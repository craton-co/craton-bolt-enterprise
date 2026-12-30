// SPDX-License-Identifier: BUSL-1.1

//! Watermarked per-device memory allocator implementing [`DeviceAllocatorSpi`].
//!
//! Enforces the three VRAM pressure tiers from blueprint Section 5.2 (Step B.1):
//! - Green (`< 75%`): pure in-VRAM execution.
//! - Yellow (`75%..=88%`): evicts unpinned cached entries to Tier 1/2.
//! - Red (`> 88%`): mandatory operator spilling (`ExecutionTier::GpuOutOfCore`)
//!   rather than returning raw OOM when spill budget allows.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bolt_core_spi::{
    BoltError, BoltResult, DeviceAllocatorSpi, DeviceId, ExecutionTier, FastHashMap, FastHashSet,
    QueryMemoryContext, RawDeviceAllocation, ReservationPermit, TenantId,
};
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};

use crate::spill::{SpillBudgetReservation, SpillHandle, SpillManager, SpillTier};

/// Upper bound on live zero-byte cache and raw allocation metadata entries per device.
const MAX_ZERO_BYTE_ENTRIES_PER_DEVICE: usize = 1024;

/// VRAM utilization watermark tier.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Watermark {
    #[default]
    Green,
    Yellow,
    Red,
}

impl Watermark {
    /// Classify `used_bytes / capacity_bytes` using exact integer arithmetic.
    pub fn classify(used_bytes: usize, capacity_bytes: usize) -> Self {
        if capacity_bytes == 0 {
            return Self::Red;
        }
        let lhs = (used_bytes as u128) * 100;
        let cap = capacity_bytes as u128;
        if lhs < cap * 75 {
            Self::Green
        } else if lhs <= cap * 88 {
            Self::Yellow
        } else {
            Self::Red
        }
    }
}

/// Per-device memory accounting snapshot.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct DeviceMemoryStats {
    pub capacity_bytes: usize,
    pub allocated_bytes: usize,
    pub pinned_bytes: usize,
    pub evictable_cache_bytes: usize,
    pub spills_triggered: u64,
    pub bytes_spilled: u64,
    /// Number of Red-watermark spill-budget reservations granted by `reserve_or_spill`.
    pub spill_reservations: u64,
    /// Total bytes reserved for spilling by `reserve_or_spill` (may exceed `bytes_spilled`
    /// if a permit is released without spilling).
    pub reserved_spill_bytes: u64,
    pub evictions: u64,
    pub watermark: Watermark,
}

struct CacheEntry {
    pinned: bool,
    fifo_seq: u64,
    data: Vec<u8>,
}

struct DeviceState {
    capacity_bytes: usize,
    allocated_bytes: usize,
    pinned_bytes: usize,
    evictable_cache_bytes: usize,
    spills_triggered: u64,
    bytes_spilled: u64,
    spill_reservations: u64,
    reserved_spill_bytes: u64,
    evictions: u64,
    cache: BTreeMap<u64, CacheEntry>,
    unpinned_order: BTreeSet<(u64, u64)>,
    next_fifo_seq: u64,
    evicting: FastHashMap<u64, bool>,
    spilled_cache: FastHashMap<u64, SpillHandle>,
    live_allocations: FastHashMap<u64, (usize, TenantId)>,
    live_reservations: FastHashMap<u64, (usize, TenantId, SpillBudgetReservation, bool)>,
    zero_byte_entries: usize,
}

impl DeviceState {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            allocated_bytes: 0,
            pinned_bytes: 0,
            evictable_cache_bytes: 0,
            spills_triggered: 0,
            bytes_spilled: 0,
            spill_reservations: 0,
            reserved_spill_bytes: 0,
            evictions: 0,
            cache: BTreeMap::new(),
            unpinned_order: BTreeSet::new(),
            next_fifo_seq: 0,
            evicting: FastHashMap::default(),
            spilled_cache: FastHashMap::default(),
            live_allocations: FastHashMap::default(),
            live_reservations: FastHashMap::default(),
            zero_byte_entries: 0,
        }
    }

    fn check_zero_byte_cap(&self, device: DeviceId) -> BoltResult<()> {
        if self.zero_byte_entries >= MAX_ZERO_BYTE_ENTRIES_PER_DEVICE {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: 0,
                available: 0,
            });
        }
        Ok(())
    }

    fn watermark(&self) -> Watermark {
        Watermark::classify(self.allocated_bytes, self.capacity_bytes)
    }

    fn to_stats(&self) -> DeviceMemoryStats {
        DeviceMemoryStats {
            capacity_bytes: self.capacity_bytes,
            allocated_bytes: self.allocated_bytes,
            pinned_bytes: self.pinned_bytes,
            evictable_cache_bytes: self.evictable_cache_bytes,
            spills_triggered: self.spills_triggered,
            bytes_spilled: self.bytes_spilled,
            spill_reservations: self.spill_reservations,
            reserved_spill_bytes: self.reserved_spill_bytes,
            evictions: self.evictions,
            watermark: self.watermark(),
        }
    }

    fn green_ceiling(&self) -> usize {
        let ceiling = ((self.capacity_bytes as u128) * 75 / 100) as usize;
        if Watermark::classify(ceiling, self.capacity_bytes) != Watermark::Green {
            ceiling.saturating_sub(1)
        } else {
            ceiling
        }
    }

    fn yellow_ceiling(&self) -> usize {
        ((self.capacity_bytes as u128) * 88 / 100) as usize
    }
}

/// Multi-device watermarked allocator backed by [`SpillManager`].
///
/// # Example
/// ```
/// # fn main() -> bolt_core_spi::BoltResult<()> {
/// use std::sync::Arc;
/// use bolt_core_spi::{DeviceAllocatorSpi, DeviceId, QueryId, QueryMemoryContext, TenantId};
/// use bolt_out_of_core::allocator::{Watermark, WatermarkedAllocator};
/// use bolt_out_of_core::spill::{SpillConfig, SpillManager};
///
/// let dir = tempfile::tempdir()?;
/// let spill = Arc::new(SpillManager::new(
///     SpillConfig {
///         pinned_host_budget_bytes: 1024,
///         nvme_budget_bytes: 1024 * 1024,
///         nvme_dir: dir.path().to_path_buf(),
///         nvme_alignment: 4096,
///     },
///     None,
/// )?);
/// let alloc = WatermarkedAllocator::new(1000, spill);
/// let dev = DeviceId(0);
/// alloc.register_device_if_absent(dev, 1000);
///
/// let ctx = QueryMemoryContext {
///     query_id: QueryId(1),
///     tenant_id: TenantId(1),
///     operator_name: "scan".into(),
///     spillable: true,
/// };
/// let permit = alloc.reserve_or_spill(dev, 500, &ctx)?;
/// assert_eq!(alloc.watermark(dev), Watermark::Green);
/// alloc.release_reservation(permit);
/// assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
/// # Ok(())
/// # }
/// ```
struct DeviceSlot {
    state: Mutex<DeviceState>,
    evict_cv: Condvar,
}

impl DeviceSlot {
    fn new(capacity_bytes: usize) -> Self {
        Self {
            state: Mutex::new(DeviceState::new(capacity_bytes)),
            evict_cv: Condvar::new(),
        }
    }

    fn wait_for_eviction(
        &self,
        guard: &mut parking_lot::MutexGuard<'_, DeviceState>,
        bytes: usize,
    ) {
        loop {
            let should_wait = !guard.evicting.is_empty()
                && guard
                    .allocated_bytes
                    .checked_add(bytes)
                    .is_some_and(|p| p > guard.capacity_bytes);
            if !should_wait {
                break;
            }
            self.evict_cv.wait(guard);
        }
    }

    fn wait_for_entry_eviction(
        &self,
        guard: &mut parking_lot::MutexGuard<'_, DeviceState>,
        id: u64,
    ) {
        while guard.evicting.contains_key(&id) {
            self.evict_cv.wait(guard);
        }
    }
}

pub struct WatermarkedAllocator {
    default_capacity_bytes: usize,
    spill_manager: Arc<SpillManager>,
    next_id: AtomicU64,
    devices: RwLock<FastHashMap<DeviceId, Arc<DeviceSlot>>>,
}

impl Drop for WatermarkedAllocator {
    fn drop(&mut self) {
        let devices = std::mem::take(self.devices.get_mut());
        for (_, slot) in devices {
            let (handles, reservations) = {
                let mut st = slot.state.lock();
                let handles: Vec<SpillHandle> = st.spilled_cache.drain().map(|(_, h)| h).collect();
                let reservations: Vec<SpillBudgetReservation> = st
                    .live_reservations
                    .drain()
                    .map(|(_, (_, _, res, _))| res)
                    .collect();
                (handles, reservations)
            };
            for h in handles {
                let _ = self.spill_manager.discard(&h);
            }
            for res in reservations {
                if res.pinned_bytes > 0 || res.nvme_bytes > 0 {
                    self.spill_manager.release_spill_budget(res);
                }
            }
        }
    }
}

impl WatermarkedAllocator {
    pub fn new(default_capacity_bytes: usize, spill_manager: Arc<SpillManager>) -> Self {
        Self {
            default_capacity_bytes,
            spill_manager,
            next_id: AtomicU64::new(1),
            devices: RwLock::new(FastHashMap::default()),
        }
    }

    fn get_slot(&self, device: DeviceId) -> Option<Arc<DeviceSlot>> {
        self.devices.read().get(&device).cloned()
    }

    fn get_or_create_slot(&self, device: DeviceId) -> Arc<DeviceSlot> {
        if let Some(slot) = self.get_slot(device) {
            return slot;
        }
        let mut map = self.devices.write();
        Arc::clone(
            map.entry(device)
                .or_insert_with(|| Arc::new(DeviceSlot::new(self.default_capacity_bytes))),
        )
    }

    fn commit_vram_reservation(
        &self,
        st: &mut DeviceState,
        device: DeviceId,
        tenant: TenantId,
        needed_bytes: usize,
        projected: usize,
        evicted: usize,
    ) -> BoltResult<ReservationPermit> {
        let is_zero_byte = needed_bytes == 0;
        if is_zero_byte {
            st.check_zero_byte_cap(device)?;
            st.zero_byte_entries = st.zero_byte_entries.saturating_add(1);
        }
        let permit_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        st.allocated_bytes = projected;
        st.live_reservations.insert(
            permit_id,
            (
                needed_bytes,
                tenant,
                SpillBudgetReservation::default(),
                is_zero_byte,
            ),
        );
        Ok(ReservationPermit {
            permit_id,
            device,
            tenant,
            reserved_bytes: needed_bytes,
            vram_bytes: needed_bytes,
            spilled_bytes: evicted,
            tier: if evicted > 0 {
                ExecutionTier::GpuOutOfCore
            } else {
                ExecutionTier::Gpu
            },
        })
    }

    pub fn register_device(&self, device: DeviceId, capacity_bytes: usize) {
        let slot = {
            let mut map = self.devices.write();
            match map.entry(device) {
                Entry::Occupied(entry) => Arc::clone(entry.get()),
                Entry::Vacant(entry) => {
                    entry.insert(Arc::new(DeviceSlot::new(capacity_bytes)));
                    return;
                }
            }
        };
        let notify = {
            let mut st = slot.state.lock();
            let grew = capacity_bytes > st.capacity_bytes;
            st.capacity_bytes = capacity_bytes;
            grew && !st.evicting.is_empty()
        };
        if notify {
            slot.evict_cv.notify_all();
        }
    }

    /// Register `device` with `capacity_bytes` only if it is not already registered,
    /// preserving any existing capacity override or live accounting state.
    pub fn register_device_if_absent(&self, device: DeviceId, capacity_bytes: usize) {
        if self.devices.read().contains_key(&device) {
            return;
        }
        self.devices
            .write()
            .entry(device)
            .or_insert_with(|| Arc::new(DeviceSlot::new(capacity_bytes)));
    }

    pub fn spill_manager(&self) -> &Arc<SpillManager> {
        &self.spill_manager
    }

    /// Register a cached buffer in VRAM accounting as unpinned (evictable under pressure).
    pub fn register_cache(&self, device: DeviceId, data: Vec<u8>) -> BoltResult<u64> {
        let len = data.len();
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let slot = self.get_or_create_slot(device);
        let mut st = slot.state.lock();
        slot.wait_for_eviction(&mut st, len);
        let Some(projected) = st.allocated_bytes.checked_add(len) else {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: len,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        };
        if projected > st.capacity_bytes {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: len,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        }
        if len == 0 {
            st.check_zero_byte_cap(device)?;
        }
        let fifo_seq = st.next_fifo_seq;
        let next_seq = fifo_seq
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("cache fifo sequence exhausted".into()))?;
        if len == 0 {
            st.zero_byte_entries = st.zero_byte_entries.saturating_add(1);
        }
        st.next_fifo_seq = next_seq;
        st.allocated_bytes = projected;
        st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_add(len);
        st.cache.insert(
            id,
            CacheEntry {
                pinned: false,
                fifo_seq,
                data,
            },
        );
        st.unpinned_order.insert((fifo_seq, id));
        Ok(id)
    }

    /// Pin a cached entry so Yellow/Red pressure cannot evict it.
    pub fn pin_cache(&self, device: DeviceId, cache_id: u64) -> BoltResult<()> {
        let slot = self
            .get_slot(device)
            .ok_or_else(|| BoltError::NotFound(format!("device {} not registered", device.0)))?;
        let mut st = slot.state.lock();
        slot.wait_for_entry_eviction(&mut st, cache_id);
        let entry = st
            .cache
            .get_mut(&cache_id)
            .ok_or_else(|| BoltError::NotFound(format!("cache entry {cache_id} not found")))?;
        if !entry.pinned {
            let len = entry.data.len();
            let fifo_seq = entry.fifo_seq;
            entry.pinned = true;
            st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_sub(len);
            st.pinned_bytes = st.pinned_bytes.saturating_add(len);
            st.unpinned_order.remove(&(fifo_seq, cache_id));
        }
        Ok(())
    }

    /// Unpin a previously pinned cached entry.
    pub fn unpin_cache(&self, device: DeviceId, cache_id: u64) -> BoltResult<()> {
        let slot = self
            .get_slot(device)
            .ok_or_else(|| BoltError::NotFound(format!("device {} not registered", device.0)))?;
        let mut st = slot.state.lock();
        slot.wait_for_entry_eviction(&mut st, cache_id);
        let fifo_seq = st.next_fifo_seq;
        let entry = st
            .cache
            .get_mut(&cache_id)
            .ok_or_else(|| BoltError::NotFound(format!("cache entry {cache_id} not found")))?;
        if entry.pinned {
            let next_seq = fifo_seq
                .checked_add(1)
                .ok_or_else(|| BoltError::Internal("cache fifo sequence exhausted".into()))?;
            let len = entry.data.len();
            entry.pinned = false;
            entry.fifo_seq = fifo_seq;
            st.next_fifo_seq = next_seq;
            st.pinned_bytes = st.pinned_bytes.saturating_sub(len);
            st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_add(len);
            st.unpinned_order.insert((fifo_seq, cache_id));
        }
        Ok(())
    }

    /// Return the spill handle if a cached entry was evicted to Tier 1/2.
    pub fn spilled_cache_handle(&self, device: DeviceId, cache_id: u64) -> Option<SpillHandle> {
        let slot = self.get_slot(device)?;
        let mut st = slot.state.lock();
        slot.wait_for_entry_eviction(&mut st, cache_id);
        st.spilled_cache.get(&cache_id).cloned()
    }

    /// Remove and return the spill handle for an evicted cache entry, preventing map growth.
    pub fn take_spilled_cache_handle(
        &self,
        device: DeviceId,
        cache_id: u64,
    ) -> Option<SpillHandle> {
        let slot = self.get_slot(device)?;
        let mut st = slot.state.lock();
        slot.wait_for_entry_eviction(&mut st, cache_id);
        st.spilled_cache.remove(&cache_id)
    }

    /// Remove a resident or spilled cache entry and reclaim its VRAM / spill accounting.
    pub fn remove_cache(&self, device: DeviceId, cache_id: u64) -> bool {
        let Some(slot) = self.get_slot(device) else {
            return false;
        };
        let (removed, spilled_handle, notify) = {
            let mut st = slot.state.lock();
            let (resident, freed_bytes) = if let Some(entry) = st.cache.remove(&cache_id) {
                let len = entry.data.len();
                if len == 0 {
                    st.zero_byte_entries = st.zero_byte_entries.saturating_sub(1);
                }
                st.allocated_bytes = st.allocated_bytes.saturating_sub(len);
                if entry.pinned {
                    st.pinned_bytes = st.pinned_bytes.saturating_sub(len);
                } else {
                    st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_sub(len);
                    st.unpinned_order.remove(&(entry.fifo_seq, cache_id));
                }
                (true, len)
            } else {
                (false, 0)
            };
            let mut marked_evicting = false;
            if let Some(discarded) = st.evicting.get_mut(&cache_id) {
                *discarded = true;
                marked_evicting = true;
            }
            let spilled = st.spilled_cache.remove(&cache_id);
            let notify = freed_bytes > 0 && !st.evicting.is_empty();
            (resident || marked_evicting, spilled, notify)
        };
        if notify {
            slot.evict_cv.notify_all();
        }
        if let Some(handle) = spilled_handle {
            let _ = self.spill_manager.discard(&handle);
            return true;
        }
        removed
    }

    /// Spill `data` using the spill-budget reservation attached to `permit` so the
    /// spill budget is not double-counted.
    ///
    /// # Single-writer contract
    /// While concurrent calls sharing the same `&ReservationPermit` remain memory-safe
    /// and never double-count or leak reserved budget, a single logical writer should
    /// consume a permit's attached reservation so another thread does not transiently
    /// see an empty reservation while an in-flight spill holds it.
    pub fn spill_with_reservation(
        &self,
        permit: &ReservationPermit,
        data: &[u8],
    ) -> BoltResult<SpillHandle> {
        let slot = self.get_slot(permit.device).ok_or_else(|| {
            BoltError::NotFound(format!("device {} not registered", permit.device.0))
        })?;
        let reservation = {
            let mut st = slot.state.lock();
            let (_, tracked_tenant, res, _) = st
                .live_reservations
                .get_mut(&permit.permit_id)
                .ok_or_else(|| {
                    BoltError::NotFound(format!(
                        "reservation permit {} not found on device {}",
                        permit.permit_id, permit.device.0
                    ))
                })?;
            if *tracked_tenant != permit.tenant {
                return Err(BoltError::SecurityViolation(format!(
                    "reservation permit {} tenant mismatch on device {}: expected {}, got {}",
                    permit.permit_id, permit.device.0, tracked_tenant.0, permit.tenant.0
                )));
            }
            std::mem::take(res)
        };

        struct SpillReservationGuard<'a> {
            alloc: &'a WatermarkedAllocator,
            slot: &'a DeviceSlot,
            permit_id: u64,
            reservation: SpillBudgetReservation,
            spilled_ok: bool,
            spilled_bytes: usize,
        }
        impl SpillReservationGuard<'_> {
            fn return_now(&mut self) {
                let spilled_ok = std::mem::take(&mut self.spilled_ok);
                let to_return = std::mem::take(&mut self.reservation);
                if !spilled_ok && to_return.pinned_bytes == 0 && to_return.nvme_bytes == 0 {
                    return;
                }
                let orphan = {
                    let mut st = self.slot.state.lock();
                    if spilled_ok {
                        st.spills_triggered = st.spills_triggered.saturating_add(1);
                        st.bytes_spilled =
                            st.bytes_spilled.saturating_add(self.spilled_bytes as u64);
                    }
                    if let Some((_, _, res, _)) = st.live_reservations.get_mut(&self.permit_id) {
                        if to_return.pinned_bytes > 0 || to_return.nvme_bytes > 0 {
                            res.instance_id = to_return.instance_id;
                        }
                        res.pinned_bytes = res.pinned_bytes.saturating_add(to_return.pinned_bytes);
                        res.nvme_bytes = res.nvme_bytes.saturating_add(to_return.nvme_bytes);
                        None
                    } else {
                        Some(to_return)
                    }
                };
                if let Some(rem) = orphan {
                    self.alloc.spill_manager.release_spill_budget(rem);
                }
            }
        }
        impl Drop for SpillReservationGuard<'_> {
            fn drop(&mut self) {
                self.return_now();
            }
        }

        let mut res_guard = SpillReservationGuard {
            alloc: self,
            slot: &slot,
            permit_id: permit.permit_id,
            reservation,
            spilled_ok: false,
            spilled_bytes: data.len(),
        };
        let attempted = SpillBudgetReservation {
            instance_id: res_guard.reservation.instance_id,
            pinned_bytes: res_guard.reservation.pinned_bytes,
            nvme_bytes: res_guard.reservation.nvme_bytes,
        };
        let result = match self
            .spill_manager
            .spill_consuming_reservation(data, attempted)
        {
            Ok((handle, mut remaining)) => {
                if handle.tier() == SpillTier::Nvme && remaining.pinned_bytes > 0 {
                    let rel = data.len().min(remaining.pinned_bytes);
                    remaining.pinned_bytes -= rel;
                    self.spill_manager
                        .release_spill_budget(SpillBudgetReservation {
                            instance_id: remaining.instance_id,
                            pinned_bytes: rel,
                            nvme_bytes: 0,
                        });
                    if remaining.pinned_bytes == 0 && remaining.nvme_bytes == 0 {
                        remaining.instance_id = [0; 8];
                    }
                } else if handle.tier() == SpillTier::PinnedHost && remaining.nvme_bytes > 0 {
                    let rel = remaining.nvme_bytes;
                    remaining.nvme_bytes = 0;
                    self.spill_manager
                        .release_spill_budget(SpillBudgetReservation {
                            instance_id: remaining.instance_id,
                            pinned_bytes: 0,
                            nvme_bytes: rel,
                        });
                    if remaining.pinned_bytes == 0 {
                        remaining.instance_id = [0; 8];
                    }
                }
                res_guard.spilled_ok = true;
                res_guard.reservation = remaining;
                Ok(handle)
            }
            Err(err) => Err(err),
        };
        res_guard.return_now();
        result
    }

    /// Release a previously granted [`ReservationPermit`] from VRAM and spill accounting.
    pub fn release_reservation(&self, permit: ReservationPermit) {
        <Self as DeviceAllocatorSpi>::release_reservation(self, permit);
    }

    /// Release a previously allocated raw device buffer from VRAM accounting.
    pub fn release_allocation(&self, alloc: RawDeviceAllocation) {
        <Self as DeviceAllocatorSpi>::release_allocation(self, alloc);
    }

    /// Evict unpinned cache entries in FIFO order to Tier 1/2 until `target_bytes` are reclaimed.
    pub fn evict_unpinned(&self, device: DeviceId, target_bytes: usize) -> BoltResult<usize> {
        let mut evicted_total = 0usize;
        self.evict_unpinned_tracking(device, target_bytes, &mut evicted_total)?;
        Ok(evicted_total)
    }

    fn evict_unpinned_tracking(
        &self,
        device: DeviceId,
        target_bytes: usize,
        evicted_total: &mut usize,
    ) -> BoltResult<()> {
        if target_bytes == 0 {
            return Ok(());
        }

        let Some(slot) = self.get_slot(device) else {
            return Ok(());
        };

        fn pull_unpinned_victims(
            st: &mut DeviceState,
            needed: usize,
            skipped: &FastHashSet<u64>,
            out: &mut VecDeque<(u64, u64, Vec<u8>)>,
        ) -> usize {
            if needed == 0 {
                return 0;
            }
            let mut pulled = 0usize;
            let mut cursor = (0u64, 0u64);
            while pulled < needed {
                let Some(&(seq, id)) = st.unpinned_order.range(cursor..).next() else {
                    break;
                };
                let next_cursor = id
                    .checked_add(1)
                    .map(|next_id| (seq, next_id))
                    .or_else(|| seq.checked_add(1).map(|next_seq| (next_seq, 0)));
                if !skipped.contains(&id) {
                    st.unpinned_order.remove(&(seq, id));
                    if let Some(entry) = st.cache.remove(&id) {
                        let len = entry.data.len();
                        if len == 0 {
                            // Drop empty entries directly instead of consuming a spill slot.
                            st.zero_byte_entries = st.zero_byte_entries.saturating_sub(1);
                            st.evictions = st.evictions.saturating_add(1);
                        } else {
                            // Keep `allocated_bytes` charged until spill succeeds so concurrent
                            // allocators cannot steal VRAM that might be rolled back on spill failure.
                            st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_sub(len);
                            st.evicting.insert(id, false);
                            pulled = pulled.saturating_add(len);
                            out.push_back((id, seq, entry.data));
                        }
                    }
                }
                let Some(next) = next_cursor else {
                    break;
                };
                cursor = next;
            }
            pulled
        }

        let mut skipped: FastHashSet<u64> = FastHashSet::default();
        let mut victims: VecDeque<(u64, u64, Vec<u8>)> = VecDeque::new();
        let mut pending_bytes = {
            let mut st = slot.state.lock();
            pull_unpinned_victims(&mut st, target_bytes, &skipped, &mut victims)
        };

        struct EvictUnpinnedGuard<'a> {
            slot: &'a DeviceSlot,
            current: Option<(u64, u64, Vec<u8>)>,
            pending: VecDeque<(u64, u64, Vec<u8>)>,
        }
        impl EvictUnpinnedGuard<'_> {
            fn rollback_one(st: &mut DeviceState, id: u64, fifo_seq: u64, data: Vec<u8>) -> usize {
                let len = data.len();
                if st.evicting.remove(&id).unwrap_or(false) {
                    st.allocated_bytes = st.allocated_bytes.saturating_sub(len);
                    len
                } else {
                    st.evictable_cache_bytes = st.evictable_cache_bytes.saturating_add(len);
                    st.cache.insert(
                        id,
                        CacheEntry {
                            pinned: false,
                            fifo_seq,
                            data,
                        },
                    );
                    st.unpinned_order.insert((fifo_seq, id));
                    0
                }
            }
        }
        impl Drop for EvictUnpinnedGuard<'_> {
            fn drop(&mut self) {
                if self.current.is_none() && self.pending.is_empty() {
                    return;
                }
                {
                    let mut st = self.slot.state.lock();
                    if let Some((id, fifo_seq, data)) = self.current.take() {
                        Self::rollback_one(&mut st, id, fifo_seq, data);
                    }
                    for (rem_id, rem_seq, rem_data) in self.pending.drain(..) {
                        Self::rollback_one(&mut st, rem_id, rem_seq, rem_data);
                    }
                }
                self.slot.evict_cv.notify_all();
            }
        }

        let mut discarded_total = 0usize;
        let mut last_err: Option<BoltError> = None;
        let mut evict_guard = EvictUnpinnedGuard {
            slot: &slot,
            current: None,
            pending: victims,
        };
        while let Some((id, fifo_seq, data)) = evict_guard.pending.pop_front() {
            let len = data.len();
            pending_bytes = pending_bytes.saturating_sub(len);
            let (already_discarded, notify) = {
                let mut st = slot.state.lock();
                if st.evicting.get(&id).copied() == Some(true) {
                    let before = st.allocated_bytes;
                    st.evicting.remove(&id);
                    st.allocated_bytes = st.allocated_bytes.saturating_sub(len);
                    (true, st.evicting.is_empty() || st.allocated_bytes < before)
                } else {
                    (false, false)
                }
            };
            if notify {
                slot.evict_cv.notify_all();
            }
            if already_discarded {
                discarded_total = discarded_total.saturating_add(len);
                continue;
            }
            evict_guard.current = Some((id, fifo_seq, data));
            let spill_res = {
                let (_, _, ref cur_data) = evict_guard.current.as_ref().expect("current set");
                self.spill_manager.spill(cur_data)
            };
            match spill_res {
                Ok(handle) => {
                    let (_, _, data) = evict_guard.current.take().expect("current set");
                    let len = data.len();
                    let (discard_handle, notify) = {
                        let mut st = slot.state.lock();
                        let before = st.allocated_bytes;
                        st.allocated_bytes = st.allocated_bytes.saturating_sub(len);
                        let discarded = st.evicting.remove(&id).unwrap_or(false);
                        let notify = st.evicting.is_empty() || st.allocated_bytes < before;
                        if discarded {
                            (Some(handle), notify)
                        } else {
                            st.spilled_cache.insert(id, handle);
                            st.evictions = st.evictions.saturating_add(1);
                            st.spills_triggered = st.spills_triggered.saturating_add(1);
                            st.bytes_spilled = st.bytes_spilled.saturating_add(len as u64);
                            (None, notify)
                        }
                    };
                    if notify {
                        slot.evict_cv.notify_all();
                    }
                    if let Some(h) = discard_handle {
                        let _ = self.spill_manager.discard(&h);
                        discarded_total = discarded_total.saturating_add(len);
                    } else {
                        *evicted_total = evicted_total.saturating_add(len);
                    }
                }
                Err(BoltError::OutOfMemory {
                    requested,
                    available,
                    ..
                }) => {
                    // Roll back an oversized/unspillable victim and keep scanning newer entries.
                    let (_, fifo_seq, data) = evict_guard.current.take().expect("current set");
                    skipped.insert(id);
                    let freed = {
                        let mut st = slot.state.lock();
                        let freed = EvictUnpinnedGuard::rollback_one(&mut st, id, fifo_seq, data);
                        let remaining_target = target_bytes
                            .saturating_sub(*evicted_total)
                            .saturating_sub(discarded_total)
                            .saturating_sub(freed)
                            .saturating_sub(pending_bytes);
                        let pulled = pull_unpinned_victims(
                            &mut st,
                            remaining_target,
                            &skipped,
                            &mut evict_guard.pending,
                        );
                        pending_bytes = pending_bytes.saturating_add(pulled);
                        freed
                    };
                    slot.evict_cv.notify_all();
                    if freed > 0 {
                        discarded_total = discarded_total.saturating_add(freed);
                    } else {
                        last_err = Some(BoltError::OutOfMemory {
                            device: device.0,
                            requested,
                            available,
                        });
                    }
                }
                Err(err) => {
                    drop(evict_guard);
                    return Err(err);
                }
            }
        }
        if *evicted_total == 0 && discarded_total == 0 {
            if let Some(err) = last_err {
                return Err(err);
            }
        }

        if *evicted_total > 0 {
            tracing::debug!(
                device = device.0,
                evicted_total = *evicted_total,
                "evicted unpinned cache entries"
            );
        }
        Ok(())
    }

    pub fn watermark(&self, device: DeviceId) -> Watermark {
        self.get_slot(device)
            .map(|slot| slot.state.lock().watermark())
            .unwrap_or_else(|| Watermark::classify(0, self.default_capacity_bytes))
    }

    pub fn device_stats(&self, device: DeviceId) -> DeviceMemoryStats {
        match self.get_slot(device) {
            Some(slot) => slot.state.lock().to_stats(),
            None => DeviceMemoryStats {
                capacity_bytes: self.default_capacity_bytes,
                watermark: Watermark::classify(0, self.default_capacity_bytes),
                ..DeviceMemoryStats::default()
            },
        }
    }

    /// Return memory statistics for all registered devices.
    pub fn all_device_stats(&self) -> Vec<(DeviceId, DeviceMemoryStats)> {
        let slots: Vec<(DeviceId, Arc<DeviceSlot>)> = self
            .devices
            .read()
            .iter()
            .map(|(&device, slot)| (device, Arc::clone(slot)))
            .collect();
        slots
            .into_iter()
            .map(|(device, slot)| (device, slot.state.lock().to_stats()))
            .collect()
    }
}

impl DeviceAllocatorSpi for WatermarkedAllocator {
    fn allocate(
        &self,
        device: DeviceId,
        bytes: usize,
        align: usize,
        tenant: TenantId,
    ) -> BoltResult<RawDeviceAllocation> {
        if !align.is_power_of_two() {
            return Err(BoltError::InvalidArgument(format!(
                "alignment must be a non-zero power of two, got {align}"
            )));
        }
        let slot = self.get_or_create_slot(device);
        let (cap, projected, evict_target) = {
            let mut st = slot.state.lock();
            slot.wait_for_eviction(&mut st, bytes);
            if bytes == 0 {
                st.check_zero_byte_cap(device)?;
            }
            let Some(projected) = st.allocated_bytes.checked_add(bytes) else {
                return Err(BoltError::OutOfMemory {
                    device: device.0,
                    requested: bytes,
                    available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
                });
            };
            let wm = Watermark::classify(projected, st.capacity_bytes);
            let target = if bytes == 0 || wm == Watermark::Green {
                0
            } else {
                projected.saturating_sub(st.green_ceiling())
            };
            (st.capacity_bytes, projected, target)
        };

        let evict_err = if evict_target > 0 {
            self.evict_unpinned(device, evict_target).err()
        } else {
            None
        };
        if let Some(err) = evict_err.as_ref().filter(|_| projected <= cap) {
            tracing::warn!(
                device = device.0,
                evict_target,
                error = %err,
                "opportunistic Yellow-watermark eviction failed"
            );
        }

        let mut st = slot.state.lock();
        slot.wait_for_eviction(&mut st, bytes);
        let Some(post_projected) = st.allocated_bytes.checked_add(bytes) else {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: bytes,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        };
        if post_projected > st.capacity_bytes {
            if let Some(err) =
                evict_err.filter(|e| projected > cap && !matches!(e, BoltError::OutOfMemory { .. }))
            {
                return Err(err);
            }
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: bytes,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        }
        if bytes == 0 {
            st.check_zero_byte_cap(device)?;
            st.zero_byte_entries = st.zero_byte_entries.saturating_add(1);
        }
        let handle_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        st.allocated_bytes = post_projected;
        st.live_allocations.insert(handle_id, (bytes, tenant));
        Ok(RawDeviceAllocation {
            device,
            bytes,
            align,
            tenant,
            handle_id,
        })
    }

    fn reserve_or_spill(
        &self,
        device: DeviceId,
        needed_bytes: usize,
        ctx: &QueryMemoryContext,
    ) -> BoltResult<ReservationPermit> {
        let slot = self.get_or_create_slot(device);
        let (cap, projected, target) = {
            let mut st = slot.state.lock();
            slot.wait_for_eviction(&mut st, needed_bytes);
            if needed_bytes == 0 {
                st.check_zero_byte_cap(device)?;
            }
            let Some(projected) = st.allocated_bytes.checked_add(needed_bytes) else {
                return Err(BoltError::OutOfMemory {
                    device: device.0,
                    requested: needed_bytes,
                    available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
                });
            };
            let wm = Watermark::classify(projected, st.capacity_bytes);
            if wm == Watermark::Green && projected <= st.capacity_bytes {
                // Commit immediately while holding the lock so concurrent callers cannot oversubscribe.
                return self.commit_vram_reservation(
                    &mut st,
                    device,
                    ctx.tenant_id,
                    needed_bytes,
                    projected,
                    0,
                );
            }
            let target = if needed_bytes == 0 {
                0
            } else {
                projected.saturating_sub(st.green_ceiling())
            };
            (st.capacity_bytes, projected, target)
        };

        // Yellow and Red first evict unpinned cached entries to Tier 1/2.
        // Eviction failure is only fatal when a non-spillable request still exceeds VRAM
        // capacity after re-checking under lock (partial eviction or concurrent free may suffice).
        let mut evicted = 0usize;
        let evict_err = if target > 0 {
            match self.evict_unpinned_tracking(device, target, &mut evicted) {
                Ok(()) => None,
                Err(err) => {
                    if !(projected > cap && !ctx.spillable) {
                        tracing::warn!(
                            device = device.0,
                            target,
                            evicted,
                            error = %err,
                            "opportunistic cache eviction failed"
                        );
                    }
                    Some(err)
                }
            }
        } else {
            None
        };

        let mut st = slot.state.lock();
        slot.wait_for_eviction(&mut st, needed_bytes);
        let Some(post_projected) = st.allocated_bytes.checked_add(needed_bytes) else {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: needed_bytes,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        };
        let post_wm = Watermark::classify(post_projected, st.capacity_bytes);

        if post_wm != Watermark::Red && post_projected <= st.capacity_bytes {
            return self.commit_vram_reservation(
                &mut st,
                device,
                ctx.tenant_id,
                needed_bytes,
                post_projected,
                evicted,
            );
        }

        // Red watermark (or Yellow pushed over capacity).
        if !ctx.spillable {
            if post_projected > st.capacity_bytes {
                if let Some(err) = evict_err
                    .filter(|e| projected > cap && !matches!(e, BoltError::OutOfMemory { .. }))
                {
                    return Err(err);
                }
                return Err(BoltError::OutOfMemory {
                    device: device.0,
                    requested: needed_bytes,
                    available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
                });
            }
            return self.commit_vram_reservation(
                &mut st,
                device,
                ctx.tenant_id,
                needed_bytes,
                post_projected,
                evicted,
            );
        }

        let spill_needed = if post_wm == Watermark::Red || post_projected > st.capacity_bytes {
            let excess = post_projected.saturating_sub(st.yellow_ceiling());
            let mandatory = if needed_bytes > 0 {
                excess.min(needed_bytes).max(1)
            } else {
                0
            };
            let raw_spill = if post_projected > st.capacity_bytes {
                mandatory.max(post_projected - st.capacity_bytes)
            } else {
                mandatory
            };
            raw_spill.min(needed_bytes)
        } else {
            0
        };

        let vram_delta = needed_bytes - spill_needed;
        let Some(new_allocated) = st.allocated_bytes.checked_add(vram_delta) else {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: needed_bytes,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        };
        if new_allocated > st.capacity_bytes {
            return Err(BoltError::OutOfMemory {
                device: device.0,
                requested: needed_bytes,
                available: st.capacity_bytes.saturating_sub(st.allocated_bytes),
            });
        }

        let is_zero_byte = needed_bytes == 0;
        if is_zero_byte {
            st.check_zero_byte_cap(device)?;
        }

        let spill_res = self
            .spill_manager
            .reserve_spill_budget(spill_needed)
            .map_err(|_| BoltError::OutOfMemory {
                device: device.0,
                requested: needed_bytes,
                available: vram_delta.saturating_add(
                    self.spill_manager
                        .available_spill_bytes()
                        .min(spill_needed.saturating_sub(1)),
                ),
            })?;

        if is_zero_byte {
            st.zero_byte_entries = st.zero_byte_entries.saturating_add(1);
        }
        let permit_id = self.next_id.fetch_add(1, Ordering::Relaxed);
        st.allocated_bytes = new_allocated;
        st.live_reservations.insert(
            permit_id,
            (vram_delta, ctx.tenant_id, spill_res, is_zero_byte),
        );
        if spill_needed > 0 {
            st.spill_reservations = st.spill_reservations.saturating_add(1);
            st.reserved_spill_bytes = st.reserved_spill_bytes.saturating_add(spill_needed as u64);
        }

        tracing::debug!(
            device = device.0,
            query_id = ctx.query_id.0,
            operator = %ctx.operator_name,
            needed_bytes,
            evicted,
            spill_needed,
            projected,
            "granting out-of-core reservation permit"
        );

        Ok(ReservationPermit {
            permit_id,
            device,
            tenant: ctx.tenant_id,
            reserved_bytes: needed_bytes,
            vram_bytes: vram_delta,
            spilled_bytes: evicted.saturating_add(spill_needed),
            tier: if evicted > 0 || spill_needed > 0 {
                ExecutionTier::GpuOutOfCore
            } else {
                ExecutionTier::Gpu
            },
        })
    }

    fn release_allocation(&self, alloc: RawDeviceAllocation) {
        let Some(slot) = self.get_slot(alloc.device) else {
            return;
        };
        let notify = {
            let mut st = slot.state.lock();
            match st.live_allocations.entry(alloc.handle_id) {
                Entry::Occupied(entry) if entry.get().1 == alloc.tenant => {
                    let (tracked_bytes, _) = entry.remove();
                    if tracked_bytes == 0 {
                        st.zero_byte_entries = st.zero_byte_entries.saturating_sub(1);
                    }
                    st.allocated_bytes = st.allocated_bytes.saturating_sub(tracked_bytes);
                    tracked_bytes > 0 && !st.evicting.is_empty()
                }
                Entry::Occupied(entry) => {
                    tracing::warn!(
                        device = alloc.device.0,
                        handle_id = alloc.handle_id,
                        expected_tenant = entry.get().1 .0,
                        got_tenant = alloc.tenant.0,
                        "ignoring cross-tenant release of allocation"
                    );
                    false
                }
                Entry::Vacant(_) => {
                    tracing::warn!(
                        device = alloc.device.0,
                        handle_id = alloc.handle_id,
                        "ignoring release of unknown or already-released allocation"
                    );
                    false
                }
            }
        };
        if notify {
            slot.evict_cv.notify_all();
        }
    }

    fn release_reservation(&self, permit: ReservationPermit) {
        let Some(slot) = self.get_slot(permit.device) else {
            return;
        };
        let (spill_res, notify) = {
            let mut st = slot.state.lock();
            match st.live_reservations.entry(permit.permit_id) {
                Entry::Occupied(entry) if entry.get().1 == permit.tenant => {
                    let (vram_bytes, _, spill_res, is_zero_byte) = entry.remove();
                    if is_zero_byte {
                        st.zero_byte_entries = st.zero_byte_entries.saturating_sub(1);
                    }
                    st.allocated_bytes = st.allocated_bytes.saturating_sub(vram_bytes);
                    let notify = vram_bytes > 0 && !st.evicting.is_empty();
                    (Some(spill_res), notify)
                }
                Entry::Occupied(entry) => {
                    tracing::warn!(
                        device = permit.device.0,
                        permit_id = permit.permit_id,
                        expected_tenant = entry.get().1 .0,
                        got_tenant = permit.tenant.0,
                        "ignoring cross-tenant release of reservation permit"
                    );
                    (None, false)
                }
                Entry::Vacant(_) => {
                    tracing::warn!(
                        device = permit.device.0,
                        permit_id = permit.permit_id,
                        "ignoring release of unknown or already-released reservation permit"
                    );
                    (None, false)
                }
            }
        };
        if notify {
            slot.evict_cv.notify_all();
        }
        if let Some(res) = spill_res {
            self.spill_manager.release_spill_budget(res);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spill::SpillConfig;

    #[test]
    fn all_device_stats_snapshots_all_registered_devices() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 4096,
                    nvme_budget_bytes: 1024 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, spill);
        assert!(alloc.all_device_stats().is_empty());

        let d0 = DeviceId(0);
        let d1 = DeviceId(1);
        alloc.register_device(d0, 1000);
        alloc.register_device(d1, 2000);
        let a0 = alloc.allocate(d0, 800, 64, TenantId(1)).unwrap();
        let a1 = alloc.allocate(d1, 500, 64, TenantId(1)).unwrap();

        let all: FastHashMap<DeviceId, DeviceMemoryStats> =
            alloc.all_device_stats().into_iter().collect();
        assert_eq!(all.len(), 2);

        let s0 = all.get(&d0).expect("device 0 stats");
        assert_eq!(s0.capacity_bytes, 1000);
        assert_eq!(s0.allocated_bytes, 800);
        assert_eq!(s0.watermark, Watermark::Yellow);
        assert_eq!(s0.allocated_bytes, alloc.device_stats(d0).allocated_bytes);

        let s1 = all.get(&d1).expect("device 1 stats");
        assert_eq!(s1.capacity_bytes, 2000);
        assert_eq!(s1.allocated_bytes, 500);
        assert_eq!(s1.watermark, Watermark::Green);
        assert_eq!(s1.allocated_bytes, alloc.device_stats(d1).allocated_bytes);

        alloc.release_allocation(a0);
        alloc.release_allocation(a1);
        let after: FastHashMap<DeviceId, DeviceMemoryStats> =
            alloc.all_device_stats().into_iter().collect();
        assert_eq!(after[&d0].allocated_bytes, 0);
        assert_eq!(after[&d1].allocated_bytes, 0);
    }

    #[test]
    fn spill_with_reservation_and_evict_unpinned_panic_restore_accounting() {
        use crate::spill::BlockCipherHook;

        struct PanickingEncryptCipher;
        impl BlockCipherHook for PanickingEncryptCipher {
            fn encrypt(&self, _plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                panic!("simulated encrypt panic");
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 4096,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(Arc::new(PanickingEncryptCipher)),
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);

        // 1. Panic in spill_with_reservation returns the reserved spill budget to the permit.
        let fill = alloc.allocate(dev, 900, 64, TenantId(1)).unwrap();
        let ctx = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "sort".into(),
            spillable: true,
        };
        let permit = alloc.reserve_or_spill(dev, 500, &ctx).unwrap();
        assert_eq!(spill.available_spill_bytes(), 0);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            alloc.spill_with_reservation(&permit, &vec![0xABu8; 500])
        }));
        assert!(res.is_err());
        alloc.release_reservation(permit);
        assert_eq!(spill.available_spill_bytes(), 4096);
        alloc.release_allocation(fill);

        // 2. Panic in evict_unpinned rolls victim cache entries back cleanly.
        let cid = alloc.register_cache(dev, vec![0xCDu8; 400]).unwrap();
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            alloc.evict_unpinned(dev, 400)
        }));
        assert!(res2.is_err());
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 400);
        assert_eq!(alloc.device_stats(dev).evictable_cache_bytes, 400);
        assert!(alloc.remove_cache(dev, cid));
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    struct BlockingCipher {
        entered: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl crate::spill::BlockCipherHook for BlockingCipher {
        fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
            if let Some(tx) = self.entered.lock().take() {
                let _ = tx.send(());
                let _ = self.release.lock().recv();
            }
            Ok(plaintext.to_vec())
        }
        fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
            Ok(ciphertext.to_vec())
        }
    }

    #[test]
    fn concurrent_allocate_and_reserve_wait_for_inflight_eviction() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(BlockingCipher {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let fill = alloc.allocate(dev, 400, 64, TenantId(1)).unwrap();
        let _cache = alloc.register_cache(dev, vec![0xAAu8; 500]).unwrap();

        // Thread A starts evicting the 500B cache and blocks inside spill encryption.
        let alloc_a = Arc::clone(&alloc);
        let thread_a = std::thread::spawn(move || alloc_a.allocate(dev, 200, 64, TenantId(1)));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("thread A entered eviction");

        // Thread B (allocate) and Thread C (non-spillable reserve_or_spill) both project
        // 900 + 200 > 1000 while eviction is in flight, so both must wait instead of OOMing.
        let (done_tx, done_rx) = mpsc::channel();
        let alloc_b = Arc::clone(&alloc);
        let done_b = done_tx.clone();
        let thread_b = std::thread::spawn(move || {
            let res = alloc_b.allocate(dev, 200, 64, TenantId(2));
            let _ = done_b.send("b");
            res
        });
        let alloc_c = Arc::clone(&alloc);
        let thread_c = std::thread::spawn(move || {
            let ctx = QueryMemoryContext {
                query_id: bolt_core_spi::QueryId(7),
                tenant_id: TenantId(3),
                operator_name: "lookup".into(),
                spillable: false,
            };
            let res = alloc_c.reserve_or_spill(dev, 200, &ctx);
            let _ = done_tx.send("c");
            res
        });

        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "waiters must block while eviction is in flight"
        );
        release_tx.send(()).expect("release eviction");

        let a_alloc = thread_a.join().unwrap().expect("thread A succeeds");
        let b_alloc = thread_b
            .join()
            .unwrap()
            .expect("thread B waited and succeeded");
        let c_permit = thread_c
            .join()
            .unwrap()
            .expect("thread C waited and succeeded");
        assert_eq!(c_permit.tenant, TenantId(3));
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 1000);

        alloc.release_reservation(c_permit);
        alloc.release_allocation(b_alloc);
        alloc.release_allocation(a_alloc);
        alloc.release_allocation(fill);
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn concurrent_register_cache_waits_for_inflight_eviction() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(BlockingCipher {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let fill = alloc.allocate(dev, 400, 64, TenantId(1)).unwrap();
        let _cache = alloc.register_cache(dev, vec![0xAAu8; 500]).unwrap();

        // Thread A triggers eviction of the 500B cache and blocks in encryption.
        let alloc_a = Arc::clone(&alloc);
        let thread_a = std::thread::spawn(move || alloc_a.allocate(dev, 200, 64, TenantId(1)));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("thread A entered eviction");

        // Thread B calls register_cache projecting 900 + 200 > 1000 and must wait.
        let (done_tx, done_rx) = mpsc::channel();
        let alloc_b = Arc::clone(&alloc);
        let thread_b = std::thread::spawn(move || {
            let res = alloc_b.register_cache(dev, vec![0xBBu8; 200]);
            let _ = done_tx.send(());
            res
        });

        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "register_cache must wait while eviction is in flight"
        );
        release_tx.send(()).expect("release eviction");

        let a_alloc = thread_a.join().unwrap().expect("thread A succeeds");
        let b_cache = thread_b
            .join()
            .unwrap()
            .expect("register_cache waited and succeeded");
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 800);
        assert!(alloc.remove_cache(dev, b_cache));
        alloc.release_allocation(a_alloc);
        alloc.release_allocation(fill);
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn cross_tenant_allocation_and_reservation_operations_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 4096,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);

        let raw_a = alloc.allocate(dev, 900, 64, TenantId(1)).unwrap();
        let ctx_a = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "sort".into(),
            spillable: true,
        };
        let permit_a = alloc.reserve_or_spill(dev, 500, &ctx_a).unwrap();
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 900);
        assert_eq!(spill.available_spill_bytes(), 0);

        // Wrong tenant cannot consume Tenant 1's reserved spill budget.
        let forged_permit = ReservationPermit {
            permit_id: permit_a.permit_id,
            device: permit_a.device,
            tenant: TenantId(2),
            reserved_bytes: permit_a.reserved_bytes,
            vram_bytes: permit_a.vram_bytes,
            spilled_bytes: permit_a.spilled_bytes,
            tier: permit_a.tier,
        };
        assert!(matches!(
            alloc.spill_with_reservation(&forged_permit, &vec![0xAAu8; 500]),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(spill.available_spill_bytes(), 0);

        // Wrong tenant cannot release Tenant 1's allocation or reservation.
        let forged_alloc = RawDeviceAllocation {
            device: raw_a.device,
            bytes: raw_a.bytes,
            align: raw_a.align,
            tenant: TenantId(2),
            handle_id: raw_a.handle_id,
        };
        alloc.release_allocation(forged_alloc);
        alloc.release_reservation(forged_permit);
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 900);
        assert_eq!(spill.available_spill_bytes(), 0);

        // Owning tenant can still consume its reservation and release both cleanly.
        let handle = alloc
            .spill_with_reservation(&permit_a, &vec![0xBBu8; 500])
            .expect("owning tenant can spill with its reservation");
        alloc.release_reservation(permit_a);
        alloc.release_allocation(raw_a);
        spill.discard(&handle).unwrap();
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
        assert_eq!(spill.available_spill_bytes(), 4096);
    }

    #[test]
    fn concurrent_waiter_wakes_when_partial_eviction_frees_enough_bytes() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct TwoStepBlockingCipher {
            calls: std::sync::atomic::AtomicUsize,
            entered1: Mutex<Option<mpsc::Sender<()>>>,
            release1: Mutex<mpsc::Receiver<()>>,
            entered2: Mutex<Option<mpsc::Sender<()>>>,
            release2: Mutex<mpsc::Receiver<()>>,
        }
        impl crate::spill::BlockCipherHook for TwoStepBlockingCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    if let Some(tx) = self.entered1.lock().take() {
                        let _ = tx.send(());
                        let _ = self.release1.lock().recv();
                    }
                } else if n == 1 {
                    if let Some(tx) = self.entered2.lock().take() {
                        let _ = tx.send(());
                        let _ = self.release2.lock().recv();
                    }
                }
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (entered1_tx, entered1_rx) = mpsc::channel();
        let (release1_tx, release1_rx) = mpsc::channel();
        let (entered2_tx, entered2_rx) = mpsc::channel();
        let (release2_tx, release2_rx) = mpsc::channel();
        let cipher = Arc::new(TwoStepBlockingCipher {
            calls: std::sync::atomic::AtomicUsize::new(0),
            entered1: Mutex::new(Some(entered1_tx)),
            release1: Mutex::new(release1_rx),
            entered2: Mutex::new(Some(entered2_tx)),
            release2: Mutex::new(release2_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let _c1 = alloc.register_cache(dev, vec![0xAAu8; 500]).unwrap();
        let _c2 = alloc.register_cache(dev, vec![0xBBu8; 500]).unwrap();

        let alloc_a = Arc::clone(&alloc);
        let thread_a = std::thread::spawn(move || alloc_a.evict_unpinned(dev, 1000));
        entered1_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("victim 1 entered encryption");

        let (done_tx, done_rx) = mpsc::channel();
        let alloc_b = Arc::clone(&alloc);
        let thread_b = std::thread::spawn(move || {
            let res = alloc_b.allocate(dev, 200, 64, TenantId(2));
            let _ = done_tx.send(());
            res
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "waiter must block while both victims are unspilled"
        );

        // Complete victim 1 (dropping allocated_bytes from 1000 -> 500) while victim 2 blocks.
        release1_tx.send(()).unwrap();
        entered2_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("victim 2 entered encryption");

        let woke_early = done_rx.recv_timeout(Duration::from_secs(2)).is_ok();
        release2_tx.send(()).unwrap();

        let b_alloc = thread_b.join().unwrap().expect("waiter succeeds");
        assert_eq!(thread_a.join().unwrap().unwrap(), 1000);
        alloc.release_allocation(b_alloc);
        assert!(
            woke_early,
            "waiter must wake as soon as partial eviction drops allocated_bytes enough"
        );
    }

    #[test]
    fn evict_unpinned_drops_zero_byte_entries_without_spilling() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);

        let empty_id = alloc.register_cache(dev, Vec::new()).unwrap();
        assert_eq!(alloc.evict_unpinned(dev, 100).unwrap(), 0);
        assert_eq!(spill.stats().spill_ops, 0);
        assert!(alloc.spilled_cache_handle(dev, empty_id).is_none());
        assert!(!alloc.remove_cache(dev, empty_id));
        let stats = alloc.device_stats(dev);
        assert_eq!(stats.evictions, 1);
        assert_eq!(stats.spills_triggered, 0);
        assert_eq!(stats.bytes_spilled, 0);
    }

    #[test]
    fn concurrent_waiter_wakes_on_remove_cache_while_eviction_inflight() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(BlockingCipher {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let _c1 = alloc.register_cache(dev, vec![0xAAu8; 500]).unwrap();
        let c2 = alloc.register_cache(dev, vec![0xBBu8; 500]).unwrap();

        // Thread A blocks inside eviction of c1 (allocated_bytes stays 1000).
        let alloc_a = Arc::clone(&alloc);
        let thread_a = std::thread::spawn(move || alloc_a.evict_unpinned(dev, 500));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("c1 entered eviction");

        // Thread B needs 300 B, so 1000 + 300 > 1000 and it waits on evict_cv.
        let (done_tx, done_rx) = mpsc::channel();
        let alloc_b = Arc::clone(&alloc);
        let thread_b = std::thread::spawn(move || {
            let res = alloc_b.allocate(dev, 300, 64, TenantId(2));
            let _ = done_tx.send(());
            res
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "waiter must block while allocated_bytes + 300 > capacity"
        );

        // Removing resident c2 frees 500 B while c1 is still evicting; Thread B must wake now.
        assert!(alloc.remove_cache(dev, c2));
        let woke_early = done_rx.recv_timeout(Duration::from_secs(2)).is_ok();
        release_tx.send(()).unwrap();

        let b_alloc = thread_b.join().unwrap().expect("waiter succeeds");
        assert_eq!(thread_a.join().unwrap().unwrap(), 500);
        alloc.release_allocation(b_alloc);
        assert!(
            woke_early,
            "waiter must wake immediately when remove_cache frees resident VRAM"
        );
    }

    #[test]
    fn evict_unpinned_skips_oversized_victim_for_smaller_newer_entry() {
        let dir = tempfile::tempdir().unwrap();
        // Pinned fits only the smaller 300 B entry; NVMe is disabled so the 600 B entry cannot spill.
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 350,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);

        let oversized = alloc.register_cache(dev, vec![0xAAu8; 600]).unwrap();
        let small = alloc.register_cache(dev, vec![0xBBu8; 300]).unwrap();

        // Allocation needs 250 B (projected 1150 > 1000, target >= 400 B).
        // Oversized older victim (600 B) cannot spill, so newer 300 B entry must be evicted instead.
        let got = alloc
            .allocate(dev, 250, 64, TenantId(1))
            .expect("skipping oversized victim lets smaller newer entry satisfy allocation");
        assert!(alloc.spilled_cache_handle(dev, oversized).is_none());
        assert!(alloc.spilled_cache_handle(dev, small).is_some());
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 850);
        assert_eq!(alloc.device_stats(dev).evictable_cache_bytes, 600);

        alloc.release_allocation(got);
        assert!(alloc.remove_cache(dev, oversized));
        assert!(alloc.remove_cache(dev, small));
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn zero_byte_entries_capped_on_full_device() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(64, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 64);
        // Fill the device completely with a pinned entry.
        let pinned_id = alloc.register_cache(dev, vec![0xAAu8; 64]).unwrap();
        alloc.pin_cache(dev, pinned_id).unwrap();

        let cap = MAX_ZERO_BYTE_ENTRIES_PER_DEVICE;
        let half = cap / 2;
        let mut cache_ids = Vec::with_capacity(half);
        for _ in 0..half {
            cache_ids.push(alloc.register_cache(dev, Vec::new()).unwrap());
        }
        let mut raw_allocs = Vec::with_capacity(cap - half);
        for _ in 0..(cap - half) {
            raw_allocs.push(alloc.allocate(dev, 0, 8, TenantId(1)).unwrap());
        }

        // Next zero-byte register_cache and allocate must fail with OutOfMemory.
        assert!(matches!(
            alloc.register_cache(dev, Vec::new()),
            Err(BoltError::OutOfMemory {
                device: 0,
                requested: 0,
                available: 0,
            })
        ));
        assert!(matches!(
            alloc.allocate(dev, 0, 8, TenantId(1)),
            Err(BoltError::OutOfMemory {
                device: 0,
                requested: 0,
                available: 0,
            })
        ));

        // Removing one cache entry frees a slot for register_cache.
        assert!(alloc.remove_cache(dev, cache_ids.pop().unwrap()));
        cache_ids.push(alloc.register_cache(dev, Vec::new()).unwrap());
        assert!(matches!(
            alloc.register_cache(dev, Vec::new()),
            Err(BoltError::OutOfMemory { .. })
        ));

        // Releasing one raw allocation frees a slot for allocate.
        alloc.release_allocation(raw_allocs.pop().unwrap());
        raw_allocs.push(alloc.allocate(dev, 0, 8, TenantId(1)).unwrap());

        // Evicting unpinned zero-byte cache entries also reclaims slots.
        for cid in &cache_ids {
            assert!(alloc.remove_cache(dev, *cid));
        }
        for a in raw_allocs {
            alloc.release_allocation(a);
        }
        assert!(alloc.remove_cache(dev, pinned_id));

        let c_evict = alloc.register_cache(dev, Vec::new()).unwrap();
        assert_eq!(alloc.evict_unpinned(dev, 1).unwrap(), 0);
        assert!(!alloc.remove_cache(dev, c_evict));
        // Still have full capacity of zero-byte slots after eviction.
        let mut refills = Vec::with_capacity(cap);
        for _ in 0..cap {
            refills.push(alloc.register_cache(dev, Vec::new()).unwrap());
        }
        assert!(matches!(
            alloc.register_cache(dev, Vec::new()),
            Err(BoltError::OutOfMemory { .. })
        ));
        for cid in refills {
            assert!(alloc.remove_cache(dev, cid));
        }
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn zero_byte_reserve_or_spill_enforces_cap_and_releases_slot() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(64, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 64);

        let ctx_green = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "noop".into(),
            spillable: false,
        };
        let cap = MAX_ZERO_BYTE_ENTRIES_PER_DEVICE;
        let mut permits = Vec::with_capacity(cap);
        for _ in 0..cap {
            permits.push(alloc.reserve_or_spill(dev, 0, &ctx_green).unwrap());
        }
        assert!(matches!(
            alloc.reserve_or_spill(dev, 0, &ctx_green),
            Err(BoltError::OutOfMemory {
                device: 0,
                requested: 0,
                available: 0,
            })
        ));
        // Also fails when entering Red/spillable path on a full device.
        let fill = alloc.allocate(dev, 64, 8, TenantId(1)).unwrap();
        let ctx_red = QueryMemoryContext {
            spillable: true,
            ..ctx_green.clone()
        };
        assert!(matches!(
            alloc.reserve_or_spill(dev, 0, &ctx_red),
            Err(BoltError::OutOfMemory {
                device: 0,
                requested: 0,
                available: 0,
            })
        ));
        // Releasing one permit frees a slot for Red/spillable 0-byte reservation.
        alloc.release_reservation(permits.pop().unwrap());
        permits.push(alloc.reserve_or_spill(dev, 0, &ctx_red).unwrap());
        assert!(matches!(
            alloc.reserve_or_spill(dev, 0, &ctx_red),
            Err(BoltError::OutOfMemory { .. })
        ));
        for p in permits {
            alloc.release_reservation(p);
        }
        alloc.release_allocation(fill);
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn zero_byte_reserve_or_spill_does_not_evict_unpinned_cache() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 4096,
                    nvme_budget_bytes: 4096,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);

        // Push device into Yellow (80%) using an unpinned cache entry.
        let cid_yellow = alloc.register_cache(dev, vec![0xAAu8; 800]).unwrap();
        assert_eq!(alloc.watermark(dev), Watermark::Yellow);

        let ctx = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "noop".into(),
            spillable: true,
        };
        let p_yellow = alloc.reserve_or_spill(dev, 0, &ctx).unwrap();
        assert_eq!(p_yellow.spilled_bytes, 0);
        assert_eq!(p_yellow.tier, ExecutionTier::Gpu);
        assert_eq!(alloc.device_stats(dev).evictions, 0);
        assert_eq!(alloc.device_stats(dev).evictable_cache_bytes, 800);
        assert!(alloc.spilled_cache_handle(dev, cid_yellow).is_none());
        alloc.release_reservation(p_yellow);

        // Push device into Red (90%) with unpinned cache; 0-byte reservation must still not evict.
        let cid_red = alloc.register_cache(dev, vec![0xBBu8; 100]).unwrap();
        assert_eq!(alloc.watermark(dev), Watermark::Red);
        let p_red = alloc.reserve_or_spill(dev, 0, &ctx).unwrap();
        assert_eq!(p_red.spilled_bytes, 0);
        assert_eq!(alloc.device_stats(dev).evictions, 0);
        assert_eq!(alloc.device_stats(dev).evictable_cache_bytes, 900);
        assert!(alloc.spilled_cache_handle(dev, cid_red).is_none());
        alloc.release_reservation(p_red);

        assert!(alloc.remove_cache(dev, cid_yellow));
        assert!(alloc.remove_cache(dev, cid_red));
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn concurrent_remove_cache_during_evict_unpinned_does_not_false_oom() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct OomBlockingCipher {
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl crate::spill::BlockCipherHook for OomBlockingCipher {
            fn encrypt(&self, _plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                if let Some(tx) = self.entered.lock().take() {
                    let _ = tx.send(());
                    let _ = self.release.lock().recv();
                }
                Err(BoltError::OutOfMemory {
                    device: u32::MAX,
                    requested: 500,
                    available: 0,
                })
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(OomBlockingCipher {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let c1 = alloc.register_cache(dev, vec![0xAAu8; 500]).unwrap();

        let alloc_t = Arc::clone(&alloc);
        let thread = std::thread::spawn(move || alloc_t.evict_unpinned(dev, 500));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("entered eviction");

        // Concurrently discard the in-flight victim while its spill fails with OOM.
        assert!(alloc.remove_cache(dev, c1));
        release_tx.send(()).unwrap();

        let res = thread.join().unwrap();
        assert!(
            res.is_ok(),
            "expected Ok when concurrent remove_cache freed the victim VRAM, got {res:?}"
        );
        assert_eq!(alloc.device_stats(dev).allocated_bytes, 0);
    }

    #[test]
    fn evict_unpinned_skips_queued_victim_discarded_before_its_turn() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        struct CountingBlockingCipher {
            encrypt_calls: AtomicUsize,
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl crate::spill::BlockCipherHook for CountingBlockingCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                self.encrypt_calls.fetch_add(1, Ordering::SeqCst);
                if let Some(tx) = self.entered.lock().take() {
                    let _ = tx.send(());
                    let _ = self.release.lock().recv();
                }
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(CountingBlockingCipher {
            encrypt_calls: AtomicUsize::new(0),
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(Arc::clone(&cipher) as _),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let _c1 = alloc.register_cache(dev, vec![0xAAu8; 300]).unwrap();
        let c2 = alloc.register_cache(dev, vec![0xBBu8; 300]).unwrap();

        let alloc_t = Arc::clone(&alloc);
        let thread = std::thread::spawn(move || alloc_t.evict_unpinned(dev, 600));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("entered eviction of first victim");

        // `c2` is already queued in `evict_guard.pending` and marked `evicting[c2] = false`.
        // Discard it before the eviction loop pops it.
        assert!(alloc.remove_cache(dev, c2));
        release_tx.send(()).unwrap();

        let evicted = thread.join().unwrap().unwrap();
        assert_eq!(evicted, 300);
        assert_eq!(
            cipher.encrypt_calls.load(Ordering::SeqCst),
            1,
            "queued victim discarded before its turn must not invoke spill"
        );
        let stats = alloc.device_stats(dev);
        assert_eq!(stats.allocated_bytes, 0);
        assert_eq!(stats.spills_triggered, 1);
        assert_eq!(stats.bytes_spilled, 300);
    }

    #[test]
    fn concurrent_entry_ops_wait_for_inflight_eviction_on_success_and_oom() {
        use std::sync::mpsc;
        use std::time::Duration;

        // (a) Spill success: spilled_cache_handle waits and returns Some(handle).
        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(BlockingCipher {
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher),
            )
            .unwrap(),
        );
        let alloc = Arc::new(WatermarkedAllocator::new(1000, spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let c1 = alloc.register_cache(dev, vec![0xAAu8; 400]).unwrap();

        let alloc_e = Arc::clone(&alloc);
        let evictor = std::thread::spawn(move || alloc_e.evict_unpinned(dev, 400));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("c1 entered eviction");

        let (done_tx, done_rx) = mpsc::channel();
        let alloc_w = Arc::clone(&alloc);
        let waiter = std::thread::spawn(move || {
            let h = alloc_w.spilled_cache_handle(dev, c1);
            let _ = done_tx.send(());
            h
        });
        assert!(done_rx.recv_timeout(Duration::from_millis(50)).is_err());

        release_tx.send(()).unwrap();
        assert_eq!(evictor.join().unwrap().unwrap(), 400);
        let handle = waiter.join().unwrap();
        assert!(
            handle.is_some(),
            "spilled_cache_handle must wait and observe the committed spill handle"
        );
        assert!(alloc.remove_cache(dev, c1));

        // (b) OOM rollback: pin_cache waits and returns Ok(()) after rollback.
        struct OomBlockingCipher {
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl crate::spill::BlockCipherHook for OomBlockingCipher {
            fn encrypt(&self, _plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                if let Some(tx) = self.entered.lock().take() {
                    let _ = tx.send(());
                    let _ = self.release.lock().recv();
                }
                Err(BoltError::OutOfMemory {
                    device: u32::MAX,
                    requested: 400,
                    available: 0,
                })
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir2 = tempfile::tempdir().unwrap();
        let (entered_tx2, entered_rx2) = mpsc::channel();
        let (release_tx2, release_rx2) = mpsc::channel();
        let cipher2 = Arc::new(OomBlockingCipher {
            entered: Mutex::new(Some(entered_tx2)),
            release: Mutex::new(release_rx2),
        });
        let spill2 = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir2.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(cipher2),
            )
            .unwrap(),
        );
        let alloc2 = Arc::new(WatermarkedAllocator::new(1000, spill2));
        alloc2.register_device(dev, 1000);
        let c2 = alloc2.register_cache(dev, vec![0xBBu8; 400]).unwrap();

        let alloc2_e = Arc::clone(&alloc2);
        let evictor2 = std::thread::spawn(move || alloc2_e.evict_unpinned(dev, 400));
        entered_rx2
            .recv_timeout(Duration::from_secs(5))
            .expect("c2 entered eviction");

        let (done_tx2, done_rx2) = mpsc::channel();
        let alloc2_w = Arc::clone(&alloc2);
        let waiter2 = std::thread::spawn(move || {
            let res = alloc2_w.pin_cache(dev, c2);
            let _ = done_tx2.send(());
            res
        });
        assert!(done_rx2.recv_timeout(Duration::from_millis(50)).is_err());

        release_tx2.send(()).unwrap();
        assert!(evictor2.join().unwrap().is_err());
        assert!(
            waiter2.join().unwrap().is_ok(),
            "pin_cache must wait for OOM rollback and succeed"
        );
        assert_eq!(alloc2.device_stats(dev).pinned_bytes, 400);
    }

    #[test]
    fn unpinned_order_preserves_fifo_on_repin_and_stays_bounded_in_green() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 4096,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(10_000, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 10_000);

        // (a) pin + unpin moves c1 behind c2.
        let c1 = alloc.register_cache(dev, vec![1u8; 300]).unwrap();
        let c2 = alloc.register_cache(dev, vec![2u8; 300]).unwrap();
        alloc.pin_cache(dev, c1).unwrap();
        alloc.unpin_cache(dev, c1).unwrap();
        assert_eq!(alloc.evict_unpinned(dev, 300).unwrap(), 300);
        assert!(alloc.spilled_cache_handle(dev, c2).is_some());
        assert!(alloc.spilled_cache_handle(dev, c1).is_none());
        assert!(alloc.remove_cache(dev, c1));
        assert!(alloc.remove_cache(dev, c2));

        // (b) churn pin/unpin and register/remove in Green; unpinned_order never leaks entries.
        for i in 0..200 {
            let cid = alloc.register_cache(dev, vec![i as u8; 16]).unwrap();
            alloc.pin_cache(dev, cid).unwrap();
            alloc.unpin_cache(dev, cid).unwrap();
            if i % 2 == 0 {
                alloc.pin_cache(dev, cid).unwrap();
            }
            assert!(alloc.remove_cache(dev, cid));
        }
        let slot = alloc.get_slot(dev).unwrap();
        let st = slot.state.lock();
        assert!(st.unpinned_order.len() <= st.cache.len());
        assert!(st.unpinned_order.is_empty());
    }

    #[test]
    fn spill_with_reservation_releases_pinned_budget_on_nvme_overflow() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 160,
                    nvme_budget_bytes: 4096,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let fill = alloc.allocate(dev, 900, 64, TenantId(1)).unwrap();
        let ctx = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "spill".into(),
            spillable: true,
        };
        let permit = alloc.reserve_or_spill(dev, 160, &ctx).unwrap();
        assert_eq!(permit.spilled_bytes, 160);

        let handle = alloc
            .spill_with_reservation(&permit, &[0xABu8; 200])
            .unwrap();
        assert_eq!(handle.tier(), SpillTier::Nvme);

        // The 160 B pinned reservation must be released immediately on NVMe overflow.
        let again = spill
            .reserve_spill_budget(160)
            .expect("pinned reservation must not remain double-counted");
        assert_eq!(again.pinned_bytes(), 160);
        spill.release_spill_budget(again);
        spill.discard(&handle).unwrap();
        alloc.release_reservation(permit);
        alloc.release_allocation(fill);
    }

    #[test]
    fn dropping_allocator_reclaims_spilled_cache_and_live_reservations() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 200,
                    nvme_budget_bytes: 8192,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let initial_avail = spill.available_spill_bytes();

        {
            let alloc = WatermarkedAllocator::new(1000, Arc::clone(&spill));
            let dev = DeviceId(0);
            alloc.register_device(dev, 1000);
            let cid = alloc.register_cache(dev, vec![0xCCu8; 300]).unwrap();
            assert_eq!(alloc.evict_unpinned(dev, 300).unwrap(), 300);
            assert!(alloc.spilled_cache_handle(dev, cid).is_some());

            let fill = alloc.allocate(dev, 900, 64, TenantId(1)).unwrap();
            let ctx = QueryMemoryContext {
                query_id: bolt_core_spi::QueryId(7),
                tenant_id: TenantId(1),
                operator_name: "leak".into(),
                spillable: true,
            };
            let _leaked_permit = alloc.reserve_or_spill(dev, 100, &ctx).unwrap();
            let _ = fill;
        }

        let stats = spill.stats();
        assert_eq!(stats.pinned_used_bytes, 0);
        assert_eq!(stats.nvme_used_bytes, 0);
        assert_eq!(stats.nvme_spill_files, 0);
        assert_eq!(spill.available_spill_bytes(), initial_avail);
    }

    #[test]
    fn reserve_or_spill_yellow_ceiling_and_allocate_oom_accuracy() {
        // (a) Yellow->Red cliff at 880 / 1000.
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 50,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let base = alloc.allocate(dev, 800, 64, TenantId(1)).unwrap();
        let ctx = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "op".into(),
            spillable: true,
        };
        let p = alloc.reserve_or_spill(dev, 100, &ctx).unwrap();
        assert_eq!(p.vram_bytes, 80);
        assert_eq!(p.spilled_bytes, 20);

        let err = alloc.reserve_or_spill(dev, 60, &ctx).unwrap_err();
        match err {
            BoltError::OutOfMemory {
                requested,
                available,
                ..
            } => {
                assert_eq!(requested, 60);
                assert!(
                    available < 60,
                    "OOM available ({available}) must be < requested (60)"
                );
            }
            other => panic!("expected OutOfMemory, got {other:?}"),
        }
        alloc.release_reservation(p);
        alloc.release_allocation(base);

        // (b) allocate OOM reports device requested/available instead of 4096 sector OOM.
        let dir2 = tempfile::tempdir().unwrap();
        let spill2 = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 0,
                    nvme_dir: dir2.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc2 = WatermarkedAllocator::new(1000, spill2);
        alloc2.register_device(dev, 1000);
        let _c = alloc2.register_cache(dev, vec![0xAAu8; 900]).unwrap();
        let err2 = alloc2.allocate(dev, 200, 64, TenantId(1)).unwrap_err();
        assert!(
            matches!(
                err2,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: 200,
                    available: 100,
                }
            ),
            "expected OutOfMemory {{ requested: 200, available: 100 }}, got {err2:?}"
        );
    }

    #[test]
    fn zero_byte_red_reservation_reports_gpu_tier() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let fill = alloc.allocate(dev, 900, 64, TenantId(1)).unwrap();
        assert_eq!(alloc.watermark(dev), Watermark::Red);
        let ctx = QueryMemoryContext {
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: TenantId(1),
            operator_name: "noop".into(),
            spillable: true,
        };
        let permit = alloc.reserve_or_spill(dev, 0, &ctx).unwrap();
        assert_eq!(permit.spilled_bytes, 0);
        assert_eq!(permit.tier, ExecutionTier::Gpu);
        alloc.release_reservation(permit);
        alloc.release_allocation(fill);
    }

    #[test]
    fn fifo_seq_exhaustion_returns_internal_error_and_eviction_handles_max_seq() {
        let dir = tempfile::tempdir().unwrap();
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 4096,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .unwrap(),
        );
        let alloc = WatermarkedAllocator::new(1000, spill);
        let dev = DeviceId(0);
        alloc.register_device(dev, 1000);
        let id = alloc.register_cache(dev, vec![0x42u8; 64]).unwrap();
        alloc.pin_cache(dev, id).unwrap();
        {
            let slot = alloc.get_slot(dev).unwrap();
            let mut st = slot.state.lock();
            st.next_fifo_seq = u64::MAX;
        }
        assert!(matches!(
            alloc.register_cache(dev, vec![0u8; 0]),
            Err(BoltError::Internal(_))
        ));
        assert!(matches!(
            alloc.unpin_cache(dev, id),
            Err(BoltError::Internal(_))
        ));
        // Even if an entry already held seq == u64::MAX, eviction must not overflow cursor_seq.
        {
            let slot = alloc.get_slot(dev).unwrap();
            let mut st = slot.state.lock();
            st.next_fifo_seq = 1;
            st.cache.insert(
                u64::MAX,
                CacheEntry {
                    pinned: false,
                    fifo_seq: u64::MAX,
                    data: vec![0x77u8; 64],
                },
            );
            st.allocated_bytes += 64;
            st.evictable_cache_bytes += 64;
            st.unpinned_order.insert((u64::MAX, u64::MAX));
        }
        assert_eq!(alloc.evict_unpinned(dev, 64).unwrap(), 64);
    }
}
