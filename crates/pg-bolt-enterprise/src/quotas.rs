// SPDX-License-Identifier: BUSL-1.1

//! Per-role and per-database VRAM quota catalog mirroring `bolt.role_quotas`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use bolt_core_spi::{
    BoltError, BoltResult, DeviceAllocatorSpi, DeviceId, ExecutionTier, FastHashMap,
    QueryMemoryContext, RawDeviceAllocation, ReservationPermit, StreamPriority, TenantId,
};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};

/// Encode `(role_oid, database_oid)` into a [`TenantId`] crossing the SPI boundary.
pub fn encode_tenant_id(role_oid: u32, database_oid: u32) -> TenantId {
    TenantId((u64::from(role_oid) << 32) | u64::from(database_oid))
}

/// Decode a [`TenantId`] produced by [`encode_tenant_id`].
pub fn decode_tenant_id(tenant: TenantId) -> (u32, u32) {
    ((tenant.0 >> 32) as u32, tenant.0 as u32)
}

/// Quota row mirroring `bolt.role_quotas`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoleQuota {
    pub role_oid: u32,
    pub database_oid: u32,
    pub max_cache_vram_bytes: usize,
    pub max_query_scratch_vram_bytes: usize,
    pub priority: StreamPriority,
}

#[derive(Debug, Clone)]
struct QuotaEntry {
    quota: RoleQuota,
    cache_used_bytes: usize,
    scratch_used_bytes: usize,
}

type TenantTrackedMap = FastHashMap<(u32, u32), BTreeMap<u64, (DeviceId, usize)>>;

/// Snapshot of `(device_usage, tenant_usage)` returned atomically by
/// [`RoleQuotaCatalog::snapshot_device_and_tenant_usage`].
pub type DeviceAndTenantUsage = (Vec<(DeviceId, usize)>, Vec<(TenantId, u64)>);

const NUM_QUOTA_SHARDS: usize = 32;

#[inline]
fn quota_shard_idx(key: (u32, u32)) -> usize {
    let mut x = ((u64::from(key.0) << 32) | u64::from(key.1)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x ^= x >> 32;
    (x as usize) & (NUM_QUOTA_SHARDS - 1)
}

#[derive(Debug, Default)]
struct DeviceQuotaSlot {
    has_cap: AtomicBool,
    cap: AtomicUsize,
    used: AtomicUsize,
}

impl DeviceQuotaSlot {
    fn capacity(&self) -> Option<usize> {
        self.has_cap
            .load(Ordering::Acquire)
            .then(|| self.cap.load(Ordering::Acquire))
    }

    fn set_capacity(&self, capacity_bytes: usize) {
        self.cap.store(capacity_bytes, Ordering::Release);
        self.has_cap.store(true, Ordering::Release);
    }

    /// Atomically reserve up to `min(wanted, role_avail, dev_avail)` bytes.
    /// When `exact` is true, fails with `OutOfMemory` if `wanted > available`.
    fn try_reserve(
        &self,
        device: DeviceId,
        wanted: usize,
        role_avail: usize,
        exact: bool,
    ) -> BoltResult<(usize, usize)> {
        let cap = self.capacity();
        loop {
            let cur = self.used.load(Ordering::Acquire);
            let dev_avail = cap.map_or(usize::MAX.saturating_sub(cur), |c| c.saturating_sub(cur));
            let available = role_avail.min(dev_avail);
            let take = if wanted <= available {
                wanted
            } else if exact {
                return Err(BoltError::OutOfMemory {
                    device: device.0,
                    requested: wanted,
                    available,
                });
            } else {
                available
            };
            if take == 0 {
                return Ok((0, available));
            }
            if self
                .used
                .compare_exchange_weak(cur, cur + take, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok((take, available));
            }
        }
    }
}

#[derive(Debug, Default)]
struct TenantShard {
    entries: FastHashMap<(u32, u32), QuotaEntry>,
    active_handles: TenantTrackedMap,
    handle_owners: FastHashMap<u64, (u32, u32)>,
    active_permits: TenantTrackedMap,
    permit_owners: FastHashMap<u64, (u32, u32)>,
}

/// Strict per-`(role_oid, database_oid)` VRAM accountant implementing [`DeviceAllocatorSpi`].
///
/// Shards tenant state across 32 `RwLock` buckets with atomic per-device usage counters so
/// concurrent admissions/releases for disjoint tenants never contend on a global write lock.
/// Snapshots lock all shards in strict ascending order for a mutually consistent view.
///
/// ```
/// use bolt_core_spi::{DeviceId, StreamPriority};
/// use pg_bolt_enterprise::{encode_tenant_id, RoleQuota, RoleQuotaCatalog};
///
/// let catalog = RoleQuotaCatalog::new();
/// catalog.set_device_capacity(DeviceId(0), 4096);
/// catalog.upsert_quota(RoleQuota {
///     role_oid: 10,
///     database_oid: 1,
///     max_cache_vram_bytes: 2048,
///     max_query_scratch_vram_bytes: 1024,
///     priority: StreamPriority::Normal,
/// });
/// let tenant = encode_tenant_id(10, 1);
/// {
///     let alloc = catalog.allocate_scoped(DeviceId(0), 512, 64, tenant).unwrap();
///     assert_eq!(alloc.allocation().bytes, 512);
///     assert_eq!(catalog.cache_used_bytes(10, 1), 512);
/// }
/// assert_eq!(catalog.cache_used_bytes(10, 1), 0);
/// ```
#[derive(Debug)]
pub struct RoleQuotaCatalog {
    shards: [RwLock<TenantShard>; NUM_QUOTA_SHARDS],
    devices: RwLock<FastHashMap<DeviceId, Arc<DeviceQuotaSlot>>>,
    next_handle: AtomicU64,
    next_permit: AtomicU64,
    handle_wrapped: AtomicBool,
    permit_wrapped: AtomicBool,
}

struct ShardWriteLock<'a> {
    before: Vec<parking_lot::RwLockReadGuard<'a, TenantShard>>,
    target: parking_lot::RwLockWriteGuard<'a, TenantShard>,
    after: Vec<parking_lot::RwLockReadGuard<'a, TenantShard>>,
    all_shards_locked: bool,
}

impl Default for RoleQuotaCatalog {
    fn default() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(TenantShard::default())),
            devices: RwLock::new(FastHashMap::default()),
            next_handle: AtomicU64::new(0),
            next_permit: AtomicU64::new(0),
            handle_wrapped: AtomicBool::new(false),
            permit_wrapped: AtomicBool::new(false),
        }
    }
}

impl RoleQuotaCatalog {
    pub fn new() -> Self {
        Self::default()
    }

    fn get_device_slot(&self, device: DeviceId) -> Option<Arc<DeviceQuotaSlot>> {
        self.devices.read().get(&device).cloned()
    }

    fn get_or_create_device_slot(&self, device: DeviceId) -> Arc<DeviceQuotaSlot> {
        if let Some(slot) = self.get_device_slot(device) {
            return slot;
        }
        let mut map = self.devices.write();
        Arc::clone(map.entry(device).or_default())
    }

    fn lock_shard_for_id(&self, idx: usize, lock_all: bool) -> ShardWriteLock<'_> {
        if !lock_all {
            return ShardWriteLock {
                before: Vec::new(),
                target: self.shards[idx].write(),
                after: Vec::new(),
                all_shards_locked: false,
            };
        }
        // Lock all shards in strict ascending order to prevent ABBA deadlocks.
        let before = (0..idx).map(|i| self.shards[i].read()).collect();
        let target = self.shards[idx].write();
        let after = (idx + 1..NUM_QUOTA_SHARDS)
            .map(|i| self.shards[i].read())
            .collect();
        ShardWriteLock {
            before,
            target,
            after,
            all_shards_locked: true,
        }
    }

    fn alloc_unique_id<'a>(
        &'a self,
        idx: usize,
        mut lock: ShardWriteLock<'a>,
        counter: &AtomicU64,
        wrapped: &AtomicBool,
        is_handle: bool,
    ) -> (ShardWriteLock<'a>, u64) {
        let mut scan_candidate: Option<u64> = None;
        loop {
            let id = if let Some(cand) = scan_candidate.as_mut() {
                let next = *cand;
                *cand = cand.wrapping_add(1).max(1);
                next
            } else {
                // Saturate at u64::MAX so no concurrent caller can wrap back to 1 ahead of
                // the all-shards-locked slow path.
                match counter.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    cur.checked_add(1)
                }) {
                    Ok(prev) => prev + 1,
                    Err(_) => {
                        wrapped.store(true, Ordering::Release);
                        if !lock.all_shards_locked {
                            drop(lock);
                            lock = self.lock_shard_for_id(idx, true);
                        }
                        scan_candidate = Some(1);
                        continue;
                    }
                }
            };
            if !lock.all_shards_locked && wrapped.load(Ordering::Acquire) {
                drop(lock);
                lock = self.lock_shard_for_id(idx, true);
            }
            let in_use = |s: &TenantShard| {
                if is_handle {
                    s.handle_owners.contains_key(&id)
                } else {
                    s.permit_owners.contains_key(&id)
                }
            };
            if !in_use(&lock.target)
                && !lock.before.iter().any(|g| in_use(g))
                && !lock.after.iter().any(|g| in_use(g))
            {
                return (lock, id);
            }
        }
    }

    fn sub_device_used(&self, device: DeviceId, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let Some(slot) = self.get_device_slot(device) else {
            return;
        };
        let prev = slot.used.fetch_sub(bytes, Ordering::AcqRel);
        drop(slot);
        if prev <= bytes {
            // Best-effort prune only when the map holds the sole Arc to this empty, uncapped slot.
            if let Some(mut map) = self.devices.try_write() {
                if let Some(cur) = map.get(&device) {
                    if Arc::strong_count(cur) == 1
                        && cur.used.load(Ordering::Acquire) == 0
                        && !cur.has_cap.load(Ordering::Acquire)
                    {
                        map.remove(&device);
                    }
                }
            }
        }
    }

    fn try_reserve_device(
        &self,
        device: DeviceId,
        wanted: usize,
        role_avail: usize,
        exact: bool,
    ) -> BoltResult<usize> {
        let slot = match self.get_device_slot(device) {
            Some(slot) => slot,
            None => {
                let take = if wanted <= role_avail {
                    wanted
                } else if exact {
                    return Err(BoltError::OutOfMemory {
                        device: device.0,
                        requested: wanted,
                        available: role_avail,
                    });
                } else {
                    role_avail
                };
                if take == 0 {
                    return Ok(0);
                }
                self.get_or_create_device_slot(device)
            }
        };
        slot.try_reserve(device, wanted, role_avail, exact)
            .map(|(reserved, _)| reserved)
    }

    /// Configure a physical per-device VRAM ceiling so aggregate role quotas cannot overcommit VRAM.
    pub fn set_device_capacity(&self, device: DeviceId, capacity_bytes: usize) {
        self.get_or_create_device_slot(device)
            .set_capacity(capacity_bytes);
    }

    /// Return the configured physical VRAM ceiling for `device`, if set.
    pub fn device_capacity(&self, device: DeviceId) -> Option<usize> {
        self.get_device_slot(device).and_then(|s| s.capacity())
    }

    /// Insert or update a role quota while preserving live usage counters.
    pub fn upsert_quota(&self, quota: RoleQuota) {
        let key = (quota.role_oid, quota.database_oid);
        let mut guard = self.shards[quota_shard_idx(key)].write();
        if let Some(existing) = guard.entries.get_mut(&key) {
            existing.quota = quota;
        } else {
            guard.entries.insert(
                key,
                QuotaEntry {
                    quota,
                    cache_used_bytes: 0,
                    scratch_used_bytes: 0,
                },
            );
        }
    }

    /// Remove an idle quota entry for `(role_oid, database_oid)`.
    ///
    /// Returns `Ok(false)` if not found, `Ok(true)` if removed, or
    /// [`BoltError::Conflict`] if live bytes, active handles, or active permits remain.
    pub fn remove_quota(&self, role_oid: u32, database_oid: u32) -> BoltResult<bool> {
        let key = (role_oid, database_oid);
        let mut guard = self.shards[quota_shard_idx(key)].write();
        let Some(entry) = guard.entries.get(&key) else {
            return Ok(false);
        };
        if entry.cache_used_bytes > 0
            || entry.scratch_used_bytes > 0
            || guard.active_handles.contains_key(&key)
            || guard.active_permits.contains_key(&key)
        {
            return Err(BoltError::Conflict(format!(
                "cannot remove quota for role_oid={role_oid}, database_oid={database_oid}: live allocations or permits remain"
            )));
        }
        guard.entries.remove(&key);
        Ok(true)
    }

    pub fn get_quota(&self, role_oid: u32, database_oid: u32) -> Option<RoleQuota> {
        let key = (role_oid, database_oid);
        self.shards[quota_shard_idx(key)]
            .read()
            .entries
            .get(&key)
            .map(|e| e.quota.clone())
    }

    pub fn cache_used_bytes(&self, role_oid: u32, database_oid: u32) -> usize {
        let key = (role_oid, database_oid);
        self.shards[quota_shard_idx(key)]
            .read()
            .entries
            .get(&key)
            .map_or(0, |e| e.cache_used_bytes)
    }

    pub fn scratch_used_bytes(&self, role_oid: u32, database_oid: u32) -> usize {
        let key = (role_oid, database_oid);
        self.shards[quota_shard_idx(key)]
            .read()
            .entries
            .get(&key)
            .map_or(0, |e| e.scratch_used_bytes)
    }

    /// Return a role's quota and current `scratch_used_bytes` under a single read lock.
    pub fn quota_and_scratch_used(
        &self,
        role_oid: u32,
        database_oid: u32,
    ) -> Option<(RoleQuota, usize)> {
        let key = (role_oid, database_oid);
        self.shards[quota_shard_idx(key)]
            .read()
            .entries
            .get(&key)
            .map(|e| (e.quota.clone(), e.scratch_used_bytes))
    }

    /// Return a tenant's combined `cache_used_bytes + scratch_used_bytes` under a single read lock.
    pub fn total_used_bytes(&self, role_oid: u32, database_oid: u32) -> Option<u64> {
        let key = (role_oid, database_oid);
        self.shards[quota_shard_idx(key)]
            .read()
            .entries
            .get(&key)
            .map(|e| (e.cache_used_bytes as u64).saturating_add(e.scratch_used_bytes as u64))
    }

    /// Atomically shrink an active scratch reservation to `new_vram_bytes`, releasing
    /// the delta from `active_permits`, `device_used`, and the tenant's `scratch_used_bytes`,
    /// and updating `permit` in place.
    ///
    /// Applies only to active non-zero-byte permits (`permit.vram_bytes > 0`): zero-byte
    /// permits from `reserve_or_spill` and permits already released or shrunk to `0` are not
    /// tracked in `active_permits` and return [`BoltError::NotFound`] to preserve
    /// double-release safety.
    pub fn shrink_reservation(
        &self,
        permit: &mut ReservationPermit,
        new_vram_bytes: usize,
    ) -> BoltResult<usize> {
        let key = decode_tenant_id(permit.tenant);
        let permit_id = permit.permit_id;
        let not_found = || BoltError::NotFound(format!("reservation permit {permit_id} not found"));
        if permit_id == 0 {
            return Err(not_found());
        }
        let mut guard = self.shards[quota_shard_idx(key)].write();
        let shard = &mut *guard;
        let owner = match shard.permit_owners.get(&permit_id) {
            Some(&o) => o,
            None => {
                // Check other shards read-only so foreign-tenant calls keep returning InvalidArgument.
                let caller_idx = quota_shard_idx(key);
                drop(guard);
                for (idx, other) in self.shards.iter().enumerate() {
                    if idx == caller_idx {
                        continue;
                    }
                    if other.read().permit_owners.contains_key(&permit_id) {
                        return Err(BoltError::InvalidArgument(format!(
                            "reservation permit {permit_id} does not belong to tenant {:?}",
                            permit.tenant
                        )));
                    }
                }
                return Err(not_found());
            }
        };
        if owner != key {
            return Err(BoltError::InvalidArgument(format!(
                "reservation permit {permit_id} does not belong to tenant {:?}",
                permit.tenant
            )));
        }
        let tenant_map = shard.active_permits.get_mut(&key).ok_or_else(not_found)?;
        let (tracked_device, tracked_bytes) =
            tenant_map.get_mut(&permit_id).ok_or_else(not_found)?;
        if *tracked_device != permit.device {
            return Err(BoltError::InvalidArgument(format!(
                "reservation permit {permit_id} device mismatch: expected {:?}, got {:?}",
                *tracked_device, permit.device
            )));
        }
        if new_vram_bytes > *tracked_bytes {
            return Err(BoltError::InvalidArgument(format!(
                "cannot grow reservation permit {permit_id} from {} to {} bytes",
                *tracked_bytes, new_vram_bytes
            )));
        }
        let delta = *tracked_bytes - new_vram_bytes;
        if delta > 0 {
            let device = *tracked_device;
            if new_vram_bytes == 0 {
                tenant_map.remove(&permit.permit_id);
                shard.permit_owners.remove(&permit.permit_id);
                if tenant_map.is_empty() {
                    shard.active_permits.remove(&key);
                }
            } else {
                *tracked_bytes = new_vram_bytes;
            }
            self.sub_device_used(device, delta);
            if let Some(entry) = shard.entries.get_mut(&key) {
                entry.scratch_used_bytes = entry.scratch_used_bytes.saturating_sub(delta);
            }
            permit.tier = ExecutionTier::GpuOutOfCore;
        }
        permit.vram_bytes = new_vram_bytes;
        permit.reserved_bytes = new_vram_bytes;
        permit.spilled_bytes = permit.spilled_bytes.saturating_add(delta);
        Ok(delta)
    }

    pub fn device_used_bytes(&self, device: DeviceId) -> usize {
        self.get_device_slot(device)
            .map_or(0, |s| s.used.load(Ordering::Acquire))
    }

    fn collect_sorted_tenant_usage(
        guards: &[parking_lot::RwLockReadGuard<'_, TenantShard>],
    ) -> Vec<(TenantId, u64)> {
        let mut tenant_usage = Vec::new();
        for g in guards {
            for (&(role_oid, database_oid), entry) in &g.entries {
                let total_used =
                    (entry.cache_used_bytes as u64).saturating_add(entry.scratch_used_bytes as u64);
                tenant_usage.push((encode_tenant_id(role_oid, database_oid), total_used));
            }
        }
        tenant_usage.sort_unstable_by_key(|&(tenant, _)| tenant.0);
        tenant_usage
    }

    /// Return a consistent `(tenant_id, total_used_bytes)` snapshot for every registered
    /// role quota by locking all shards in ascending order.
    pub fn all_tenant_usage_snapshot(&self) -> Vec<(TenantId, u64)> {
        let guards: Vec<_> = self.shards.iter().map(|s| s.read()).collect();
        Self::collect_sorted_tenant_usage(&guards)
    }

    /// Return a consistent `(device_usage, tenant_usage)` snapshot for `devices` and
    /// every registered role quota by locking all shards in ascending order.
    pub fn snapshot_device_and_tenant_usage(&self, devices: &[DeviceId]) -> DeviceAndTenantUsage {
        let guards: Vec<_> = self.shards.iter().map(|s| s.read()).collect();
        let tenant_usage = Self::collect_sorted_tenant_usage(&guards);
        let dev_map = self.devices.read();
        let device_usage = devices
            .iter()
            .map(|&d| {
                let used = dev_map
                    .get(&d)
                    .map_or(0, |s| s.used.load(Ordering::Acquire));
                (d, used)
            })
            .collect();
        (device_usage, tenant_usage)
    }

    /// Allocate cache VRAM and return a drop-safe guard that releases it on scope exit or panic.
    pub fn allocate_scoped(
        &self,
        device: DeviceId,
        bytes: usize,
        align: usize,
        tenant: TenantId,
    ) -> BoltResult<ScopedCacheAllocation<'_>> {
        let alloc = self.allocate(device, bytes, align, tenant)?;
        Ok(ScopedCacheAllocation {
            catalog: self,
            alloc: Some(alloc),
        })
    }

    /// Reserve query scratch VRAM (or spill) and return a drop-safe guard that releases it on scope exit or panic.
    pub fn reserve_or_spill_scoped(
        &self,
        device: DeviceId,
        needed_bytes: usize,
        ctx: &QueryMemoryContext,
    ) -> BoltResult<ScopedScratchPermit<'_>> {
        let permit = self.reserve_or_spill(device, needed_bytes, ctx)?;
        Ok(ScopedScratchPermit {
            catalog: self,
            permit: Some(permit),
        })
    }
}

/// Drop-safe RAII guard releasing a [`RawDeviceAllocation`] back to [`RoleQuotaCatalog`].
#[must_use = "dropping ScopedCacheAllocation immediately releases the VRAM allocation"]
#[derive(Debug)]
pub struct ScopedCacheAllocation<'a> {
    catalog: &'a RoleQuotaCatalog,
    alloc: Option<RawDeviceAllocation>,
}

impl ScopedCacheAllocation<'_> {
    pub fn allocation(&self) -> &RawDeviceAllocation {
        self.alloc.as_ref().expect("live until drop")
    }
}

impl Drop for ScopedCacheAllocation<'_> {
    fn drop(&mut self) {
        if let Some(alloc) = self.alloc.take() {
            self.catalog.release_allocation(alloc);
        }
    }
}

/// Drop-safe RAII guard releasing a [`ReservationPermit`] back to [`RoleQuotaCatalog`].
#[must_use = "dropping ScopedScratchPermit immediately releases the scratch reservation"]
#[derive(Debug)]
pub struct ScopedScratchPermit<'a> {
    catalog: &'a RoleQuotaCatalog,
    permit: Option<ReservationPermit>,
}

impl ScopedScratchPermit<'_> {
    pub fn permit(&self) -> &ReservationPermit {
        self.permit.as_ref().expect("live until drop")
    }

    /// Shrink the underlying scratch reservation to `new_vram_bytes`, releasing the
    /// freed bytes back to the catalog and updating [`Self::permit`] in place.
    pub fn shrink(&mut self, new_vram_bytes: usize) -> BoltResult<()> {
        let permit = self.permit.as_mut().expect("live until drop");
        self.catalog
            .shrink_reservation(permit, new_vram_bytes)
            .map(|_| ())
    }
}

impl Drop for ScopedScratchPermit<'_> {
    fn drop(&mut self) {
        if let Some(permit) = self.permit.take() {
            self.catalog.release_reservation(permit);
        }
    }
}

fn release_tracked_id(
    tracked: &mut TenantTrackedMap,
    owners: &mut FastHashMap<u64, (u32, u32)>,
    id: u64,
    expected_device: DeviceId,
    expected_tenant: Option<(u32, u32)>,
) -> Option<((u32, u32), usize)> {
    let &key = owners.get(&id)?;
    if expected_tenant.is_some_and(|t| t != key) {
        return None;
    }
    let &(device, bytes) = tracked.get(&key)?.get(&id)?;
    if expected_device != device {
        return None;
    }
    owners.remove(&id);
    let remove_tenant = if let Some(tenant_map) = tracked.get_mut(&key) {
        tenant_map.remove(&id);
        tenant_map.is_empty()
    } else {
        false
    };
    if remove_tenant {
        tracked.remove(&key);
    }
    Some((key, bytes))
}

impl DeviceAllocatorSpi for RoleQuotaCatalog {
    fn allocate(
        &self,
        device: DeviceId,
        bytes: usize,
        align: usize,
        tenant: TenantId,
    ) -> BoltResult<RawDeviceAllocation> {
        if align == 0 || !align.is_power_of_two() {
            return Err(BoltError::InvalidArgument(format!(
                "allocation alignment must be a non-zero power of two, got {align}"
            )));
        }
        let charged_bytes = bytes.checked_next_multiple_of(align).ok_or_else(|| {
            BoltError::InvalidArgument(format!(
                "allocation size {bytes} overflows alignment {align}"
            ))
        })?;
        let key = decode_tenant_id(tenant);
        let shard_idx = quota_shard_idx(key);
        let lock = self.lock_shard_for_id(shard_idx, self.handle_wrapped.load(Ordering::Acquire));
        if !lock.target.entries.contains_key(&key) {
            return Err(BoltError::NotFound(format!(
                "no quota registered for role_oid={}, database_oid={}",
                key.0, key.1
            )));
        }
        if charged_bytes == 0 {
            return Ok(RawDeviceAllocation {
                device,
                bytes: 0,
                align,
                tenant,
                handle_id: 0,
            });
        }
        // Allocate ID before reserving device bytes so wraparound lock re-acquisition
        // cannot expose an uncommitted device reservation or stale role_avail.
        let (mut lock, handle_id) = self.alloc_unique_id(
            shard_idx,
            lock,
            &self.next_handle,
            &self.handle_wrapped,
            true,
        );
        let role_avail = {
            let entry = lock.target.entries.get(&key).ok_or_else(|| {
                BoltError::NotFound(format!(
                    "no quota registered for role_oid={}, database_oid={}",
                    key.0, key.1
                ))
            })?;
            entry
                .quota
                .max_cache_vram_bytes
                .saturating_sub(entry.cache_used_bytes)
        };
        self.try_reserve_device(device, charged_bytes, role_avail, true)?;
        if let Some(entry) = lock.target.entries.get_mut(&key) {
            entry.cache_used_bytes = entry.cache_used_bytes.saturating_add(charged_bytes);
        }
        lock.target
            .active_handles
            .entry(key)
            .or_default()
            .insert(handle_id, (device, charged_bytes));
        lock.target.handle_owners.insert(handle_id, key);
        Ok(RawDeviceAllocation {
            device,
            bytes: charged_bytes,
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
        let key = decode_tenant_id(ctx.tenant_id);
        let shard_idx = quota_shard_idx(key);
        let lock = self.lock_shard_for_id(shard_idx, self.permit_wrapped.load(Ordering::Acquire));
        if !lock.target.entries.contains_key(&key) {
            return Err(BoltError::NotFound(format!(
                "no quota registered for role_oid={}, database_oid={}",
                key.0, key.1
            )));
        }
        // Allocate ID before reserving device bytes so wraparound lock re-acquisition
        // cannot expose an uncommitted device reservation or stale role_avail.
        let (mut lock, permit_id) = self.alloc_unique_id(
            shard_idx,
            lock,
            &self.next_permit,
            &self.permit_wrapped,
            false,
        );
        let role_avail = {
            let entry = lock.target.entries.get(&key).ok_or_else(|| {
                BoltError::NotFound(format!(
                    "no quota registered for role_oid={}, database_oid={}",
                    key.0, key.1
                ))
            })?;
            entry
                .quota
                .max_query_scratch_vram_bytes
                .saturating_sub(entry.scratch_used_bytes)
        };
        let (vram_bytes, spilled_bytes, tier) = if needed_bytes == 0 {
            (0, 0, ExecutionTier::Gpu)
        } else {
            let reserved =
                self.try_reserve_device(device, needed_bytes, role_avail, !ctx.spillable)?;
            if reserved == needed_bytes {
                (needed_bytes, 0, ExecutionTier::Gpu)
            } else {
                (
                    reserved,
                    needed_bytes - reserved,
                    ExecutionTier::GpuOutOfCore,
                )
            }
        };
        if let Some(entry) = lock.target.entries.get_mut(&key) {
            entry.scratch_used_bytes = entry.scratch_used_bytes.saturating_add(vram_bytes);
        }
        if vram_bytes > 0 {
            lock.target
                .active_permits
                .entry(key)
                .or_default()
                .insert(permit_id, (device, vram_bytes));
            lock.target.permit_owners.insert(permit_id, key);
        }

        Ok(ReservationPermit {
            permit_id,
            device,
            tenant: ctx.tenant_id,
            reserved_bytes: vram_bytes,
            vram_bytes,
            spilled_bytes,
            tier,
        })
    }

    fn release_allocation(&self, alloc: RawDeviceAllocation) {
        if alloc.handle_id == 0 {
            return;
        }
        let key = decode_tenant_id(alloc.tenant);
        let mut guard = self.shards[quota_shard_idx(key)].write();
        let shard = &mut *guard;
        let Some((owner, bytes)) = release_tracked_id(
            &mut shard.active_handles,
            &mut shard.handle_owners,
            alloc.handle_id,
            alloc.device,
            Some(key),
        ) else {
            return;
        };
        self.sub_device_used(alloc.device, bytes);
        if let Some(entry) = shard.entries.get_mut(&owner) {
            entry.cache_used_bytes = entry.cache_used_bytes.saturating_sub(bytes);
        }
    }

    fn release_reservation(&self, permit: ReservationPermit) {
        if permit.permit_id == 0 {
            return;
        }
        let key = decode_tenant_id(permit.tenant);
        let mut guard = self.shards[quota_shard_idx(key)].write();
        let shard = &mut *guard;
        let Some((owner, bytes)) = release_tracked_id(
            &mut shard.active_permits,
            &mut shard.permit_owners,
            permit.permit_id,
            permit.device,
            Some(key),
        ) else {
            return;
        };
        self.sub_device_used(permit.device, bytes);
        if let Some(entry) = shard.entries.get_mut(&owner) {
            entry.scratch_used_bytes = entry.scratch_used_bytes.saturating_sub(bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_checks_tenant_registration_before_device_capacity() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 0);

        let unknown_tenant = encode_tenant_id(999, 1);
        let err = catalog
            .allocate(dev, 1024, 64, unknown_tenant)
            .expect_err("unregistered tenant must fail with NotFound");
        assert!(
            matches!(err, BoltError::NotFound(_)),
            "expected NotFound before OutOfMemory, got {err:?}"
        );
    }

    #[test]
    fn all_tenant_usage_snapshot_matches_per_tenant_queries() {
        let catalog = RoleQuotaCatalog::new();
        assert!(catalog.all_tenant_usage_snapshot().is_empty());

        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 64 * 1024);

        let tenants = [(10u32, 1u32), (20, 1), (30, 2), (40, 2)];
        for &(role_oid, database_oid) in &tenants {
            catalog.upsert_quota(RoleQuota {
                role_oid,
                database_oid,
                max_cache_vram_bytes: 8192,
                max_query_scratch_vram_bytes: 8192,
                priority: StreamPriority::Normal,
            });
        }

        let t1 = encode_tenant_id(10, 1);
        let t2 = encode_tenant_id(20, 1);
        let t3 = encode_tenant_id(30, 2);

        // Tenant 1: cache only.
        let _c1 = catalog
            .allocate_scoped(dev, 1024, 64, t1)
            .expect("t1 cache");
        // Tenant 2: scratch only.
        let _s2 = catalog
            .reserve_or_spill_scoped(
                dev,
                2048,
                &QueryMemoryContext {
                    tenant_id: t2,
                    query_id: bolt_core_spi::QueryId(1),
                    operator_name: "hash_join".to_string(),
                    spillable: false,
                },
            )
            .expect("t2 scratch");
        // Tenant 3: both cache and scratch.
        let _c3 = catalog.allocate_scoped(dev, 512, 64, t3).expect("t3 cache");
        let s3 = catalog
            .reserve_or_spill_scoped(
                dev,
                768,
                &QueryMemoryContext {
                    tenant_id: t3,
                    query_id: bolt_core_spi::QueryId(2),
                    operator_name: "sort".to_string(),
                    spillable: false,
                },
            )
            .expect("t3 scratch");
        // Tenant 4: zero usage.

        let assert_matches = || {
            let raw_snap = catalog.all_tenant_usage_snapshot();
            assert!(
                raw_snap.windows(2).all(|w| w[0].0 .0 < w[1].0 .0),
                "tenant usage snapshot must be deterministically sorted by TenantId: {raw_snap:?}"
            );
            let snap: FastHashMap<TenantId, u64> = raw_snap.into_iter().collect();
            assert_eq!(snap.len(), tenants.len());
            for &(role_oid, database_oid) in &tenants {
                let tid = encode_tenant_id(role_oid, database_oid);
                let expected = catalog
                    .cache_used_bytes(role_oid, database_oid)
                    .saturating_add(catalog.scratch_used_bytes(role_oid, database_oid))
                    as u64;
                assert_eq!(snap.get(&tid).copied(), Some(expected));
            }
        };

        assert_matches();
        drop(s3);
        assert_matches();
    }

    #[test]
    fn snapshot_device_and_tenant_usage_is_consistent_across_devices() {
        let catalog = RoleQuotaCatalog::new();
        let d0 = DeviceId(0);
        let d1 = DeviceId(1);
        let d_empty = DeviceId(9);
        catalog.set_device_capacity(d0, 16 * 1024);
        catalog.set_device_capacity(d1, 16 * 1024);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 8192,
            max_query_scratch_vram_bytes: 8192,
            priority: StreamPriority::Normal,
        });
        let t1 = encode_tenant_id(1, 1);
        let _a0 = catalog.allocate_scoped(d0, 1024, 64, t1).expect("d0 alloc");
        let _p1 = catalog
            .reserve_or_spill_scoped(
                d1,
                2048,
                &QueryMemoryContext {
                    tenant_id: t1,
                    query_id: bolt_core_spi::QueryId(7),
                    operator_name: "scan".to_string(),
                    spillable: false,
                },
            )
            .expect("d1 reserve");

        let (dev_usage, tenant_usage) =
            catalog.snapshot_device_and_tenant_usage(&[d0, d1, d_empty]);
        assert_eq!(dev_usage, vec![(d0, 1024), (d1, 2048), (d_empty, 0)]);
        assert_eq!(tenant_usage, vec![(t1, 3072)]);
        assert_eq!(
            dev_usage.iter().map(|&(_, b)| b as u64).sum::<u64>(),
            tenant_usage.iter().map(|&(_, b)| b).sum::<u64>()
        );
    }

    #[test]
    fn allocate_reports_min_of_role_and_device_available_without_leaking_sibling_usage() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 1000);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 200,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        catalog.upsert_quota(RoleQuota {
            role_oid: 2,
            database_oid: 1,
            max_cache_vram_bytes: 900,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        let tenant_a = encode_tenant_id(1, 1);
        let tenant_b = encode_tenant_id(2, 1);

        // Tenant B consumes 640B -> dev_avail = 360B.
        let _b = catalog
            .allocate_scoped(dev, 640, 64, tenant_b)
            .expect("tenant B alloc");
        // Tenant A consumes 128B -> role_avail = 72B.
        let _a = catalog
            .allocate_scoped(dev, 128, 64, tenant_a)
            .expect("tenant A alloc");

        // Tenant A requests 512B (exceeds BOTH dev_avail=360 and role_avail=72).
        // Error must report min(72, 360) = 72, never dev_avail=360.
        let err = catalog
            .allocate(dev, 512, 64, tenant_a)
            .expect_err("must fail with OOM");
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: 512,
                    available: 72,
                }
            ),
            "expected available=72 (no sibling leak), got {err:?}"
        );
    }

    #[test]
    fn release_prunes_zero_device_used_entries() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(7);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let t = encode_tenant_id(1, 1);
        let alloc = catalog.allocate(dev, 256, 64, t).expect("alloc");
        assert!(catalog.devices.read().contains_key(&dev));
        catalog.release_allocation(alloc);
        assert!(
            !catalog.devices.read().contains_key(&dev),
            "zero-valued device_used entry should be pruned on release"
        );

        let a2 = catalog.allocate(dev, 128, 64, t).expect("alloc 2");
        assert!(catalog.devices.read().contains_key(&dev));
        catalog.release_allocation(a2);
        assert!(
            !catalog.devices.read().contains_key(&dev),
            "zero-valued device_used entry should be pruned on release"
        );
    }

    #[test]
    fn zero_byte_requests_agree_on_overcommitted_device() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        // Overcommit device: allocate 512 bytes, then lower capacity to 100.
        let held = catalog.allocate_scoped(dev, 512, 64, tenant).expect("held");
        catalog.set_device_capacity(dev, 100);
        assert!(catalog.device_used_bytes(dev) > catalog.device_capacity(dev).unwrap());

        let alloc = catalog
            .allocate(dev, 0, 64, tenant)
            .expect("0-byte allocate should succeed on overcommitted device");
        assert_eq!(alloc.bytes, 0);
        catalog.release_allocation(alloc);

        for spillable in [false, true] {
            let ctx = QueryMemoryContext {
                tenant_id: tenant,
                query_id: bolt_core_spi::QueryId(1),
                operator_name: "noop".to_string(),
                spillable,
            };
            let permit = catalog
                .reserve_or_spill(dev, 0, &ctx)
                .expect("0-byte reserve_or_spill should succeed on overcommitted device");
            assert_eq!(permit.vram_bytes, 0);
            assert_eq!(permit.spilled_bytes, 0);
            assert_eq!(permit.tier, ExecutionTier::Gpu);
            catalog.release_reservation(permit);
        }

        assert_eq!(catalog.device_used_bytes(dev), 512);
        drop(held);
        assert_eq!(catalog.device_used_bytes(dev), 0);
    }

    #[test]
    fn lowered_role_quota_below_live_usage_caps_cache_and_spills_scratch() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 4096);
        catalog.upsert_quota(RoleQuota {
            role_oid: 7,
            database_oid: 2,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(7, 2);
        let held_cache = catalog
            .allocate_scoped(dev, 512, 64, tenant)
            .expect("initial cache");
        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(10),
            operator_name: "sort".to_string(),
            spillable: true,
        };
        let held_scratch = catalog
            .reserve_or_spill_scoped(dev, 512, &ctx)
            .expect("initial scratch");

        // Lower both quotas below live usage; existing usage must be preserved.
        catalog.upsert_quota(RoleQuota {
            role_oid: 7,
            database_oid: 2,
            max_cache_vram_bytes: 128,
            max_query_scratch_vram_bytes: 128,
            priority: StreamPriority::Normal,
        });
        assert_eq!(catalog.cache_used_bytes(7, 2), 512);
        assert_eq!(catalog.scratch_used_bytes(7, 2), 512);

        // Zero-byte requests succeed even below live usage.
        let zero_cache = catalog
            .allocate(dev, 0, 64, tenant)
            .expect("0-byte cache alloc");
        assert_eq!(zero_cache.bytes, 0);
        catalog.release_allocation(zero_cache);
        let zero_scratch = catalog
            .reserve_or_spill(dev, 0, &ctx)
            .expect("0-byte scratch reserve");
        assert_eq!(zero_scratch.vram_bytes, 0);
        assert_eq!(zero_scratch.spilled_bytes, 0);
        assert_eq!(zero_scratch.tier, ExecutionTier::Gpu);
        catalog.release_reservation(zero_scratch);

        // Non-zero cache allocation fails with OutOfMemory { available: 0 }.
        let err = catalog
            .allocate(dev, 64, 64, tenant)
            .expect_err("non-zero cache must fail when quota < live usage");
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: 64,
                    available: 0,
                }
            ),
            "expected OutOfMemory {{ available: 0 }}, got {err:?}"
        );

        // Spillable scratch request spills 100%.
        let spilled = catalog
            .reserve_or_spill(dev, 256, &ctx)
            .expect("spillable scratch must spill");
        assert_eq!(spilled.vram_bytes, 0);
        assert_eq!(spilled.reserved_bytes, 0);
        assert_eq!(spilled.spilled_bytes, 256);
        assert_eq!(spilled.tier, ExecutionTier::GpuOutOfCore);
        catalog.release_reservation(spilled);

        drop(held_scratch);
        drop(held_cache);
        assert_eq!(catalog.cache_used_bytes(7, 2), 0);
        assert_eq!(catalog.scratch_used_bytes(7, 2), 0);
    }

    #[test]
    fn quota_and_scratch_used_returns_consistent_snapshot() {
        let catalog = RoleQuotaCatalog::new();
        assert!(catalog.quota_and_scratch_used(10, 1).is_none());

        let quota = RoleQuota {
            role_oid: 10,
            database_oid: 1,
            max_cache_vram_bytes: 2048,
            max_query_scratch_vram_bytes: 4096,
            priority: StreamPriority::High,
        };
        catalog.upsert_quota(quota.clone());
        assert_eq!(
            catalog.quota_and_scratch_used(10, 1),
            Some((quota.clone(), 0))
        );

        let tenant = encode_tenant_id(10, 1);
        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(42),
            operator_name: "hash_join".to_string(),
            spillable: false,
        };
        let permit = catalog
            .reserve_or_spill(DeviceId(0), 1024, &ctx)
            .expect("reserve");
        assert_eq!(
            catalog.quota_and_scratch_used(10, 1),
            Some((quota.clone(), 1024))
        );

        catalog.release_reservation(permit);
        assert_eq!(catalog.quota_and_scratch_used(10, 1), Some((quota, 0)));
    }

    #[test]
    fn shrink_reservation_updates_accounting_and_rejects_invalid_requests() {
        let catalog = RoleQuotaCatalog::new();
        let dev0 = DeviceId(0);
        let dev1 = DeviceId(1);
        catalog.set_device_capacity(dev0, 4096);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 10,
            max_cache_vram_bytes: 4096,
            max_query_scratch_vram_bytes: 4096,
            priority: StreamPriority::Normal,
        });
        catalog.upsert_quota(RoleQuota {
            role_oid: 2,
            database_oid: 10,
            max_cache_vram_bytes: 4096,
            max_query_scratch_vram_bytes: 4096,
            priority: StreamPriority::Normal,
        });
        let tenant_a = encode_tenant_id(1, 10);
        let tenant_b = encode_tenant_id(2, 10);
        let ctx = QueryMemoryContext {
            tenant_id: tenant_a,
            query_id: bolt_core_spi::QueryId(9),
            operator_name: "sort".to_string(),
            spillable: true,
        };

        let mut permit = catalog.reserve_or_spill(dev0, 1000, &ctx).expect("reserve");
        assert_eq!(catalog.device_used_bytes(dev0), 1000);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 1000);

        // No-op shrink returns 0 and leaves state unchanged.
        assert_eq!(catalog.shrink_reservation(&mut permit, 1000).unwrap(), 0);
        assert_eq!(permit.vram_bytes, 1000);
        assert_eq!(permit.reserved_bytes, 1000);
        assert_eq!(permit.spilled_bytes, 0);

        // Grow attempt rejected without mutating permit or counters.
        let grow_err = catalog
            .shrink_reservation(&mut permit, 1200)
            .expect_err("cannot grow permit");
        assert!(matches!(grow_err, BoltError::InvalidArgument(_)));
        assert_eq!(permit.vram_bytes, 1000);
        assert_eq!(catalog.device_used_bytes(dev0), 1000);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 1000);

        // Foreign tenant rejected without mutating permit or counters.
        let mut foreign_permit = ReservationPermit {
            permit_id: permit.permit_id,
            device: permit.device,
            tenant: tenant_b,
            reserved_bytes: permit.reserved_bytes,
            vram_bytes: permit.vram_bytes,
            spilled_bytes: permit.spilled_bytes,
            tier: permit.tier,
        };
        assert!(matches!(
            catalog.shrink_reservation(&mut foreign_permit, 500),
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(catalog.device_used_bytes(dev0), 1000);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 1000);

        // Wrong device rejected without mutating permit or counters.
        let mut wrong_dev_permit = ReservationPermit {
            permit_id: permit.permit_id,
            device: dev1,
            tenant: permit.tenant,
            reserved_bytes: permit.reserved_bytes,
            vram_bytes: permit.vram_bytes,
            spilled_bytes: permit.spilled_bytes,
            tier: permit.tier,
        };
        assert!(matches!(
            catalog.shrink_reservation(&mut wrong_dev_permit, 500),
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(catalog.device_used_bytes(dev0), 1000);

        // Unknown permit rejected with NotFound.
        let mut unknown_permit = ReservationPermit {
            permit_id: 999_999,
            device: dev0,
            tenant: tenant_a,
            reserved_bytes: 100,
            vram_bytes: 100,
            spilled_bytes: 0,
            tier: ExecutionTier::Gpu,
        };
        assert!(matches!(
            catalog.shrink_reservation(&mut unknown_permit, 50),
            Err(BoltError::NotFound(_))
        ));

        // Partial shrink 1000 -> 350 releases 650 bytes and records spill.
        assert_eq!(catalog.shrink_reservation(&mut permit, 350).unwrap(), 650);
        assert_eq!(permit.vram_bytes, 350);
        assert_eq!(permit.reserved_bytes, 350);
        assert_eq!(permit.spilled_bytes, 650);
        assert_eq!(catalog.device_used_bytes(dev0), 350);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 350);

        // Growing past shrunk tracked size (350) is rejected.
        assert!(matches!(
            catalog.shrink_reservation(&mut permit, 500),
            Err(BoltError::InvalidArgument(_))
        ));

        // Full shrink 350 -> 0 removes permit and prunes zero device_used entry.
        assert_eq!(catalog.shrink_reservation(&mut permit, 0).unwrap(), 350);
        assert_eq!(permit.vram_bytes, 0);
        assert_eq!(permit.reserved_bytes, 0);
        assert_eq!(permit.spilled_bytes, 1000);
        assert_eq!(catalog.device_used_bytes(dev0), 0);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 0);
        assert!(!catalog.shards[quota_shard_idx((1, 10))]
            .read()
            .permit_owners
            .contains_key(&permit.permit_id));
        assert!(catalog.shards[quota_shard_idx((1, 10))]
            .read()
            .active_permits
            .is_empty());

        // Subsequent shrink on removed permit returns NotFound; release is a clean no-op.
        assert!(matches!(
            catalog.shrink_reservation(&mut permit, 0),
            Err(BoltError::NotFound(_))
        ));
        catalog.release_reservation(permit);
        assert_eq!(catalog.device_used_bytes(dev0), 0);
        assert_eq!(catalog.scratch_used_bytes(1, 10), 0);
    }

    #[test]
    fn shrink_reservation_sets_out_of_core_tier_when_spilling() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 4096);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 10,
            max_cache_vram_bytes: 4096,
            max_query_scratch_vram_bytes: 4096,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 10);
        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(11),
            operator_name: "hash_join".to_string(),
            spillable: true,
        };

        let mut permit = catalog.reserve_or_spill(dev, 1000, &ctx).expect("reserve");
        assert_eq!(permit.tier, ExecutionTier::Gpu);
        assert_eq!(permit.spilled_bytes, 0);

        // No-op shrink keeps Gpu tier.
        assert_eq!(catalog.shrink_reservation(&mut permit, 1000).unwrap(), 0);
        assert_eq!(permit.tier, ExecutionTier::Gpu);

        // Shrinking with delta > 0 records spilled_bytes and must transition tier to GpuOutOfCore.
        assert_eq!(catalog.shrink_reservation(&mut permit, 350).unwrap(), 650);
        assert_eq!(permit.vram_bytes, 350);
        assert_eq!(permit.reserved_bytes, 350);
        assert_eq!(permit.spilled_bytes, 650);
        assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);

        // Shrinking further to 0 preserves GpuOutOfCore.
        assert_eq!(catalog.shrink_reservation(&mut permit, 0).unwrap(), 350);
        assert_eq!(permit.spilled_bytes, 1000);
        assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    }

    #[test]
    fn allocate_charges_aligned_size_and_rejects_overflow() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 1024);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 128,
            max_query_scratch_vram_bytes: 128,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        // 1 byte aligned to 64 must charge 64 bytes.
        let alloc = catalog.allocate(dev, 1, 64, tenant).expect("aligned alloc");
        assert_eq!(alloc.bytes, 64);
        assert_eq!(catalog.cache_used_bytes(1, 1), 64);
        assert_eq!(catalog.device_used_bytes(dev), 64);

        // 65 bytes rounds up to 128, which exceeds remaining 64 bytes.
        assert!(matches!(
            catalog.allocate(dev, 65, 64, tenant),
            Err(BoltError::OutOfMemory {
                device: 0,
                requested: 128,
                available: 64,
            })
        ));
        catalog.release_allocation(alloc);
        assert_eq!(catalog.cache_used_bytes(1, 1), 0);

        // Overflowing checked_next_multiple_of returns InvalidArgument.
        assert!(matches!(
            catalog.allocate(dev, usize::MAX, 64, tenant),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn allocate_and_reserve_skip_active_ids_on_wraparound() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        let a1 = catalog.allocate(dev, 64, 64, tenant).expect("alloc 1");
        assert_eq!(a1.handle_id, 1);
        catalog.next_handle.store(u64::MAX, Ordering::Relaxed);
        let a2 = catalog.allocate(dev, 64, 64, tenant).expect("alloc 2");
        assert_ne!(a2.handle_id, 0);
        assert_ne!(a2.handle_id, a1.handle_id);
        catalog.release_allocation(a1);
        catalog.release_allocation(a2);

        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(1),
            operator_name: "wrap".to_string(),
            spillable: false,
        };
        let p1 = catalog.reserve_or_spill(dev, 64, &ctx).expect("permit 1");
        assert_eq!(p1.permit_id, 1);
        catalog.next_permit.store(u64::MAX, Ordering::Relaxed);
        let p2 = catalog.reserve_or_spill(dev, 64, &ctx).expect("permit 2");
        assert_ne!(p2.permit_id, 0);
        assert_ne!(p2.permit_id, p1.permit_id);
        catalog.release_reservation(p1);
        catalog.release_reservation(p2);
    }

    #[test]
    fn concurrent_shrink_release_and_snapshot_stay_consistent() {
        use std::sync::Arc;
        let catalog = Arc::new(RoleQuotaCatalog::new());
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 1024 * 1024);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024 * 1024,
            max_query_scratch_vram_bytes: 1024 * 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        let mut threads = Vec::new();
        for tid in 0..4u64 {
            let cat = Arc::clone(&catalog);
            threads.push(std::thread::spawn(move || {
                let ctx = QueryMemoryContext {
                    tenant_id: tenant,
                    query_id: bolt_core_spi::QueryId(tid),
                    operator_name: "race".to_string(),
                    spillable: true,
                };
                for _ in 0..100 {
                    let mut p = cat.reserve_or_spill(dev, 1024, &ctx).expect("reserve");
                    let _ = cat.shrink_reservation(&mut p, 512).expect("shrink");
                    cat.release_reservation(p);
                }
            }));
        }
        let cat_snap = Arc::clone(&catalog);
        let reader = std::thread::spawn(move || {
            for _ in 0..200 {
                let (devs, tenants) = cat_snap.snapshot_device_and_tenant_usage(&[dev]);
                assert_eq!(devs[0].1 as u64, tenants[0].1);
            }
        });
        for t in threads {
            t.join().expect("worker");
        }
        reader.join().expect("reader");
        assert_eq!(catalog.device_used_bytes(dev), 0);
        assert_eq!(catalog.scratch_used_bytes(1, 1), 0);
    }

    #[test]
    fn zero_byte_allocate_uses_handle_zero_and_skips_next_handle() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 1024 * 1024);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024 * 1024,
            max_query_scratch_vram_bytes: 1024 * 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);
        let before = catalog.next_handle.load(Ordering::Relaxed);
        let zero = catalog.allocate_scoped(dev, 0, 64, tenant).unwrap();
        assert_eq!(zero.allocation().handle_id, 0);
        assert_eq!(catalog.next_handle.load(Ordering::Relaxed), before);
        drop(zero);

        let live = catalog.allocate_scoped(dev, 256, 64, tenant).unwrap();
        assert_eq!(catalog.total_used_bytes(1, 1), Some(256));
        assert_eq!(catalog.total_used_bytes(99, 1), None);
        drop(live);
        assert_eq!(catalog.total_used_bytes(1, 1), Some(0));
    }

    #[test]
    fn sub_device_used_keeps_live_slot_and_prunes_sole_owner() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(42);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        let a1 = catalog.allocate(dev, 256, 64, tenant).expect("alloc 1");
        let external_clone = catalog.get_device_slot(dev).expect("slot exists");
        catalog.release_allocation(a1);
        assert!(
            catalog.devices.read().contains_key(&dev),
            "must not evict slot while external Arc clone is live"
        );
        assert_eq!(external_clone.used.load(Ordering::Acquire), 0);
        drop(external_clone);

        // Once the sole owner is the map, releasing to zero prunes the uncapped slot.
        let a2 = catalog.allocate(dev, 128, 64, tenant).expect("alloc 2");
        catalog.release_allocation(a2);
        assert!(
            !catalog.devices.read().contains_key(&dev),
            "must prune uncapped zero-used slot when strong_count == 1"
        );
    }

    #[test]
    fn concurrent_disjoint_shards_uncapped_device_stays_consistent() {
        let catalog = Arc::new(RoleQuotaCatalog::new());
        let dev = DeviceId(77);
        // Pick role_oids that map to distinct quota shards.
        let mut roles = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for role_oid in 1u32..500 {
            let shard = quota_shard_idx((role_oid, 1));
            if seen.insert(shard) {
                catalog.upsert_quota(RoleQuota {
                    role_oid,
                    database_oid: 1,
                    max_cache_vram_bytes: 4096,
                    max_query_scratch_vram_bytes: 4096,
                    priority: StreamPriority::Normal,
                });
                roles.push(role_oid);
                if roles.len() == 6 {
                    break;
                }
            }
        }
        assert_eq!(roles.len(), 6);

        let mut threads = Vec::new();
        for (i, role_oid) in roles.iter().copied().enumerate() {
            let cat = Arc::clone(&catalog);
            threads.push(std::thread::spawn(move || {
                let tenant = encode_tenant_id(role_oid, 1);
                let ctx = QueryMemoryContext {
                    tenant_id: tenant,
                    query_id: bolt_core_spi::QueryId(i as u64),
                    operator_name: "prune-race".to_string(),
                    spillable: true,
                };
                for _ in 0..200 {
                    let a = cat.allocate(dev, 64, 64, tenant).expect("alloc");
                    let p = cat.reserve_or_spill(dev, 64, &ctx).expect("reserve");
                    cat.release_allocation(a);
                    cat.release_reservation(p);
                }
            }));
        }
        let cat_snap = Arc::clone(&catalog);
        let checker = std::thread::spawn(move || {
            for _ in 0..200 {
                let (devs, tenants) = cat_snap.snapshot_device_and_tenant_usage(&[dev]);
                let tenant_sum: u64 = tenants.iter().map(|&(_, u)| u).sum();
                assert_eq!(devs[0].1 as u64, tenant_sum);
            }
        });
        for t in threads {
            t.join().expect("worker");
        }
        checker.join().expect("checker");
        assert_eq!(catalog.device_used_bytes(dev), 0);
        for role_oid in roles {
            assert_eq!(catalog.total_used_bytes(role_oid, 1), Some(0));
        }
    }

    #[test]
    fn failed_alloc_and_full_spill_on_unconfigured_device_do_not_leak_slot() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(99);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 128,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);

        let err = catalog
            .allocate(dev, 256, 64, tenant)
            .expect_err("over-quota allocate must fail");
        assert!(matches!(err, BoltError::OutOfMemory { .. }), "got {err:?}");
        assert!(!catalog.devices.read().contains_key(&dev));

        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(1),
            operator_name: "full-spill".to_string(),
            spillable: true,
        };
        let permit = catalog
            .reserve_or_spill(dev, 512, &ctx)
            .expect("spillable reservation must succeed");
        assert_eq!(permit.vram_bytes, 0);
        assert_eq!(permit.spilled_bytes, 512);
        assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
        assert!(!catalog.devices.read().contains_key(&dev));
    }

    #[test]
    fn wraparound_avoids_id_collision_across_distinct_shards() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        let role_a = 1u32;
        let shard_a = quota_shard_idx((role_a, 1));
        let role_b = (2u32..500)
            .find(|&r| quota_shard_idx((r, 1)) != shard_a)
            .expect("distinct shard role");
        assert_ne!(quota_shard_idx((role_a, 1)), quota_shard_idx((role_b, 1)));

        for role_oid in [role_a, role_b] {
            catalog.upsert_quota(RoleQuota {
                role_oid,
                database_oid: 1,
                max_cache_vram_bytes: 4096,
                max_query_scratch_vram_bytes: 4096,
                priority: StreamPriority::Normal,
            });
        }
        let tenant_a = encode_tenant_id(role_a, 1);
        let tenant_b = encode_tenant_id(role_b, 1);

        // Allocate handle 1 on shard A, wrap counter, then allocate on shard B.
        let a1 = catalog.allocate(dev, 64, 64, tenant_a).expect("alloc a1");
        assert_eq!(a1.handle_id, 1);
        catalog.next_handle.store(u64::MAX, Ordering::Relaxed);
        let b1 = catalog.allocate(dev, 64, 64, tenant_b).expect("alloc b1");
        assert_ne!(b1.handle_id, 0);
        assert_ne!(b1.handle_id, a1.handle_id);
        assert!(catalog.handle_wrapped.load(Ordering::Acquire));

        // While wrapped flag is latched, resetting counter to 0 still skips active IDs on both shards.
        catalog.next_handle.store(0, Ordering::Relaxed);
        let b2 = catalog.allocate(dev, 64, 64, tenant_b).expect("alloc b2");
        assert_ne!(b2.handle_id, a1.handle_id);
        assert_ne!(b2.handle_id, b1.handle_id);

        catalog.release_allocation(a1);
        catalog.release_allocation(b1);
        catalog.release_allocation(b2);

        // Same cross-shard wraparound protection for scratch permits.
        let ctx_a = QueryMemoryContext {
            tenant_id: tenant_a,
            query_id: bolt_core_spi::QueryId(1),
            operator_name: "wrap-a".to_string(),
            spillable: false,
        };
        let ctx_b = QueryMemoryContext {
            tenant_id: tenant_b,
            query_id: bolt_core_spi::QueryId(2),
            operator_name: "wrap-b".to_string(),
            spillable: false,
        };
        let p1 = catalog
            .reserve_or_spill(dev, 64, &ctx_a)
            .expect("permit a1");
        assert_eq!(p1.permit_id, 1);
        catalog.next_permit.store(u64::MAX, Ordering::Relaxed);
        let p2 = catalog
            .reserve_or_spill(dev, 64, &ctx_b)
            .expect("permit b1");
        assert_ne!(p2.permit_id, 0);
        assert_ne!(p2.permit_id, p1.permit_id);
        assert!(catalog.permit_wrapped.load(Ordering::Acquire));

        catalog.next_permit.store(0, Ordering::Relaxed);
        let p3 = catalog
            .reserve_or_spill(dev, 64, &ctx_b)
            .expect("permit b2");
        assert_ne!(p3.permit_id, p1.permit_id);
        assert_ne!(p3.permit_id, p2.permit_id);

        catalog.release_reservation(p1);
        catalog.release_reservation(p2);
        catalog.release_reservation(p3);
    }

    #[test]
    fn scoped_scratch_permit_shrink_updates_permit_and_releases_on_drop() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 4096);
        catalog.upsert_quota(RoleQuota {
            role_oid: 3,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 2048,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(3, 1);
        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(12),
            operator_name: "hash_agg".to_string(),
            spillable: true,
        };

        {
            let mut scoped = catalog
                .reserve_or_spill_scoped(dev, 1024, &ctx)
                .expect("reserve scoped");
            assert_eq!(scoped.permit().vram_bytes, 1024);
            assert_eq!(catalog.scratch_used_bytes(3, 1), 1024);
            assert_eq!(catalog.device_used_bytes(dev), 1024);

            scoped.shrink(400).expect("partial shrink");
            assert_eq!(scoped.permit().vram_bytes, 400);
            assert_eq!(scoped.permit().spilled_bytes, 624);
            assert_eq!(scoped.permit().tier, ExecutionTier::GpuOutOfCore);
            assert_eq!(catalog.scratch_used_bytes(3, 1), 400);
            assert_eq!(catalog.device_used_bytes(dev), 400);

            assert!(matches!(
                scoped.shrink(500),
                Err(BoltError::InvalidArgument(_))
            ));
            assert_eq!(scoped.permit().vram_bytes, 400);
        }
        assert_eq!(catalog.scratch_used_bytes(3, 1), 0);
        assert_eq!(catalog.device_used_bytes(dev), 0);
    }

    #[test]
    fn wraparound_does_not_expose_uncommitted_device_reservation() {
        let catalog = Arc::new(RoleQuotaCatalog::new());
        let dev = DeviceId(0);
        catalog.set_device_capacity(dev, 4096);
        // Pick a role whose shard is > 0 so locking shard 0 blocks lock_all before it re-acquires shard_a.
        let role_oid = (1u32..500)
            .find(|&r| quota_shard_idx((r, 1)) > 0)
            .expect("role on shard > 0");
        catalog.upsert_quota(RoleQuota {
            role_oid,
            database_oid: 1,
            max_cache_vram_bytes: 512,
            max_query_scratch_vram_bytes: 512,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(role_oid, 1);
        let shard_a = quota_shard_idx((role_oid, 1));
        assert!(shard_a > 0);
        let other_shard = 0;

        // 1. Cache allocate wraparound pauses with shard_a dropped and must not have charged device_used yet.
        catalog.next_handle.store(u64::MAX, Ordering::Relaxed);
        let other_guard = catalog.shards[other_shard].write();
        let cat_bg = Arc::clone(&catalog);
        let handle = std::thread::spawn(move || cat_bg.allocate(dev, 512, 64, tenant));
        while !catalog.handle_wrapped.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Wait until the worker releases shard_a before blocking on shard 0.
        let shard_a_guard = catalog.shards[shard_a].write();
        drop(shard_a_guard);
        assert_eq!(catalog.device_used_bytes(dev), 0);
        assert_eq!(catalog.cache_used_bytes(role_oid, 1), 0);
        drop(other_guard);
        let alloc = handle.join().expect("thread join").expect("alloc");
        assert_eq!(alloc.bytes, 512);
        assert_eq!(catalog.device_used_bytes(dev), 512);
        assert_eq!(catalog.cache_used_bytes(role_oid, 1), 512);
        catalog.release_allocation(alloc);

        // 2. Scratch reserve_or_spill wraparound pauses with shard_a dropped and must not have charged device_used yet.
        catalog.next_permit.store(u64::MAX, Ordering::Relaxed);
        let other_guard = catalog.shards[other_shard].write();
        let cat_bg = Arc::clone(&catalog);
        let handle = std::thread::spawn(move || {
            let ctx = QueryMemoryContext {
                tenant_id: tenant,
                query_id: bolt_core_spi::QueryId(7),
                operator_name: "wrap-atomicity".to_string(),
                spillable: false,
            };
            cat_bg.reserve_or_spill(dev, 512, &ctx)
        });
        while !catalog.permit_wrapped.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let shard_a_guard = catalog.shards[shard_a].write();
        drop(shard_a_guard);
        assert_eq!(catalog.device_used_bytes(dev), 0);
        assert_eq!(catalog.scratch_used_bytes(role_oid, 1), 0);
        drop(other_guard);
        let permit = handle.join().expect("thread join").expect("permit");
        assert_eq!(permit.vram_bytes, 512);
        assert_eq!(catalog.device_used_bytes(dev), 512);
        assert_eq!(catalog.scratch_used_bytes(role_oid, 1), 512);
        catalog.release_reservation(permit);
    }

    #[test]
    fn remove_quota_handles_missing_idle_and_active_tenants() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        assert!(!catalog.remove_quota(42, 1).unwrap());

        catalog.upsert_quota(RoleQuota {
            role_oid: 42,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(42, 1);

        // Live cache allocation blocks removal.
        let alloc = catalog.allocate(dev, 64, 64, tenant).expect("alloc");
        assert!(matches!(
            catalog.remove_quota(42, 1),
            Err(BoltError::Conflict(_))
        ));
        catalog.release_allocation(alloc);

        // Live scratch permit blocks removal.
        let ctx = QueryMemoryContext {
            tenant_id: tenant,
            query_id: bolt_core_spi::QueryId(1),
            operator_name: "remove-check".to_string(),
            spillable: false,
        };
        let permit = catalog.reserve_or_spill(dev, 64, &ctx).expect("permit");
        assert!(matches!(
            catalog.remove_quota(42, 1),
            Err(BoltError::Conflict(_))
        ));
        catalog.release_reservation(permit);

        // Once idle, removal succeeds and repeating returns Ok(false).
        assert!(catalog.remove_quota(42, 1).unwrap());
        assert!(catalog.get_quota(42, 1).is_none());
        assert!(!catalog.remove_quota(42, 1).unwrap());
    }

    #[test]
    fn zero_id_operations_return_immediately_without_locking_shards() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        let tenant = encode_tenant_id(1, 1);
        let shard_idx = quota_shard_idx((1, 1));
        let _held = catalog.shards[shard_idx].write();

        let mut zero_permit = ReservationPermit {
            permit_id: 0,
            device: dev,
            tenant,
            reserved_bytes: 0,
            vram_bytes: 0,
            spilled_bytes: 0,
            tier: ExecutionTier::Gpu,
        };
        assert!(matches!(
            catalog.shrink_reservation(&mut zero_permit, 0),
            Err(BoltError::NotFound(_))
        ));
        catalog.release_reservation(zero_permit);
        catalog.release_allocation(RawDeviceAllocation {
            device: dev,
            bytes: 0,
            align: 64,
            tenant,
            handle_id: 0,
        });
    }

    #[test]
    fn alloc_unique_id_counter_saturates_at_u64_max() {
        let catalog = RoleQuotaCatalog::new();
        let dev = DeviceId(0);
        catalog.upsert_quota(RoleQuota {
            role_oid: 1,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 1024,
            priority: StreamPriority::Normal,
        });
        let tenant = encode_tenant_id(1, 1);
        let a1 = catalog.allocate(dev, 64, 64, tenant).expect("alloc 1");
        assert_eq!(a1.handle_id, 1);

        catalog.next_handle.store(u64::MAX, Ordering::Relaxed);
        let a2 = catalog.allocate(dev, 64, 64, tenant).expect("alloc 2");
        assert_eq!(catalog.next_handle.load(Ordering::Acquire), u64::MAX);
        assert!(catalog.handle_wrapped.load(Ordering::Acquire));
        assert_ne!(a2.handle_id, 0);
        assert_ne!(a2.handle_id, a1.handle_id);

        catalog.release_allocation(a1);
        catalog.release_allocation(a2);
    }
}
