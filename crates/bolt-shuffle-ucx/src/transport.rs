// SPDX-License-Identifier: BUSL-1.1

//! High-speed GPU-to-GPU shuffle transport over OpenUCX/GPUDirect RDMA, NCCL
//! collectives, or staged pinned-host TCP fallback.
//!
//! The current implementation is an in-process host-stub modeling UCX/NCCL/TCP
//! byte accounting and borrow-checker RDMA lifetime safety.

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use bolt_core_spi::{
    validate_kernel_view_context, BoltError, BoltResult, CudaEvent, CudaStream, DeviceContext,
    DeviceContextId, FastHashMap, GpuBuffer, GpuView, ShuffleTransportSpi, StageId, StreamPriority,
};
use bytemuck::Pod;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};

/// Maximum number of remote peers tracked by a single [`UcxTransport`].
pub const MAX_PEERS: usize = 4096;

/// Maximum UTF-8 byte length permitted in [`UcxEndpoint::node_id`].
pub const MAX_UCX_NODE_ID_BYTES: usize = 1024;

/// Maximum serialized UCX worker address size permitted in [`UcxEndpoint::address_bytes`].
pub const MAX_UCX_ADDRESS_BYTES: usize = 65_536;

static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn has_disallowed_node_id_control(raw: &str) -> bool {
    raw.chars().any(|c| c.is_control() && c != '\t') || raw.trim().chars().any(char::is_control)
}

fn validate_endpoint(role: &str, ep: &mut UcxEndpoint) -> BoltResult<()> {
    if ep.node_id.len() > MAX_UCX_NODE_ID_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "{role} UCX endpoint node_id ({} bytes) exceeds maximum of {MAX_UCX_NODE_ID_BYTES}",
            ep.node_id.len()
        )));
    }
    if has_disallowed_node_id_control(&ep.node_id) {
        return Err(BoltError::InvalidArgument(format!(
            "{role} UCX endpoint node_id must not contain control characters"
        )));
    }
    let trimmed_id = ep.node_id.trim();
    if trimmed_id.is_empty() || ep.address_bytes.is_empty() {
        return Err(BoltError::InvalidArgument(format!(
            "{role} UCX endpoint must have non-empty node_id and address_bytes"
        )));
    }
    if ep.address_bytes.len() > MAX_UCX_ADDRESS_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "{role} UCX endpoint address_bytes ({} bytes) exceeds maximum of {MAX_UCX_ADDRESS_BYTES}",
            ep.address_bytes.len()
        )));
    }
    if trimmed_id.len() != ep.node_id.len() {
        ep.node_id = trimmed_id.to_owned();
    }
    Ok(())
}

/// Active transport backend selected during [`UcxTransport::new`] or [`UcxTransport::with_driver`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ShuffleBackendKind {
    GpudirectRdma,
    NcclCollective,
    PinnedTcpFallback,
}

/// Serialized UCX worker endpoint exchanged during stage setup.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UcxEndpoint {
    pub node_id: String,
    pub address_bytes: Vec<u8>,
}

impl UcxEndpoint {
    pub fn new(node_id: impl Into<String>, address_bytes: Vec<u8>) -> Self {
        Self {
            node_id: node_id.into(),
            address_bytes,
        }
    }
}

/// Runtime knobs governing backend selection and automatic RDMA fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UcxTransportConfig {
    pub prefer_rdma: bool,
    pub prefer_nccl: bool,
    pub tcp_fallback_enabled: bool,
    pub peermem_detected: bool,
}

impl Default for UcxTransportConfig {
    fn default() -> Self {
        Self {
            prefer_rdma: true,
            prefer_nccl: false,
            tcp_fallback_enabled: true,
            peermem_detected: false,
        }
    }
}

#[derive(Debug)]
struct DrainInner {
    driver_attached: bool,
    active_handles: usize,
}

#[derive(Debug)]
struct DrainState {
    inner: Mutex<DrainInner>,
    cvar: Condvar,
}

impl DrainState {
    fn new() -> Self {
        Self {
            inner: Mutex::new(DrainInner {
                driver_attached: false,
                active_handles: 0,
            }),
            cvar: Condvar::new(),
        }
    }

    fn attach_handle(&self) {
        let mut inner = self.inner.lock();
        inner.driver_attached = true;
        inner.active_handles += 1;
    }

    fn clone_handle(&self) {
        let mut inner = self.inner.lock();
        inner.active_handles += 1;
    }

    /// Decrement `active_handles`; returns `(is_last_handle, was_complete)`.
    fn release_handle(&self, state: &PendingState) -> (bool, bool) {
        let mut inner = self.inner.lock();
        inner.active_handles = inner.active_handles.saturating_sub(1);
        let was_complete = state.is_completed();
        if inner.active_handles == 0 {
            self.cvar.notify_all();
            (true, was_complete)
        } else {
            (false, was_complete)
        }
    }

    fn signal_complete(&self, state: &PendingState) {
        let _inner = self.inner.lock();
        state.swap_completed_true();
        self.cvar.notify_all();
    }
}

/// Coalesced RDMA borrow state: one `Arc` allocation per exchange instead of three.
/// External `completion_handle()` / `cancellation_handle()` atomics are allocated lazily.
#[derive(Debug)]
struct PendingState {
    rdma_completed: AtomicBool,
    rdma_cancelled: AtomicBool,
    drain: DrainState,
    completed_handle: OnceLock<Arc<AtomicBool>>,
    cancelled_handle: OnceLock<Arc<AtomicBool>>,
}

impl PendingState {
    fn new() -> Self {
        Self {
            rdma_completed: AtomicBool::new(false),
            rdma_cancelled: AtomicBool::new(false),
            drain: DrainState::new(),
            completed_handle: OnceLock::new(),
            cancelled_handle: OnceLock::new(),
        }
    }

    #[inline]
    fn is_completed(&self) -> bool {
        self.rdma_completed.load(Ordering::Acquire)
            || self
                .completed_handle
                .get()
                .is_some_and(|h| h.load(Ordering::Acquire))
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.rdma_cancelled.load(Ordering::Acquire)
            || self
                .cancelled_handle
                .get()
                .is_some_and(|h| h.load(Ordering::Acquire))
    }

    fn set_cancelled(&self) {
        self.rdma_cancelled.store(true, Ordering::Release);
        if let Some(h) = self.cancelled_handle.get() {
            h.store(true, Ordering::Release);
        }
    }

    fn swap_completed_true(&self) -> bool {
        let prev = self.rdma_completed.swap(true, Ordering::AcqRel);
        let prev_handle = self
            .completed_handle
            .get()
            .is_some_and(|h| h.swap(true, Ordering::AcqRel));
        prev || prev_handle
    }

    fn completion_handle(&self) -> Arc<AtomicBool> {
        if let Some(h) = self.completed_handle.get() {
            return Arc::clone(h);
        }
        let _inner = self.drain.inner.lock();
        Arc::clone(
            self.completed_handle
                .get_or_init(|| Arc::new(AtomicBool::new(self.is_completed()))),
        )
    }

    fn cancellation_handle(&self) -> Arc<AtomicBool> {
        if let Some(h) = self.cancelled_handle.get() {
            return Arc::clone(h);
        }
        let _inner = self.drain.inner.lock();
        Arc::clone(
            self.cancelled_handle
                .get_or_init(|| Arc::new(AtomicBool::new(self.is_cancelled()))),
        )
    }
}

/// Handle passed to an async RDMA progress driver so it can observe cancellation
/// and acknowledge drain before [`PendingRdmaBorrow::drop`] releases the borrowed
/// GPU view.
#[derive(Debug)]
pub struct RdmaDrainHandle {
    state: Arc<PendingState>,
    acknowledged: AtomicBool,
}

impl Clone for RdmaDrainHandle {
    fn clone(&self) -> Self {
        let already_acked = if self.acknowledged.load(Ordering::Acquire) {
            true
        } else {
            self.state.drain.clone_handle();
            // Re-check after acquiring the drain mutex in `clone_handle`: if a concurrent
            // `acknowledge_drained()` already swapped and released, undo the increment so
            // we never resurrect a drained handle.
            if self.acknowledged.load(Ordering::Acquire) {
                self.state.drain.release_handle(&self.state);
                true
            } else {
                false
            }
        };
        Self {
            state: Arc::clone(&self.state),
            acknowledged: AtomicBool::new(already_acked),
        }
    }
}

impl RdmaDrainHandle {
    /// Returns `true` once [`PendingRdmaBorrow::drop`] has requested cancellation.
    pub fn is_cancelled(&self) -> bool {
        self.state.is_cancelled()
    }

    /// Acknowledge that this driver handle will no longer read the borrowed buffer.
    ///
    /// Once all active handles have acknowledged (or dropped), any waiting
    /// [`PendingRdmaBorrow::drop`] drain barrier is unblocked.
    pub fn acknowledge_drained(&self) {
        if !self.acknowledged.swap(true, Ordering::AcqRel) {
            self.state.drain.release_handle(&self.state);
        }
    }
}

impl Drop for RdmaDrainHandle {
    fn drop(&mut self) {
        if !self.acknowledged.swap(true, Ordering::AcqRel) {
            let (last, was_complete) = self.state.drain.release_handle(&self.state);
            if last && !was_complete {
                tracing::warn!(
                    "RdmaDrainHandle dropped without explicit acknowledge_drained; unblocking PendingRdmaBorrow"
                );
            }
        }
    }
}

/// Linear borrow guard keeping a [`GpuView<'a, T>`] alive until both the async
/// RDMA request callback and the associated [`CudaEvent`] report completion.
///
/// Dropping before RDMA completion triggers explicit cancellation/drain so
/// backing VRAM cannot be reused while an in-flight NIC transfer still reads it.
/// When a background driver is attached via [`Self::attach_driver`], `Drop`
/// blocks on a condition variable until the driver calls
/// [`RdmaDrainHandle::acknowledge_drained`].
#[derive(Debug)]
pub struct PendingRdmaBorrow<'a, T: Pod> {
    view: GpuView<'a, T>,
    event: CudaEvent,
    state: Arc<PendingState>,
}

impl<'a, T: Pod> PendingRdmaBorrow<'a, T> {
    fn new_unchecked(view: GpuView<'a, T>, event: CudaEvent) -> Self {
        Self {
            view,
            event,
            state: Arc::new(PendingState::new()),
        }
    }

    pub fn new(view: GpuView<'a, T>, event: CudaEvent) -> Self {
        assert_eq!(
            view.ctx_id(),
            event.ctx(),
            "PendingRdmaBorrow view and event must belong to the same DeviceContext"
        );
        Self::new_unchecked(view, event)
    }

    pub fn try_new(view: GpuView<'a, T>, event: CudaEvent) -> BoltResult<Self> {
        validate_kernel_view_context(view.ctx_id(), event.ctx(), None)?;
        Ok(Self::new_unchecked(view, event))
    }

    pub fn view(&self) -> GpuView<'a, T> {
        self.view
    }

    pub fn event(&self) -> &CudaEvent {
        &self.event
    }

    /// Attach a background RDMA driver; if this borrow is dropped before completion,
    /// `Drop` will wait for [`RdmaDrainHandle::acknowledge_drained`].
    pub fn attach_driver(&self) -> RdmaDrainHandle {
        self.state.drain.attach_handle();
        RdmaDrainHandle {
            state: Arc::clone(&self.state),
            acknowledged: AtomicBool::new(false),
        }
    }

    /// Handle passed to the async UCX completion driver to signal transfer end.
    ///
    /// Prefer [`Self::mark_rdma_complete`] and [`RdmaDrainHandle::acknowledge_drained`]:
    /// storing directly to this atomic does not notify the drain condition variable,
    /// so [`Drop`] falls back to 5 ms polling intervals while waiting for completion.
    pub fn completion_handle(&self) -> Arc<AtomicBool> {
        self.state.completion_handle()
    }

    /// Handle observed by the async UCX driver to cancel an aborted transfer.
    pub fn cancellation_handle(&self) -> Arc<AtomicBool> {
        self.state.cancellation_handle()
    }

    pub fn mark_rdma_complete(&self) {
        self.state.drain.signal_complete(&self.state);
    }

    pub fn is_rdma_complete(&self) -> bool {
        self.state.is_completed()
    }

    pub fn is_complete(&self) -> bool {
        self.is_rdma_complete() && self.event.is_complete()
    }

    /// Consume the guard only once both RDMA and CUDA event completion fired.
    pub fn try_release(self) -> Result<(), Self> {
        if self.is_complete() {
            Ok(())
        } else {
            Err(self)
        }
    }
}

impl<T: Pod> Drop for PendingRdmaBorrow<'_, T> {
    fn drop(&mut self) {
        let sync_outcome =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.event.synchronize()));
        match sync_outcome {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                tracing::warn!(
                    error = %err,
                    event_id = self.event.id(),
                    "PendingRdmaBorrow event synchronize failed in drop"
                );
            }
            Err(_) => {
                tracing::error!(
                    event_id = self.event.id(),
                    "PendingRdmaBorrow event synchronize panicked in drop; proceeding to RDMA cancel/drain"
                );
            }
        }
        if !self.is_rdma_complete() {
            let mut inner = self.state.drain.inner.lock();
            if self.is_rdma_complete() {
                return;
            }
            // Signal cancellation and wait for all attached driver handles to acknowledge
            // drain (or external completion) before releasing the `'a` borrow (under real
            // UCX FFI: `ucp_request_cancel` + progress).
            self.state.set_cancelled();
            if inner.driver_attached {
                while inner.active_handles > 0 && !self.is_rdma_complete() {
                    // Short timeout ensures direct `completion_handle().store(true)`
                    // (which does not touch `cvar`) cannot deadlock forever.
                    let _ = self
                        .state
                        .drain
                        .cvar
                        .wait_for(&mut inner, Duration::from_millis(5));
                }
            }
            let was_completed = self.state.swap_completed_true();
            drop(inner);
            if !was_completed {
                tracing::warn!(
                    event_id = self.event.id(),
                    "PendingRdmaBorrow dropped before RDMA completion; cancelled and drained transfer"
                );
            }
        }
    }
}

/// Default maximum number of cached RDMA memory registrations per [`UcxTransport`].
pub const DEFAULT_MR_CACHE_CAPACITY: usize = 256;

/// Key identifying a registered VRAM buffer slice inside a [`UcxDriverBackend`] MR cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MrKey {
    pub ctx_id: DeviceContextId,
    pub buffer_id: u64,
    pub byte_len: usize,
}

/// Snapshot of RDMA memory-registration cache hit/miss/eviction activity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MrCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub entries: usize,
}

type MrSlotKey = (DeviceContextId, u64);

fn slot_key(key: &MrKey) -> MrSlotKey {
    (key.ctx_id, key.buffer_id)
}

fn full_key(slot: MrSlotKey, byte_len: usize) -> MrKey {
    MrKey {
        ctx_id: slot.0,
        buffer_id: slot.1,
        byte_len,
    }
}

#[derive(Debug)]
struct MrEntry {
    id: u64,
    byte_len: usize,
    handle: u64,
    seq: u64,
    pins: usize,
}

#[derive(Debug, Default)]
struct MrCacheState {
    entries: FastHashMap<MrSlotKey, MrEntry>,
    /// Tracks unpinned entries (`pins == 0`) in LRU order for O(log N) eviction.
    unpinned_order: BTreeMap<u64, MrSlotKey>,
    retired: FastHashMap<u64, (MrKey, u64, usize)>,
    next_id: u64,
    seq: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl MrCacheState {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn next_entry_id(&mut self) -> u64 {
        self.next_id = self.next_id.wrapping_add(1);
        self.next_id
    }

    fn get_and_touch(&mut self, key: &MrKey, pin: bool) -> Option<(u64, u64)> {
        let sk = slot_key(key);
        let (stored_len, handle, old_seq, id, was_unpinned) = {
            let entry = self.entries.get(&sk)?;
            (
                entry.byte_len,
                entry.handle,
                entry.seq,
                entry.id,
                entry.pins == 0,
            )
        };
        if stored_len != key.byte_len {
            return None;
        }
        let new_seq = self.next_seq();
        if was_unpinned {
            self.unpinned_order.remove(&old_seq);
        }
        let now_unpinned = if let Some(entry) = self.entries.get_mut(&sk) {
            entry.seq = new_seq;
            if pin {
                entry.pins = entry.pins.saturating_add(1);
            }
            entry.pins == 0
        } else {
            false
        };
        if now_unpinned {
            self.unpinned_order.insert(new_seq, sk);
        }
        self.hits = self.hits.saturating_add(1);
        Some((handle, id))
    }

    fn retire_or_collect(
        &mut self,
        sk: MrSlotKey,
        entry: MrEntry,
        to_deregister: &mut Vec<(MrKey, u64)>,
    ) {
        let key = full_key(sk, entry.byte_len);
        if entry.pins == 0 {
            to_deregister.push((key, entry.handle));
        } else {
            self.retired
                .insert(entry.id, (key, entry.handle, entry.pins));
        }
    }
}

/// RAII pin protecting a cached RDMA memory registration handle from eviction
/// or immediate deregistration while an RDMA transfer is in flight.
///
/// Dropping the last [`MrLease`] for a previously invalidated or cleared entry
/// deregisters the underlying handle via [`UcxDriverBackend::deregister_mr`].
#[derive(Debug)]
pub struct MrLease {
    cache: Arc<MrRegistrationCache>,
    driver: Arc<dyn UcxDriverBackend>,
    key: MrKey,
    handle: u64,
    entry_id: u64,
}

impl MrLease {
    /// Memory-region key associated with this lease.
    pub fn key(&self) -> MrKey {
        self.key
    }

    /// Driver-assigned RDMA memory-registration handle.
    pub fn handle(&self) -> u64 {
        self.handle
    }
}

impl Drop for MrLease {
    fn drop(&mut self) {
        self.cache
            .release_pin(self.key, self.entry_id, self.driver.as_ref());
    }
}

/// Bounded LRU cache of RDMA memory registrations (`ucp_mem_map` handles).
#[derive(Debug)]
struct MrRegistrationCache {
    capacity: usize,
    // Serializes slow paths (miss, invalidate, clear) so hits only lock `state`.
    reg_lock: Mutex<()>,
    state: Mutex<MrCacheState>,
}

impl MrRegistrationCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            reg_lock: Mutex::new(()),
            state: Mutex::new(MrCacheState::default()),
        }
    }

    fn get_or_register(&self, key: MrKey, driver: &dyn UcxDriverBackend) -> BoltResult<u64> {
        self.get_or_register_inner(key, driver, false)
            .map(|(handle, _)| handle)
    }

    fn get_or_register_inner(
        &self,
        key: MrKey,
        driver: &dyn UcxDriverBackend,
        pin: bool,
    ) -> BoltResult<(u64, u64)> {
        if let Some(hit) = self.state.lock().get_and_touch(&key, pin) {
            return Ok(hit);
        }
        let _reg_guard = self.reg_lock.lock();
        let sk = slot_key(&key);
        let mut stale: Vec<(MrKey, u64)> = Vec::new();
        {
            let mut st = self.state.lock();
            if let Some(hit) = st.get_and_touch(&key, pin) {
                return Ok(hit);
            }
            if let Some(old_entry) = st.entries.remove(&sk) {
                if old_entry.pins == 0 {
                    st.unpinned_order.remove(&old_entry.seq);
                }
                st.retire_or_collect(sk, old_entry, &mut stale);
            }
        }
        for (old_key, old_handle) in stale {
            deregister_mr_quietly(driver, old_key, old_handle);
        }
        let handle = driver.register_mr(key)?;
        // Deregister the new handle (if uncommitted) and any evicted handles on unwind or return.
        let mut dereg_guard = MrDeregisterGuard {
            driver,
            pending_new: Some((key, handle)),
            handles: Vec::new(),
        };
        let id = {
            let mut st = self.state.lock();
            st.misses = st.misses.saturating_add(1);
            while st.entries.len() >= self.capacity {
                // Evict the oldest unpinned entry in O(log N); if all entries are pinned,
                // allow temporary overshoot rather than deregistering an active in-flight handle.
                let Some((&evict_seq, &evict_sk)) = st.unpinned_order.first_key_value() else {
                    break;
                };
                // Reserve before removing so push cannot panic on OOM after unlinking the handle.
                dereg_guard.handles.reserve(1);
                st.unpinned_order.remove(&evict_seq);
                if let Some(evicted) = st.entries.remove(&evict_sk) {
                    st.evictions = st.evictions.saturating_add(1);
                    dereg_guard
                        .handles
                        .push((full_key(evict_sk, evicted.byte_len), evicted.handle));
                }
            }
            let seq = st.next_seq();
            let id = st.next_entry_id();
            if !pin {
                st.unpinned_order.insert(seq, sk);
            }
            st.entries.insert(
                sk,
                MrEntry {
                    id,
                    byte_len: key.byte_len,
                    handle,
                    seq,
                    pins: usize::from(pin),
                },
            );
            dereg_guard.pending_new = None;
            id
        };
        drop(dereg_guard);
        Ok((handle, id))
    }

    fn release_pin(&self, key: MrKey, entry_id: u64, driver: &dyn UcxDriverBackend) {
        let sk = slot_key(&key);
        let deferred = {
            let mut st = self.state.lock();
            if let Some(entry) = st.entries.get_mut(&sk) {
                if entry.id == entry_id {
                    entry.pins = entry.pins.saturating_sub(1);
                    if entry.pins == 0 {
                        let seq = entry.seq;
                        st.unpinned_order.insert(seq, sk);
                    }
                    return;
                }
            }
            let mut dereg = None;
            if let Some((_, _, remaining)) = st.retired.get_mut(&entry_id) {
                *remaining = remaining.saturating_sub(1);
                if *remaining == 0 {
                    if let Some((rk, rh, _)) = st.retired.remove(&entry_id) {
                        dereg = Some((rk, rh));
                    }
                }
            }
            dereg
        };
        if let Some((rk, rh)) = deferred {
            deregister_mr_quietly(driver, rk, rh);
        }
    }

    fn invalidate(&self, key: MrKey, driver: &dyn UcxDriverBackend) -> bool {
        let _reg_guard = self.reg_lock.lock();
        let sk = slot_key(&key);
        let mut to_deregister: Vec<(MrKey, u64)> = Vec::new();
        let removed = {
            let mut st = self.state.lock();
            if let Some(entry) = st.entries.remove(&sk) {
                if entry.pins == 0 {
                    st.unpinned_order.remove(&entry.seq);
                }
                st.retire_or_collect(sk, entry, &mut to_deregister);
                true
            } else {
                false
            }
        };
        for (stored_key, handle) in to_deregister {
            deregister_mr_quietly(driver, stored_key, handle);
        }
        removed
    }

    fn clear(&self, driver: &dyn UcxDriverBackend) {
        let _reg_guard = self.reg_lock.lock();
        let mut to_deregister: Vec<(MrKey, u64)> = Vec::new();
        {
            let mut st = self.state.lock();
            st.unpinned_order.clear();
            let drained: Vec<(MrSlotKey, MrEntry)> = st.entries.drain().collect();
            for (sk, entry) in drained {
                st.retire_or_collect(sk, entry, &mut to_deregister);
            }
        }
        for (k, h) in to_deregister {
            deregister_mr_quietly(driver, k, h);
        }
    }

    fn stats(&self) -> MrCacheStats {
        let st = self.state.lock();
        MrCacheStats {
            hits: st.hits,
            misses: st.misses,
            evictions: st.evictions,
            entries: st.entries.len(),
        }
    }
}

struct MrDeregisterGuard<'a> {
    driver: &'a dyn UcxDriverBackend,
    pending_new: Option<(MrKey, u64)>,
    handles: Vec<(MrKey, u64)>,
}

impl Drop for MrDeregisterGuard<'_> {
    fn drop(&mut self) {
        if let Some((key, handle)) = self.pending_new.take() {
            deregister_mr_quietly(self.driver, key, handle);
        }
        for (key, handle) in self.handles.drain(..) {
            deregister_mr_quietly(self.driver, key, handle);
        }
    }
}

fn deregister_mr_quietly(driver: &dyn UcxDriverBackend, key: MrKey, mr_handle: u64) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        driver.deregister_mr(key, mr_handle);
    }))
    .is_err()
    {
        tracing::error!(
            buffer_id = key.buffer_id,
            mr_handle,
            "UcxDriverBackend::deregister_mr panicked during cleanup"
        );
    }
}

/// Pluggable low-level UCX/NCCL/TCP driver seam behind [`UcxTransport`].
///
/// Defaults to [`HostStubUcxBackend`]; native `libucp`/`NCCL` bindings can
/// implement this trait without changing [`UcxTransport`] callers.
pub trait UcxDriverBackend: std::fmt::Debug + Send + Sync {
    /// Exchange one partition. `request_id` names this call: it is the id a later
    /// [`Self::cancel_request`] carries.
    #[allow(clippy::too_many_arguments)]
    fn exchange_partition(
        &self,
        ctx: &Arc<DeviceContext>,
        stream: &CudaStream,
        request_id: u64,
        backend: ShuffleBackendKind,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'_, u8>,
    ) -> BoltResult<GpuBuffer>;

    /// Cancel an in-flight driver request identified by `request_id`.
    ///
    /// The id is unknown to the driver when the transfer was dropped before it started.
    ///
    /// Invoked when a scoped or cancel-safe RDMA transfer fails or is dropped
    /// before completion (under native UCX FFI: `ucp_request_cancel` + progress drain).
    fn cancel_request(&self, _request_id: u64) {}

    /// Register a VRAM buffer with the native RDMA NIC (`ucp_mem_map`).
    fn register_mr(&self, _key: MrKey) -> BoltResult<u64> {
        Ok(0)
    }

    /// Release a previously registered RDMA memory handle (`ucp_mem_unmap`).
    fn deregister_mr(&self, _key: MrKey, _mr_handle: u64) {}
}

fn cancel_request_quietly(driver: &dyn UcxDriverBackend, request_id: u64) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        driver.cancel_request(request_id);
    }))
    .is_err()
    {
        tracing::error!(
            request_id,
            "UcxDriverBackend::cancel_request panicked during cleanup"
        );
    }
}

/// Cancel-safe future representing an in-flight partition exchange.
///
/// Stream, CUDA event, and [`PendingRdmaBorrow`] creation are deferred until
/// the first [`Future::poll`], so dropping an unpolled future cancels the
/// request ID without synchronizing a CUDA stream or logging a premature-drop
/// warning. Once polled, any failure or panic cancels via
/// [`UcxDriverBackend::cancel_request`] and drains/synchronizes the underlying
/// borrow before `'a` ends.
#[must_use = "futures do nothing unless you `.await` or poll them"]
pub struct RdmaSendFuture<'a> {
    transport: &'a UcxTransport,
    stage_id: StageId,
    partition_id: u32,
    request_id: u64,
    view: Option<GpuView<'a, u8>>,
    init_err: Option<BoltError>,
    completed: bool,
}

impl<'a> RdmaSendFuture<'a> {
    fn new(
        transport: &'a UcxTransport,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'a, u8>,
    ) -> Self {
        let request_id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        match validate_kernel_view_context(view.ctx_id(), transport.ctx.id(), None) {
            Ok(()) => Self {
                transport,
                stage_id,
                partition_id,
                request_id,
                view: Some(view),
                init_err: None,
                completed: false,
            },
            Err(err) => Self {
                transport,
                stage_id,
                partition_id,
                request_id,
                view: None,
                init_err: Some(err),
                completed: true,
            },
        }
    }

    /// Monotonic identifier passed to [`UcxDriverBackend::cancel_request`] on cancellation.
    pub fn request_id(&self) -> u64 {
        self.request_id
    }
}

struct SubmitGuard<'a, 'b> {
    driver: &'a dyn UcxDriverBackend,
    stream: &'a CudaStream,
    request_id: u64,
    pending: Option<PendingRdmaBorrow<'b, u8>>,
    cancel_on_drop: bool,
}

impl<'b> SubmitGuard<'_, 'b> {
    fn finish<T>(mut self, res: BoltResult<T>) -> BoltResult<(T, PendingRdmaBorrow<'b, u8>)> {
        match res {
            Ok(out) => {
                // Record the completion event before disarming drop cancellation.
                let post_event = self.stream.record_event();
                self.cancel_on_drop = false;
                let mut pending = self.pending.take().expect("pending borrow set");
                pending.event = post_event;
                Ok((out, pending))
            }
            Err(err) => {
                // Dropping `self` cancels, records the post-submit event, and syncs/drains.
                Err(err)
            }
        }
    }
}

impl Drop for SubmitGuard<'_, '_> {
    fn drop(&mut self) {
        if self.cancel_on_drop {
            cancel_request_quietly(self.driver, self.request_id);
        }
        if let Some(pending) = &mut self.pending {
            // Update to a post-submit event before `pending` drops and synchronizes.
            pending.event = self.stream.record_event();
        }
    }
}

impl Future for RdmaSendFuture<'_> {
    type Output = BoltResult<GpuBuffer>;

    fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
        if let Some(err) = self.init_err.take() {
            self.completed = true;
            return Poll::Ready(Err(err));
        }
        let Some(view) = self.view.take() else {
            return Poll::Ready(Err(BoltError::Internal(
                "RdmaSendFuture polled after completion".into(),
            )));
        };
        self.completed = true;
        Poll::Ready(self.transport.execute_exchange_sync(
            self.request_id,
            self.stage_id,
            self.partition_id,
            view,
        ))
    }
}

impl Drop for RdmaSendFuture<'_> {
    fn drop(&mut self) {
        if !self.completed {
            cancel_request_quietly(self.transport.driver.as_ref(), self.request_id);
        }
    }
}

/// Default in-process host-stub UCX driver backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct HostStubUcxBackend;

impl UcxDriverBackend for HostStubUcxBackend {
    fn exchange_partition(
        &self,
        ctx: &Arc<DeviceContext>,
        _stream: &CudaStream,
        _request_id: u64,
        _backend: ShuffleBackendKind,
        _stage_id: StageId,
        _partition_id: u32,
        view: GpuView<'_, u8>,
    ) -> BoltResult<GpuBuffer> {
        copy_view_to_buffer(ctx, view)
    }
}

const STREAM_POOL_SIZE: usize = 4;

/// [`ShuffleTransportSpi`] implementation backed by OpenUCX GPUDirect RDMA with
/// optional NCCL collective path and automatic pinned-host TCP fallback.
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{DeviceContext, DeviceId};
/// use bolt_shuffle_ucx::{ShuffleBackendKind, UcxEndpoint, UcxTransport, UcxTransportConfig};
///
/// let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
/// let transport = UcxTransport::new(
///     ctx,
///     UcxEndpoint::new("worker-0", vec![1, 2, 3, 4]),
///     UcxTransportConfig::default(),
/// )
/// .unwrap();
/// assert_eq!(transport.backend(), ShuffleBackendKind::PinnedTcpFallback);
/// transport
///     .try_register_peer(UcxEndpoint::new("worker-1", vec![5, 6, 7, 8]))
///     .unwrap();
/// assert_eq!(transport.peers().len(), 1);
/// ```
#[derive(Debug)]
pub struct UcxTransport {
    ctx: Arc<DeviceContext>,
    stream_pool: Vec<CudaStream>,
    next_stream: AtomicUsize,
    local_endpoint: UcxEndpoint,
    peers: RwLock<BTreeMap<String, UcxEndpoint>>,
    config: UcxTransportConfig,
    backend: ShuffleBackendKind,
    driver: Arc<dyn UcxDriverBackend>,
    mr_cache: Arc<MrRegistrationCache>,
    rdma_bytes: AtomicU64,
    nccl_bytes: AtomicU64,
    tcp_fallback_bytes: AtomicU64,
    exchanges_completed: AtomicU64,
}

impl UcxTransport {
    pub fn new(
        ctx: Arc<DeviceContext>,
        local_endpoint: UcxEndpoint,
        config: UcxTransportConfig,
    ) -> BoltResult<Self> {
        Self::with_driver(ctx, local_endpoint, config, Arc::new(HostStubUcxBackend))
    }

    /// Construct a [`UcxTransport`] with an explicit [`UcxDriverBackend`] implementation
    /// (e.g. a native `libucp`/NCCL driver or test double).
    pub fn with_driver(
        ctx: Arc<DeviceContext>,
        mut local_endpoint: UcxEndpoint,
        config: UcxTransportConfig,
        driver: Arc<dyn UcxDriverBackend>,
    ) -> BoltResult<Self> {
        validate_endpoint("local", &mut local_endpoint)?;
        let backend = select_backend(&local_endpoint.node_id, &config)?;
        let stream_pool: Vec<CudaStream> = (0..STREAM_POOL_SIZE)
            .map(|_| ctx.create_stream(StreamPriority::High))
            .collect();
        Ok(Self {
            ctx,
            stream_pool,
            next_stream: AtomicUsize::new(0),
            local_endpoint,
            peers: RwLock::new(BTreeMap::new()),
            config,
            backend,
            driver,
            mr_cache: Arc::new(MrRegistrationCache::new(DEFAULT_MR_CACHE_CAPACITY)),
            rdma_bytes: AtomicU64::new(0),
            nccl_bytes: AtomicU64::new(0),
            tcp_fallback_bytes: AtomicU64::new(0),
            exchanges_completed: AtomicU64::new(0),
        })
    }

    #[inline]
    fn next_stream(&self) -> &CudaStream {
        let idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % self.stream_pool.len();
        &self.stream_pool[idx]
    }

    pub fn ctx(&self) -> &Arc<DeviceContext> {
        &self.ctx
    }

    pub fn local_endpoint(&self) -> &UcxEndpoint {
        &self.local_endpoint
    }

    pub fn config(&self) -> &UcxTransportConfig {
        &self.config
    }

    pub fn backend(&self) -> ShuffleBackendKind {
        self.backend
    }

    pub fn rdma_bytes(&self) -> u64 {
        self.rdma_bytes.load(Ordering::Relaxed)
    }

    pub fn nccl_bytes(&self) -> u64 {
        self.nccl_bytes.load(Ordering::Relaxed)
    }

    pub fn tcp_fallback_bytes(&self) -> u64 {
        self.tcp_fallback_bytes.load(Ordering::Relaxed)
    }

    pub fn exchanges_completed(&self) -> u64 {
        self.exchanges_completed.load(Ordering::Relaxed)
    }

    /// Look up or lazily register an RDMA memory region handle for `key`.
    pub fn ensure_mr_registered(&self, key: MrKey) -> BoltResult<u64> {
        validate_kernel_view_context(key.ctx_id, self.ctx.id(), None)?;
        if key.byte_len == 0 {
            return Err(BoltError::InvalidArgument(
                "MR registration byte_len must be non-zero".into(),
            ));
        }
        self.mr_cache.get_or_register(key, self.driver.as_ref())
    }

    /// Look up or register an RDMA memory region and return a pinned RAII [`MrLease`].
    ///
    /// While any [`MrLease`] is held for an entry, LRU eviction will not evict it, and
    /// [`Self::invalidate_mr`] / [`Self::clear_mr_cache`] defer `deregister_mr` until
    /// the last lease drops.
    pub fn acquire_mr_lease(&self, key: MrKey) -> BoltResult<MrLease> {
        validate_kernel_view_context(key.ctx_id, self.ctx.id(), None)?;
        if key.byte_len == 0 {
            return Err(BoltError::InvalidArgument(
                "MR registration byte_len must be non-zero".into(),
            ));
        }
        let (handle, entry_id) =
            self.mr_cache
                .get_or_register_inner(key, self.driver.as_ref(), true)?;
        Ok(MrLease {
            cache: Arc::clone(&self.mr_cache),
            driver: Arc::clone(&self.driver),
            key,
            handle,
            entry_id,
        })
    }

    /// Invalidate and deregister a cached RDMA memory region handle.
    pub fn invalidate_mr(&self, key: MrKey) -> bool {
        if key.ctx_id != self.ctx.id() {
            return false;
        }
        self.mr_cache.invalidate(key, self.driver.as_ref())
    }

    /// Clear all cached RDMA memory registrations, deregistering each handle.
    pub fn clear_mr_cache(&self) {
        self.mr_cache.clear(self.driver.as_ref());
    }

    /// Snapshot RDMA memory-registration cache hit/miss/eviction statistics.
    pub fn mr_cache_stats(&self) -> MrCacheStats {
        self.mr_cache.stats()
    }

    /// Validated peer registration rejecting empty `node_id`, empty or oversized `address_bytes`, self, or registry overflow.
    pub fn try_register_peer(&self, mut peer: UcxEndpoint) -> BoltResult<()> {
        validate_endpoint("peer", &mut peer)?;
        if peer.node_id == self.local_endpoint.node_id {
            return Err(BoltError::InvalidArgument(format!(
                "cannot register local node '{}' as remote peer",
                peer.node_id
            )));
        }
        let mut peers = self.peers.write();
        if !peers.contains_key(&peer.node_id) && peers.len() >= MAX_PEERS {
            return Err(BoltError::InvalidArgument(format!(
                "peer registry full: maximum {MAX_PEERS} peers allowed"
            )));
        }
        peers.insert(peer.node_id.clone(), peer);
        Ok(())
    }

    /// Unregister a remote peer by `node_id` (trimming surrounding whitespace).
    /// Returns `true` if the peer was present and removed.
    pub fn unregister_peer(&self, node_id: &str) -> bool {
        if has_disallowed_node_id_control(node_id) {
            return false;
        }
        let trimmed = node_id.trim();
        if trimmed.is_empty() {
            return false;
        }
        self.peers.write().remove(trimmed).is_some()
    }

    pub fn peers(&self) -> Vec<UcxEndpoint> {
        self.peers.read().values().cloned().collect()
    }

    fn record_bytes(&self, bytes: u64) {
        match self.backend {
            ShuffleBackendKind::GpudirectRdma => {
                self.rdma_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            ShuffleBackendKind::NcclCollective => {
                self.nccl_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            ShuffleBackendKind::PinnedTcpFallback => {
                self.tcp_fallback_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    fn complete_pending_exchange<T: Pod>(
        &self,
        request_id: u64,
        pending: PendingRdmaBorrow<'_, T>,
        stage_id: StageId,
        partition_id: u32,
        bytes: u64,
    ) -> BoltResult<()> {
        struct CancelOnDrop<'a> {
            driver: &'a dyn UcxDriverBackend,
            request_id: u64,
            armed: bool,
        }
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if self.armed {
                    cancel_request_quietly(self.driver, self.request_id);
                }
            }
        }
        // Cancel before `pending` (a parameter, dropped after locals) drains on sync error or panic.
        let mut cancel_guard = CancelOnDrop {
            driver: self.driver.as_ref(),
            request_id,
            armed: true,
        };
        // Surface device faults before marking RDMA complete so drop triggers cancel/drain.
        pending.event().synchronize()?;
        pending.mark_rdma_complete();
        if let Err(pending) = pending.try_release() {
            cancel_request_quietly(self.driver.as_ref(), request_id);
            cancel_guard.armed = false;
            drop(pending);
            return Err(BoltError::Internal(
                "PendingRdmaBorrow remained incomplete after transfer".into(),
            ));
        }
        cancel_guard.armed = false;
        self.record_bytes(bytes);
        self.exchanges_completed.fetch_add(1, Ordering::Relaxed);
        tracing::debug!(
            stage = stage_id.0,
            partition = partition_id,
            backend = ?self.backend,
            bytes,
            "shuffle exchange complete"
        );
        Ok(())
    }

    fn execute_exchange_sync(
        &self,
        request_id: u64,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'_, u8>,
    ) -> BoltResult<GpuBuffer> {
        let stream = self.next_stream();
        let event = stream.record_event();
        let guard = SubmitGuard {
            driver: self.driver.as_ref(),
            stream,
            request_id,
            pending: Some(PendingRdmaBorrow::new_unchecked(view, event)),
            cancel_on_drop: true,
        };
        let res = self.driver.exchange_partition(
            &self.ctx,
            stream,
            request_id,
            self.backend,
            stage_id,
            partition_id,
            view,
        );
        let (out, pending) = guard.finish(res)?;
        let bytes = out.len() as u64;
        self.complete_pending_exchange(request_id, pending, stage_id, partition_id, bytes)?;
        Ok(out)
    }

    /// Execute an RDMA partition send inside a lexical scope.
    ///
    /// Because callers cannot move or `std::mem::forget` the internal
    /// [`PendingRdmaBorrow`], any failure or panic cancels via
    /// [`UcxDriverBackend::cancel_request`] and drains/synchronizes the borrow
    /// before this method returns.
    pub fn with_rdma_send<R>(
        &self,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'_, u8>,
        on_complete: impl FnOnce(GpuBuffer) -> R,
    ) -> BoltResult<R> {
        validate_kernel_view_context(view.ctx_id(), self.ctx.id(), None)?;
        let request_id = NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed);
        let out = self.execute_exchange_sync(request_id, stage_id, partition_id, view)?;
        Ok(on_complete(out))
    }

    /// Return a cancel-safe [`RdmaSendFuture`] that cancels and drains the
    /// underlying [`PendingRdmaBorrow`] if dropped before completion.
    pub fn exchange_partitions_cancel_safe<'a>(
        &'a self,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'a, u8>,
    ) -> RdmaSendFuture<'a> {
        RdmaSendFuture::new(self, stage_id, partition_id, view)
    }

    /// Symmetric in-place sum allreduce across simulated worker buffers.
    ///
    /// In stub mode the byte counter records total buffer volume across all ranks
    /// (`ranks * elems * size_of::<f64>()`), not ring-allreduce wire traffic
    /// (`2 * (ranks - 1) * elems * size_of::<f64>()`).
    pub async fn allreduce_sum_f64(&self, worker_buffers: &mut [Vec<f64>]) -> BoltResult<()> {
        #[cfg(not(feature = "cuda-stub"))]
        {
            let _ = worker_buffers;
            Err(BoltError::Unsupported(
                "allreduce_sum_f64 requires cuda-stub; native NCCL/UCX backend not linked".into(),
            ))
        }
        #[cfg(feature = "cuda-stub")]
        {
            if worker_buffers.len() <= 1 {
                return Ok(());
            }
            let elem_count = worker_buffers[0].len();
            for (rank, buf) in worker_buffers.iter().enumerate().skip(1) {
                if buf.len() != elem_count {
                    return Err(BoltError::InvalidArgument(format!(
                        "allreduce_sum_f64 length mismatch at rank {rank}: expected {elem_count}, got {}",
                        buf.len()
                    )));
                }
            }

            if elem_count == 0 {
                return Ok(());
            }

            // Tile reduce+broadcast over 8 KiB chunks so working tiles stay L1/L2-hot.
            const TILE_ELEMS: usize = 1024;
            if let Some((first, rest)) = worker_buffers.split_first_mut() {
                for start in (0..elem_count).step_by(TILE_ELEMS) {
                    let end = (start + TILE_ELEMS).min(elem_count);
                    let dst = &mut first[start..end];
                    for buf in rest.iter() {
                        for (acc, &val) in dst.iter_mut().zip(&buf[start..end]) {
                            *acc += val;
                        }
                    }
                    for buf in rest.iter_mut() {
                        buf[start..end].copy_from_slice(dst);
                    }
                }
            }

            let bytes = allreduce_byte_count(worker_buffers.len(), elem_count);
            self.record_bytes(bytes);
            self.exchanges_completed.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(
                ranks = worker_buffers.len(),
                elems = elem_count,
                backend = ?self.backend,
                bytes,
                "allreduce_sum_f64 complete"
            );
            Ok(())
        }
    }
}

fn select_backend(node_id: &str, config: &UcxTransportConfig) -> BoltResult<ShuffleBackendKind> {
    if config.prefer_rdma && config.peermem_detected {
        Ok(ShuffleBackendKind::GpudirectRdma)
    } else if config.prefer_rdma && !config.peermem_detected {
        if config.prefer_nccl {
            tracing::warn!(
                node_id = %node_id,
                "nvidia-peermem not detected; falling back from GPUDirect RDMA to NCCL collective"
            );
            Ok(ShuffleBackendKind::NcclCollective)
        } else if config.tcp_fallback_enabled {
            tracing::warn!(
                node_id = %node_id,
                "nvidia-peermem not detected; falling back from GPUDirect RDMA to pinned-host TCP"
            );
            Ok(ShuffleBackendKind::PinnedTcpFallback)
        } else {
            Err(BoltError::Unsupported(
                "GPUDirect RDMA requires nvidia-peermem and TCP fallback is disabled".into(),
            ))
        }
    } else if config.prefer_nccl {
        Ok(ShuffleBackendKind::NcclCollective)
    } else if config.tcp_fallback_enabled {
        Ok(ShuffleBackendKind::PinnedTcpFallback)
    } else {
        Err(BoltError::Unsupported(
            "no shuffle transport backend enabled".into(),
        ))
    }
}

fn copy_view_to_buffer(ctx: &Arc<DeviceContext>, view: GpuView<'_, u8>) -> BoltResult<GpuBuffer> {
    #[cfg(feature = "cuda-stub")]
    {
        // shortcut: cuda-stub copies synchronously in-process; replace with ucp_tag_send_nbx / staged TCP sockets under real UCX FFI.
        GpuBuffer::from_bytes(ctx, view.as_slice_stub())
    }
    #[cfg(not(feature = "cuda-stub"))]
    {
        let _ = (ctx, view);
        Err(BoltError::Unsupported(
            "native UCX/CUDA shuffle backend not linked".into(),
        ))
    }
}

#[cfg(any(feature = "cuda-stub", test))]
fn allreduce_byte_count(ranks: usize, elem_count: usize) -> u64 {
    (ranks as u64)
        .saturating_mul(elem_count as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
}

impl ShuffleTransportSpi for UcxTransport {
    fn exchange_partitions<'life0, 'life1, 'async_trait>(
        &'life0 self,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'life1, u8>,
    ) -> Pin<Box<dyn Future<Output = BoltResult<GpuBuffer>> + Send + 'async_trait>>
    where
        'life0: 'async_trait,
        'life1: 'async_trait,
        Self: 'async_trait,
    {
        // Box `RdmaSendFuture` directly without an `async move` wrapper so dropping
        // even an unpolled future invokes `cancel_request` and drains the borrow.
        Box::pin(self.exchange_partitions_cancel_safe(stage_id, partition_id, view))
    }
}

impl Drop for UcxTransport {
    fn drop(&mut self) {
        self.mr_cache.clear(self.driver.as_ref());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn exchange_propagates_stream_sync_fault() {
        use bolt_core_spi::{DeviceBackend, DeviceId, GpuVec};

        #[derive(Debug)]
        struct FaultySync;
        impl DeviceBackend for FaultySync {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Err(BoltError::Internal("stream fault".into()))
            }
        }

        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", Arc::new(FaultySync));
        let transport = UcxTransport::new(
            Arc::clone(&ctx),
            UcxEndpoint::new("w0", vec![1]),
            UcxTransportConfig::default(),
        )
        .unwrap();
        let src = GpuVec::from_slice(&ctx, &[1u8, 2, 3]).unwrap();
        let res = transport.with_rdma_send(StageId(0), 0, src.try_view().unwrap(), |_| ());
        assert!(matches!(res, Err(BoltError::Internal(_))), "got {res:?}");
        assert_eq!(transport.exchanges_completed(), 0);
    }

    #[test]
    fn allreduce_byte_count_widens_to_u64_before_multiplying() {
        assert_eq!(allreduce_byte_count(1 << 20, 1 << 12), 1u64 << 35);
        assert_eq!(allreduce_byte_count(usize::MAX, 4), u64::MAX);
    }

    #[test]
    fn mr_registration_cache_reuses_evicts_invalidates_and_clears() {
        #[derive(Debug, Default)]
        struct TrackingMrDriver {
            next: AtomicU64,
            registers: AtomicU64,
            deregisters: AtomicU64,
            active: Mutex<Vec<u64>>,
        }
        impl UcxDriverBackend for TrackingMrDriver {
            fn exchange_partition(
                &self,
                ctx: &Arc<DeviceContext>,
                _stream: &CudaStream,
                _request_id: u64,
                _backend: ShuffleBackendKind,
                _stage_id: StageId,
                _partition_id: u32,
                view: GpuView<'_, u8>,
            ) -> BoltResult<GpuBuffer> {
                copy_view_to_buffer(ctx, view)
            }
            fn register_mr(&self, _key: MrKey) -> BoltResult<u64> {
                let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;
                self.registers.fetch_add(1, Ordering::Relaxed);
                self.active.lock().push(id);
                Ok(id)
            }
            fn deregister_mr(&self, _key: MrKey, mr_handle: u64) {
                self.deregisters.fetch_add(1, Ordering::Relaxed);
                self.active.lock().retain(|&h| h != mr_handle);
            }
        }

        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let driver = Arc::new(TrackingMrDriver::default());
        let cache = MrRegistrationCache::new(2);
        let mk = |buffer_id: u64| MrKey {
            ctx_id: ctx.id(),
            buffer_id,
            byte_len: 1024,
        };

        let h1 = cache.get_or_register(mk(1), driver.as_ref()).unwrap();
        assert_eq!(cache.get_or_register(mk(1), driver.as_ref()).unwrap(), h1);
        let h2 = cache.get_or_register(mk(2), driver.as_ref()).unwrap();
        // Touch mk(1) so mk(2) becomes LRU.
        assert_eq!(cache.get_or_register(mk(1), driver.as_ref()).unwrap(), h1);
        let _h3 = cache.get_or_register(mk(3), driver.as_ref()).unwrap();
        assert_eq!(cache.stats().hits, 2);
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().entries, 2);
        assert!(!driver.active.lock().contains(&h2));

        assert!(cache.invalidate(mk(1), driver.as_ref()));
        assert!(!cache.invalidate(mk(1), driver.as_ref()));
        assert_eq!(cache.stats().entries, 1);

        // Transport Drop cleans up remaining registered handles.
        {
            let t = UcxTransport::with_driver(
                Arc::clone(&ctx),
                UcxEndpoint::new("w0", vec![1]),
                UcxTransportConfig::default(),
                driver.clone(),
            )
            .unwrap();
            let ht = t.ensure_mr_registered(mk(9)).unwrap();
            assert!(driver.active.lock().contains(&ht));
            assert_eq!(t.mr_cache_stats().entries, 1);
            drop(t);
            assert!(!driver.active.lock().contains(&ht));
        }

        cache.clear(driver.as_ref());
        assert!(driver.active.lock().is_empty());
        assert_eq!(
            driver.registers.load(Ordering::Relaxed),
            driver.deregisters.load(Ordering::Relaxed)
        );
    }

    #[derive(Debug, Default)]
    struct BarrierMrDriver {
        next: AtomicU64,
        registers: AtomicU64,
        deregisters: AtomicU64,
        active: Mutex<Vec<u64>>,
        deregistered_keys: Mutex<Vec<(MrKey, u64)>>,
        pause_barrier: Mutex<Option<Arc<std::sync::Barrier>>>,
    }

    impl UcxDriverBackend for BarrierMrDriver {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            _stream: &CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            copy_view_to_buffer(ctx, view)
        }

        fn register_mr(&self, _key: MrKey) -> BoltResult<u64> {
            let barrier = self.pause_barrier.lock().take();
            if let Some(b) = barrier {
                b.wait();
            }
            let id = self.next.fetch_add(1, Ordering::Relaxed) + 1;
            self.registers.fetch_add(1, Ordering::Relaxed);
            self.active.lock().push(id);
            Ok(id)
        }

        fn deregister_mr(&self, key: MrKey, mr_handle: u64) {
            self.deregisters.fetch_add(1, Ordering::Relaxed);
            self.active.lock().retain(|&h| h != mr_handle);
            self.deregistered_keys.lock().push((key, mr_handle));
        }
    }

    #[test]
    fn mr_cache_replaces_on_resize_and_invalidates_by_buffer_id() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let driver = Arc::new(BarrierMrDriver::default());
        let t = UcxTransport::with_driver(
            Arc::clone(&ctx),
            UcxEndpoint::new("w0", vec![1]),
            UcxTransportConfig::default(),
            driver.clone(),
        )
        .unwrap();

        let k_4096 = MrKey {
            ctx_id: ctx.id(),
            buffer_id: 42,
            byte_len: 4096,
        };
        let k_1024 = MrKey {
            ctx_id: ctx.id(),
            buffer_id: 42,
            byte_len: 1024,
        };

        let h1 = t.ensure_mr_registered(k_4096).unwrap();
        let h2 = t.ensure_mr_registered(k_1024).unwrap();
        assert!(!driver.active.lock().contains(&h1));
        assert!(driver.active.lock().contains(&h2));
        assert_eq!(t.mr_cache_stats().entries, 1);
        assert!(driver.deregistered_keys.lock().contains(&(k_4096, h1)));

        assert!(t.invalidate_mr(k_1024));
        assert!(driver.active.lock().is_empty());

        let h3 = t.ensure_mr_registered(k_4096).unwrap();
        assert_ne!(h3, h1);
        assert!(t.invalidate_mr(k_1024)); // mismatched byte_len still removes stored k_4096
        assert!(driver.active.lock().is_empty());
        assert_eq!(driver.deregistered_keys.lock().last(), Some(&(k_4096, h3)));
    }

    #[test]
    fn mr_cache_serializes_miss_against_invalidate_clear_and_cold_race() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let mk = |buffer_id: u64| MrKey {
            ctx_id: ctx.id(),
            buffer_id,
            byte_len: 1024,
        };

        for use_clear in [false, true] {
            let driver = Arc::new(BarrierMrDriver::default());
            let barrier = Arc::new(std::sync::Barrier::new(2));
            *driver.pause_barrier.lock() = Some(Arc::clone(&barrier));
            let t = Arc::new(
                UcxTransport::with_driver(
                    Arc::clone(&ctx),
                    UcxEndpoint::new("w0", vec![1]),
                    UcxTransportConfig::default(),
                    driver.clone(),
                )
                .unwrap(),
            );

            let ta = Arc::clone(&t);
            let tb = Arc::clone(&t);
            let k1 = mk(1);
            let a = std::thread::spawn(move || ta.ensure_mr_registered(k1).unwrap());
            let b = std::thread::spawn(move || {
                barrier.wait();
                if use_clear {
                    tb.clear_mr_cache();
                } else {
                    assert!(tb.invalidate_mr(k1));
                }
            });
            a.join().unwrap();
            b.join().unwrap();
            assert_eq!(t.mr_cache_stats().entries, 0);
            assert!(driver.active.lock().is_empty());
        }

        // Cold race on mk(7): exactly one register_mr call, 1 miss and 1 hit.
        let driver = Arc::new(BarrierMrDriver::default());
        let t = Arc::new(
            UcxTransport::with_driver(
                Arc::clone(&ctx),
                UcxEndpoint::new("w0", vec![1]),
                UcxTransportConfig::default(),
                driver.clone(),
            )
            .unwrap(),
        );
        let start = Arc::new(std::sync::Barrier::new(2));
        let k7 = mk(7);
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let ts = Arc::clone(&t);
                let sb = Arc::clone(&start);
                std::thread::spawn(move || {
                    sb.wait();
                    ts.ensure_mr_registered(k7).unwrap()
                })
            })
            .collect();
        let h_a = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(h_a[0], h_a[1]);
        assert_eq!(driver.registers.load(Ordering::Relaxed), 1);
        let stats = t.mr_cache_stats();
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.misses, 1);
    }

    #[test]
    fn ensure_mr_registered_rejects_foreign_ctx_and_zero_len() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let foreign = DeviceContext::new(bolt_core_spi::DeviceId(1), 4096, "sm_90");
        let driver = Arc::new(BarrierMrDriver::default());
        let t = UcxTransport::with_driver(
            Arc::clone(&ctx),
            UcxEndpoint::new("w0", vec![1]),
            UcxTransportConfig::default(),
            driver.clone(),
        )
        .unwrap();

        let foreign_key = MrKey {
            ctx_id: foreign.id(),
            buffer_id: 1,
            byte_len: 1024,
        };
        assert!(matches!(
            t.ensure_mr_registered(foreign_key),
            Err(BoltError::ContextMismatch { .. })
        ));
        assert!(!t.invalidate_mr(foreign_key));

        let zero_key = MrKey {
            ctx_id: ctx.id(),
            buffer_id: 2,
            byte_len: 0,
        };
        assert!(matches!(
            t.ensure_mr_registered(zero_key),
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(driver.registers.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn mr_lease_protects_pinned_handle_under_lru_pressure_and_deferred_invalidation() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let driver = Arc::new(BarrierMrDriver::default());
        let cache = Arc::new(MrRegistrationCache::new(2));
        let mk = |buffer_id: u64| MrKey {
            ctx_id: ctx.id(),
            buffer_id,
            byte_len: 1024,
        };
        let pin = |key: MrKey| {
            let (handle, entry_id) = cache
                .get_or_register_inner(key, driver.as_ref(), true)
                .unwrap();
            MrLease {
                cache: Arc::clone(&cache),
                driver: driver.clone(),
                key,
                handle,
                entry_id,
            }
        };

        // Pin mk(1) (LRU), insert unpinned mk(2), then insert mk(3): mk(2) is evicted, not mk(1).
        let lease1 = pin(mk(1));
        let h1 = lease1.handle();
        let h2 = cache.get_or_register(mk(2), driver.as_ref()).unwrap();
        let lease3 = pin(mk(3));
        let h3 = lease3.handle();
        assert!(driver.active.lock().contains(&h1));
        assert!(!driver.active.lock().contains(&h2));
        assert!(driver.active.lock().contains(&h3));

        // All entries pinned: inserting mk(4) overshoots cleanly without deregistering h1 or h3.
        let h4 = cache.get_or_register(mk(4), driver.as_ref()).unwrap();
        assert!(driver.active.lock().contains(&h1));
        assert!(driver.active.lock().contains(&h3));
        assert!(driver.active.lock().contains(&h4));

        // Dropping lease1 makes mk(1) eligible for eviction on the next insert.
        drop(lease1);
        let _h5 = cache.get_or_register(mk(5), driver.as_ref()).unwrap();
        assert!(!driver.active.lock().contains(&h1));
        assert!(driver.active.lock().contains(&h3));
        drop(lease3);
        cache.clear(driver.as_ref());
        assert!(driver.active.lock().is_empty());

        // UcxTransport::acquire_mr_lease defers invalidate_mr and clear_mr_cache until last drop.
        let t = UcxTransport::with_driver(
            Arc::clone(&ctx),
            UcxEndpoint::new("w0", vec![1]),
            UcxTransportConfig::default(),
            driver.clone(),
        )
        .unwrap();
        let l10a = t.acquire_mr_lease(mk(10)).unwrap();
        let l10b = t.acquire_mr_lease(mk(10)).unwrap();
        assert_eq!(l10a.handle(), l10b.handle());
        assert_eq!(l10a.key(), mk(10));
        let h10 = l10a.handle();
        assert!(t.invalidate_mr(mk(10)));
        assert!(driver.active.lock().contains(&h10));
        drop(l10a);
        assert!(driver.active.lock().contains(&h10));
        drop(l10b);
        assert!(!driver.active.lock().contains(&h10));

        // Outliving transport drop also defers deregistration until MrLease drops.
        let l11 = t.acquire_mr_lease(mk(11)).unwrap();
        let h11 = l11.handle();
        drop(t);
        assert!(driver.active.lock().contains(&h11));
        drop(l11);
        assert!(!driver.active.lock().contains(&h11));
        assert_eq!(
            driver.registers.load(Ordering::Relaxed),
            driver.deregisters.load(Ordering::Relaxed)
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn unpolled_rdma_send_future_drop_skips_stream_sync_and_warning() {
        use bolt_core_spi::{DeviceBackend, DeviceId, GpuVec};

        #[derive(Debug, Default)]
        struct CountingSyncBackend {
            syncs: AtomicUsize,
        }
        impl DeviceBackend for CountingSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.syncs.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }

        struct WarnCounter(Arc<AtomicUsize>);
        impl tracing::Subscriber for WarnCounter {
            fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {
            }
            fn event(&self, event: &tracing::Event<'_>) {
                if *event.metadata().level() <= tracing::Level::WARN {
                    self.0.fetch_add(1, Ordering::AcqRel);
                }
            }
            fn enter(&self, _span: &tracing::span::Id) {}
            fn exit(&self, _span: &tracing::span::Id) {}
        }

        let backend = Arc::new(CountingSyncBackend::default());
        let ctx =
            DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", Arc::clone(&backend) as _);
        let transport = UcxTransport::new(
            Arc::clone(&ctx),
            UcxEndpoint::new("w0", vec![1]),
            UcxTransportConfig::default(),
        )
        .unwrap();
        let src = GpuVec::from_slice(&ctx, &[1u8, 2, 3, 4]).unwrap();

        let warn_count = Arc::new(AtomicUsize::new(0));
        let subscriber = WarnCounter(Arc::clone(&warn_count));
        tracing::subscriber::with_default(subscriber, || {
            let fut =
                transport.exchange_partitions_cancel_safe(StageId(1), 0, src.try_view().unwrap());
            drop(fut);
        });
        assert_eq!(backend.syncs.load(Ordering::Acquire), 0);
        assert_eq!(warn_count.load(Ordering::Acquire), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn pending_completion_handle_never_misses_concurrent_mark_complete() {
        use bolt_core_spi::{DeviceId, GpuVec};

        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let stream = ctx.create_stream(StreamPriority::Normal);
        let buf = GpuVec::from_slice(&ctx, &[1u8, 2, 3, 4]).unwrap();

        for _ in 0..1_000 {
            let pending = PendingRdmaBorrow::new(buf.try_view().unwrap(), stream.record_event());
            let barrier = std::sync::Barrier::new(2);
            let h = std::thread::scope(|s| {
                let b = &barrier;
                let p = &pending;
                let t_b = s.spawn(move || {
                    b.wait();
                    p.mark_rdma_complete();
                });
                b.wait();
                let h = p.completion_handle();
                t_b.join().unwrap();
                h
            });
            assert!(
                h.load(Ordering::Acquire),
                "completion_handle missed concurrent mark_rdma_complete"
            );
        }
    }

    #[test]
    fn mr_deregister_guard_cleans_up_new_and_evicted_handles_on_panic() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let driver = Arc::new(BarrierMrDriver::default());
        let mk = |buffer_id: u64| MrKey {
            ctx_id: ctx.id(),
            buffer_id,
            byte_len: 1024,
        };

        let h_new = driver.register_mr(mk(1)).unwrap();
        let h_evict = driver.register_mr(mk(2)).unwrap();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = MrDeregisterGuard {
                driver: driver.as_ref(),
                pending_new: Some((mk(1), h_new)),
                handles: vec![(mk(2), h_evict)],
            };
            panic!("simulated failure before commit");
        }));
        assert!(res.is_err());
        assert!(
            driver.active.lock().is_empty(),
            "both new and evicted handles must be deregistered on unwind"
        );

        let h_commit = driver.register_mr(mk(3)).unwrap();
        let h_evict2 = driver.register_mr(mk(4)).unwrap();
        {
            let mut guard = MrDeregisterGuard {
                driver: driver.as_ref(),
                pending_new: Some((mk(3), h_commit)),
                handles: vec![(mk(4), h_evict2)],
            };
            guard.pending_new = None;
        }
        let active = driver.active.lock().clone();
        assert!(
            active.contains(&h_commit),
            "committed handle must stay live"
        );
        assert!(
            !active.contains(&h_evict2),
            "evicted handle must be deregistered after commit"
        );
    }

    #[test]
    fn mr_cache_unpinned_order_skips_many_pinned_entries_and_evicts_oldest_unpinned() {
        let ctx = DeviceContext::new(bolt_core_spi::DeviceId(0), 4096, "sm_90");
        let driver = Arc::new(BarrierMrDriver::default());
        let cache = MrRegistrationCache::new(260);
        let mk = |buffer_id: u64| MrKey {
            ctx_id: ctx.id(),
            buffer_id,
            byte_len: 1024,
        };

        // Insert 258 pinned MRs; none should appear in unpinned_order.
        let mut pinned_ids = Vec::with_capacity(258);
        for i in 1..=258u64 {
            let (_h, id) = cache
                .get_or_register_inner(mk(i), driver.as_ref(), true)
                .unwrap();
            pinned_ids.push((i, id));
        }
        assert!(cache.state.lock().unpinned_order.is_empty());

        // Insert 2 unpinned MRs filling capacity (260).
        let (h_old_unpinned, _) = cache
            .get_or_register_inner(mk(1000), driver.as_ref(), false)
            .unwrap();
        let (h_new_unpinned, _) = cache
            .get_or_register_inner(mk(1001), driver.as_ref(), false)
            .unwrap();
        assert_eq!(cache.state.lock().unpinned_order.len(), 2);

        // Touch mk(1000) to make mk(1001) the oldest unpinned MR, then pin mk(1001) and unpin it.
        cache.get_or_register(mk(1000), driver.as_ref()).unwrap();
        let (_, id_1001) = cache
            .get_or_register_inner(mk(1001), driver.as_ref(), true)
            .unwrap();
        assert_eq!(cache.state.lock().unpinned_order.len(), 1);
        cache.release_pin(mk(1001), id_1001, driver.as_ref());
        assert_eq!(cache.state.lock().unpinned_order.len(), 2);

        // Inserting one more must evict mk(1000) (older seq than touched+pinned+unpinned mk(1001)).
        let _ = cache
            .get_or_register_inner(mk(1002), driver.as_ref(), false)
            .unwrap();
        let active = driver.active.lock().clone();
        assert!(!active.contains(&h_old_unpinned));
        assert!(active.contains(&h_new_unpinned));
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.state.lock().unpinned_order.len(), 2);

        // Release all pins and clear: unpinned_order must return empty and all handles deregister.
        for (buf_id, entry_id) in pinned_ids {
            cache.release_pin(mk(buf_id), entry_id, driver.as_ref());
        }
        assert_eq!(cache.state.lock().unpinned_order.len(), 260);
        cache.clear(driver.as_ref());
        assert!(cache.state.lock().unpinned_order.is_empty());
        assert!(driver.active.lock().is_empty());
    }
}
