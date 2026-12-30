// SPDX-License-Identifier: Apache-2.0

//! Per-context CUDA device state, streams, events, and memory pools.
//!
//! Eliminates the process-wide single-`Engine` restriction by scoping pools,
//! stream caches, and module caches inside [`Arc<DeviceContext>`] keyed by
//! a non-forgable [`DeviceContextId`].

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(test)]
use std::sync::Weak;
use std::sync::{Arc, OnceLock};

use bytemuck::{Pod, Zeroable};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{BoltError, BoltResult};

/// 64-byte aligned storage block guaranteeing safe `bytemuck::cast_slice` for
/// all scalar, SIMD, and CUDA vector `Pod` types up to 64-byte alignment.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct AlignedBlock(pub [u8; 64]);

/// Maximum number of cached PTX/cubin modules per [`DeviceContext`].
const MAX_CACHED_MODULES: usize = 1024;
/// Maximum total payload bytes (`ptx_source.len() + cubin.len()`) cached per [`DeviceContext`].
/// Metadata overhead (`by_key`, `by_source`, `lru` nodes, and key strings) is bounded by
/// [`MAX_CACHED_MODULES`].
const MAX_CACHED_MODULE_BYTES: usize = 64 * 1024 * 1024;

static NEXT_CONTEXT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EVENT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

/// Pluggable low-level CUDA driver seam behind [`DeviceContext`].
///
/// Defaults to `StubDeviceBackend` under `cuda-stub` and fails closed with
/// [`BoltError::Unsupported`] when `cuda-stub` is disabled; native `cudarc` /
/// Driver API implementations (`cuMemAlloc_v2`, `cuMemFree_v2`,
/// `cuCtxEnablePeerAccess`, `cuStreamSynchronize`) plug in via
/// [`DeviceContext::with_backend`] without changing downstream crates.
pub trait DeviceBackend: std::fmt::Debug + Send + Sync {
    /// Allocate `bytes` of device storage and return an opaque handle (e.g. `CUdeviceptr`).
    fn alloc(&self, device: DeviceId, bytes: usize) -> BoltResult<u64>;

    /// Release a handle previously returned by [`Self::alloc`].
    ///
    /// Implementations must not panic (this may be called from `Drop` or unwind paths).
    fn free(&self, device: DeviceId, handle: u64, bytes: usize);

    /// Release a handle whose async completion events failed to synchronize (`!allow_reuse`).
    ///
    /// Defaults to [`Self::free`]; GPU backends should quarantine the handle until
    /// stream synchronization succeeds rather than returning it to immediate reuse.
    /// Implementations must not panic.
    fn free_unsynchronized(&self, device: DeviceId, handle: u64, bytes: usize) {
        self.free(device, handle, bytes);
    }

    /// Validate or enable P2P access between two distinct physical GPU devices.
    fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()>;

    /// Synchronize a context stream by its opaque stream ID.
    fn synchronize_stream(&self, device: DeviceId, stream_id: u64) -> BoltResult<()>;

    /// Copy `src` from host memory into device storage addressed by `handle` on `device`.
    ///
    /// Defaults to [`BoltError::Unsupported`] so existing backends continue compiling
    /// until native host-to-device transfer support is implemented.
    fn copy_htod(&self, _device: DeviceId, _handle: u64, _src: &[u8]) -> BoltResult<()> {
        Err(BoltError::Unsupported(
            "native DeviceBackend::copy_htod not implemented".into(),
        ))
    }

    /// Copy device storage addressed by `handle` on `device` into host buffer `dst`.
    ///
    /// Defaults to [`BoltError::Unsupported`] so existing backends continue compiling
    /// until native device-to-host transfer support is implemented.
    fn copy_dtoh(&self, _device: DeviceId, _handle: u64, _dst: &mut [u8]) -> BoltResult<()> {
        Err(BoltError::Unsupported(
            "native DeviceBackend::copy_dtoh not implemented".into(),
        ))
    }

    /// Fill `len` bytes of device storage addressed by `handle` on `device` with `value`.
    ///
    /// Defaults to [`BoltError::Unsupported`] so existing backends continue compiling
    /// until native device memset support is implemented.
    fn memset(&self, _device: DeviceId, _handle: u64, _value: u8, _len: usize) -> BoltResult<()> {
        Err(BoltError::Unsupported(
            "native DeviceBackend::memset not implemented".into(),
        ))
    }
}

/// Default host-stub [`DeviceBackend`] used under `cuda-stub`.
#[cfg(feature = "cuda-stub")]
#[derive(Debug, Default, Clone, Copy)]
pub struct StubDeviceBackend;

#[cfg(feature = "cuda-stub")]
impl DeviceBackend for StubDeviceBackend {
    fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
        Ok(0)
    }

    fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

    fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()> {
        if src == dst {
            return Err(BoltError::InvalidArgument(
                "PeerAccessibleToken requires two distinct physical GPU devices".into(),
            ));
        }
        Ok(())
    }

    fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
        Ok(())
    }

    fn copy_htod(&self, _device: DeviceId, _handle: u64, _src: &[u8]) -> BoltResult<()> {
        // Host-stub backend stores payload bytes in `GpuBuffer`'s aligned host blocks.
        Ok(())
    }

    fn copy_dtoh(&self, _device: DeviceId, _handle: u64, _dst: &mut [u8]) -> BoltResult<()> {
        // Host-stub backend stores payload bytes in `GpuBuffer`'s aligned host blocks.
        Ok(())
    }

    fn memset(&self, _device: DeviceId, _handle: u64, _value: u8, _len: usize) -> BoltResult<()> {
        // Host-stub backend stores payload bytes in `GpuBuffer`'s aligned host blocks.
        Ok(())
    }
}

#[cfg(not(feature = "cuda-stub"))]
#[derive(Debug, Default, Clone, Copy)]
struct UnconfiguredDeviceBackend;

#[cfg(not(feature = "cuda-stub"))]
impl DeviceBackend for UnconfiguredDeviceBackend {
    fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
        Err(BoltError::Unsupported(
            "cuda-stub feature is disabled and no DeviceBackend was configured; construct DeviceContext via DeviceContext::with_backend".into(),
        ))
    }

    fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

    fn free_unsynchronized(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

    fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
        Err(BoltError::Unsupported(
            "cuda-stub feature is disabled and no DeviceBackend was configured; construct DeviceContext via DeviceContext::with_backend".into(),
        ))
    }

    fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
        Err(BoltError::Unsupported(
            "cuda-stub feature is disabled and no DeviceBackend was configured; construct DeviceContext via DeviceContext::with_backend".into(),
        ))
    }
}

fn default_device_backend() -> Arc<dyn DeviceBackend> {
    static DEFAULT_BACKEND: OnceLock<Arc<dyn DeviceBackend>> = OnceLock::new();
    #[cfg(feature = "cuda-stub")]
    {
        Arc::clone(DEFAULT_BACKEND.get_or_init(|| Arc::new(StubDeviceBackend)))
    }
    #[cfg(not(feature = "cuda-stub"))]
    {
        Arc::clone(DEFAULT_BACKEND.get_or_init(|| Arc::new(UnconfiguredDeviceBackend)))
    }
}

/// Physical GPU device ordinal (`0..N`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DeviceId(pub u32);

/// Non-forgable identity bound to a single `(DeviceId, CUcontext)` lifetime.
///
/// The inner `u64` is private and only minted by [`DeviceContext::new`], so
/// callers cannot forge a token claiming ownership of another device's context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceContextId {
    device: DeviceId,
    instance: u64,
}

impl DeviceContextId {
    fn mint(device: DeviceId) -> Self {
        Self {
            device,
            instance: NEXT_CONTEXT_ID.fetch_add(1, Ordering::Relaxed),
        }
    }

    pub fn device(&self) -> DeviceId {
        self.device
    }

    pub fn instance_id(&self) -> u64 {
        self.instance
    }
}

/// Verified witness that `src` device memory may be accessed from `dst` device
/// (e.g., after `cuCtxEnablePeerAccess` succeeds in NVLink/PCIe P2P mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerAccessibleToken {
    src: DeviceContextId,
    dst: DeviceContextId,
}

impl PeerAccessibleToken {
    /// Mint a token after verifying P2P access between two distinct physical GPUs
    /// backed by the same [`DeviceBackend`] instance.
    pub fn grant(src: &DeviceContext, dst: &DeviceContext) -> BoltResult<Self> {
        if src.id() == dst.id() || src.device() == dst.device() {
            return Err(BoltError::InvalidArgument(
                "PeerAccessibleToken requires two distinct physical GPU devices".into(),
            ));
        }
        if !Arc::ptr_eq(src.backend(), dst.backend()) {
            return Err(BoltError::InvalidArgument(
                "PeerAccessibleToken requires both contexts to share the same DeviceBackend".into(),
            ));
        }
        src.backend()
            .enable_peer_access(src.device(), dst.device())?;
        Ok(Self {
            src: src.id(),
            dst: dst.id(),
        })
    }

    pub fn src(&self) -> DeviceContextId {
        self.src
    }

    pub fn dst(&self) -> DeviceContextId {
        self.dst
    }

    pub fn authorizes(&self, view_ctx: DeviceContextId, target_ctx: DeviceContextId) -> bool {
        self.src == view_ctx && self.dst == target_ctx
    }
}

/// Hardware stream scheduling priority mapped via `cuCtxGetStreamPriorityRange`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum StreamPriority {
    Low = 0,
    Normal = 1,
    High = 2,
}

#[derive(Debug)]
struct StreamState {
    next_seq: Mutex<u64>,
    completed_seq: AtomicU64,
    has_manual: AtomicBool,
    manual_done: Mutex<HashSet<u64>>,
}

impl StreamState {
    fn new() -> Self {
        Self {
            next_seq: Mutex::new(0),
            completed_seq: AtomicU64::new(0),
            has_manual: AtomicBool::new(false),
            manual_done: Mutex::new(HashSet::new()),
        }
    }

    fn is_complete(&self, seq: u64) -> bool {
        if self.completed_seq.load(Ordering::Acquire) >= seq {
            return true;
        }
        self.has_manual.load(Ordering::Acquire) && self.manual_done.lock().contains(&seq)
    }

    fn mark_manual(&self, seq: u64) {
        if self.completed_seq.load(Ordering::Acquire) >= seq {
            return;
        }
        let mut done = self.manual_done.lock();
        // Publish `has_manual` before re-reading `completed_seq` (SeqCst pairs with `advance_watermark`).
        self.has_manual.store(true, Ordering::SeqCst);
        let watermark = self.completed_seq.load(Ordering::SeqCst);
        done.retain(|&s| s > watermark);
        if watermark >= seq {
            if done.is_empty() {
                self.has_manual.store(false, Ordering::Release);
            }
            return;
        }
        done.insert(seq);
    }

    fn advance_watermark(&self, target_seq: u64) {
        let prev = self.completed_seq.fetch_max(target_seq, Ordering::SeqCst);
        let watermark = prev.max(target_seq);
        if self.has_manual.load(Ordering::SeqCst) {
            let mut done = self.manual_done.lock();
            done.retain(|&s| s > watermark);
            if done.is_empty() {
                self.has_manual.store(false, Ordering::Release);
            }
        }
    }
}

#[derive(Debug, Clone)]
enum EventCompletion {
    Standalone(Arc<AtomicBool>),
    Stream { state: Arc<StreamState>, seq: u64 },
}

/// Lightweight completion event used to tie asynchronous DMA/kernel borrows to
/// hardware completion before VRAM is reused or unborrowed.
#[derive(Debug, Clone)]
pub struct CudaEvent {
    id: u64,
    ctx: DeviceContextId,
    completed: EventCompletion,
    stream_backend: Option<(Arc<dyn DeviceBackend>, u64)>,
}

impl CudaEvent {
    pub fn new(ctx: DeviceContextId) -> Self {
        Self {
            id: NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed),
            ctx,
            completed: EventCompletion::Standalone(Arc::new(AtomicBool::new(false))),
            stream_backend: None,
        }
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn ctx(&self) -> DeviceContextId {
        self.ctx
    }

    /// Record completion (called by stream/driver completion path or stub).
    pub fn mark_complete(&self) {
        match &self.completed {
            EventCompletion::Standalone(flag) => flag.store(true, Ordering::Release),
            EventCompletion::Stream { state, seq } => state.mark_manual(*seq),
        }
    }

    pub fn is_complete(&self) -> bool {
        match &self.completed {
            EventCompletion::Standalone(flag) => flag.load(Ordering::Acquire),
            EventCompletion::Stream { state, seq } => state.is_complete(*seq),
        }
    }

    pub(crate) fn is_watermark_complete(&self) -> bool {
        match &self.completed {
            EventCompletion::Standalone(flag) => flag.load(Ordering::Acquire),
            EventCompletion::Stream { state, seq } => {
                state.completed_seq.load(Ordering::Acquire) >= *seq
            }
        }
    }

    pub(crate) fn has_backend(&self) -> bool {
        self.stream_backend.is_some()
    }

    pub(crate) fn same_stream(&self, other: &Self) -> bool {
        match (&self.stream_backend, &other.stream_backend) {
            (Some((b1, s1)), Some((b2, s2))) => s1 == s2 && Arc::ptr_eq(b1, b2),
            _ => false,
        }
    }

    /// Block until the recorded work completes, propagating backend faults.
    ///
    /// Returns immediately if the event is already complete or covered by its stream's
    /// completion watermark. On backend error the event stays incomplete so callers can
    /// observe or retry the failure. In `cuda-stub` mode with a no-op backend this marks
    /// an incomplete event complete rather than blocking; outside `cuda-stub`, synchronizing
    /// an incomplete backend-less event returns [`BoltError::Unsupported`].
    pub fn synchronize(&self) -> BoltResult<()> {
        self.synchronize_inner(false)
    }

    /// Like [`Self::synchronize`], but ignores per-event `manual_done` on stream events
    /// so earlier evicted events on the same stream remain protected until the watermark advances.
    pub(crate) fn synchronize_watermark(&self) -> BoltResult<()> {
        self.synchronize_inner(true)
    }

    fn synchronize_inner(&self, require_watermark: bool) -> BoltResult<()> {
        let done = if require_watermark {
            self.is_watermark_complete()
        } else {
            self.is_complete()
        };
        if done {
            return Ok(());
        }
        if let Some((backend, stream_id)) = &self.stream_backend {
            backend.synchronize_stream(self.ctx.device(), *stream_id)?;
        } else {
            #[cfg(not(feature = "cuda-stub"))]
            return Err(BoltError::Unsupported(
                "cannot synchronize backend-less CudaEvent outside cuda-stub".into(),
            ));
        }
        match &self.completed {
            EventCompletion::Standalone(flag) => flag.store(true, Ordering::Release),
            EventCompletion::Stream { state, seq } => state.advance_watermark(*seq),
        }
        Ok(())
    }
}

/// Per-context CUDA stream carrying its owning [`DeviceContextId`] and priority.
#[derive(Debug, Clone)]
pub struct CudaStream {
    id: u64,
    ctx: DeviceContextId,
    priority: StreamPriority,
    state: Arc<StreamState>,
    backend: Option<Arc<dyn DeviceBackend>>,
}

impl CudaStream {
    pub(crate) fn new(ctx: DeviceContextId, priority: StreamPriority) -> Self {
        Self {
            id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
            ctx,
            priority,
            state: Arc::new(StreamState::new()),
            backend: None,
        }
    }

    fn with_backend(
        ctx: DeviceContextId,
        priority: StreamPriority,
        backend: Arc<dyn DeviceBackend>,
    ) -> Self {
        let mut s = Self::new(ctx, priority);
        s.backend = Some(backend);
        s
    }

    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn ctx(&self) -> DeviceContextId {
        self.ctx
    }

    pub fn priority(&self) -> StreamPriority {
        self.priority
    }

    /// Record an event on this stream representing all previously enqueued work.
    pub fn record_event(&self) -> CudaEvent {
        // Mint event ID and stream sequence under the same lock so `event.id()` matches
        // stream enqueue order for `push_pending_event`'s same-stream deduplication.
        let (id, seq) = {
            let mut next_seq = self.state.next_seq.lock();
            *next_seq = next_seq.wrapping_add(1);
            let id = NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed);
            (id, *next_seq)
        };
        CudaEvent {
            id,
            ctx: self.ctx,
            completed: EventCompletion::Stream {
                state: Arc::clone(&self.state),
                seq,
            },
            stream_backend: self.backend.clone().map(|b| (b, self.id)),
        }
    }

    /// Synchronize the stream, completing every event recorded prior to this call.
    ///
    /// The sequence watermark is snapshotted before calling
    /// [`DeviceBackend::synchronize_stream`] so events recorded concurrently during
    /// synchronization remain pending. On backend error or panic unwind the watermark
    /// is left unchanged so earlier events remain incomplete for subsequent retries.
    pub fn synchronize(&self) -> BoltResult<()> {
        let target_seq = *self.state.next_seq.lock();
        if let Some(backend) = &self.backend {
            backend.synchronize_stream(self.ctx.device(), self.id)?;
        } else {
            #[cfg(not(feature = "cuda-stub"))]
            return Err(BoltError::Unsupported(
                "cannot synchronize backend-less CudaStream outside cuda-stub".into(),
            ));
        }
        self.state.advance_watermark(target_seq);
        Ok(())
    }
}

/// Deterministic execution tier reported by `QueryHandle::planned_execution_tier()`
/// and `EXPLAIN (GPU_PROFILE)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionTier {
    Gpu,
    GpuDistributed,
    GpuOutOfCore,
    Hybrid,
    Host,
}

#[derive(Debug, Default)]
struct PooledBuckets {
    by_size: HashMap<usize, VecDeque<(Vec<AlignedBlock>, u64)>>,
    gen_by_size: HashMap<usize, u64>,
    /// Deterministic LRU order of non-empty bucket sizes: smallest generation is evicted first.
    lru: BTreeSet<(u64, usize)>,
    next_gen: u64,
    /// Evicted pooled bytes currently inside `backend.free()` outside the `buckets` lock.
    in_flight_free_bytes: usize,
}

impl PooledBuckets {
    fn touch(&mut self, bucket: usize) {
        if let Some(old_gen) = self.gen_by_size.remove(&bucket) {
            self.lru.remove(&(old_gen, bucket));
        }
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.gen_by_size.insert(bucket, generation);
        self.lru.insert((generation, bucket));
    }

    fn remove_from_lru(&mut self, bucket: usize) {
        if let Some(old_gen) = self.gen_by_size.remove(&bucket) {
            self.lru.remove(&(old_gen, bucket));
        }
    }
}

/// Per-context memory pool replacing the old process-wide singleton.
#[derive(Debug)]
pub struct DeviceMemPool {
    ctx_id: DeviceContextId,
    capacity_bytes: usize,
    backend: Arc<dyn DeviceBackend>,
    allocated_bytes: AtomicUsize,
    pooled_bytes: AtomicUsize,
    buckets: Mutex<PooledBuckets>,
    free_cv: Condvar,
    alloc_count: AtomicU64,
    reuse_count: AtomicU64,
}

impl DeviceMemPool {
    pub(crate) fn with_backend(
        ctx_id: DeviceContextId,
        capacity_bytes: usize,
        backend: Arc<dyn DeviceBackend>,
    ) -> Self {
        Self {
            ctx_id,
            capacity_bytes,
            backend,
            allocated_bytes: AtomicUsize::new(0),
            pooled_bytes: AtomicUsize::new(0),
            buckets: Mutex::new(PooledBuckets::default()),
            free_cv: Condvar::new(),
            alloc_count: AtomicU64::new(0),
            reuse_count: AtomicU64::new(0),
        }
    }

    pub fn ctx_id(&self) -> DeviceContextId {
        self.ctx_id
    }

    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Acquire)
    }

    pub fn pooled_bytes(&self) -> usize {
        self.pooled_bytes.load(Ordering::Acquire)
    }

    pub fn alloc_count(&self) -> u64 {
        self.alloc_count.load(Ordering::Relaxed)
    }

    pub fn reuse_count(&self) -> u64 {
        self.reuse_count.load(Ordering::Relaxed)
    }

    /// Allocate a 64-byte-aligned backing buffer (stub for `cuMemAlloc_v2`).
    /// When `zero_init` is `false`, pooled buffers skip redundant zero-filling
    /// because the caller immediately overwrites `[..bytes]` (e.g. `GpuBuffer::from_bytes`).
    /// Returns `(blocks, allocated_bucket, backend_handle, reused)`.
    pub(crate) fn allocate_aligned(
        &self,
        bytes: usize,
        zero_init: bool,
    ) -> BoltResult<(Vec<AlignedBlock>, usize, u64, bool)> {
        let bucket = Self::bucket_size_checked(bytes).ok_or_else(|| BoltError::OutOfMemory {
            device: self.ctx_id.device().0,
            requested: bytes,
            available: self
                .capacity_bytes
                .saturating_sub(self.allocated_bytes.load(Ordering::Acquire)),
        })?;
        if bucket == 0 {
            self.alloc_count.fetch_add(1, Ordering::Relaxed);
            return Ok((Vec::new(), 0, 0, false));
        }
        let mut cur = self.allocated_bytes.load(Ordering::Acquire);
        loop {
            let next = cur
                .checked_add(bucket)
                .filter(|&n| n <= self.capacity_bytes)
                .ok_or(BoltError::OutOfMemory {
                    device: self.ctx_id.device().0,
                    requested: bytes,
                    available: self.capacity_bytes.saturating_sub(cur),
                })?;
            match self.allocated_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let mut rollback = AllocRollbackGuard {
            allocated_bytes: &self.allocated_bytes,
            backend: self.backend.as_ref(),
            device: self.ctx_id.device(),
            bucket,
            handle: None,
            armed: true,
        };

        let block_count = bucket.div_ceil(64);
        // Declared before locking `buckets` so any unwind during eviction drops the lock
        // first and still frees every already-popped handle before `rollback` runs.
        let mut evict_guard = EvictedFreeGuard {
            pool: self,
            evicted: Vec::new(),
            evicted_bytes: 0,
            in_flight_tracked: false,
        };
        let mut guard = self.buckets.lock();
        if let Some(((mut reused, handle), now_empty)) = guard
            .by_size
            .get_mut(&bucket)
            .and_then(|q| q.pop_back().map(|buf| (buf, q.is_empty())))
        {
            rollback.handle = Some(handle);
            if now_empty {
                guard.by_size.remove(&bucket);
                guard.remove_from_lru(bucket);
            } else {
                guard.touch(bucket);
            }
            self.pooled_bytes.fetch_sub(bucket, Ordering::AcqRel);
            drop(guard);
            if zero_init {
                reused.fill(AlignedBlock([0u8; 64]));
            }
            reused.resize(block_count, AlignedBlock([0u8; 64]));
            self.reuse_count.fetch_add(1, Ordering::Relaxed);
            self.alloc_count.fetch_add(1, Ordering::Relaxed);
            rollback.armed = false;
            return Ok((reused, bucket, handle, true));
        }
        // Keep `allocated + pooled + in_flight_free <= capacity_bytes` before calling
        // `backend.alloc`. Re-evict after waking or freeing so concurrent `release_aligned`
        // calls cannot push pooled bytes past the remaining headroom.
        loop {
            let live = self.allocated_bytes.load(Ordering::Acquire);
            let max_pooled = self
                .capacity_bytes
                .saturating_sub(live)
                .saturating_sub(guard.in_flight_free_bytes);
            self.evict_pooled_locked(&mut guard, max_pooled, &mut evict_guard.evicted);
            if !evict_guard.evicted.is_empty() {
                let evicted_bytes = Self::evicted_bytes(&evict_guard.evicted);
                guard.in_flight_free_bytes =
                    guard.in_flight_free_bytes.saturating_add(evicted_bytes);
                drop(guard);
                let evicted = std::mem::take(&mut evict_guard.evicted);
                self.free_evicted_tracked(evicted, evicted_bytes);
                guard = self.buckets.lock();
                continue;
            }
            if live
                .saturating_add(self.pooled_bytes.load(Ordering::Acquire))
                .saturating_add(guard.in_flight_free_bytes)
                <= self.capacity_bytes
            {
                break;
            }
            self.free_cv.wait(&mut guard);
        }
        drop(guard);
        let handle = self.backend.alloc(self.ctx_id.device(), bucket)?;
        rollback.handle = Some(handle);
        let blocks = vec![AlignedBlock([0u8; 64]); block_count];
        self.alloc_count.fetch_add(1, Ordering::Relaxed);
        rollback.armed = false;
        Ok((blocks, bucket, handle, false))
    }

    fn evicted_bytes(evicted: &[(Vec<AlignedBlock>, usize, u64)]) -> usize {
        evicted
            .iter()
            .fold(0usize, |acc, (_, size, _)| acc.saturating_add(*size))
    }

    fn free_evicted_tracked(
        &self,
        evicted: Vec<(Vec<AlignedBlock>, usize, u64)>,
        evicted_bytes: usize,
    ) {
        if evicted_bytes == 0 {
            return;
        }
        struct InFlightFreeGuard<'a> {
            buckets: &'a Mutex<PooledBuckets>,
            free_cv: &'a Condvar,
            bytes: usize,
        }
        impl Drop for InFlightFreeGuard<'_> {
            fn drop(&mut self) {
                let mut guard = self.buckets.lock();
                guard.in_flight_free_bytes = guard.in_flight_free_bytes.saturating_sub(self.bytes);
                self.free_cv.notify_all();
            }
        }
        let _guard = InFlightFreeGuard {
            buckets: &self.buckets,
            free_cv: &self.free_cv,
            bytes: evicted_bytes,
        };
        self.free_evicted_handles(evicted);
    }

    fn free_handle_unwind_safe(&self, handle: u64, bytes: usize, unsynchronized: bool) {
        resume_if_not_panicking(try_free_handle(
            self.backend.as_ref(),
            self.ctx_id.device(),
            handle,
            bytes,
            unsynchronized,
        ));
    }

    fn free_evicted_handles(&self, evicted: Vec<(Vec<AlignedBlock>, usize, u64)>) {
        let dev = self.ctx_id.device();
        let mut first_panic = Ok(());
        for (_buf, size, handle) in evicted {
            let res = try_free_handle(self.backend.as_ref(), dev, handle, size, false);
            if first_panic.is_ok() {
                first_panic = res;
            }
        }
        resume_if_not_panicking(first_panic);
    }

    fn evict_pooled_locked(
        &self,
        guard: &mut PooledBuckets,
        max_pooled: usize,
        evicted: &mut Vec<(Vec<AlignedBlock>, usize, u64)>,
    ) {
        let mut cur_pooled = self.pooled_bytes.load(Ordering::Acquire);
        while cur_pooled > max_pooled {
            let Some(&(oldest_gen, k)) = guard.lru.first() else {
                break;
            };
            let remove_key = if let Some(q) = guard.by_size.get_mut(&k) {
                while cur_pooled > max_pooled {
                    if let Some((buf, handle)) = q.pop_front() {
                        cur_pooled = cur_pooled.saturating_sub(k);
                        self.pooled_bytes.fetch_sub(k, Ordering::AcqRel);
                        evicted.push((buf, k, handle));
                    } else {
                        break;
                    }
                }
                q.is_empty()
            } else {
                true
            };
            if remove_key {
                guard.by_size.remove(&k);
                guard.gen_by_size.remove(&k);
                guard.lru.remove(&(oldest_gen, k));
            }
        }
    }

    fn sub_allocated(&self, bucket: usize) {
        sub_atomic_saturating(&self.allocated_bytes, bucket);
    }
}

fn try_free_handle(
    backend: &dyn DeviceBackend,
    device: DeviceId,
    handle: u64,
    bytes: usize,
    unsynchronized: bool,
) -> std::thread::Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if unsynchronized {
            backend.free_unsynchronized(device, handle, bytes);
        } else {
            backend.free(device, handle, bytes);
        }
    }))
}

pub(crate) fn resume_if_not_panicking(res: std::thread::Result<()>) {
    if let Err(payload) = res {
        if !std::thread::panicking() {
            std::panic::resume_unwind(payload);
        }
    }
}

fn sub_atomic_saturating(atom: &AtomicUsize, delta: usize) {
    let mut cur = atom.load(Ordering::Acquire);
    while let Err(actual) = atom.compare_exchange_weak(
        cur,
        cur.saturating_sub(delta),
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        cur = actual;
    }
}

struct AllocRollbackGuard<'a> {
    allocated_bytes: &'a AtomicUsize,
    backend: &'a dyn DeviceBackend,
    device: DeviceId,
    bucket: usize,
    handle: Option<u64>,
    armed: bool,
}

impl Drop for AllocRollbackGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let result = match self.handle.take() {
                Some(handle) => {
                    try_free_handle(self.backend, self.device, handle, self.bucket, false)
                }
                None => Ok(()),
            };
            sub_atomic_saturating(self.allocated_bytes, self.bucket);
            resume_if_not_panicking(result);
        }
    }
}

struct EvictedFreeGuard<'a> {
    pool: &'a DeviceMemPool,
    evicted: Vec<(Vec<AlignedBlock>, usize, u64)>,
    evicted_bytes: usize,
    in_flight_tracked: bool,
}

impl Drop for EvictedFreeGuard<'_> {
    fn drop(&mut self) {
        if self.evicted.is_empty() {
            return;
        }
        let evicted = std::mem::take(&mut self.evicted);
        if self.in_flight_tracked {
            self.pool.free_evicted_tracked(evicted, self.evicted_bytes);
        } else {
            self.pool.free_evicted_handles(evicted);
        }
    }
}

struct PooledInsertGuard<'a, 'b, 'c> {
    pool: &'a DeviceMemPool,
    guard: &'b mut PooledBuckets,
    bucket: usize,
    handle: Option<u64>,
    blocks: Option<Vec<AlignedBlock>>,
    rollback_out: &'c mut Vec<(Vec<AlignedBlock>, usize, u64)>,
    pushed: bool,
    committed: bool,
}

impl PooledInsertGuard<'_, '_, '_> {
    fn commit(&mut self, touch: impl FnOnce(&mut PooledBuckets, usize)) {
        // Reserve rollback slot up front so unwind never allocates or drops `handle`.
        self.rollback_out.reserve(1);
        let blocks = self.blocks.take().expect("blocks present before commit");
        let handle = self.handle.expect("handle present before commit");
        let q = self.guard.by_size.entry(self.bucket).or_default();
        q.reserve(1);
        q.push_back((blocks, handle));
        self.pushed = true;
        self.pool
            .pooled_bytes
            .fetch_add(self.bucket, Ordering::AcqRel);
        touch(self.guard, self.bucket);
        self.committed = true;
        self.handle = None;
    }
}

impl Drop for PooledInsertGuard<'_, '_, '_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        if self.pushed {
            if let Some(q) = self.guard.by_size.get_mut(&self.bucket) {
                if let Some((blocks, handle)) = q.pop_back() {
                    self.rollback_out.push((blocks, self.bucket, handle));
                }
                if q.is_empty() {
                    self.guard.by_size.remove(&self.bucket);
                }
            }
            self.pool
                .pooled_bytes
                .fetch_sub(self.bucket, Ordering::AcqRel);
            self.handle = None;
        } else if let Some(handle) = self.handle.take() {
            let blocks = self.blocks.take().unwrap_or_default();
            self.rollback_out.push((blocks, self.bucket, handle));
        }
    }
}

impl DeviceMemPool {
    /// Return a buffer to this context's pool (never crosses contexts).
    ///
    /// When `allow_reuse` is `false` (for example, after an async completion event
    /// failed to synchronize on drop), the handle is freed directly and never placed
    /// back into the free buckets for reuse by another allocation or tenant.
    pub(crate) fn release_aligned(
        &self,
        blocks: Vec<AlignedBlock>,
        bucket: usize,
        handle: u64,
        allow_reuse: bool,
    ) {
        if bucket == 0 {
            return;
        }
        struct SubAllocGuard<'a> {
            pool: &'a DeviceMemPool,
            bucket: usize,
        }
        impl Drop for SubAllocGuard<'_> {
            fn drop(&mut self) {
                self.pool.sub_allocated(self.bucket);
            }
        }
        let _sub_guard = SubAllocGuard { pool: self, bucket };
        if !allow_reuse || blocks.capacity() == 0 || bucket > self.capacity_bytes {
            // Free backend storage before releasing the pool reservation so concurrent
            // allocators cannot observe free capacity ahead of the driver.
            self.free_handle_unwind_safe(handle, bucket, !allow_reuse);
            return;
        }
        // Declared before locking `buckets` so any unwind inside the critical section
        // drops the lock first and still frees every evicted handle before `_sub_guard`
        // releases `bucket`'s reservation.
        let mut evict_guard = EvictedFreeGuard {
            pool: self,
            evicted: Vec::new(),
            evicted_bytes: 0,
            in_flight_tracked: false,
        };
        let mut rejected_guard = EvictedFreeGuard {
            pool: self,
            evicted: Vec::new(),
            evicted_bytes: 0,
            in_flight_tracked: false,
        };
        {
            let mut guard = self.buckets.lock();
            let live = self.allocated_bytes.load(Ordering::Acquire);
            let max_pooled = self
                .capacity_bytes
                .saturating_sub(live)
                .saturating_sub(guard.in_flight_free_bytes);
            if guard.by_size.get(&bucket).is_some_and(|q| q.len() >= 16) {
                rejected_guard.evicted.push((blocks, bucket, handle));
            } else {
                // `live` still includes this buffer's reservation, so evicting to
                // `capacity - live - in_flight` keeps
                // `(live - bucket) + (pooled + bucket) + in_flight <= capacity`.
                self.evict_pooled_locked(&mut guard, max_pooled, &mut evict_guard.evicted);
                // Guard against host OOM unwind while inserting into `by_size` / `lru` so
                // `handle` is freed after unlocking `buckets` and `pooled_bytes` stays exact.
                let mut insert_guard = PooledInsertGuard {
                    pool: self,
                    guard: &mut guard,
                    bucket,
                    handle: Some(handle),
                    blocks: Some(blocks),
                    rollback_out: &mut rejected_guard.evicted,
                    pushed: false,
                    committed: false,
                };
                insert_guard.commit(|g, b| g.touch(b));
                drop(insert_guard);
                let evicted_bytes = Self::evicted_bytes(&evict_guard.evicted);
                evict_guard.evicted_bytes = evicted_bytes;
                if evicted_bytes > 0 {
                    guard.in_flight_free_bytes =
                        guard.in_flight_free_bytes.saturating_add(evicted_bytes);
                    evict_guard.in_flight_tracked = true;
                }
            }
        }
        // `rejected_guard` and `evict_guard` drop here (after `buckets` unlocks, before `_sub_guard`).
    }

    /// Checked 4-subclasses-per-octave geometric bucketing (<=25% overhead for `n >= 256`;
    /// rounded up to 64-byte `AlignedBlock` granularity for `1..=255`, and `0` for `n == 0`).
    /// Returns `None` if rounding up would overflow `usize`.
    pub fn bucket_size_checked(n: usize) -> Option<usize> {
        if n == 0 {
            return Some(0);
        }
        if n <= 64 {
            return Some(64);
        }
        let pow2 = 1usize << (usize::BITS - 1 - n.leading_zeros());
        let step = (pow2 / 4).max(64);
        n.div_ceil(step).checked_mul(step)
    }

    /// 4-subclasses-per-octave geometric bucketing, saturating to `usize::MAX & !63`
    /// on overflow.
    ///
    /// **Warning:** For inputs `> usize::MAX & !63`, the returned value is smaller than `n`
    /// (it saturates downward to the largest 64-byte-aligned `usize`). Prefer
    /// [`Self::bucket_size_checked`] to handle overflow explicitly.
    // shortcut: retain deprecated pub fn until 0.2/1.0 semver break
    #[deprecated(
        since = "0.1.0",
        note = "use bucket_size_checked; inputs > usize::MAX & !63 return a value smaller than n"
    )]
    pub fn bucket_size(n: usize) -> usize {
        Self::bucket_size_checked(n).unwrap_or(usize::MAX & !63)
    }
}

impl Drop for DeviceMemPool {
    fn drop(&mut self) {
        let drained = std::mem::take(&mut self.buckets.get_mut().by_size);
        let evicted: Vec<_> = drained
            .into_iter()
            .flat_map(|(size, q)| q.into_iter().map(move |(buf, handle)| (buf, size, handle)))
            .collect();
        self.free_evicted_handles(evicted);
    }
}

/// Content-addressed PTX cache key scoped by architecture (`sm_XX`).
///
/// `arch` is **not** path-sanitized (this function does not strip path separators or
/// traversal sequences). Callers using the returned key as a filename or filesystem
/// path segment must validate `arch` against `[A-Za-z0-9_-]+`.
pub fn ptx_cache_key(ptx_source: &str, arch: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(arch.as_bytes());
    hasher.update([0u8]);
    hasher.update(ptx_source.as_bytes());
    format!("{}_{}", arch, hex::encode(hasher.finalize()))
}

const MAX_RECENT_OVERSIZED: usize = 32;

#[inline]
fn gen_is_newer(lhs: u64, rhs: u64) -> bool {
    (lhs.wrapping_sub(rhs) as i64) > 0
}

#[derive(Debug)]
struct CachedModuleEntry {
    cubin: Arc<[u8]>,
    ptx_source: Arc<str>,
    bytes: usize,
    generation: u64,
    write_gen: u64,
}

/// Bounded per-context PTX/cubin cache.
///
/// `total_bytes` enforces the 64 MiB payload cap (`ptx_source.len() + cubin.len()`,
/// see [`MAX_CACHED_MODULE_BYTES`]); per-entry metadata overhead (`by_key`, `by_source`,
/// `lru` nodes, and key strings) is bounded by [`MAX_CACHED_MODULES`] (1024 entries).
#[derive(Debug, Default)]
struct ModuleCache {
    by_key: HashMap<Arc<str>, CachedModuleEntry>,
    /// Exact PTX source -> content-addressed key index using stdlib SipHash `RandomState`
    /// and zero-allocation `Borrow<str>` lookups.
    by_source: HashMap<Arc<str>, Arc<str>>,
    /// O(log N) LRU index: smallest generation is least-recently-used.
    lru: BTreeSet<(u64, Arc<str>)>,
    /// Bounded recent oversized evictions `(key, op_gen)` preventing stale in-flight puts from resurrecting entries.
    recent_oversized: VecDeque<(Arc<str>, u64)>,
    /// Active in-flight puts `(slot_id, key, op_gen, superseded)` so oversized evictions always
    /// supersede concurrent older puts even if > `MAX_RECENT_OVERSIZED` other oversized puts intervene.
    in_flight_puts: Vec<(u64, Arc<str>, u64, bool)>,
    next_in_flight_id: u64,
    next_gen: u64,
    total_bytes: usize,
}

impl ModuleCache {
    fn next_generation(&mut self) -> u64 {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        generation
    }

    fn begin_in_flight(&mut self, key_arc: Arc<str>, op_gen: u64) -> u64 {
        let slot_id = self.next_in_flight_id;
        self.next_in_flight_id = self.next_in_flight_id.wrapping_add(1);
        self.in_flight_puts.push((slot_id, key_arc, op_gen, false));
        slot_id
    }

    fn take_in_flight(&mut self, slot_id: u64) -> bool {
        if let Some(pos) = self
            .in_flight_puts
            .iter()
            .position(|(id, ..)| *id == slot_id)
        {
            self.in_flight_puts.swap_remove(pos).3
        } else {
            false
        }
    }

    fn touch(&mut self, key: &Arc<str>) {
        if let Some(entry) = self.by_key.get_mut(key.as_ref()) {
            self.lru.remove(&(entry.generation, Arc::clone(key)));
            let generation = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1);
            entry.generation = generation;
            self.lru.insert((generation, Arc::clone(key)));
        }
    }

    fn remove_entry(&mut self, key: &str) {
        if let Some((key_arc, entry)) = self.by_key.remove_entry(key) {
            self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
            self.lru.remove(&(entry.generation, Arc::clone(&key_arc)));
            self.by_source.remove(entry.ptx_source.as_ref());
        }
    }

    fn evict_lru_one(&mut self) -> bool {
        let Some((_old_gen, evicted_key)) = self.lru.pop_first() else {
            return false;
        };
        self.remove_entry(evicted_key.as_ref());
        true
    }

    fn apply_oversized(&mut self, key_arc: Arc<str>, op_gen: u64) {
        if self
            .by_key
            .get(key_arc.as_ref())
            .is_some_and(|e| gen_is_newer(op_gen, e.write_gen))
        {
            self.remove_entry(key_arc.as_ref());
        }
        // Mark any older in-flight put for this key so it stays superseded even if
        // `recent_oversized` rotates past MAX_RECENT_OVERSIZED entries.
        for (_, k, g, superseded) in &mut self.in_flight_puts {
            if k.as_ref() == key_arc.as_ref() && gen_is_newer(op_gen, *g) {
                *superseded = true;
            }
        }
        if let Some((_, existing_gen)) = self
            .recent_oversized
            .iter_mut()
            .find(|(k, _)| *k == key_arc)
        {
            if gen_is_newer(op_gen, *existing_gen) {
                *existing_gen = op_gen;
            }
            return;
        }
        if self.recent_oversized.len() >= MAX_RECENT_OVERSIZED {
            self.recent_oversized.pop_front();
        }
        self.recent_oversized.push_back((key_arc, op_gen));
    }

    fn has_newer_write(&self, key: &str, op_gen: u64) -> bool {
        self.by_key
            .get(key)
            .is_some_and(|e| gen_is_newer(e.write_gen, op_gen))
            || self
                .recent_oversized
                .iter()
                .any(|(k, g)| k.as_ref() == key && gen_is_newer(*g, op_gen))
    }

    fn commit_put(
        &mut self,
        key_arc: Arc<str>,
        src_arc: Arc<str>,
        cubin_arc: Arc<[u8]>,
        entry_bytes: usize,
        op_gen: u64,
    ) {
        if self.has_newer_write(key_arc.as_ref(), op_gen) {
            return;
        }
        self.remove_entry(key_arc.as_ref());
        while self.by_key.len() >= MAX_CACHED_MODULES
            || (self.total_bytes.saturating_add(entry_bytes) > MAX_CACHED_MODULE_BYTES
                && !self.by_key.is_empty())
        {
            if !self.evict_lru_one() {
                break;
            }
        }
        let lru_gen = self.next_generation();
        self.lru.insert((lru_gen, Arc::clone(&key_arc)));
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.by_source
            .insert(Arc::clone(&src_arc), Arc::clone(&key_arc));
        self.by_key.insert(
            key_arc,
            CachedModuleEntry {
                cubin: cubin_arc,
                ptx_source: src_arc,
                bytes: entry_bytes,
                generation: lru_gen,
                write_gen: op_gen,
            },
        );
    }
}

/// Owns a single device's memory pool and bounded module cache.
/// Multiple `DeviceContext` instances coexist freely in the same OS process.
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{DeviceContext, DeviceId, GpuVec};
///
/// let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
/// # #[cfg(feature = "cuda-stub")]
/// # {
/// let vec = GpuVec::from_slice(&ctx, &[10i64, 20, 30]).unwrap();
/// assert_eq!(vec.copy_to_vec(), vec![10, 20, 30]);
/// # }
/// # #[cfg(not(feature = "cuda-stub"))]
/// # assert!(matches!(
/// #     GpuVec::from_slice(&ctx, &[10i64, 20, 30]),
/// #     Err(bolt_core_spi::BoltError::Unsupported(_))
/// # ));
/// ```
#[derive(Debug)]
pub struct DeviceContext {
    id: DeviceContextId,
    arch: String,
    backend: Arc<dyn DeviceBackend>,
    pool: Arc<DeviceMemPool>,
    modules: Mutex<ModuleCache>,
    zero_pool_tail: AtomicBool,
}

impl DeviceContext {
    pub fn new(device: DeviceId, capacity_bytes: usize, arch: impl Into<String>) -> Arc<Self> {
        Self::with_backend(device, capacity_bytes, arch, default_device_backend())
    }

    /// Construct a [`DeviceContext`] backed by an explicit [`DeviceBackend`]
    /// implementation (e.g. a future `cudarc`/Driver API backend or test double).
    pub fn with_backend(
        device: DeviceId,
        capacity_bytes: usize,
        arch: impl Into<String>,
        backend: Arc<dyn DeviceBackend>,
    ) -> Arc<Self> {
        let id = DeviceContextId::mint(device);
        let pool = Arc::new(DeviceMemPool::with_backend(
            id,
            capacity_bytes,
            Arc::clone(&backend),
        ));
        Arc::new(Self {
            id,
            arch: arch.into(),
            backend,
            pool,
            modules: Mutex::new(ModuleCache::default()),
            zero_pool_tail: AtomicBool::new(true),
        })
    }

    pub fn backend(&self) -> &Arc<dyn DeviceBackend> {
        &self.backend
    }

    pub fn id(&self) -> DeviceContextId {
        self.id
    }

    pub fn device(&self) -> DeviceId {
        self.id.device()
    }

    pub fn arch(&self) -> &str {
        &self.arch
    }

    pub fn pool(&self) -> &Arc<DeviceMemPool> {
        &self.pool
    }

    /// Do not disable on multi-tenant contexts where untrusted kernels may read past logical length.
    pub fn set_zero_pool_tail(&self, enabled: bool) {
        self.zero_pool_tail.store(enabled, Ordering::Release);
    }

    pub fn zero_pool_tail(&self) -> bool {
        self.zero_pool_tail.load(Ordering::Acquire)
    }

    pub fn create_stream(&self, priority: StreamPriority) -> CudaStream {
        CudaStream::with_backend(self.id, priority, Arc::clone(&self.backend))
    }

    /// Cache a compiled cubin under `ptx_source` for this context's architecture.
    ///
    /// Returns the content-addressed [`ptx_cache_key`]. When `ptx_source.len()` alone
    /// exceeds the per-context cache byte cap (`64 MiB`), hashing is skipped entirely
    /// (no cached entry can match) and an empty `String` is returned. If only
    /// `ptx_source.len() + cubin.len()` exceeds the cap, the oversized payload is not
    /// inserted and unrelated healthy modules are preserved, while any stale prior entry
    /// for the same key is removed so subsequent lookups cannot observe outdated bytes.
    pub fn cache_module(&self, ptx_source: &str, cubin: Vec<u8>) -> String {
        if ptx_source.len() > MAX_CACHED_MODULE_BYTES {
            // No cached entry can have `stored_ptx.len() > MAX_CACHED_MODULE_BYTES`.
            return String::new();
        }
        let entry_bytes = ptx_source.len().saturating_add(cubin.len());
        let (op_gen, cached_src, cached_key) = {
            let mut guard = self.modules.lock();
            let op_gen = guard.next_generation();
            // Never evict healthy cached modules for a single oversized payload that exceeds the
            // cap, but remove any stale prior entry for this exact source and record the eviction.
            if entry_bytes > MAX_CACHED_MODULE_BYTES {
                if let Some(key_arc) = guard.by_source.get(ptx_source).cloned() {
                    let key = key_arc.to_string();
                    guard.apply_oversized(key_arc, op_gen);
                    return key;
                }
                drop(guard);
                let key = ptx_cache_key(ptx_source, &self.arch);
                self.modules
                    .lock()
                    .apply_oversized(Arc::from(key.as_str()), op_gen);
                return key;
            }
            match guard.by_source.get_key_value(ptx_source) {
                Some((s, k)) => (op_gen, Some(Arc::clone(s)), Some(Arc::clone(k))),
                None => (op_gen, None, None),
            }
        };
        let key_arc =
            cached_key.unwrap_or_else(|| Arc::from(ptx_cache_key(ptx_source, &self.arch)));
        let key = key_arc.to_string();
        struct InFlightPutGuard<'a> {
            modules: &'a Mutex<ModuleCache>,
            slot_id: Option<u64>,
        }
        impl Drop for InFlightPutGuard<'_> {
            fn drop(&mut self) {
                if let Some(slot_id) = self.slot_id.take() {
                    let _ = self.modules.lock().take_in_flight(slot_id);
                }
            }
        }
        let slot_id = self
            .modules
            .lock()
            .begin_in_flight(Arc::clone(&key_arc), op_gen);
        let mut in_flight_guard = InFlightPutGuard {
            modules: &self.modules,
            slot_id: Some(slot_id),
        };
        // Copy payload bytes outside `self.modules` so large cubins do not stall readers.
        let src_arc: Arc<str> = cached_src.unwrap_or_else(|| Arc::from(ptx_source));
        let cubin_arc: Arc<[u8]> = Arc::from(cubin);
        let mut guard = self.modules.lock();
        let superseded = in_flight_guard
            .slot_id
            .take()
            .is_some_and(|id| guard.take_in_flight(id));
        if !superseded {
            guard.commit_put(key_arc, src_arc, cubin_arc, entry_bytes, op_gen);
        }
        drop(guard);
        key
    }

    /// Look up a cached cubin directly by its precomputed [`ptx_cache_key`] (zero hashing/alloc).
    pub fn get_module_by_key(&self, key: &str) -> Option<Arc<[u8]>> {
        let mut guard = self.modules.lock();
        let (key_arc, cubin) = guard
            .by_key
            .get_key_value(key)
            .map(|(k, e)| (Arc::clone(k), Arc::clone(&e.cubin)))?;
        guard.touch(&key_arc);
        Some(cubin)
    }

    pub fn get_module(&self, ptx_source: &str) -> Option<Arc<[u8]>> {
        let mut guard = self.modules.lock();
        let cache = &mut *guard;
        let key = cache.by_source.get(ptx_source)?;
        let (key_arc, cubin) = cache
            .by_key
            .get(key.as_ref())
            .map(|e| (Arc::clone(key), Arc::clone(&e.cubin)))?;
        cache.touch(&key_arc);
        Some(cubin)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Default)]
    struct CheckOrderBackend {
        next_handle: AtomicU64,
        pool: Mutex<Option<Weak<DeviceMemPool>>>,
        observed_allocated_on_free: Mutex<Vec<usize>>,
        unsync_free_calls: AtomicUsize,
    }

    impl DeviceBackend for CheckOrderBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
            if let Some(pool) = self.pool.lock().as_ref().and_then(Weak::upgrade) {
                self.observed_allocated_on_free
                    .lock()
                    .push(pool.allocated_bytes());
            }
        }

        fn free_unsynchronized(&self, device: DeviceId, handle: u64, bytes: usize) {
            self.unsync_free_calls.fetch_add(1, Ordering::Relaxed);
            self.free(device, handle, bytes);
        }

        fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()> {
            if src == dst {
                return Err(BoltError::InvalidArgument("same device".into()));
            }
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            Ok(())
        }
    }

    #[test]
    fn module_cache_by_source_handles_replace_miss_and_clear() {
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let key_a = ctx.cache_module("kernel_a", vec![1, 2, 3]);
        let (orig_src, orig_key) = {
            let guard = ctx.modules.lock();
            let (s, k) = guard.by_source.get_key_value("kernel_a").unwrap();
            (Arc::clone(s), Arc::clone(k))
        };
        assert_eq!(ctx.cache_module("kernel_a", vec![1, 2, 4]), key_a);
        {
            let guard = ctx.modules.lock();
            let (s, k) = guard.by_source.get_key_value("kernel_a").unwrap();
            assert!(Arc::ptr_eq(&orig_src, s));
            assert!(Arc::ptr_eq(&orig_key, k));
        }
        assert_eq!(ctx.get_module("kernel_a").as_deref(), Some(&[1, 2, 4][..]));
        assert!(ctx.get_module("never_cached").is_none());

        let key_b = ctx.cache_module("kernel_b", vec![9, 8]);
        assert_ne!(key_a, key_b);
        assert_eq!(ctx.get_module("kernel_b").as_deref(), Some(&[9, 8][..]));
        assert_eq!(ctx.get_module("kernel_a").as_deref(), Some(&[1, 2, 4][..]));
        assert_eq!(ctx.get_module_by_key(&key_b).as_deref(), Some(&[9, 8][..]));
        assert!(ctx.get_module("still_missing").is_none());

        // Clearing all entries removes both primary and source-indexed maps.
        {
            let mut guard = ctx.modules.lock();
            let keys: Vec<_> = guard.by_key.keys().map(|k| k.to_string()).collect();
            for k in keys {
                guard.remove_entry(&k);
            }
            assert!(guard.by_key.is_empty());
            assert!(guard.by_source.is_empty());
            assert_eq!(guard.total_bytes, 0);
        }
    }

    #[test]
    fn release_aligned_frees_before_decrementing_allocated_bytes() {
        let backend = Arc::new(CheckOrderBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 17 * 128, "sm_90", backend.clone());
        *backend.pool.lock() = Some(Arc::downgrade(ctx.pool()));

        // Direct free (`!allow_reuse`) must keep reservation until after `backend.free_unsynchronized`.
        let (blocks, bucket, handle, reused) = ctx.pool().allocate_aligned(128, true).unwrap();
        assert!(!reused);
        ctx.pool().release_aligned(blocks, bucket, handle, false);
        assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(*backend.observed_allocated_on_free.lock(), vec![128]);
        assert_eq!(ctx.pool().allocated_bytes(), 0);

        // Bucket-cap rejection (`q.len() >= 16`) must keep reservation until after `free` (synchronized).
        let allocs: Vec<_> = (0..17)
            .map(|_| ctx.pool().allocate_aligned(128, true).unwrap())
            .collect();
        for (b, sz, h, _) in allocs {
            ctx.pool().release_aligned(b, sz, h, true);
        }
        assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(*backend.observed_allocated_on_free.lock(), vec![128, 128]);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
        assert_eq!(ctx.pool().pooled_bytes(), 16 * 128);
    }

    #[test]
    fn release_aligned_pooled_eviction_keeps_reservation_until_freed() {
        let backend = Arc::new(CheckOrderBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 256, "sm_90", backend.clone());
        *backend.pool.lock() = Some(Arc::downgrade(ctx.pool()));

        let (b1, sz1, h1, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let (b2, sz2, h2, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        ctx.pool().release_aligned(b1, sz1, h1, true);
        assert_eq!(ctx.pool().pooled_bytes(), 128);
        assert_eq!(ctx.pool().allocated_bytes(), 128);

        // Simulate a concurrent allocator that reserved 128 bytes before acquiring `buckets`,
        // forcing `release_aligned(b2)` to evict `b1` while `b2`'s reservation must remain held.
        ctx.pool().allocated_bytes.fetch_add(128, Ordering::AcqRel);
        ctx.pool().release_aligned(b2, sz2, h2, true);
        assert_eq!(*backend.observed_allocated_on_free.lock(), vec![256]);
        assert_eq!(ctx.pool().allocated_bytes(), 128);
        assert_eq!(ctx.pool().pooled_bytes(), 128);
        ctx.pool().sub_allocated(128);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn synchronize_stream_restores_pending_events_on_panic() {
        #[derive(Debug)]
        struct PanicOnceBackend {
            should_panic: AtomicBool,
        }

        impl DeviceBackend for PanicOnceBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()> {
                if src == dst {
                    return Err(BoltError::InvalidArgument("same device".into()));
                }
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.should_panic.swap(false, Ordering::AcqRel) {
                    panic!("injected synchronize_stream panic");
                }
                Ok(())
            }
        }

        let backend = Arc::new(PanicOnceBackend {
            should_panic: AtomicBool::new(true),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend);
        let stream = ctx.create_stream(StreamPriority::Normal);
        let ev1 = stream.record_event();
        let ev2 = stream.record_event();

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = stream.synchronize();
        }));
        assert!(res.is_err(), "expected synchronize_stream panic");
        assert!(!ev1.is_complete());
        assert!(!ev2.is_complete());
        assert_eq!(stream.state.completed_seq.load(Ordering::Acquire), 0);

        // Subsequent synchronize must complete both events via the watermark.
        stream.synchronize().expect("retry sync succeeds");
        assert!(ev1.is_complete());
        assert!(ev2.is_complete());
        assert_eq!(stream.state.completed_seq.load(Ordering::Acquire), 2);
    }

    #[test]
    fn cache_module_oversized_ptx_skips_hashing_and_handles_stale_removal() {
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let huge_ptx = String::from_utf8(vec![b'p'; MAX_CACHED_MODULE_BYTES + 1]).unwrap();

        // Empty cache: oversized PTX returns empty key immediately without inserting.
        assert_eq!(ctx.cache_module(&huge_ptx, vec![1, 2, 3]), "");
        assert!(ctx.modules.lock().by_key.is_empty());

        // Non-empty cache: oversized PTX preserves healthy entries and still returns empty key.
        let keep_key = ctx.cache_module("keep_kernel", vec![7, 8]);
        let stale_key = ctx.cache_module("stale_kernel", vec![1, 2]);
        assert_eq!(ctx.cache_module(&huge_ptx, vec![9]), "");
        assert_eq!(
            ctx.get_module_by_key(&keep_key).as_deref(),
            Some(&[7, 8][..])
        );

        // Small PTX + oversized cubin still hashes, evicts stale entry, and preserves healthy ones.
        let removed_key = ctx.cache_module("stale_kernel", vec![0u8; MAX_CACHED_MODULE_BYTES + 1]);
        assert_eq!(removed_key, stale_key);
        assert!(ctx.get_module_by_key(&stale_key).is_none());
        assert!(ctx.get_module("stale_kernel").is_none());
        assert_eq!(
            ctx.get_module_by_key(&keep_key).as_deref(),
            Some(&[7, 8][..])
        );
    }

    #[test]
    fn allocate_waits_for_concurrent_release_eviction_free() {
        use std::sync::mpsc;
        use std::time::Duration;

        #[derive(Debug)]
        struct BlockingFreeBackend {
            capacity: usize,
            next_handle: AtomicU64,
            live_bytes: AtomicUsize,
            max_live_bytes: AtomicUsize,
            block_next_free: AtomicBool,
            free_entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_free_rx: Mutex<Option<mpsc::Receiver<()>>>,
            notify_free_handle: AtomicU64,
            b2_freed_tx: Mutex<Option<mpsc::Sender<()>>>,
        }

        impl DeviceBackend for BlockingFreeBackend {
            fn alloc(&self, _device: DeviceId, bytes: usize) -> BoltResult<u64> {
                let live = self.live_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
                self.max_live_bytes.fetch_max(live, Ordering::AcqRel);
                assert!(
                    live <= self.capacity,
                    "driver live bytes {live} exceeded capacity {}",
                    self.capacity
                );
                Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
            }

            fn free(&self, _device: DeviceId, handle: u64, bytes: usize) {
                if self.block_next_free.swap(false, Ordering::AcqRel) {
                    if let Some(tx) = self.free_entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_free_rx.lock().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                }
                self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
                if handle == self.notify_free_handle.load(Ordering::Acquire) {
                    if let Some(tx) = self.b2_freed_tx.lock().take() {
                        let _ = tx.send(());
                    }
                }
            }

            fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()> {
                if src == dst {
                    return Err(BoltError::InvalidArgument("same device".into()));
                }
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (b2_freed_tx, b2_freed_rx) = mpsc::channel();
        let backend = Arc::new(BlockingFreeBackend {
            capacity: 1024,
            next_handle: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            max_live_bytes: AtomicUsize::new(0),
            block_next_free: AtomicBool::new(false),
            free_entered_tx: Mutex::new(Some(entered_tx)),
            release_free_rx: Mutex::new(Some(release_rx)),
            notify_free_handle: AtomicU64::new(0),
            b2_freed_tx: Mutex::new(Some(b2_freed_tx)),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend.clone());

        // Pool b1 (512 bytes) while holding b2 (64 bytes).
        let (b1, sz1, h1, _) = ctx.pool().allocate_aligned(512, true).unwrap();
        let (b2, sz2, h2, _) = ctx.pool().allocate_aligned(64, true).unwrap();
        ctx.pool().release_aligned(b1, sz1, h1, true);
        assert_eq!(ctx.pool().pooled_bytes(), 512);
        assert_eq!(ctx.pool().allocated_bytes(), 64);

        // Hold an 896-byte reservation (exact bucket size; 64 + 896 = 960 <= 1024) as if
        // Thread B passed the CAS before Thread A locks `buckets`, forcing Thread A to evict b1.
        ctx.pool().allocated_bytes.fetch_add(896, Ordering::AcqRel);
        backend.block_next_free.store(true, Ordering::Release);

        let pool_a = Arc::clone(ctx.pool());
        let handle_a = std::thread::spawn(move || {
            pool_a.release_aligned(b2, sz2, h2, true);
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Release the temporary reservation so Thread B drives `allocate_aligned` directly
        // while b1 (512) is still blocked inside backend.free.
        backend.notify_free_handle.store(h2, Ordering::Release);
        ctx.pool().allocated_bytes.fetch_sub(896, Ordering::AcqRel);
        let pool_b = Arc::clone(ctx.pool());
        let handle_b = std::thread::spawn(move || {
            let (b, sz, h, _) = pool_b.allocate_aligned(896, true).unwrap();
            assert_eq!(sz, 896);
            pool_b.release_aligned(b, sz, h, false);
        });

        // Wait deterministically until Thread B has evicted and freed b2 while b1 is still
        // blocked inside backend.free, ensuring Thread B must wait on in_flight_free_bytes.
        b2_freed_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(
            !handle_b.is_finished(),
            "allocate must wait while evicted pooled bytes are still inside backend.free"
        );
        let _ = release_tx.send(());
        handle_a.join().unwrap();
        handle_b.join().unwrap();
        assert!(backend.max_live_bytes.load(Ordering::Acquire) <= 1024);
        assert_eq!(backend.live_bytes.load(Ordering::Acquire), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
    }

    #[test]
    fn release_aligned_sub_alloc_guard_decrements_on_free_panic() {
        #[derive(Debug)]
        struct PanicFreeBackend;

        impl DeviceBackend for PanicFreeBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                panic!("injected free panic");
            }

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let ctx =
            DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", Arc::new(PanicFreeBackend));
        let (blocks, bucket, handle, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ctx.pool().release_aligned(blocks, bucket, handle, false);
        }));
        assert!(res.is_err());
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn backendless_event_synchronize_respects_feature_and_completion() {
        let ctx = DeviceContext::new(DeviceId(0), 1024, "sm_90");
        let done = CudaEvent::new(ctx.id());
        done.mark_complete();
        assert!(done.synchronize().is_ok());

        let pending = CudaEvent::new(ctx.id());
        #[cfg(feature = "cuda-stub")]
        {
            assert!(pending.synchronize().is_ok());
            assert!(pending.is_complete());
        }
        #[cfg(not(feature = "cuda-stub"))]
        {
            assert!(matches!(
                pending.synchronize(),
                Err(BoltError::Unsupported(_))
            ));
            assert!(!pending.is_complete());
        }
    }

    #[test]
    fn backendless_stream_synchronize_respects_feature() {
        let ctx = DeviceContext::new(DeviceId(0), 1024, "sm_90");
        let stream = CudaStream::new(ctx.id(), StreamPriority::Normal);
        let event = stream.record_event();
        #[cfg(feature = "cuda-stub")]
        {
            assert!(stream.synchronize().is_ok());
            assert!(event.is_complete());
        }
        #[cfg(not(feature = "cuda-stub"))]
        {
            assert!(matches!(
                stream.synchronize(),
                Err(BoltError::Unsupported(_))
            ));
            assert!(!event.is_complete());
        }
    }

    #[test]
    fn module_cache_byte_cap_evicts_lru_three_25mib_modules() {
        const SIZE_25_MIB: usize = 25 * 1024 * 1024;
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let k1 = ctx.cache_module("m1", vec![1u8; SIZE_25_MIB]);
        let k2 = ctx.cache_module("m2", vec![2u8; SIZE_25_MIB]);
        assert_eq!(ctx.modules.lock().by_key.len(), 2);
        // Touch m1 so m2 becomes LRU before inserting m3.
        assert!(ctx.get_module("m1").is_some());
        let k3 = ctx.cache_module("m3", vec![3u8; SIZE_25_MIB]);
        let guard = ctx.modules.lock();
        assert!(
            guard.total_bytes <= MAX_CACHED_MODULE_BYTES,
            "total_bytes {} exceeded cap {}",
            guard.total_bytes,
            MAX_CACHED_MODULE_BYTES
        );
        assert!(guard.by_key.contains_key(k1.as_str()));
        assert!(!guard.by_key.contains_key(k2.as_str()));
        assert!(guard.by_key.contains_key(k3.as_str()));
    }

    #[test]
    fn allocate_respects_capacity_with_in_flight_and_pooled_bytes() {
        use std::sync::mpsc;
        use std::time::Duration;

        #[derive(Debug)]
        struct StallingFreeBackend {
            capacity: usize,
            next_handle: AtomicU64,
            live_bytes: AtomicUsize,
            max_live_bytes: AtomicUsize,
            stall_handle: AtomicU64,
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_rx: Mutex<Option<mpsc::Receiver<()>>>,
        }

        impl DeviceBackend for StallingFreeBackend {
            fn alloc(&self, _device: DeviceId, bytes: usize) -> BoltResult<u64> {
                let live = self.live_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
                self.max_live_bytes.fetch_max(live, Ordering::AcqRel);
                assert!(
                    live <= self.capacity,
                    "driver live bytes {live} exceeded capacity {}",
                    self.capacity
                );
                Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
            }

            fn free(&self, _device: DeviceId, handle: u64, bytes: usize) {
                if handle == self.stall_handle.load(Ordering::Acquire) {
                    if let Some(tx) = self.entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    if let Some(rx) = self.release_rx.lock().take() {
                        let _ = rx.recv_timeout(Duration::from_secs(5));
                    }
                }
                self.live_bytes.fetch_sub(bytes, Ordering::AcqRel);
            }

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let backend = Arc::new(StallingFreeBackend {
            capacity: 1024,
            next_handle: AtomicU64::new(0),
            live_bytes: AtomicUsize::new(0),
            max_live_bytes: AtomicUsize::new(0),
            stall_handle: AtomicU64::new(0),
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend.clone());

        // Pool b1 (512B) while keeping b2..b5 (128B each) live (driver live = 1024).
        let (b1, sz1, h1, _) = ctx.pool().allocate_aligned(512, true).unwrap();
        let live_128: Vec<_> = (0..4)
            .map(|_| ctx.pool().allocate_aligned(128, true).unwrap())
            .collect();
        ctx.pool().release_aligned(b1, sz1, h1, true);
        assert_eq!(ctx.pool().pooled_bytes(), 512);
        assert_eq!(ctx.pool().allocated_bytes(), 512);

        // Thread A allocates 64B, evicts b1 (512B), and stalls inside backend.free(h1).
        backend.stall_handle.store(h1, Ordering::Release);
        let pool_a = Arc::clone(ctx.pool());
        let handle_a = std::thread::spawn(move || pool_a.allocate_aligned(64, true).unwrap());
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Release b2..b5 while b1 is still in-flight in backend.free.
        for (b, sz, h, _) in live_128 {
            ctx.pool().release_aligned(b, sz, h, true);
        }
        assert_eq!(ctx.pool().allocated_bytes(), 64);

        // Thread B allocates 448B: previously `allocated(512) + pooled(512) + in_flight(512)`
        // allowed backend.alloc(448) to drive live driver bytes to 1472 > 1024.
        let (bb, bsz, bh, _) = ctx.pool().allocate_aligned(448, true).unwrap();
        assert!(backend.max_live_bytes.load(Ordering::Acquire) <= 1024);

        let _ = release_tx.send(());
        let (ba, asz, ah, _) = handle_a.join().unwrap();
        ctx.pool().release_aligned(ba, asz, ah, true);
        ctx.pool().release_aligned(bb, bsz, bh, true);
        assert!(backend.max_live_bytes.load(Ordering::Acquire) <= 1024);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn free_evicted_tracked_frees_remaining_handles_after_panic() {
        #[derive(Debug, Default)]
        struct PanicFirstFreeBackend {
            next_handle: AtomicU64,
            panicked: AtomicBool,
            freed_handles: Mutex<Vec<u64>>,
        }

        impl DeviceBackend for PanicFirstFreeBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
            }

            fn free(&self, _device: DeviceId, handle: u64, _bytes: usize) {
                self.freed_handles.lock().push(handle);
                if !self.panicked.swap(true, Ordering::AcqRel) {
                    panic!("injected panic on first evicted free");
                }
            }

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let backend = Arc::new(PanicFirstFreeBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 384, "sm_90", backend.clone());

        let (b1, sz1, h1, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let (b2, sz2, h2, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let (b3, sz3, h3, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        ctx.pool().release_aligned(b1, sz1, h1, true);
        ctx.pool().release_aligned(b2, sz2, h2, true);
        ctx.pool().release_aligned(b3, sz3, h3, true);
        assert_eq!(ctx.pool().pooled_bytes(), 384);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = ctx.pool().allocate_aligned(384, true);
        }));
        assert!(res.is_err(), "first panic must be resumed");
        assert_eq!(*backend.freed_handles.lock(), vec![h1, h2, h3]);
        assert_eq!(ctx.pool().buckets.lock().in_flight_free_bytes, 0);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn evicted_free_guard_frees_handles_on_unwind() {
        #[derive(Debug, Default)]
        struct TrackingFreeBackend {
            freed_handles: Mutex<Vec<u64>>,
        }

        impl DeviceBackend for TrackingFreeBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, handle: u64, _bytes: usize) {
                self.freed_handles.lock().push(handle);
            }

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let backend = Arc::new(TrackingFreeBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 512, "sm_90", backend.clone());

        // Untracked unwind (e.g., OOM in entry()/push_back()/touch() before in_flight_free_bytes is bumped).
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = EvictedFreeGuard {
                pool: ctx.pool(),
                evicted: vec![(Vec::new(), 128, 11), (Vec::new(), 128, 12)],
                evicted_bytes: 0,
                in_flight_tracked: false,
            };
            let _buckets_guard = ctx.pool().buckets.lock();
            panic!("simulated OOM during bucket insert");
        }));
        assert!(res.is_err());
        assert_eq!(*backend.freed_handles.lock(), vec![11, 12]);
        assert_eq!(ctx.pool().buckets.lock().in_flight_free_bytes, 0);

        // Tracked unwind (after in_flight_free_bytes was incremented).
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = EvictedFreeGuard {
                pool: ctx.pool(),
                evicted: vec![(Vec::new(), 256, 21)],
                evicted_bytes: 256,
                in_flight_tracked: true,
            };
            let mut buckets_guard = ctx.pool().buckets.lock();
            buckets_guard.in_flight_free_bytes = 256;
            panic!("simulated unwind after tracking");
        }));
        assert!(res.is_err());
        assert_eq!(*backend.freed_handles.lock(), vec![11, 12, 21]);
        assert_eq!(ctx.pool().buckets.lock().in_flight_free_bytes, 0);
    }

    #[test]
    fn concurrent_record_event_preserves_id_order_in_pending_queue() {
        let ctx = DeviceContext::new(DeviceId(0), 1024, "sm_90");
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut saw_inversion = false;
        for _attempt in 0..20 {
            let stream = ctx.create_stream(StreamPriority::Normal);
            let mut handles = Vec::new();
            for _ in 0..8 {
                let s = stream.clone();
                let b = Arc::clone(&barrier);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    (0..512).map(|_| s.record_event()).collect::<Vec<_>>()
                }));
            }
            let mut pairs = Vec::with_capacity(8 * 512);
            for h in handles {
                for ev in h.join().unwrap() {
                    let seq = match &ev.completed {
                        EventCompletion::Stream { seq, .. } => *seq,
                        EventCompletion::Standalone(_) => panic!("expected stream event"),
                    };
                    pairs.push((seq, ev.id()));
                }
            }
            pairs.sort_unstable_by_key(|&(seq, _)| seq);
            let ids: Vec<u64> = pairs.into_iter().map(|(_, id)| id).collect();
            assert_eq!(ids.len(), 8 * 512);
            if ids.windows(2).any(|w| w[0] >= w[1]) {
                saw_inversion = true;
                break;
            }
        }
        assert!(
            !saw_inversion,
            "CudaStream::record_event enqueued events out of id() order"
        );
    }

    #[test]
    fn allocate_aligned_oom_reports_requested_bytes_not_bucket() {
        let ctx = DeviceContext::new(DeviceId(0), 128, "sm_90");
        // 130 rounds up to bucket 192 (> 128), but OOM must report requested: 130.
        let err = ctx.pool().allocate_aligned(130, true).unwrap_err();
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: 130,
                    available: 128,
                }
            ),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn alloc_rollback_guard_decrements_allocated_bytes_on_free_panic() {
        #[derive(Debug)]
        struct PanicFreeBackend;

        impl DeviceBackend for PanicFreeBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(42)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                panic!("injected rollback free panic");
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let allocated = AtomicUsize::new(128);
        let backend = PanicFreeBackend;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = AllocRollbackGuard {
                allocated_bytes: &allocated,
                backend: &backend,
                device: DeviceId(0),
                bucket: 128,
                handle: Some(42),
                armed: true,
            };
        }));
        assert!(
            res.is_err(),
            "panic must propagate when not already unwinding"
        );
        assert_eq!(
            allocated.load(Ordering::Acquire),
            0,
            "allocated_bytes must be decremented even when backend.free panics"
        );
    }

    #[test]
    fn device_mem_pool_drop_frees_all_handles_when_free_panics() {
        #[derive(Debug, Default)]
        struct PanicFirstFreePoolBackend {
            next_handle: AtomicU64,
            panic_on_free: AtomicBool,
            freed_handles: Mutex<Vec<u64>>,
        }

        impl DeviceBackend for PanicFirstFreePoolBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
            }
            fn free(&self, _device: DeviceId, handle: u64, _bytes: usize) {
                self.freed_handles.lock().push(handle);
                if self.panic_on_free.swap(false, Ordering::AcqRel) {
                    panic!("injected pool drop free panic");
                }
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let backend = Arc::new(PanicFirstFreePoolBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend.clone());
        let (b1, sz1, h1, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let (b2, sz2, h2, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        let (b3, sz3, h3, _) = ctx.pool().allocate_aligned(256, true).unwrap();
        ctx.pool().release_aligned(b1, sz1, h1, true);
        ctx.pool().release_aligned(b2, sz2, h2, true);
        ctx.pool().release_aligned(b3, sz3, h3, true);

        backend.panic_on_free.store(true, Ordering::Release);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(ctx);
        }));
        assert!(res.is_err(), "first panic must propagate on normal drop");
        let mut freed = backend.freed_handles.lock().clone();
        freed.sort_unstable();
        assert_eq!(
            freed,
            vec![h1, h2, h3],
            "all pooled handles must be freed even if an earlier free panics"
        );
    }

    #[test]
    fn release_aligned_does_not_abort_when_free_panics_during_unwind() {
        #[derive(Debug, Default)]
        struct PanicFreeBackend {
            free_calls: AtomicUsize,
            unsync_free_calls: AtomicUsize,
        }

        impl DeviceBackend for PanicFreeBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.free_calls.fetch_add(1, Ordering::Relaxed);
                panic!("injected free panic during unwind");
            }
            fn free_unsynchronized(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.unsync_free_calls.fetch_add(1, Ordering::Relaxed);
                panic!("injected unsync free panic during unwind");
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        struct ReleaseOnUnwind<'a> {
            pool: &'a DeviceMemPool,
            blocks: Vec<AlignedBlock>,
            bucket: usize,
            handle: u64,
            allow_reuse: bool,
        }
        impl Drop for ReleaseOnUnwind<'_> {
            fn drop(&mut self) {
                let blocks = std::mem::take(&mut self.blocks);
                self.pool
                    .release_aligned(blocks, self.bucket, self.handle, self.allow_reuse);
            }
        }

        let backend = Arc::new(PanicFreeBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 17 * 64, "sm_90", backend.clone());

        // 1. Direct `!allow_reuse` path during unwind must not double-panic abort.
        let (blocks, bucket, handle, _) = ctx.pool().allocate_aligned(64, true).unwrap();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ReleaseOnUnwind {
                pool: ctx.pool(),
                blocks,
                bucket,
                handle,
                allow_reuse: false,
            };
            panic!("original unwind");
        }));
        assert!(res.is_err());
        assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.pool().allocated_bytes(), 0);

        // 2. Bucket-cap rejection path during unwind must not double-panic abort.
        let filled: Vec<_> = (0..16)
            .map(|_| ctx.pool().allocate_aligned(64, true).unwrap())
            .collect();
        let (extra_blocks, extra_bucket, extra_handle, _) =
            ctx.pool().allocate_aligned(64, true).unwrap();
        for (b, sz, h, _) in filled {
            ctx.pool().release_aligned(b, sz, h, true);
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = ReleaseOnUnwind {
                pool: ctx.pool(),
                blocks: extra_blocks,
                bucket: extra_bucket,
                handle: extra_handle,
                allow_reuse: true,
            };
            panic!("original unwind on rejected handle");
        }));
        assert!(res.is_err());
        assert_eq!(backend.free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.pool().allocated_bytes(), 0);

        // Clear pooled handles so ctx drop doesn't re-trigger PanicFreeBackend::free.
        ctx.pool().buckets.lock().by_size.clear();
    }

    #[test]
    fn allocate_aligned_reports_reused_flag_and_handles_overflow() {
        let backend = Arc::new(CheckOrderBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 512, "sm_90", backend);

        let (z_blocks, z_bucket, z_handle, z_reused) =
            ctx.pool().allocate_aligned(0, false).unwrap();
        assert!(!z_reused);
        assert_eq!(z_bucket, 0);
        assert_eq!(z_handle, 0);
        assert!(z_blocks.is_empty());

        let (b1, sz1, h1, r1) = ctx.pool().allocate_aligned(100, false).unwrap();
        assert!(!r1);
        assert_eq!(sz1, 128);
        ctx.pool().release_aligned(b1, sz1, h1, true);

        let (b2, sz2, h2, r2) = ctx.pool().allocate_aligned(100, false).unwrap();
        assert!(r2);
        assert_eq!(sz2, sz1);
        assert_eq!(h2, h1);
        ctx.pool().release_aligned(b2, sz2, h2, true);

        let err = ctx.pool().allocate_aligned(usize::MAX, false).unwrap_err();
        assert!(matches!(
            err,
            BoltError::OutOfMemory {
                device: 0,
                requested: usize::MAX,
                available: 512,
            }
        ));
    }

    #[test]
    fn bucket_size_checked_invariants_hold() {
        let mut prev = 0usize;
        let samples = (0..=4096)
            .chain((12..24).map(|shift| 1usize << shift))
            .chain((12..24).map(|shift| (1usize << shift) + 1))
            .chain((12..24).map(|shift| (1usize << shift) - 1));
        for n in samples {
            let b = DeviceMemPool::bucket_size_checked(n).expect("valid bucket");
            assert!(b >= prev, "non-monotonic at n={n}: {b} < {prev}");
            assert!(b >= n, "bucket smaller than request at n={n}: {b}");
            assert_eq!(b % 64, 0, "bucket not 64-byte aligned at n={n}: {b}");
            if n >= 256 {
                assert!(
                    (b - n) * 4 <= n,
                    "overhead > 25% at n={n}: bucket={b}, overhead={}",
                    b - n
                );
            }
            if n < 4096 {
                prev = b;
            }
        }
        assert_eq!(DeviceMemPool::bucket_size_checked(usize::MAX), None);
        assert_eq!(DeviceMemPool::bucket_size_checked(usize::MAX - 10), None);
    }

    #[test]
    fn concurrent_cache_module_and_get_module() {
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let seed_key = ctx.cache_module("seed_kernel", vec![42u8; 4096]);
        let barrier = Arc::new(std::sync::Barrier::new(6));
        let mut handles = Vec::new();

        for t in 0..3 {
            let c = Arc::clone(&ctx);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..32usize {
                    let src = format!("writer_{t}_kernel_{i}");
                    let key = c.cache_module(&src, vec![t as u8; 1024 + i]);
                    assert!(!key.is_empty());
                }
            }));
        }

        for _ in 0..3 {
            let c = Arc::clone(&ctx);
            let b = Arc::clone(&barrier);
            let sk = seed_key.clone();
            handles.push(std::thread::spawn(move || {
                b.wait();
                for _ in 0..64 {
                    if let Some(bytes) = c.get_module("seed_kernel") {
                        assert_eq!(bytes.len(), 4096);
                        assert_eq!(bytes[0], 42);
                    }
                    if let Some(bytes) = c.get_module_by_key(&sk) {
                        assert_eq!(bytes.len(), 4096);
                    }
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        assert!(ctx.modules.lock().by_key.len() <= MAX_CACHED_MODULES);
        assert!(ctx.modules.lock().total_bytes <= MAX_CACHED_MODULE_BYTES);
    }

    #[test]
    fn device_backend_transfer_defaults_and_stub_impl() {
        let backend = CheckOrderBackend::default();
        assert!(matches!(
            backend.copy_htod(DeviceId(0), 1, b"abc"),
            Err(BoltError::Unsupported(_))
        ));
        let mut dst = [0u8; 3];
        assert!(matches!(
            backend.copy_dtoh(DeviceId(0), 1, &mut dst),
            Err(BoltError::Unsupported(_))
        ));
        assert!(matches!(
            backend.memset(DeviceId(0), 1, 0, 3),
            Err(BoltError::Unsupported(_))
        ));

        #[cfg(feature = "cuda-stub")]
        {
            let stub = StubDeviceBackend;
            assert!(stub.copy_htod(DeviceId(0), 0, b"abc").is_ok());
            assert!(stub.copy_dtoh(DeviceId(0), 0, &mut dst).is_ok());
            assert!(stub.memset(DeviceId(0), 0, 0xFF, 3).is_ok());
            assert!(stub.synchronize_stream(DeviceId(0), 1).is_ok());
            assert!(stub.enable_peer_access(DeviceId(0), DeviceId(0)).is_err());
            assert!(stub.enable_peer_access(DeviceId(0), DeviceId(1)).is_ok());
        }
    }

    #[test]
    fn cuda_event_watermark_skips_redundant_sync_and_isolates_manual_mark() {
        #[derive(Debug)]
        struct CountingSyncBackend(AtomicUsize);
        impl DeviceBackend for CountingSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn copy_htod(&self, _device: DeviceId, _handle: u64, _src: &[u8]) -> BoltResult<()> {
                Ok(())
            }
            fn copy_dtoh(
                &self,
                _device: DeviceId,
                _handle: u64,
                _dst: &mut [u8],
            ) -> BoltResult<()> {
                Ok(())
            }
            fn memset(
                &self,
                _device: DeviceId,
                _handle: u64,
                _value: u8,
                _len: usize,
            ) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
        }
        let backend = Arc::new(CountingSyncBackend(AtomicUsize::new(0)));
        let ctx =
            DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", Arc::clone(&backend) as _);
        let stream = ctx.create_stream(StreamPriority::Normal);
        let ev1 = stream.record_event();
        let ev2 = stream.record_event();
        let ev3 = stream.record_event();

        ev1.mark_complete();
        assert!(ev1.is_complete());
        assert!(!ev2.is_complete());
        assert!(!ev3.is_complete());

        ev2.synchronize().unwrap();
        assert_eq!(backend.0.load(Ordering::Relaxed), 1);
        assert!(ev2.is_complete());
        assert!(!ev3.is_complete());
        // Syncing ev1 or ev2 again hits watermark fast path.
        ev1.synchronize().unwrap();
        ev2.synchronize().unwrap();
        assert_eq!(backend.0.load(Ordering::Relaxed), 1);
        // Earlier manual mark pruned once watermark advances past it.
        assert!(!stream.state.has_manual.load(Ordering::Acquire));
        ev3.synchronize().unwrap();
        assert_eq!(backend.0.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn stream_state_mark_manual_and_advance_watermark_leave_no_stale_entry() {
        let state = StreamState::new();
        state.advance_watermark(5);
        state.mark_manual(3);
        assert!(!state.has_manual.load(Ordering::Acquire));
        assert!(state.manual_done.lock().is_empty());
        assert!(state.is_complete(3));

        state.mark_manual(7);
        assert!(state.has_manual.load(Ordering::Acquire));
        assert!(state.is_complete(7));
        state.advance_watermark(6);
        assert!(state.has_manual.load(Ordering::Acquire));
        assert!(state.manual_done.lock().contains(&7));
        state.advance_watermark(7);
        assert!(!state.has_manual.load(Ordering::Acquire));
        assert!(state.manual_done.lock().is_empty());

        // Stress concurrent mark_manual vs advance_watermark for the same seq: no stale entry may linger.
        for seq in 1..=512u64 {
            let shared = StreamState::new();
            let barrier = std::sync::Barrier::new(2);
            std::thread::scope(|s| {
                let st = &shared;
                let b = &barrier;
                let t = s.spawn(move || {
                    b.wait();
                    st.advance_watermark(seq);
                });
                b.wait();
                st.mark_manual(seq);
                t.join().unwrap();
            });
            assert!(
                !shared.has_manual.load(Ordering::Acquire),
                "stale has_manual left set at seq={seq}"
            );
            assert!(
                shared.manual_done.lock().is_empty(),
                "stale manual_done entry left at seq={seq}"
            );
        }
    }

    #[test]
    fn module_cache_linearizes_oversized_evictions_and_valid_puts_with_wraparound() {
        let mut cache = ModuleCache {
            next_gen: u64::MAX,
            ..ModuleCache::default()
        };
        let key: Arc<str> = Arc::from("sm_90_k");
        let src: Arc<str> = Arc::from("kernel_k");

        let g_old_valid = cache.next_generation();
        assert_eq!(g_old_valid, u64::MAX);
        let g_oversized = cache.next_generation();
        assert_eq!(g_oversized, 0);
        assert!(gen_is_newer(g_oversized, g_old_valid));

        // Oversized eviction at gen 0 commits before older in-flight valid put at gen u64::MAX.
        cache.apply_oversized(Arc::clone(&key), g_oversized);
        cache.commit_put(
            Arc::clone(&key),
            Arc::clone(&src),
            Arc::from(&[1u8, 2][..]),
            2,
            g_old_valid,
        );
        assert!(
            !cache.by_key.contains_key(key.as_ref()),
            "stale valid put must not resurrect an entry after newer oversized eviction"
        );

        // Newer valid put at gen 2 (after LRU gen bump) commits and survives an older oversized eviction.
        let g_newer_valid = cache.next_generation();
        cache.commit_put(
            Arc::clone(&key),
            Arc::clone(&src),
            Arc::from(&[3u8, 4][..]),
            2,
            g_newer_valid,
        );
        assert_eq!(
            cache.by_key.get(key.as_ref()).map(|e| e.cubin.as_ref()),
            Some(&[3u8, 4][..])
        );
        cache.apply_oversized(Arc::clone(&key), g_oversized);
        assert_eq!(
            cache.by_key.get(key.as_ref()).map(|e| e.cubin.as_ref()),
            Some(&[3u8, 4][..]),
            "older oversized eviction must not drop a newer valid put"
        );

        // Reader touch bumps LRU `generation` without blocking a newer oversized eviction.
        cache.touch(&key);
        let g_final_oversized = cache.next_generation();
        cache.apply_oversized(Arc::clone(&key), g_final_oversized);
        assert!(!cache.by_key.contains_key(key.as_ref()));

        // `recent_oversized` stays bounded to MAX_RECENT_OVERSIZED entries.
        for i in 0..(MAX_RECENT_OVERSIZED + 10) {
            let g = cache.next_generation();
            cache.apply_oversized(Arc::from(format!("sm_90_k_{i}")), g);
        }
        assert_eq!(cache.recent_oversized.len(), MAX_RECENT_OVERSIZED);
    }

    #[test]
    fn module_cache_in_flight_put_stays_superseded_after_tombstone_rotation() {
        let mut cache = ModuleCache::default();
        let key: Arc<str> = Arc::from("sm_90_target");
        let src: Arc<str> = Arc::from("kernel_target");

        let op_gen = cache.next_generation();
        let slot_id = cache.begin_in_flight(Arc::clone(&key), op_gen);

        // Oversized eviction on target key, followed by enough distinct oversized puts to evict
        // target's tombstone from `recent_oversized`.
        let evict_gen = cache.next_generation();
        cache.apply_oversized(Arc::clone(&key), evict_gen);
        for i in 0..(MAX_RECENT_OVERSIZED + 5) {
            let g = cache.next_generation();
            cache.apply_oversized(Arc::from(format!("sm_90_other_{i}")), g);
        }
        assert!(!cache.recent_oversized.iter().any(|(k, _)| k == &key));

        let superseded = cache.take_in_flight(slot_id);
        assert!(superseded, "in-flight put must remain marked superseded");
        assert!(cache.in_flight_puts.is_empty());
        if !superseded {
            cache.commit_put(key.clone(), src, Arc::from(&[1u8][..]), 1, op_gen);
        }
        assert!(!cache.by_key.contains_key(key.as_ref()));
    }

    #[test]
    fn pooled_insert_guard_rolls_back_and_frees_handle_on_touch_panic() {
        let backend = Arc::new(CheckOrderBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 256, "sm_90", backend.clone());
        *backend.pool.lock() = Some(Arc::downgrade(ctx.pool()));
        let (blocks, bucket, handle, _) = ctx.pool().allocate_aligned(128, true).unwrap();
        assert_eq!(ctx.pool().pooled_bytes(), 0);

        let mut rollback = EvictedFreeGuard {
            pool: ctx.pool(),
            evicted: Vec::new(),
            evicted_bytes: 0,
            in_flight_tracked: false,
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut guard = ctx.pool().buckets.lock();
            let mut insert_guard = PooledInsertGuard {
                pool: ctx.pool(),
                guard: &mut guard,
                bucket,
                handle: Some(handle),
                blocks: Some(blocks),
                rollback_out: &mut rollback.evicted,
                pushed: false,
                committed: false,
            };
            insert_guard.commit(|_, _| panic!("simulated OOM in touch"));
        }));
        assert!(res.is_err());
        assert_eq!(rollback.evicted.len(), 1);
        drop(rollback);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert!(ctx.pool().buckets.lock().by_size.is_empty());
        assert_eq!(backend.observed_allocated_on_free.lock().len(), 1);
    }
}
