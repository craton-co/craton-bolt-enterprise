// SPDX-License-Identifier: Apache-2.0

//! Device-tagged CUDA-Oxide memory types (`GpuBuffer`, `GpuVec`, `GpuView`, `GpuViewMut`).
//!
//! Enforces compile-time borrow-checking against concurrent host/device aliasing
//! and runtime context verification (requiring either matching [`DeviceContextId`]
//! or a verified [`PeerAccessibleToken`]).

use std::marker::PhantomData;
use std::sync::Arc;

use bytemuck::Pod;

use crate::device::{
    AlignedBlock, CudaEvent, DeviceContext, DeviceContextId, DeviceMemPool, PeerAccessibleToken,
};
use crate::error::{BoltError, BoltResult};

/// Validate that a view owned by `view_ctx` may be passed to a kernel launched
/// on `target_ctx`, either directly or via an authorized P2P token.
pub fn validate_kernel_view_context(
    view_ctx: DeviceContextId,
    target_ctx: DeviceContextId,
    peer: Option<&PeerAccessibleToken>,
) -> BoltResult<()> {
    if view_ctx == target_ctx {
        return Ok(());
    }
    if let Some(tok) = peer {
        if tok.authorizes(view_ctx, target_ctx) {
            return Ok(());
        }
    }
    Err(BoltError::ContextMismatch {
        expected: target_ctx,
        actual: view_ctx,
    })
}

fn unsynced_backendless_error() -> BoltError {
    BoltError::Unsupported(
        "evicted incomplete backend-less CudaEvent cannot be synchronized outside cuda-stub".into(),
    )
}

#[derive(Debug, Clone)]
struct PendingEvent {
    event: CudaEvent,
    /// Latched when two distinct incomplete same-stream events coalesce so
    /// `mark_complete()` on the newer event cannot excuse the evicted earlier event.
    requires_watermark: bool,
}

impl PendingEvent {
    fn new(event: CudaEvent) -> Self {
        Self {
            event,
            requires_watermark: false,
        }
    }

    fn id(&self) -> u64 {
        self.event.id()
    }

    fn is_complete(&self) -> bool {
        if self.requires_watermark {
            self.event.is_watermark_complete()
        } else {
            self.event.is_complete()
        }
    }

    fn synchronize(&self) -> BoltResult<()> {
        if self.requires_watermark {
            self.event.synchronize_watermark()
        } else {
            self.event.synchronize()
        }
    }
}

/// Synchronize every incomplete event in `events`, retaining any whose backend
/// sync failed so callers retry and `GpuBuffer::drop` never pools unsynchronized VRAM.
fn sync_and_retain_events_result(
    events: &mut Vec<PendingEvent>,
    has_unsynced_backendless: bool,
) -> BoltResult<()> {
    let mut first_err = None;
    events.retain(|ev| {
        if ev.is_complete() {
            return false;
        }
        match ev.synchronize() {
            Ok(()) => false,
            Err(err) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
                true
            }
        }
    });
    if has_unsynced_backendless && first_err.is_none() {
        first_err = Some(unsynced_backendless_error());
    }
    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// Retain `event` in `pending_events`, returning `true` if a distinct incomplete
/// backend-less event was evicted outside `cuda-stub`.
fn push_pending_event(pending_events: &mut Vec<PendingEvent>, event: CudaEvent) -> bool {
    if event.is_complete() {
        return false;
    }
    // Retain only the latest failing event per stream (and the latest
    // backend-less event across all unattached events) so a permanently
    // faulted stream or repeated `bind_event` cannot grow `pending_events`
    // unboundedly or let an older event replace a newer one.
    if let Some(pos) = pending_events.iter().position(|existing| {
        existing.event.same_stream(&event)
            || (!existing.event.has_backend() && !event.has_backend())
    }) {
        let same_backendless_slot =
            !pending_events[pos].event.has_backend() && !event.has_backend();
        let existing_complete = pending_events[pos].is_complete();
        let existing_id = pending_events[pos].id();
        let same_id = existing_id == event.id();
        if event.id() >= existing_id || existing_complete {
            let evicted = same_backendless_slot && !same_id && !existing_complete;
            let requires_watermark = if same_backendless_slot || existing_complete {
                false
            } else if !same_id {
                true
            } else {
                pending_events[pos].requires_watermark
            };
            pending_events[pos] = PendingEvent {
                event,
                requires_watermark,
            };
            cfg!(not(feature = "cuda-stub")) && evicted
        } else {
            if !same_backendless_slot {
                pending_events[pos].requires_watermark = true;
            }
            cfg!(not(feature = "cuda-stub")) && same_backendless_slot
        }
    } else {
        pending_events.push(PendingEvent::new(event));
        false
    }
}

fn sync_and_retain_events(events: &mut Vec<PendingEvent>, has_unsynced_backendless: bool) -> bool {
    sync_and_retain_events_result(events, has_unsynced_backendless).is_ok()
}

/// Untyped device allocation bound to a specific [`DeviceContextId`] and pool.
#[derive(Debug)]
pub struct GpuBuffer {
    ctx_id: DeviceContextId,
    pool: Arc<DeviceMemPool>,
    blocks: Vec<AlignedBlock>,
    byte_len: usize,
    allocated_bucket: usize,
    backend_handle: u64,
    pending_events: Vec<PendingEvent>,
    /// Latched when an incomplete non-stub backend-less event is evicted from the
    /// 1-slot dedup entry so completing a newer event cannot excuse it.
    has_unsynced_backendless: bool,
}

impl GpuBuffer {
    pub fn alloc(ctx: &DeviceContext, bytes: usize) -> BoltResult<Self> {
        let (blocks, allocated_bucket, backend_handle, _reused) =
            ctx.pool().allocate_aligned(bytes, true)?;
        Ok(Self {
            ctx_id: ctx.id(),
            pool: Arc::clone(ctx.pool()),
            blocks,
            byte_len: bytes,
            allocated_bucket,
            backend_handle,
            pending_events: Vec::new(),
            has_unsynced_backendless: false,
        })
    }

    pub fn from_bytes(ctx: &DeviceContext, src: &[u8]) -> BoltResult<Self> {
        // Skip full-buffer zero-fill on pooled reuse; overwrite `[..src.len()]` and zero any
        // unused bucket tail `[src.len()..allocated_bucket]` only on pooled reuse when enabled
        // (fresh allocations are already zero-initialized).
        let (mut blocks, allocated_bucket, backend_handle, reused) =
            ctx.pool().allocate_aligned(src.len(), false)?;
        let raw = bytemuck::cast_slice_mut::<AlignedBlock, u8>(&mut blocks);
        raw[..src.len()].copy_from_slice(src);
        if reused && ctx.zero_pool_tail() {
            raw[src.len()..allocated_bucket].fill(0);
        }
        Ok(Self {
            ctx_id: ctx.id(),
            pool: Arc::clone(ctx.pool()),
            blocks,
            byte_len: src.len(),
            allocated_bucket,
            backend_handle,
            pending_events: Vec::new(),
            has_unsynced_backendless: false,
        })
    }

    fn as_bytes_slice(&self) -> &[u8] {
        &bytemuck::cast_slice::<AlignedBlock, u8>(&self.blocks)[..self.byte_len]
    }

    pub fn ctx_id(&self) -> DeviceContextId {
        self.ctx_id
    }

    pub fn len(&self) -> usize {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    /// Return the opaque driver handle returned by [`crate::device::DeviceBackend::alloc`].
    pub fn backend_handle(&self) -> u64 {
        self.backend_handle
    }

    /// Synchronize any pending async events (e.g., if a previous `GpuViewMut` was forgotten).
    fn try_sync_pending_events(&self) -> BoltResult<()> {
        let mut first_err = None;
        for ev in &self.pending_events {
            if !ev.is_complete() {
                if let Err(err) = ev.synchronize() {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }
        if self.has_unsynced_backendless && first_err.is_none() {
            first_err = Some(unsynced_backendless_error());
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    fn sync_pending_events(&self) {
        let _ = self.try_sync_pending_events();
    }

    fn view_unchecked(&self) -> GpuView<'_, u8> {
        GpuView {
            ctx_id: self.ctx_id,
            backend_handle: self.backend_handle,
            data: self.as_bytes_slice(),
            _marker: PhantomData,
        }
    }

    fn view_mut_unchecked<T: Pod>(&mut self) -> GpuViewMut<'_, T> {
        let bytes =
            &mut bytemuck::cast_slice_mut::<AlignedBlock, u8>(&mut self.blocks)[..self.byte_len];
        GpuViewMut {
            ctx_id: self.ctx_id,
            backend_handle: self.backend_handle,
            data: bytemuck::cast_slice_mut(bytes),
            pending_events: &mut self.pending_events,
            has_unsynced_backendless: &mut self.has_unsynced_backendless,
            is_reborrow: false,
            _not_sync: PhantomData,
        }
    }

    /// Synchronize pending events and return a read-only view.
    ///
    /// Because this takes `&self`, completed events remain in `pending_events` until a
    /// `&mut self` method or `Drop` clears them.
    pub fn try_view(&self) -> BoltResult<GpuView<'_, u8>> {
        self.try_sync_pending_events()?;
        Ok(self.view_unchecked())
    }

    /// Infallible convenience wrapper over [`Self::try_view`]; swallows sync errors.
    /// Prefer [`Self::try_view`] in error-sensitive paths.
    pub fn view(&self) -> GpuView<'_, u8> {
        self.sync_pending_events();
        self.view_unchecked()
    }

    pub fn try_view_mut(&mut self) -> BoltResult<GpuViewMut<'_, u8>> {
        sync_and_retain_events_result(&mut self.pending_events, self.has_unsynced_backendless)?;
        Ok(self.view_mut_unchecked())
    }

    /// Infallible convenience wrapper over [`Self::try_view_mut`]; swallows sync errors.
    /// Prefer [`Self::try_view_mut`] in error-sensitive paths.
    pub fn view_mut(&mut self) -> GpuViewMut<'_, u8> {
        sync_and_retain_events(&mut self.pending_events, self.has_unsynced_backendless);
        self.view_mut_unchecked()
    }

    /// Synchronize pending events and copy bytes to host memory.
    ///
    /// Because this takes `&self`, completed events remain in `pending_events` until a
    /// `&mut self` method or `Drop` clears them.
    pub fn try_copy_to_host(&self) -> BoltResult<Vec<u8>> {
        self.try_sync_pending_events()?;
        Ok(self.as_bytes_slice().to_vec())
    }

    /// Infallible convenience wrapper over [`Self::try_copy_to_host`]; swallows sync errors.
    /// Prefer [`Self::try_copy_to_host`] in error-sensitive paths.
    pub fn copy_to_host(&self) -> Vec<u8> {
        self.sync_pending_events();
        self.as_bytes_slice().to_vec()
    }

    /// Consume this buffer, synchronize pending events, and return its bytes.
    pub fn try_into_bytes(self) -> BoltResult<Vec<u8>> {
        self.try_copy_to_host()
    }

    /// Infallible convenience wrapper over [`Self::try_into_bytes`]; swallows sync errors.
    /// Prefer [`Self::try_into_bytes`] in error-sensitive paths.
    pub fn into_bytes(self) -> Vec<u8> {
        // Synchronizes pending events and copies out; `Drop` returns the aligned
        // pool blocks with exact `allocated_bucket` accounting.
        self.copy_to_host()
    }
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        struct ReleaseOnDrop<'a> {
            buf: &'a mut GpuBuffer,
            synced: bool,
        }
        impl Drop for ReleaseOnDrop<'_> {
            fn drop(&mut self) {
                let owned = std::mem::take(&mut self.buf.blocks);
                self.buf.pool.release_aligned(
                    owned,
                    self.buf.allocated_bucket,
                    self.buf.backend_handle,
                    self.synced,
                );
            }
        }
        let mut release = ReleaseOnDrop {
            buf: self,
            synced: false,
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            sync_and_retain_events(
                &mut release.buf.pending_events,
                release.buf.has_unsynced_backendless,
            )
        }));
        if let Ok(synced) = res {
            release.synced = synced;
        }
        drop(release);
        crate::device::resume_if_not_panicking(res.map(|_| ()));
    }
}

/// Typed, device-tagged GPU vector (`GpuVec<T>`).
#[derive(Debug)]
pub struct GpuVec<T: Pod> {
    buf: GpuBuffer,
    _ty: PhantomData<T>,
}

impl<T: Pod> GpuVec<T> {
    fn validate_layout() -> BoltResult<()> {
        if std::mem::size_of::<T>() == 0 {
            return Err(BoltError::InvalidArgument(
                "zero-sized types are not supported in GpuVec".into(),
            ));
        }
        if std::mem::align_of::<T>() > 64 {
            return Err(BoltError::InvalidArgument(format!(
                "type alignment {} exceeds GpuBuffer 64-byte alignment",
                std::mem::align_of::<T>()
            )));
        }
        Ok(())
    }

    pub fn zeros(ctx: &DeviceContext, len: usize) -> BoltResult<Self> {
        Self::validate_layout()?;
        let bytes = len
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| BoltError::InvalidArgument("byte size overflow".into()))?;
        Ok(Self {
            buf: GpuBuffer::alloc(ctx, bytes)?,
            _ty: PhantomData,
        })
    }

    pub fn from_slice(ctx: &DeviceContext, slice: &[T]) -> BoltResult<Self> {
        Self::validate_layout()?;
        Ok(Self {
            buf: GpuBuffer::from_bytes(ctx, bytemuck::cast_slice(slice))?,
            _ty: PhantomData,
        })
    }

    pub fn ctx_id(&self) -> DeviceContextId {
        self.buf.ctx_id()
    }

    pub fn len(&self) -> usize {
        self.buf.len() / std::mem::size_of::<T>()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn byte_len(&self) -> usize {
        self.buf.len()
    }

    /// Return the opaque driver handle returned by [`crate::device::DeviceBackend::alloc`].
    pub fn backend_handle(&self) -> u64 {
        self.buf.backend_handle()
    }

    /// Synchronize pending events and return a typed read-only view.
    ///
    /// Because this takes `&self`, completed events remain in `pending_events` until a
    /// `&mut self` method or `Drop` clears them.
    pub fn try_view(&self) -> BoltResult<GpuView<'_, T>> {
        let v = self.buf.try_view()?;
        Ok(GpuView {
            ctx_id: v.ctx_id,
            backend_handle: v.backend_handle,
            data: bytemuck::cast_slice(v.data),
            _marker: PhantomData,
        })
    }

    /// Infallible convenience wrapper over [`Self::try_view`]; swallows sync errors.
    /// Prefer [`Self::try_view`] in error-sensitive paths.
    pub fn view(&self) -> GpuView<'_, T> {
        let v = self.buf.view();
        GpuView {
            ctx_id: v.ctx_id,
            backend_handle: v.backend_handle,
            data: bytemuck::cast_slice(v.data),
            _marker: PhantomData,
        }
    }

    pub fn try_view_mut(&mut self) -> BoltResult<GpuViewMut<'_, T>> {
        sync_and_retain_events_result(
            &mut self.buf.pending_events,
            self.buf.has_unsynced_backendless,
        )?;
        Ok(self.buf.view_mut_unchecked())
    }

    /// Infallible convenience wrapper over [`Self::try_view_mut`]; swallows sync errors.
    /// Prefer [`Self::try_view_mut`] in error-sensitive paths.
    pub fn view_mut(&mut self) -> GpuViewMut<'_, T> {
        sync_and_retain_events(
            &mut self.buf.pending_events,
            self.buf.has_unsynced_backendless,
        );
        self.buf.view_mut_unchecked()
    }

    /// Synchronize pending events and copy elements to a host `Vec<T>`.
    ///
    /// Because this takes `&self`, completed events remain in `pending_events` until a
    /// `&mut self` method or `Drop` clears them.
    pub fn try_copy_to_vec(&self) -> BoltResult<Vec<T>> {
        self.buf.try_sync_pending_events()?;
        Ok(bytemuck::cast_slice(self.buf.as_bytes_slice()).to_vec())
    }

    /// Infallible convenience wrapper over [`Self::try_copy_to_vec`]; swallows sync errors.
    /// Prefer [`Self::try_copy_to_vec`] in error-sensitive paths.
    pub fn copy_to_vec(&self) -> Vec<T> {
        self.buf.sync_pending_events();
        bytemuck::cast_slice(self.buf.as_bytes_slice()).to_vec()
    }
}

/// Shared, lifetime-tracked read-only view into device memory.
#[derive(Debug, Clone, Copy)]
pub struct GpuView<'a, T: Pod> {
    ctx_id: DeviceContextId,
    backend_handle: u64,
    data: &'a [T],
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T: Pod> GpuView<'a, T> {
    pub fn ctx_id(&self) -> DeviceContextId {
        self.ctx_id
    }

    /// Return the opaque driver handle returned by [`crate::device::DeviceBackend::alloc`].
    pub fn backend_handle(&self) -> u64 {
        self.backend_handle
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[cfg(feature = "cuda-stub")]
    pub fn as_slice_stub(&self) -> &'a [T] {
        self.data
    }

    /// Reinterpret this view as raw bytes while preserving lifetime `'a` and `DeviceContextId`.
    pub fn as_bytes(&self) -> GpuView<'a, u8> {
        GpuView {
            ctx_id: self.ctx_id,
            backend_handle: self.backend_handle,
            data: bytemuck::cast_slice(self.data),
            _marker: PhantomData,
        }
    }
}

/// Exclusive, `!Send`, `!Sync`, `!Copy` mutable view into device memory.
///
/// Tracks pending [`CudaEvent`] completions so dropping the view after an async kernel
/// or DMA write synchronizes before subsequent host/device accesses observe it.
pub struct GpuViewMut<'a, T: Pod> {
    ctx_id: DeviceContextId,
    backend_handle: u64,
    data: &'a mut [T],
    pending_events: &'a mut Vec<PendingEvent>,
    has_unsynced_backendless: &'a mut bool,
    /// True for sub-borrows created by [`Self::as_bytes_mut`], whose `Drop` must
    /// not prematurely synchronize the parent view's pending events.
    is_reborrow: bool,
    // `*const ()` makes `GpuViewMut` `!Send` and `!Sync`, matching CUDA-Oxide's
    // strict non-aliasing contract across threads.
    _not_sync: PhantomData<*const ()>,
}

impl<'a, T: Pod> GpuViewMut<'a, T> {
    pub fn ctx_id(&self) -> DeviceContextId {
        self.ctx_id
    }

    /// Return the opaque driver handle returned by [`crate::device::DeviceBackend::alloc`].
    pub fn backend_handle(&self) -> u64 {
        self.backend_handle
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    #[cfg(feature = "cuda-stub")]
    pub fn as_mut_slice_stub(&mut self) -> &mut [T] {
        self.data
    }

    /// Synchronize prior pending events, bind `event` if incomplete, and return any prior sync error.
    ///
    /// Prior events whose synchronization fails are retained alongside `event` so
    /// subsequent views and `GpuBuffer::drop` continue to observe the incomplete work.
    /// Outside `cuda-stub`, only the newest backend-less event is retained in `pending_events`;
    /// if a distinct incomplete backend-less event is evicted, the buffer latches as
    /// unsynchronized (fail-closed) even if the newer event later completes.
    pub fn try_bind_event(&mut self, event: CudaEvent) -> BoltResult<()> {
        let res =
            sync_and_retain_events_result(self.pending_events, *self.has_unsynced_backendless);
        #[cfg(not(feature = "cuda-stub"))]
        let backendless_err = (!event.is_complete() && !event.has_backend()).then(|| {
            BoltError::Unsupported(
                "cannot bind incomplete backend-less CudaEvent outside cuda-stub".into(),
            )
        });
        *self.has_unsynced_backendless |= push_pending_event(self.pending_events, event);
        res?;
        #[cfg(not(feature = "cuda-stub"))]
        if let Some(err) = backendless_err {
            return Err(err);
        }
        Ok(())
    }

    /// Infallible convenience wrapper over [`Self::try_bind_event`]; swallows prior sync errors.
    /// Prefer [`Self::try_bind_event`] in error-sensitive paths.
    pub fn bind_event(&mut self, event: CudaEvent) {
        let _ = self.try_bind_event(event);
    }

    /// Reborrow as a byte view for raw DMA APIs (e.g., GPUDirect Storage).
    pub fn as_bytes_mut(&mut self) -> GpuViewMut<'_, u8> {
        GpuViewMut {
            ctx_id: self.ctx_id,
            backend_handle: self.backend_handle,
            data: bytemuck::cast_slice_mut(self.data),
            pending_events: self.pending_events,
            has_unsynced_backendless: self.has_unsynced_backendless,
            is_reborrow: true,
            _not_sync: PhantomData,
        }
    }
}

impl<T: Pod> Drop for GpuViewMut<'_, T> {
    fn drop(&mut self) {
        if !self.is_reborrow {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                sync_and_retain_events(self.pending_events, *self.has_unsynced_backendless);
            }));
            crate::device::resume_if_not_panicking(res);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceId;

    #[derive(Debug)]
    struct TestNoopBackend;

    impl crate::device::DeviceBackend for TestNoopBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            Ok(())
        }
    }

    fn test_ctx(device: u32, capacity: usize) -> Arc<DeviceContext> {
        DeviceContext::with_backend(
            DeviceId(device),
            capacity,
            "sm_90",
            Arc::new(TestNoopBackend),
        )
    }

    #[test]
    fn from_bytes_zeros_unused_bucket_tail_on_pooled_reuse() {
        let ctx = test_ctx(0, 4096);
        let dirty = GpuBuffer::from_bytes(&ctx, &[0xAAu8; 64]).unwrap();
        drop(dirty);

        let reused = GpuBuffer::from_bytes(&ctx, &[0x55u8; 10]).unwrap();
        assert_eq!(ctx.pool().reuse_count(), 1);
        let raw = bytemuck::cast_slice::<AlignedBlock, u8>(&reused.blocks);
        assert_eq!(&raw[..10], &[0x55u8; 10]);
        assert!(
            raw[10..reused.allocated_bucket].iter().all(|&b| b == 0),
            "stale tenant bytes lingered in pooled bucket tail"
        );
    }

    #[test]
    fn zero_pool_tail_policy_controls_pooled_tail_zeroing() {
        let ctx = test_ctx(0, 4096);
        assert!(ctx.zero_pool_tail());

        // Disabling zero_pool_tail skips tail zeroing on pooled reuse.
        ctx.set_zero_pool_tail(false);
        assert!(!ctx.zero_pool_tail());
        let dirty = GpuBuffer::from_bytes(&ctx, &[0xABu8; 64]).unwrap();
        drop(dirty);

        let reused_unzeroed = GpuBuffer::from_bytes(&ctx, &[0x11u8; 10]).unwrap();
        assert_eq!(ctx.pool().reuse_count(), 1);
        let raw = bytemuck::cast_slice::<AlignedBlock, u8>(&reused_unzeroed.blocks);
        assert_eq!(&raw[..10], &[0x11u8; 10]);
        assert!(raw[10..reused_unzeroed.allocated_bucket]
            .iter()
            .all(|&b| b == 0xAB));
        drop(reused_unzeroed);

        // Re-enabling zero_pool_tail zeros the unused tail again.
        ctx.set_zero_pool_tail(true);
        assert!(ctx.zero_pool_tail());
        let reused_zeroed = GpuBuffer::from_bytes(&ctx, &[0x22u8; 10]).unwrap();
        let raw = bytemuck::cast_slice::<AlignedBlock, u8>(&reused_zeroed.blocks);
        assert_eq!(&raw[..10], &[0x22u8; 10]);
        assert!(raw[10..reused_zeroed.allocated_bucket]
            .iter()
            .all(|&b| b == 0));
    }

    #[test]
    fn bind_event_deduplicates_failed_events_per_stream() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct AlwaysFailSync {
            fail: AtomicBool,
        }

        impl DeviceBackend for AlwaysFailSync {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.fail.load(Ordering::Acquire) {
                    return Err(BoltError::HardwareFault {
                        device: device.0,
                        message: "permanent stream fault".into(),
                    });
                }
                Ok(())
            }
        }

        let backend = Arc::new(AlwaysFailSync {
            fail: AtomicBool::new(true),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
        let s1 = ctx.create_stream(StreamPriority::High);
        let s2 = ctx.create_stream(StreamPriority::Normal);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();

        let mut last_id = 0;
        {
            let mut vm = buf.view_mut();
            for _ in 0..100 {
                let ev = s1.record_event();
                last_id = ev.id();
                vm.bind_event(ev);
            }
        }
        assert_eq!(buf.pending_events.len(), 1);
        assert_eq!(buf.pending_events[0].id(), last_id);

        // A second distinct failing stream gets its own slot.
        {
            let mut vm = buf.view_mut();
            vm.bind_event(s2.record_event());
        }
        assert_eq!(buf.pending_events.len(), 2);

        backend.fail.store(false, Ordering::Release);
        assert!(buf.try_view().is_ok());
    }

    #[test]
    fn bind_event_does_not_downgrade_newer_same_stream_event() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct ToggleFailSync {
            fail: AtomicBool,
        }

        impl DeviceBackend for ToggleFailSync {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.fail.load(Ordering::Acquire) {
                    return Err(BoltError::HardwareFault {
                        device: device.0,
                        message: "stream fault".into(),
                    });
                }
                Ok(())
            }
        }

        let backend = Arc::new(ToggleFailSync {
            fail: AtomicBool::new(true),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
        let stream = ctx.create_stream(StreamPriority::High);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();

        let ev_old = stream.record_event();
        let ev_new = stream.record_event();
        assert!(ev_new.id() > ev_old.id());
        {
            let mut vm = buf.view_mut();
            vm.bind_event(ev_new.clone());
            vm.bind_event(ev_old.clone());
        }
        assert_eq!(buf.pending_events.len(), 1);
        assert_eq!(buf.pending_events[0].id(), ev_new.id());

        // Completing the older event must not allow pool reuse while the newer event is incomplete.
        ev_old.mark_complete();
        drop(buf);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn try_accessors_propagate_sync_fault_and_retain_event() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicBool, Ordering};

        #[derive(Debug)]
        struct ToggleFailSync {
            fail: AtomicBool,
        }

        impl DeviceBackend for ToggleFailSync {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.fail.load(Ordering::Acquire) {
                    return Err(BoltError::HardwareFault {
                        device: device.0,
                        message: "injected sync fault".into(),
                    });
                }
                Ok(())
            }
        }

        let backend = Arc::new(ToggleFailSync {
            fail: AtomicBool::new(true),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
        let stream = ctx.create_stream(StreamPriority::High);

        let mut buf = GpuBuffer::from_bytes(&ctx, &[1, 2, 3, 4]).unwrap();
        let ev_buf = stream.record_event();
        {
            let mut vm = buf.view_mut();
            vm.bind_event(ev_buf.clone());
        }
        assert!(matches!(
            buf.try_view(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(matches!(
            buf.try_view_mut(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(matches!(
            buf.try_copy_to_host(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(!ev_buf.is_complete());
        assert_eq!(buf.pending_events.len(), 1);

        let mut gv = GpuVec::<u32>::from_slice(&ctx, &[10, 20]).unwrap();
        let ev_vec = stream.record_event();
        {
            let mut vm = gv.view_mut();
            vm.bind_event(ev_vec.clone());
        }
        assert!(matches!(
            gv.try_view(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(matches!(
            gv.try_view_mut(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(matches!(
            gv.try_copy_to_vec(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));
        assert!(!ev_vec.is_complete());
        assert_eq!(gv.buf.pending_events.len(), 1);

        // Once backend recovers, every try_* method succeeds and clears retained events.
        backend.fail.store(false, Ordering::Release);
        assert_eq!(buf.try_copy_to_host().unwrap(), vec![1, 2, 3, 4]);
        assert!(buf.try_view().is_ok());
        assert!(buf.try_view_mut().is_ok());
        assert!(ev_buf.is_complete());
        assert!(buf.pending_events.is_empty());

        assert_eq!(gv.try_copy_to_vec().unwrap(), vec![10, 20]);
        assert!(gv.try_view().is_ok());
        assert!(gv.try_view_mut().is_ok());
        assert!(ev_vec.is_complete());
        assert!(gv.buf.pending_events.is_empty());

        // Verify try_bind_event surfaces prior sync fault while still retaining the new event.
        let s2 = ctx.create_stream(StreamPriority::Normal);
        let mut buf2 = GpuBuffer::from_bytes(&ctx, &[5, 6]).unwrap();
        backend.fail.store(true, Ordering::Release);
        let ev_prior = stream.record_event();
        let ev_new = s2.record_event();
        {
            let mut vm = buf2.view_mut();
            vm.try_bind_event(ev_prior.clone()).unwrap();
            assert!(matches!(
                vm.try_bind_event(ev_new.clone()),
                Err(BoltError::HardwareFault { device: 0, .. })
            ));
        }
        assert_eq!(buf2.pending_events.len(), 2);
        assert!(!ev_prior.is_complete());
        assert!(!ev_new.is_complete());
        assert!(matches!(
            buf2.try_into_bytes(),
            Err(BoltError::HardwareFault { device: 0, .. })
        ));

        // Healthy try_into_bytes succeeds once backend is healthy.
        backend.fail.store(false, Ordering::Release);
        let buf3 = GpuBuffer::from_bytes(&ctx, &[9, 8, 7]).unwrap();
        assert_eq!(buf3.try_into_bytes().unwrap(), vec![9, 8, 7]);
    }

    #[test]
    fn push_pending_event_deduplicates_backendless_events_keeping_newest() {
        let ctx = DeviceContext::new(DeviceId(0), 1024, "sm_90");
        let mut pending = Vec::new();
        let ev1 = CudaEvent::new(ctx.id());
        let ev2 = CudaEvent::new(ctx.id());
        let ev3 = CudaEvent::new(ctx.id());
        assert!(ev1.id() < ev2.id() && ev2.id() < ev3.id());

        push_pending_event(&mut pending, ev2.clone());
        push_pending_event(&mut pending, ev3.clone());
        // Older backend-less event must not downgrade the newer one.
        push_pending_event(&mut pending, ev1);

        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id(), ev3.id());
    }

    #[test]
    fn try_bind_event_backendless_respects_cuda_stub_feature() {
        let ctx = test_ctx(0, 1024);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();

        // Already-completed backend-less event is accepted under all feature configs.
        let done = CudaEvent::new(ctx.id());
        done.mark_complete();
        assert!(buf.view_mut().try_bind_event(done).is_ok());
        assert!(buf.pending_events.is_empty());

        #[cfg(feature = "cuda-stub")]
        {
            let mut vm = buf.view_mut();
            let ev = CudaEvent::new(ctx.id());
            let last_id = ev.id();
            assert!(vm.try_bind_event(ev).is_ok());
            assert_eq!(last_id, vm.pending_events[0].id());
        }
        #[cfg(not(feature = "cuda-stub"))]
        {
            let mut last_id = 0;
            {
                let mut vm = buf.view_mut();
                for _ in 0..10 {
                    let ev = CudaEvent::new(ctx.id());
                    last_id = ev.id();
                    assert!(matches!(
                        vm.try_bind_event(ev),
                        Err(BoltError::Unsupported(_))
                    ));
                }
            }
            assert_eq!(buf.pending_events.len(), 1);
            assert_eq!(buf.pending_events[0].id(), last_id);

            // Infallible bind_event stays bounded and fail-closed on Drop.
            {
                let mut vm = buf.view_mut();
                for _ in 0..10 {
                    let ev = CudaEvent::new(ctx.id());
                    last_id = ev.id();
                    vm.bind_event(ev);
                }
            }
            assert_eq!(buf.pending_events.len(), 1);
            assert_eq!(buf.pending_events[0].id(), last_id);
            drop(buf);
            assert_eq!(ctx.pool().pooled_bytes(), 0);
            assert_eq!(ctx.pool().allocated_bytes(), 0);
        }
    }

    #[test]
    fn try_bind_event_prior_sync_fault_takes_precedence_over_backendless_error() {
        use crate::device::{DeviceBackend, StreamPriority};

        #[derive(Debug)]
        struct AlwaysFailSync;

        impl DeviceBackend for AlwaysFailSync {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "prior sync fault".into(),
                })
            }
        }

        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", Arc::new(AlwaysFailSync));
        let stream = ctx.create_stream(StreamPriority::Normal);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();
        let ev_prior = stream.record_event();
        let ev_backendless = CudaEvent::new(ctx.id());

        {
            let mut vm = buf.view_mut();
            vm.try_bind_event(ev_prior.clone()).unwrap();
            assert!(matches!(
                vm.try_bind_event(ev_backendless.clone()),
                Err(BoltError::HardwareFault { device: 0, .. })
            ));
            assert_eq!(vm.pending_events.len(), 2);
            assert!(!ev_prior.is_complete());
            assert!(!ev_backendless.is_complete());
        }

        #[cfg(not(feature = "cuda-stub"))]
        {
            assert_eq!(buf.pending_events.len(), 2);
            assert!(!ev_backendless.is_complete());
        }
        #[cfg(feature = "cuda-stub")]
        {
            assert_eq!(buf.pending_events.len(), 1);
            assert!(ev_backendless.is_complete());
        }
        assert!(!ev_prior.is_complete());
        drop(buf);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn gpu_buffer_drop_releases_unsynchronized_when_sync_panics() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Debug)]
        struct PanicOnSyncBackend {
            panic_sync: AtomicBool,
            free_calls: AtomicUsize,
            unsync_free_calls: AtomicUsize,
        }

        impl DeviceBackend for PanicOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(7)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.free_calls.fetch_add(1, Ordering::Relaxed);
            }

            fn free_unsynchronized(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.unsync_free_calls.fetch_add(1, Ordering::Relaxed);
            }

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.panic_sync.load(Ordering::Acquire) {
                    panic!("injected synchronize_stream panic in Drop");
                }
                Ok(())
            }
        }

        let backend = Arc::new(PanicOnSyncBackend {
            panic_sync: AtomicBool::new(true),
            free_calls: AtomicUsize::new(0),
            unsync_free_calls: AtomicUsize::new(0),
        });
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend.clone());
        let stream = ctx.create_stream(StreamPriority::Normal);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();
        let ev = stream.record_event();
        {
            let mut vm = buf.view_mut();
            vm.bind_event(ev);
            // Leave the event incomplete until GpuBuffer::drop runs.
            std::mem::forget(vm);
        }

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            drop(buf);
        }));
        assert!(
            res.is_err(),
            "synchronize_stream panic must still propagate"
        );
        assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn gpu_view_mut_and_buffer_drop_do_not_abort_on_sync_panic() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug, Default)]
        struct AlwaysPanicSyncBackend {
            sync_calls: AtomicUsize,
            free_calls: AtomicUsize,
            unsync_free_calls: AtomicUsize,
        }

        impl DeviceBackend for AlwaysPanicSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(9)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.free_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn free_unsynchronized(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.unsync_free_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.sync_calls.fetch_add(1, Ordering::Relaxed);
                panic!("always-panicking synchronize_stream");
            }
        }

        // 1. GpuViewMut::drop panics normally, then GpuBuffer::drop runs while unwinding.
        let backend = Arc::new(AlwaysPanicSyncBackend::default());
        let ctx = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend.clone());
        let stream = ctx.create_stream(StreamPriority::Normal);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();
            let ev = stream.record_event();
            {
                let mut vm = buf.view_mut();
                vm.bind_event(ev);
            }
        }));
        assert!(res.is_err());
        assert_eq!(backend.sync_calls.load(Ordering::Relaxed), 2);
        assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);

        // 2. GpuBuffer::drop panics during an unrelated active unwind without aborting.
        let backend2 = Arc::new(AlwaysPanicSyncBackend::default());
        let ctx2 = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", backend2.clone());
        let stream2 = ctx2.create_stream(StreamPriority::Normal);
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut buf = GpuBuffer::alloc(&ctx2, 128).unwrap();
            let ev = stream2.record_event();
            let mut vm = buf.view_mut();
            vm.bind_event(ev);
            std::mem::forget(vm);
            panic!("original unwind");
        }));
        assert!(res2.is_err());
        assert_eq!(backend2.sync_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend2.unsync_free_calls.load(Ordering::Relaxed), 1);
        assert_eq!(backend2.free_calls.load(Ordering::Relaxed), 0);
        assert_eq!(ctx2.pool().pooled_bytes(), 0);
        assert_eq!(ctx2.pool().allocated_bytes(), 0);
    }

    #[cfg(not(feature = "cuda-stub"))]
    #[test]
    fn evicting_incomplete_backendless_event_stays_unsynchronized() {
        let ctx = test_ctx(0, 1024);
        let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();
        let ev1 = CudaEvent::new(ctx.id());
        let ev2 = CudaEvent::new(ctx.id());

        {
            let mut vm = buf.view_mut();
            assert!(matches!(
                vm.try_bind_event(ev1.clone()),
                Err(BoltError::Unsupported(_))
            ));
            // Evicts incomplete backend-less ev1 in favor of newer ev2.
            assert!(matches!(
                vm.try_bind_event(ev2.clone()),
                Err(BoltError::Unsupported(_))
            ));
        }

        // Completing ev2 alone must NOT excuse the evicted incomplete ev1.
        ev2.mark_complete();
        assert!(
            matches!(buf.try_view(), Err(BoltError::Unsupported(_))),
            "try_view must stay fail-closed after evicting incomplete backend-less ev1"
        );
        assert!(
            matches!(buf.try_view_mut(), Err(BoltError::Unsupported(_))),
            "try_view_mut must stay fail-closed after evicting incomplete backend-less ev1"
        );
        assert!(
            matches!(buf.try_copy_to_host(), Err(BoltError::Unsupported(_))),
            "try_copy_to_host must stay fail-closed after evicting incomplete backend-less ev1"
        );
        drop(buf);
        assert_eq!(ctx.pool().pooled_bytes(), 0);
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }

    #[test]
    fn push_pending_event_replaces_completed_event_with_older_incomplete() {
        let ctx = test_ctx(0, 1024);

        // Backend-less: ev2 completes before older ev1 is pushed; ev1 must not be dropped
        // and must not falsely latch has_unsynced_backendless.
        let mut pending = Vec::new();
        let ev1 = CudaEvent::new(ctx.id());
        let ev2 = CudaEvent::new(ctx.id());
        assert!(ev1.id() < ev2.id());
        assert!(!push_pending_event(&mut pending, ev2.clone()));
        ev2.mark_complete();
        assert!(!push_pending_event(&mut pending, ev1.clone()));
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id(), ev1.id());

        // Same-stream: ev2 marked complete before older ev1 is pushed; ev1 must be retained
        // so buffer drop synchronizes/observes ev1 instead of silently pooling.
        let stream = ctx.create_stream(crate::device::StreamPriority::Normal);
        let mut stream_pending = Vec::new();
        let s1 = stream.record_event();
        let s2 = stream.record_event();
        assert!(s1.id() < s2.id());
        assert!(!push_pending_event(&mut stream_pending, s2.clone()));
        s2.mark_complete();
        assert!(!push_pending_event(&mut stream_pending, s1.clone()));
        assert_eq!(stream_pending.len(), 1);
        assert_eq!(stream_pending[0].id(), s1.id());
    }

    #[test]
    fn same_stream_coalescing_requires_watermark_on_mark_complete() {
        use crate::device::{DeviceBackend, StreamPriority};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug, Default)]
        struct FaultBackend {
            free_calls: AtomicUsize,
            unsync_free_calls: AtomicUsize,
        }

        impl DeviceBackend for FaultBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.free_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn free_unsynchronized(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
                self.unsync_free_calls.fetch_add(1, Ordering::Relaxed);
            }
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "stream fault".into(),
                })
            }
        }

        for reverse in [false, true] {
            let backend = Arc::new(FaultBackend::default());
            let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
            let stream = ctx.create_stream(StreamPriority::Normal);
            let mut buf = GpuBuffer::alloc(&ctx, 128).unwrap();
            let ev1 = stream.record_event();
            let ev2 = stream.record_event();
            assert!(ev1.id() < ev2.id());
            {
                let mut vm = buf.view_mut();
                if reverse {
                    vm.bind_event(ev2.clone());
                    vm.bind_event(ev1.clone());
                } else {
                    vm.bind_event(ev1.clone());
                    vm.bind_event(ev2.clone());
                }
            }
            assert_eq!(buf.pending_events.len(), 1);
            assert_eq!(buf.pending_events[0].id(), ev2.id());
            assert!(buf.pending_events[0].requires_watermark);

            ev2.mark_complete();
            assert!(!ev1.is_complete());
            assert!(matches!(
                buf.try_view(),
                Err(BoltError::HardwareFault { device: 0, .. })
            ));
            assert!(matches!(
                buf.try_view_mut(),
                Err(BoltError::HardwareFault { device: 0, .. })
            ));
            assert!(matches!(
                buf.try_copy_to_host(),
                Err(BoltError::HardwareFault { device: 0, .. })
            ));
            drop(buf);
            assert_eq!(backend.unsync_free_calls.load(Ordering::Relaxed), 1);
            assert_eq!(backend.free_calls.load(Ordering::Relaxed), 0);
            assert_eq!(ctx.pool().pooled_bytes(), 0);
            assert_eq!(ctx.pool().allocated_bytes(), 0);
        }
    }

    #[test]
    fn backend_handle_propagates_and_fresh_from_bytes_tail_is_zero() {
        use std::sync::atomic::{AtomicU64, Ordering};

        #[derive(Debug, Default)]
        struct FixedHandleBackend {
            next: AtomicU64,
        }

        impl crate::device::DeviceBackend for FixedHandleBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(self.next.fetch_add(1, Ordering::Relaxed) + 0xBEEF)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let ctx = DeviceContext::with_backend(
            DeviceId(0),
            4096,
            "sm_90",
            Arc::new(FixedHandleBackend::default()),
        );
        ctx.set_zero_pool_tail(false);

        let mut buf = GpuBuffer::from_bytes(&ctx, &[0x77u8; 10]).unwrap();
        assert_eq!(buf.backend_handle(), 0xBEEF);
        assert_eq!(buf.view().backend_handle(), 0xBEEF);
        assert_eq!(buf.view().as_bytes().backend_handle(), 0xBEEF);
        {
            let mut vm = buf.view_mut();
            assert_eq!(vm.backend_handle(), 0xBEEF);
            assert_eq!(vm.as_bytes_mut().backend_handle(), 0xBEEF);
        }
        // Fresh allocation starts zero-filled even when `zero_pool_tail` is false.
        let raw = bytemuck::cast_slice::<AlignedBlock, u8>(&buf.blocks);
        assert_eq!(&raw[..10], &[0x77u8; 10]);
        assert!(raw[10..buf.allocated_bucket].iter().all(|&b| b == 0));

        let mut gv = GpuVec::<u32>::from_slice(&ctx, &[1, 2, 3]).unwrap();
        assert_eq!(gv.backend_handle(), 0xBEF0);
        assert_eq!(gv.view().backend_handle(), 0xBEF0);
        assert_eq!(gv.try_view().unwrap().backend_handle(), 0xBEF0);
        assert_eq!(gv.view_mut().backend_handle(), 0xBEF0);
    }
}
