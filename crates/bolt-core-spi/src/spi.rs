// SPDX-License-Identifier: Apache-2.0

//! The seven stable Open-Core extension SPI traits defining the licensing and extension boundary (see `docs/ARCHITECTURE.md`).
//!
//! Repo 1 (`Apache-2.0`) exposes these traits; Repo 2 (`BSL-1.1`) implements and
//! injects them via `EngineBuilder` / `EnterpriseEngineBuilder`.

use std::sync::Arc;

use crate::device::DeviceId;
use crate::error::BoltResult;
use crate::memory::{GpuBuffer, GpuView, GpuViewMut};
use crate::plan::{
    AuditRecord, ClusterTopology, DistributedExecutionPlan, LogicalPlan, QueryId,
    QueryMemoryContext, RawDeviceAllocation, ReservationPermit, ResolvedTableHandle,
    SessionContext, SnapshotId, StageId, TableIdent, TableTransaction, TenantId,
};

/// 1. Multi-Context & Tiered Memory Allocator Hook.
///
/// Implementations must validate `device`, `handle_id`/`permit_id`, and `tenant`
/// ownership server-side before releasing or crediting resources so callers cannot
/// release another tenant's allocation or double-credit capacity.
pub trait DeviceAllocatorSpi: Send + Sync {
    fn allocate(
        &self,
        device: DeviceId,
        bytes: usize,
        align: usize,
        tenant: TenantId,
    ) -> BoltResult<RawDeviceAllocation>;

    fn reserve_or_spill(
        &self,
        device: DeviceId,
        needed_bytes: usize,
        ctx: &QueryMemoryContext,
    ) -> BoltResult<ReservationPermit>;

    fn release_allocation(&self, alloc: RawDeviceAllocation);

    fn release_reservation(&self, permit: ReservationPermit);

    /// Allocate and wrap the handle in a [`ScopedDeviceAllocation`] that automatically
    /// calls [`Self::release_allocation`] on drop or unwind.
    ///
    /// Bounded by `Self: Sized` so `DeviceAllocatorSpi` stays dyn-compatible; for
    /// `&dyn DeviceAllocatorSpi`, use [`ScopedDeviceAllocation::new`].
    fn allocate_scoped(
        &self,
        device: DeviceId,
        bytes: usize,
        align: usize,
        tenant: TenantId,
    ) -> BoltResult<ScopedDeviceAllocation<'_, Self>>
    where
        Self: Sized,
    {
        Ok(ScopedDeviceAllocation::new(
            self,
            self.allocate(device, bytes, align, tenant)?,
        ))
    }

    /// Reserve or spill and wrap the permit in a [`ScopedReservationPermit`] that
    /// automatically calls [`Self::release_reservation`] on drop or unwind.
    ///
    /// Bounded by `Self: Sized` so `DeviceAllocatorSpi` stays dyn-compatible; for
    /// `&dyn DeviceAllocatorSpi`, use [`ScopedReservationPermit::new`].
    fn reserve_or_spill_scoped(
        &self,
        device: DeviceId,
        needed_bytes: usize,
        ctx: &QueryMemoryContext,
    ) -> BoltResult<ScopedReservationPermit<'_, Self>>
    where
        Self: Sized,
    {
        Ok(ScopedReservationPermit::new(
            self,
            self.reserve_or_spill(device, needed_bytes, ctx)?,
        ))
    }
}

/// RAII guard releasing a [`RawDeviceAllocation`] via [`DeviceAllocatorSpi::release_allocation`]
/// when dropped or unwound, unless disarmed via [`Self::into_inner`].
#[must_use]
pub struct ScopedDeviceAllocation<'a, A: DeviceAllocatorSpi + ?Sized> {
    allocator: &'a A,
    inner: Option<RawDeviceAllocation>,
}

impl<'a, A: DeviceAllocatorSpi + ?Sized> ScopedDeviceAllocation<'a, A> {
    pub fn new(allocator: &'a A, alloc: RawDeviceAllocation) -> Self {
        Self {
            allocator,
            inner: Some(alloc),
        }
    }

    pub fn allocation(&self) -> &RawDeviceAllocation {
        self.inner
            .as_ref()
            .expect("ScopedDeviceAllocation inner present until consumed")
    }

    pub fn into_inner(mut self) -> RawDeviceAllocation {
        self.inner
            .take()
            .expect("ScopedDeviceAllocation inner present until consumed")
    }

    pub fn release(mut self) {
        if let Some(alloc) = self.inner.take() {
            self.allocator.release_allocation(alloc);
        }
    }
}

impl<A: DeviceAllocatorSpi + ?Sized> Drop for ScopedDeviceAllocation<'_, A> {
    fn drop(&mut self) {
        if let Some(alloc) = self.inner.take() {
            self.allocator.release_allocation(alloc);
        }
    }
}

impl<A: DeviceAllocatorSpi + ?Sized> std::fmt::Debug for ScopedDeviceAllocation<'_, A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopedDeviceAllocation")
            .field("inner", &self.inner)
            .finish()
    }
}

/// RAII guard releasing a [`ReservationPermit`] via [`DeviceAllocatorSpi::release_reservation`]
/// when dropped or unwound, unless disarmed via [`Self::into_inner`].
#[must_use]
pub struct ScopedReservationPermit<'a, A: DeviceAllocatorSpi + ?Sized> {
    allocator: &'a A,
    inner: Option<ReservationPermit>,
}

impl<'a, A: DeviceAllocatorSpi + ?Sized> ScopedReservationPermit<'a, A> {
    pub fn new(allocator: &'a A, permit: ReservationPermit) -> Self {
        Self {
            allocator,
            inner: Some(permit),
        }
    }

    pub fn permit(&self) -> &ReservationPermit {
        self.inner
            .as_ref()
            .expect("ScopedReservationPermit inner present until consumed")
    }

    pub fn into_inner(mut self) -> ReservationPermit {
        self.inner
            .take()
            .expect("ScopedReservationPermit inner present until consumed")
    }

    pub fn release(mut self) {
        if let Some(permit) = self.inner.take() {
            self.allocator.release_reservation(permit);
        }
    }
}

impl<A: DeviceAllocatorSpi + ?Sized> Drop for ScopedReservationPermit<'_, A> {
    fn drop(&mut self) {
        if let Some(permit) = self.inner.take() {
            self.allocator.release_reservation(permit);
        }
    }
}

impl<A: DeviceAllocatorSpi + ?Sized> std::fmt::Debug for ScopedReservationPermit<'_, A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScopedReservationPermit")
            .field("inner", &self.inner)
            .finish()
    }
}

/// 2. Logical Plan Rewrite & Security Policy Injection.
pub trait SecurityAndGovernanceHook: Send + Sync {
    fn authorize_and_rewrite(
        &self,
        session: &SessionContext,
        plan: LogicalPlan,
    ) -> BoltResult<LogicalPlan>;

    fn record_audit_event(&self, event: AuditRecord) -> BoltResult<()>;
}

/// 3. Distributed & Multi-GPU Physical Planner Extension.
pub trait PhysicalPlannerSpi: Send + Sync {
    fn plan_distributed(
        &self,
        logical: &LogicalPlan,
        cluster: &ClusterTopology,
    ) -> BoltResult<Option<Arc<dyn DistributedExecutionPlan>>>;
}

/// 4. Inter-GPU & Inter-Node Zero-Copy Shuffle Transport.
#[async_trait::async_trait]
pub trait ShuffleTransportSpi: Send + Sync {
    async fn exchange_partitions(
        &self,
        stage_id: StageId,
        partition_id: u32,
        view: GpuView<'_, u8>,
    ) -> BoltResult<GpuBuffer>;
}

/// 5. Storage Direct-DMA & Persistent Cache Hook.
///
/// Uses `?Send` because [`GpuViewMut`] is intentionally `!Send` to uphold
/// CUDA-Oxide's non-aliasing guarantee across threads.
#[async_trait::async_trait(?Send)]
pub trait DirectStorageSpi: Send + Sync {
    async fn read_range_to_vram(
        &self,
        uri: &str,
        offset: u64,
        len: usize,
        dst: GpuViewMut<'_, u8>,
    ) -> BoltResult<usize>;
}

/// 6. Enterprise Catalog Provider.
#[async_trait::async_trait]
pub trait CatalogProviderSpi: Send + Sync {
    async fn resolve_table(
        &self,
        ident: &TableIdent,
        session: &SessionContext,
    ) -> BoltResult<ResolvedTableHandle>;

    async fn commit_transaction(&self, tx: TableTransaction) -> BoltResult<SnapshotId>;
}

/// 7. Kernel & Engine Profiler Sink.
pub trait KernelProfilerSpi: Send + Sync {
    fn on_ptx_compiled(&self, spec_hash: u64, ptx_bytes: usize, compile_ns: u64, cache_hit: bool);

    /// Query-scoped variant of [`Self::on_ptx_compiled`], defaulting to the
    /// legacy untagged hook for backward compatibility with existing sinks.
    fn on_ptx_compiled_for_query(
        &self,
        _query_id: QueryId,
        spec_hash: u64,
        ptx_bytes: usize,
        compile_ns: u64,
        cache_hit: bool,
    ) {
        self.on_ptx_compiled(spec_hash, ptx_bytes, compile_ns, cache_hit);
    }

    fn on_kernel_launched(
        &self,
        query_id: QueryId,
        spec_hash: u64,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        elapsed_ns: u64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::ExecutionTier;
    use crate::error::BoltError;
    use parking_lot::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Default)]
    struct TrackingAllocator {
        next_id: AtomicU64,
        released_allocs: Mutex<Vec<u64>>,
        released_permits: Mutex<Vec<u64>>,
    }

    impl DeviceAllocatorSpi for TrackingAllocator {
        fn allocate(
            &self,
            device: DeviceId,
            bytes: usize,
            align: usize,
            tenant: TenantId,
        ) -> BoltResult<RawDeviceAllocation> {
            Ok(RawDeviceAllocation {
                device,
                bytes,
                align,
                tenant,
                handle_id: self.next_id.fetch_add(1, Ordering::Relaxed) + 1,
            })
        }

        fn reserve_or_spill(
            &self,
            device: DeviceId,
            needed_bytes: usize,
            ctx: &QueryMemoryContext,
        ) -> BoltResult<ReservationPermit> {
            Ok(ReservationPermit {
                permit_id: self.next_id.fetch_add(1, Ordering::Relaxed) + 1,
                device,
                tenant: ctx.tenant_id,
                reserved_bytes: needed_bytes,
                vram_bytes: needed_bytes,
                spilled_bytes: 0,
                tier: ExecutionTier::Gpu,
            })
        }

        fn release_allocation(&self, alloc: RawDeviceAllocation) {
            self.released_allocs.lock().push(alloc.handle_id);
        }

        fn release_reservation(&self, permit: ReservationPermit) {
            self.released_permits.lock().push(permit.permit_id);
        }
    }

    #[test]
    fn scoped_allocation_and_permit_auto_release_on_drop_error_and_unwind() {
        let alloc = TrackingAllocator::default();
        let ctx = QueryMemoryContext {
            query_id: QueryId(1),
            tenant_id: TenantId(7),
            operator_name: "hash_join".into(),
            spillable: true,
        };

        // Early `?` / error return releases both guards automatically.
        let err: BoltResult<()> = (|| {
            let a = alloc.allocate_scoped(DeviceId(0), 256, 64, ctx.tenant_id)?;
            let p = alloc.reserve_or_spill_scoped(DeviceId(0), 512, &ctx)?;
            assert_eq!(a.allocation().bytes, 256);
            assert_eq!(p.permit().reserved_bytes, 512);
            Err(BoltError::InvalidArgument("early fail".into()))
        })();
        assert!(err.is_err());
        assert_eq!(*alloc.released_allocs.lock(), vec![1]);
        assert_eq!(*alloc.released_permits.lock(), vec![2]);

        // Unwind releases both guards automatically (also exercises `&dyn DeviceAllocatorSpi`).
        let dyn_alloc: &dyn DeviceAllocatorSpi = &alloc;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _a = ScopedDeviceAllocation::new(
                dyn_alloc,
                dyn_alloc
                    .allocate(DeviceId(0), 128, 64, ctx.tenant_id)
                    .unwrap(),
            );
            let _p = ScopedReservationPermit::new(
                dyn_alloc,
                dyn_alloc.reserve_or_spill(DeviceId(0), 128, &ctx).unwrap(),
            );
            panic!("boom");
        }));
        assert!(res.is_err());
        assert_eq!(*alloc.released_allocs.lock(), vec![1, 3]);
        assert_eq!(*alloc.released_permits.lock(), vec![2, 4]);

        // Explicit `.release()` releases once.
        alloc
            .allocate_scoped(DeviceId(0), 64, 64, ctx.tenant_id)
            .unwrap()
            .release();
        alloc
            .reserve_or_spill_scoped(DeviceId(0), 64, &ctx)
            .unwrap()
            .release();
        assert_eq!(*alloc.released_allocs.lock(), vec![1, 3, 5]);
        assert_eq!(*alloc.released_permits.lock(), vec![2, 4, 6]);

        // `.into_inner()` disarms auto-release until explicitly released by caller.
        let raw_a = alloc
            .allocate_scoped(DeviceId(0), 64, 64, ctx.tenant_id)
            .unwrap()
            .into_inner();
        let raw_p = alloc
            .reserve_or_spill_scoped(DeviceId(0), 64, &ctx)
            .unwrap()
            .into_inner();
        assert_eq!(*alloc.released_allocs.lock(), vec![1, 3, 5]);
        assert_eq!(*alloc.released_permits.lock(), vec![2, 4, 6]);
        alloc.release_allocation(raw_a);
        alloc.release_reservation(raw_p);
        assert_eq!(*alloc.released_allocs.lock(), vec![1, 3, 5, 7]);
        assert_eq!(*alloc.released_permits.lock(), vec![2, 4, 6, 8]);
    }
}
