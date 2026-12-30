// SPDX-License-Identifier: Apache-2.0

use bolt_core_spi::{
    ptx_cache_key, validate_kernel_view_context, BoltError, BoltResult, DeviceBackend,
    DeviceContext, DeviceId, GpuVec, PeerAccessibleToken, StreamPriority,
};
use std::sync::{Arc, OnceLock};

#[derive(Debug)]
struct TestNoopBackend;

impl DeviceBackend for TestNoopBackend {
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
}

fn test_ctx(device: DeviceId, capacity_bytes: usize, arch: &str) -> Arc<DeviceContext> {
    static SHARED: OnceLock<Arc<dyn DeviceBackend>> = OnceLock::new();
    let backend = Arc::clone(SHARED.get_or_init(|| Arc::new(TestNoopBackend)));
    DeviceContext::with_backend(device, capacity_bytes, arch, backend)
}

#[test]
fn four_concurrent_device_contexts_isolated() {
    let ctxs: Vec<_> = (0..4)
        .map(|ord| test_ctx(DeviceId(ord), 16 * 1024 * 1024, "sm_89"))
        .collect();

    // Every context has a unique non-forgable id and independent pool.
    for i in 0..4 {
        for j in (i + 1)..4 {
            assert_ne!(ctxs[i].id(), ctxs[j].id());
        }
    }

    let mut bufs = Vec::new();
    for (i, ctx) in ctxs.iter().enumerate() {
        let data = vec![i as i64; 1024];
        let vec = GpuVec::from_slice(ctx, &data).expect("alloc in own context");
        assert_eq!(vec.ctx_id(), ctx.id());
        assert_eq!(ctx.pool().allocated_bytes(), 8192);
        let stream = ctx.create_stream(StreamPriority::High);
        let ev = stream.record_event();
        assert!(!ev.is_complete());
        stream.synchronize().unwrap();
        assert!(ev.is_complete());
        bufs.push(vec);
    }

    // Dropping buffers returns memory only to each buffer's own pool.
    drop(bufs);
    for ctx in &ctxs {
        assert_eq!(ctx.pool().allocated_bytes(), 0);
        assert!(ctx.pool().pooled_bytes() > 0);
    }

    // Disk cache key is deterministic and includes architecture suffix.
    let k1 = ptx_cache_key(".visible .entry k() {}", "sm_89");
    let k2 = ptx_cache_key(".visible .entry k() {}", "sm_90");
    assert!(k1.starts_with("sm_89_"));
    assert_ne!(k1, k2);
}

#[test]
fn cross_device_view_requires_peer_token() {
    let c0 = test_ctx(DeviceId(0), 1024 * 1024, "sm_90");
    let c1 = test_ctx(DeviceId(1), 1024 * 1024, "sm_90");
    let v0 = GpuVec::from_slice(&c0, &[1u32, 2, 3, 4]).unwrap();

    // Own context allowed without token.
    assert!(validate_kernel_view_context(v0.view().ctx_id(), c0.id(), None).is_ok());

    // Foreign context rejected without token.
    assert!(validate_kernel_view_context(v0.view().ctx_id(), c1.id(), None).is_err());

    // Foreign context allowed with matching peer token.
    let p01 = PeerAccessibleToken::grant(&c0, &c1).unwrap();
    assert!(validate_kernel_view_context(v0.view().ctx_id(), c1.id(), Some(&p01)).is_ok());

    // Wrong direction token rejected.
    let p10 = PeerAccessibleToken::grant(&c1, &c0).unwrap();
    assert!(validate_kernel_view_context(v0.view().ctx_id(), c1.id(), Some(&p10)).is_err());
}

#[test]
fn gpu_view_mut_alias_fails_to_compile() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/gpu_view_mut_alias.rs");
}

#[test]
fn gpu_view_mut_is_not_send_or_sync() {
    use bolt_core_spi::{GpuBuffer, GpuViewMut};
    use std::marker::PhantomData;

    // Inherent constants shadow trait defaults only when T implements Send / Sync.
    trait FallbackNotSend {
        const IS_SEND: bool = false;
    }
    trait FallbackNotSync {
        const IS_SYNC: bool = false;
    }
    struct CheckSend<T>(PhantomData<T>);
    struct CheckSync<T>(PhantomData<T>);
    impl<T> FallbackNotSend for CheckSend<T> {}
    impl<T: Send> CheckSend<T> {
        const IS_SEND: bool = true;
    }
    impl<T> FallbackNotSync for CheckSync<T> {}
    impl<T: Sync> CheckSync<T> {
        const IS_SYNC: bool = true;
    }

    const {
        assert!(!CheckSend::<GpuViewMut<'_, u8>>::IS_SEND);
        assert!(!CheckSync::<GpuViewMut<'_, u8>>::IS_SYNC);
        assert!(CheckSend::<GpuBuffer>::IS_SEND);
        assert!(CheckSync::<GpuBuffer>::IS_SYNC);
    }
}

#[test]
fn pool_into_bytes_overflow_concurrency_and_stream_events() {
    use bolt_core_spi::{BoltError, DeviceMemPool, GpuBuffer};
    use std::sync::Arc;

    // 1. bucket_size_checked handles overflow instead of wrapping/panicking.
    assert_eq!(DeviceMemPool::bucket_size_checked(usize::MAX), None);

    // 2. GpuBuffer::into_bytes releases full allocated bucket without leaking, and pooled
    // reuse preserves zero-init on alloc while from_bytes overwrites cleanly without stale bytes.
    let ctx = test_ctx(DeviceId(0), 4096, "sm_90");
    for i in 0..10u8 {
        let buf = GpuBuffer::from_bytes(&ctx, &[i.wrapping_add(7); 1024]).unwrap();
        let bytes = buf.into_bytes();
        assert_eq!(bytes.len(), 1024);
        assert!(bytes.iter().all(|&b| b == i.wrapping_add(7)));
        assert_eq!(ctx.pool().allocated_bytes(), 0);
    }
    let dirty = GpuBuffer::from_bytes(&ctx, &[0xAAu8; 512]).unwrap();
    drop(dirty);
    let zeroed = GpuBuffer::alloc(&ctx, 512).unwrap();
    assert!(zeroed.into_bytes().iter().all(|&b| b == 0));
    let overwritten = GpuBuffer::from_bytes(&ctx, &[0x55u8; 512]).unwrap();
    assert!(overwritten.into_bytes().iter().all(|&b| b == 0x55));

    // 3. Concurrent allocations never exceed capacity_bytes.
    let tight = test_ctx(DeviceId(1), 128, "sm_90");
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let c = Arc::clone(&tight);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            GpuBuffer::alloc(&c, 100)
        }));
    }
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    let ok_count = results.iter().filter(|r| r.is_ok()).count();
    assert_eq!(ok_count, 1);
    assert!(tight.pool().allocated_bytes() <= 128);
    drop(results);
    assert_eq!(tight.pool().allocated_bytes(), 0);

    // 4. CudaStream::synchronize completes ALL previously recorded events.
    let stream = ctx.create_stream(StreamPriority::High);
    let e1 = stream.record_event();
    let e2 = stream.record_event();
    stream.synchronize().unwrap();
    assert!(e1.is_complete());
    assert!(e2.is_complete());

    // 5. Aligned Pod structs (64-byte) work safely (including 0-length), while ZSTs are rejected.
    #[repr(C, align(64))]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Debug, PartialEq)]
    struct Aligned64([u64; 8]);
    let v = GpuVec::from_slice(&ctx, &[Aligned64([42; 8])]).unwrap();
    #[cfg(feature = "cuda-stub")]
    assert_eq!(v.view().as_slice_stub()[0], Aligned64([42; 8]));
    #[cfg(not(feature = "cuda-stub"))]
    assert_eq!(v.copy_to_vec()[0], Aligned64([42; 8]));

    for mut empty_aligned in [
        GpuVec::<Aligned64>::zeros(&ctx, 0).unwrap(),
        GpuVec::<Aligned64>::from_slice(&ctx, &[]).unwrap(),
    ] {
        assert!(empty_aligned.is_empty());
        assert_eq!(empty_aligned.view().len(), 0);
        assert_eq!(empty_aligned.try_view().unwrap().len(), 0);
        assert_eq!(empty_aligned.view_mut().len(), 0);
        assert_eq!(empty_aligned.try_view_mut().unwrap().len(), 0);
        assert!(empty_aligned.copy_to_vec().is_empty());
        assert!(empty_aligned.try_copy_to_vec().unwrap().is_empty());
    }

    let zst_err = GpuVec::<()>::zeros(&ctx, 1).unwrap_err();
    assert!(matches!(zst_err, BoltError::InvalidArgument(_)));

    // 6. Self-peer token and same-physical-device peer token are rejected.
    assert!(PeerAccessibleToken::grant(&ctx, &ctx).is_err());
    let ctx0_b = test_ctx(DeviceId(0), 4096, "sm_90");
    assert!(PeerAccessibleToken::grant(&ctx, &ctx0_b).is_err());

    // 7. 64-byte bucket alignment matches AlignedBlock granularity.
    assert_eq!(DeviceMemPool::bucket_size_checked(65), Some(128));
    assert_eq!(DeviceMemPool::bucket_size_checked(100), Some(128));

    // 8. Global pool cap evicts idle buffers from other buckets so pooled_bytes <= capacity_bytes.
    let capped = test_ctx(DeviceId(2), 1024, "sm_90");
    let b1 = GpuBuffer::alloc(&capped, 512).unwrap();
    let b2 = GpuBuffer::alloc(&capped, 512).unwrap();
    drop(b1);
    drop(b2);
    assert_eq!(capped.pool().pooled_bytes(), 1024);
    let b3 = GpuBuffer::alloc(&capped, 768).unwrap();
    assert!(capped.pool().allocated_bytes() + capped.pool().pooled_bytes() <= 1024);
    drop(b3);
    assert!(capped.pool().pooled_bytes() <= 1024);

    // 9. GpuViewMut::bind_event + Drop syncs event, and mem::forget still syncs on next view().
    let mut gbuf = GpuBuffer::alloc(&ctx, 128).unwrap();
    let ev_drop = stream.record_event();
    {
        let mut vm = gbuf.view_mut();
        vm.bind_event(ev_drop.clone());
        #[cfg_attr(not(feature = "cuda-stub"), allow(unused_mut))]
        let mut bm = vm.as_bytes_mut();
        #[cfg(feature = "cuda-stub")]
        {
            bm.as_mut_slice_stub()[0] = 99;
        }
        #[cfg(not(feature = "cuda-stub"))]
        let _ = bm.len();
    }
    assert!(ev_drop.is_complete());
    let ev_forget = stream.record_event();
    {
        let mut vm = gbuf.view_mut();
        vm.bind_event(ev_forget.clone());
        std::mem::forget(vm);
    }
    assert!(!ev_forget.is_complete());
    let _v = gbuf.view();
    assert!(ev_forget.is_complete());

    // 10. Alignment > 64 is rejected.
    #[repr(C, align(128))]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct Align128([u8; 128]);
    assert!(matches!(
        GpuVec::<Align128>::zeros(&ctx, 1),
        Err(BoltError::InvalidArgument(_))
    ));

    // 11. Module cache LRU eviction at MAX_CACHED_MODULES (1024) + zero-hash get_module_by_key.
    let mod_ctx = DeviceContext::new(DeviceId(3), 4096, "sm_90");
    let mut last_key = String::new();
    for i in 0..1026usize {
        last_key = mod_ctx.cache_module(&format!("kernel_{i}"), vec![i as u8]);
    }
    assert!(mod_ctx.get_module("kernel_0").is_none());
    assert!(mod_ctx.get_module("kernel_1").is_none());
    assert_eq!(
        mod_ctx.get_module("kernel_1025").as_deref(),
        Some(&[1025usize as u8][..])
    );
    assert_eq!(
        mod_ctx.get_module_by_key(&last_key).as_deref(),
        Some(&[1025usize as u8][..])
    );

    // 12. 0-byte allocation consumes 0 bytes and succeeds even on a 0-capacity pool;
    // saturating bucket_size remains 64-byte aligned on overflow.
    assert_eq!(DeviceMemPool::bucket_size_checked(0), Some(0));
    #[allow(deprecated)]
    let saturated_bucket = DeviceMemPool::bucket_size(usize::MAX);
    assert_eq!(saturated_bucket % 64, 0);
    let zero_cap = DeviceContext::new(DeviceId(4), 0, "sm_90");
    let empty_buf = GpuBuffer::alloc(&zero_cap, 0).expect("0-byte alloc must not OOM");
    assert_eq!(empty_buf.len(), 0);
    assert_eq!(zero_cap.pool().allocated_bytes(), 0);
    drop(empty_buf);
    assert_eq!(zero_cap.pool().pooled_bytes(), 0);
}

#[test]
fn logical_plan_validate_depth_enforces_cap() {
    use bolt_core_spi::{
        BinaryOp, BoltError, Expr, LiteralValue, LogicalPlan, TableIdent, MAX_LOGICAL_PLAN_DEPTH,
    };

    let scan = || LogicalPlan::TableScan {
        table: TableIdent::new("t"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let assert_plan_boundary = |wrap: fn(LogicalPlan) -> LogicalPlan| {
        let mut plan = scan();
        for _ in 1..MAX_LOGICAL_PLAN_DEPTH {
            plan = wrap(plan);
        }
        assert!(plan.validate_depth().is_ok());
        assert!(matches!(
            wrap(plan).validate_depth(),
            Err(BoltError::InvalidArgument(_))
        ));
    };
    let assert_expr_boundary = |wrap: fn(Expr) -> Expr| {
        let mut expr = Expr::Literal(LiteralValue::Int64(1));
        for _ in 1..MAX_LOGICAL_PLAN_DEPTH {
            expr = wrap(expr);
        }
        assert!(expr.validate_depth().is_ok());
        assert!(matches!(
            wrap(expr).validate_depth(),
            Err(BoltError::InvalidArgument(_))
        ));
    };

    assert_plan_boundary(|input| LogicalPlan::Limit {
        count: 1,
        input: Box::new(input),
    });
    assert_plan_boundary(|left| LogicalPlan::Join {
        left: Box::new(left),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("r"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "a".into(),
        on_right: "b".into(),
    });
    assert_plan_boundary(|right| LogicalPlan::Join {
        left: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("l"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        right: Box::new(right),
        on_left: "a".into(),
        on_right: "b".into(),
    });

    assert_expr_boundary(|inner| Expr::Not(Box::new(inner)));
    assert_expr_boundary(|left| Expr::Binary {
        left: Box::new(left),
        op: BinaryOp::Add,
        right: Box::new(Expr::Literal(LiteralValue::Int64(1))),
    });
    assert_expr_boundary(|right| Expr::Binary {
        left: Box::new(Expr::Literal(LiteralValue::Int64(1))),
        op: BinaryOp::Add,
        right: Box::new(right),
    });
    assert_expr_boundary(|arg| Expr::MaskCall {
        func: "hash".into(),
        arg: Box::new(arg),
    });
    assert_expr_boundary(|arg| Expr::AggCall {
        func: "sum".into(),
        arg: Box::new(arg),
    });
    assert_expr_boundary(|expr| Expr::Alias {
        expr: Box::new(expr),
        name: "x".into(),
    });
}

#[test]
fn module_cache_evicts_lru_on_get_module_and_get_module_by_key() {
    let ctx = DeviceContext::new(DeviceId(5), 4096, "sm_90");
    let key_0 = ctx.cache_module("lru_0", vec![0]);
    ctx.cache_module("lru_1", vec![1]);
    for i in 2..1024usize {
        ctx.cache_module(&format!("lru_{i}"), vec![i as u8]);
    }
    // Touch lru_0 via get_module_by_key and lru_1 via get_module so lru_2 is LRU.
    assert!(ctx.get_module_by_key(&key_0).is_some());
    assert!(ctx.get_module("lru_1").is_some());

    ctx.cache_module("lru_1024", vec![42]);
    assert!(ctx.get_module("lru_0").is_some());
    assert!(ctx.get_module("lru_1").is_some());
    assert!(ctx.get_module("lru_2").is_none());
}

#[test]
fn expr_depth_join_depth_and_gpu_memory_roundtrips() {
    use bolt_core_spi::{
        BinaryOp, BoltError, Expr, GpuBuffer, LiteralValue, LogicalPlan, TableIdent,
        MAX_LOGICAL_PLAN_DEPTH,
    };

    // Deeply nested Expr must be rejected by LogicalPlan::validate_depth().
    let mut expr = Expr::Literal(LiteralValue::Int64(1));
    for _ in 0..MAX_LOGICAL_PLAN_DEPTH {
        expr = Expr::Not(Box::new(expr));
    }
    let bad_plan = LogicalPlan::Filter {
        predicate: expr,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "analytics", "events"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    assert!(matches!(
        bad_plan.validate_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    // Join, Projection, Aggregate, Sort with valid Expr depth pass validation.
    let valid = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Projection {
            exprs: vec![Expr::Alias {
                expr: Box::new(Expr::Binary {
                    left: Box::new(Expr::Column("a".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                }),
                name: "flag".into(),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("c", "s", "t1"),
                projection: Some(vec!["a".into()]),
                snapshot: None,
                branch: None,
            }),
        }),
        right: Box::new(LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("k".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "sum".into(),
                arg: Box::new(Expr::MaskCall {
                    func: "hash".into(),
                    arg: Box::new(Expr::Column("v".into())),
                }),
            }],
            input: Box::new(LogicalPlan::Sort {
                by: vec!["k".into()],
                input: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::new("t2"),
                    projection: None,
                    snapshot: None,
                    branch: None,
                }),
            }),
        }),
        on_left: "a".into(),
        on_right: "k".into(),
    };
    assert!(valid.validate_depth().is_ok());

    let ident = TableIdent::qualified("prod", "pii", "patients");
    assert_eq!(ident.full_name(), "prod.pii.patients");
    assert_eq!(TableIdent::new("raw").full_name(), "raw");

    // GpuBuffer & GpuVec view_mut + copy_to_host / copy_to_vec coverage.
    let ctx = test_ctx(DeviceId(6), 1024 * 1024, "sm_90");
    let mut buf = GpuBuffer::alloc(&ctx, 16).expect("alloc buf");
    assert_eq!(buf.len(), 16);
    assert!(!buf.is_empty());
    {
        #[cfg_attr(not(feature = "cuda-stub"), allow(unused_mut))]
        let mut vm = buf.view_mut();
        #[cfg(feature = "cuda-stub")]
        {
            vm.as_mut_slice_stub()[0] = 0xAA;
            vm.as_mut_slice_stub()[15] = 0x55;
        }
        #[cfg(not(feature = "cuda-stub"))]
        let _ = vm.len();
    }
    let host = buf.copy_to_host();
    #[cfg(feature = "cuda-stub")]
    {
        assert_eq!(host[0], 0xAA);
        assert_eq!(host[15], 0x55);
    }
    #[cfg(not(feature = "cuda-stub"))]
    assert_eq!(host.len(), 16);

    let mut gv = GpuVec::<i64>::from_slice(&ctx, &[10, 20, 30]).expect("from_slice");
    assert_eq!(gv.len(), 3);
    assert!(!gv.is_empty());
    {
        #[cfg_attr(not(feature = "cuda-stub"), allow(unused_mut))]
        let mut vm = gv.view_mut();
        #[cfg(feature = "cuda-stub")]
        {
            vm.as_mut_slice_stub()[1] = 99;
        }
        #[cfg(not(feature = "cuda-stub"))]
        let _ = vm.len();
    }
    #[cfg(feature = "cuda-stub")]
    assert_eq!(gv.copy_to_vec(), vec![10, 99, 30]);
    #[cfg(not(feature = "cuda-stub"))]
    assert_eq!(gv.copy_to_vec(), vec![10, 20, 30]);

    // Pool release_aligned at 16-buffer bucket cap must not evict other buckets.
    let small = GpuBuffer::alloc(&ctx, 64).expect("small");
    drop(small);
    let pooled_before = ctx.pool().pooled_bytes();
    assert!(pooled_before >= 64);
    let bufs: Vec<_> = (0..18)
        .map(|_| GpuBuffer::alloc(&ctx, 128).expect("128b"))
        .collect();
    drop(bufs);
    assert!(ctx.pool().pooled_bytes() >= 64 + 16 * 128);

    // Oversized (>64 MiB) PTX module must not evict existing cached modules or violate cap.
    let small_key = ctx.cache_module("ptx_keep", vec![1u8; 64]);
    let huge_key = ctx.cache_module("ptx_huge", vec![0u8; 65 * 1024 * 1024]);
    assert!(ctx.get_module_by_key(&small_key).is_some());
    assert!(ctx.get_module_by_key(&huge_key).is_none());

    // Cover GpuBuffer / GpuVec accessors & pending_event sync paths.
    let mut b = GpuBuffer::alloc(&ctx, 16).expect("alloc 16");
    assert_eq!(b.ctx_id(), ctx.id());
    assert_eq!(b.len(), 16);
    assert!(!b.is_empty());
    let stream = ctx.create_stream(StreamPriority::High);
    assert_eq!(stream.priority(), StreamPriority::High);
    {
        let mut vm = b.view_mut();
        assert_eq!(vm.ctx_id(), ctx.id());
        assert_eq!(vm.len(), 16);
        assert!(!vm.is_empty());
        let ev1 = stream.record_event();
        let ev2 = stream.record_event();
        vm.bind_event(ev1);
        vm.bind_event(ev2);
        #[cfg_attr(not(feature = "cuda-stub"), allow(unused_mut))]
        let mut raw = vm.as_bytes_mut();
        #[cfg(feature = "cuda-stub")]
        {
            raw.as_mut_slice_stub()[0] = 0xAB;
        }
        #[cfg(not(feature = "cuda-stub"))]
        let _ = raw.len();
    }
    let v = b.view();
    assert_eq!(v.ctx_id(), ctx.id());
    assert_eq!(v.len(), 16);
    assert!(!v.is_empty());
    #[cfg(feature = "cuda-stub")]
    assert_eq!(v.as_bytes().as_slice_stub()[0], 0xAB);

    // ZST rejected by GpuVec.
    assert!(GpuVec::<()>::zeros(&ctx, 1).is_err());
    assert!(GpuVec::<()>::from_slice(&ctx, &[]).is_err());
    let empty_gv = GpuVec::<i64>::zeros(&ctx, 0).expect("empty gv");
    assert!(empty_gv.is_empty());
    assert_eq!(empty_gv.byte_len(), 0);
    assert_eq!(empty_gv.ctx_id(), ctx.id());
}

#[test]
fn kernel_profiler_on_ptx_compiled_for_query_delegates_and_overrides() {
    use bolt_core_spi::{KernelProfilerSpi, QueryId};
    use std::sync::Mutex;

    #[derive(Default)]
    struct DefaultProfiler {
        calls: Mutex<Vec<(u64, usize, u64, bool)>>,
    }

    impl KernelProfilerSpi for DefaultProfiler {
        fn on_ptx_compiled(
            &self,
            spec_hash: u64,
            ptx_bytes: usize,
            compile_ns: u64,
            cache_hit: bool,
        ) {
            self.calls
                .lock()
                .unwrap()
                .push((spec_hash, ptx_bytes, compile_ns, cache_hit));
        }

        fn on_kernel_launched(
            &self,
            _query_id: QueryId,
            _spec_hash: u64,
            _grid: (u32, u32, u32),
            _block: (u32, u32, u32),
            _elapsed_ns: u64,
        ) {
        }
    }

    let default_prof = DefaultProfiler::default();
    default_prof.on_ptx_compiled_for_query(QueryId(7), 0xABCD, 512, 99, true);
    assert_eq!(
        *default_prof.calls.lock().unwrap(),
        vec![(0xABCD, 512, 99, true)]
    );

    type QueryCompiledEvent = (QueryId, u64, usize, u64, bool);

    #[derive(Default)]
    struct QueryScopedProfiler {
        legacy_calls: Mutex<usize>,
        query_calls: Mutex<Vec<QueryCompiledEvent>>,
    }

    impl KernelProfilerSpi for QueryScopedProfiler {
        fn on_ptx_compiled(
            &self,
            _spec_hash: u64,
            _ptx_bytes: usize,
            _compile_ns: u64,
            _cache_hit: bool,
        ) {
            *self.legacy_calls.lock().unwrap() += 1;
        }

        fn on_ptx_compiled_for_query(
            &self,
            query_id: QueryId,
            spec_hash: u64,
            ptx_bytes: usize,
            compile_ns: u64,
            cache_hit: bool,
        ) {
            self.query_calls
                .lock()
                .unwrap()
                .push((query_id, spec_hash, ptx_bytes, compile_ns, cache_hit));
        }

        fn on_kernel_launched(
            &self,
            _query_id: QueryId,
            _spec_hash: u64,
            _grid: (u32, u32, u32),
            _block: (u32, u32, u32),
            _elapsed_ns: u64,
        ) {
        }
    }

    let scoped = QueryScopedProfiler::default();
    scoped.on_ptx_compiled_for_query(QueryId(42), 0x1234, 1024, 250, false);
    assert_eq!(*scoped.legacy_calls.lock().unwrap(), 0);
    assert_eq!(
        *scoped.query_calls.lock().unwrap(),
        vec![(QueryId(42), 0x1234, 1024, 250, false)]
    );
}

#[test]
fn logical_plan_validate_combined_depth_and_table_ident_full_name() {
    use bolt_core_spi::{
        BoltError, Expr, LiteralValue, LogicalPlan, TableIdent, MAX_LOGICAL_PLAN_DEPTH,
    };

    // Build a plan whose plan depth (100) and expr depth (28) each pass `validate_depth()`
    // individually, yet their combined nesting depth hits the boundary MAX_LOGICAL_PLAN_DEPTH (128).
    let mut expr = Expr::Literal(LiteralValue::Bool(true));
    for _ in 1..28 {
        expr = Expr::Not(Box::new(expr));
    }
    let mut plan = LogicalPlan::TableScan {
        table: TableIdent::new("base"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    plan = LogicalPlan::Filter {
        predicate: expr.clone(),
        input: Box::new(plan),
    };
    // Filter is at depth 99 -> Filter(99) + expr(28) = 127 <= 128, TableScan is at depth 100.
    // Wait: make Filter sit at depth 100 by wrapping 99 Limit nodes around it -> 100 + 28 = 128.
    for _ in 0..99 {
        plan = LogicalPlan::Limit {
            count: 10,
            input: Box::new(plan),
        };
    }
    assert!(plan.validate_depth().is_ok());
    assert!(plan.validate_combined_depth().is_ok());

    // Add 1 more Limit outside -> Filter is at depth 101, expr depth 28 -> combined 129 > 128.
    let too_deep_combined = LogicalPlan::Limit {
        count: 10,
        input: Box::new(plan),
    };
    assert!(too_deep_combined.validate_depth().is_ok());
    assert!(matches!(
        too_deep_combined.validate_combined_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    // Also verify deeply nested Join + Projection/Aggregate exprs fail combined check.
    let mut deep_proj = LogicalPlan::Projection {
        exprs: vec![expr.clone()],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    for _ in 0..100 {
        deep_proj = LogicalPlan::Join {
            left: Box::new(deep_proj),
            right: Box::new(LogicalPlan::ExchangeScan {
                stage_id: bolt_core_spi::StageId(1),
            }),
            on_left: "k".into(),
            on_right: "k".into(),
        };
    }
    assert!(deep_proj.validate_depth().is_ok());
    assert!(matches!(
        deep_proj.validate_combined_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    // Verify Aggregate group_by and aggr_exprs are checked against combined depth.
    let mut agg_group = LogicalPlan::Aggregate {
        group_by: vec![expr.clone()],
        aggr_exprs: vec![],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    for _ in 0..100 {
        agg_group = LogicalPlan::Sort {
            by: vec!["k".into()],
            input: Box::new(agg_group),
        };
    }
    assert!(matches!(
        agg_group.validate_combined_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    let mut agg_expr = LogicalPlan::Aggregate {
        group_by: vec![],
        aggr_exprs: vec![expr],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    for _ in 0..100 {
        agg_expr = LogicalPlan::Limit {
            count: 1,
            input: Box::new(agg_expr),
        };
    }
    assert!(matches!(
        agg_expr.validate_combined_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    // Verify iterative execution does not overflow stack on extreme plan depth.
    let mut extreme = LogicalPlan::TableScan {
        table: TableIdent::new("t"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    for _ in 0..(MAX_LOGICAL_PLAN_DEPTH * 8) {
        extreme = LogicalPlan::Limit {
            count: 1,
            input: Box::new(extreme),
        };
    }
    assert!(matches!(
        extreme.validate_combined_depth(),
        Err(BoltError::InvalidArgument(_))
    ));

    // TableIdent::full_name edge cases (single String buffer output parity).
    assert_eq!(TableIdent::new("orders").full_name(), "orders");
    assert_eq!(
        TableIdent {
            catalog: Some("lake".into()),
            namespace: vec![],
            name: "events".into(),
        }
        .full_name(),
        "lake.events"
    );
    assert_eq!(
        TableIdent {
            catalog: None,
            namespace: vec!["gold".into(), "finance".into()],
            name: "ledger".into(),
        }
        .full_name(),
        "gold.finance.ledger"
    );
    assert_eq!(
        TableIdent {
            catalog: Some("prod".into()),
            namespace: vec!["a".into(), "b".into()],
            name: "c".into(),
        }
        .full_name(),
        "prod.a.b.c"
    );
}

#[test]
fn table_ident_quoted_name_prevents_embedded_dot_and_quote_collisions() {
    use bolt_core_spi::TableIdent;
    let a = TableIdent {
        catalog: Some("a.b".into()),
        namespace: vec!["c".into()],
        name: "d".into(),
    };
    let b = TableIdent {
        catalog: Some("a".into()),
        namespace: vec!["b.c".into()],
        name: "d".into(),
    };
    assert_eq!(a.full_name(), b.full_name());
    assert_eq!(a.quoted_name(), "\"a.b\".\"c\".\"d\"");
    assert_eq!(b.quoted_name(), "\"a\".\"b.c\".\"d\"");
    assert_ne!(a.quoted_name(), b.quoted_name());

    let embedded_quote = TableIdent {
        catalog: None,
        namespace: vec!["ns\"1".into()],
        name: "tbl\"2".into(),
    };
    assert_eq!(embedded_quote.quoted_name(), "\"ns\"\"1\".\"tbl\"\"2\"");
}

#[test]
fn device_backend_seam_intercepts_alloc_free_peer_and_sync() {
    use bolt_core_spi::{
        BoltError, BoltResult, DeviceBackend, GpuBuffer, PeerAccessibleToken, StreamPriority,
    };
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Debug, Default)]
    struct RecordingDeviceBackend {
        next_handle: AtomicU64,
        alloc_calls: AtomicUsize,
        free_calls: AtomicUsize,
        sync_calls: AtomicUsize,
        peer_calls: AtomicUsize,
        deny_alloc: AtomicBool,
        deny_peer: AtomicBool,
    }

    impl DeviceBackend for RecordingDeviceBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            self.alloc_calls.fetch_add(1, Ordering::Relaxed);
            if self.deny_alloc.load(Ordering::Acquire) {
                return Err(BoltError::Internal("injected alloc failure".into()));
            }
            Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
            self.free_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn enable_peer_access(&self, src: DeviceId, dst: DeviceId) -> BoltResult<()> {
            self.peer_calls.fetch_add(1, Ordering::Relaxed);
            if src == dst || self.deny_peer.load(Ordering::Acquire) {
                return Err(BoltError::PermissionDenied("peer access denied".into()));
            }
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.sync_calls.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    let backend = Arc::new(RecordingDeviceBackend::default());
    let ctx0 = DeviceContext::with_backend(DeviceId(0), 256, "sm_90", backend.clone());
    let ctx1 = DeviceContext::with_backend(DeviceId(1), 256, "sm_90", backend.clone());

    // Alloc & reuse: second alloc of same bucket hits pool without calling backend.alloc again.
    let b1 = GpuBuffer::alloc(&ctx0, 64).expect("b1");
    assert_eq!(backend.alloc_calls.load(Ordering::Relaxed), 1);
    drop(b1);
    let b2 = GpuBuffer::alloc(&ctx0, 64).expect("b2 reused");
    assert_eq!(backend.alloc_calls.load(Ordering::Relaxed), 1);
    drop(b2);

    // Backend alloc failure must roll back allocated_bytes cleanly and not increment alloc_count.
    let alloc_count_before = ctx0.pool().alloc_count();
    backend.deny_alloc.store(true, Ordering::Release);
    assert!(GpuBuffer::alloc(&ctx0, 128).is_err());
    assert_eq!(ctx0.pool().allocated_bytes(), 0);
    assert_eq!(ctx0.pool().alloc_count(), alloc_count_before);
    backend.deny_alloc.store(false, Ordering::Release);

    // Stream synchronization routes through backend.
    let stream = ctx0.create_stream(StreamPriority::High);
    stream.synchronize().unwrap();
    assert_eq!(backend.sync_calls.load(Ordering::Relaxed), 1);

    // PeerAccessibleToken::grant delegates to backend.enable_peer_access.
    assert!(PeerAccessibleToken::grant(&ctx0, &ctx1).is_ok());
    assert_eq!(backend.peer_calls.load(Ordering::Relaxed), 1);
    backend.deny_peer.store(true, Ordering::Release);
    assert!(matches!(
        PeerAccessibleToken::grant(&ctx0, &ctx1),
        Err(BoltError::PermissionDenied(_))
    ));
    assert_eq!(backend.peer_calls.load(Ordering::Relaxed), 2);

    // Dropping ctx0 frees its pooled backend handle.
    let allocs_before_drop = backend.alloc_calls.load(Ordering::Relaxed);
    drop(ctx0);
    drop(ctx1);
    // All successful allocations (1 on ctx0; the denied attempt returned Err) must be freed.
    assert_eq!(
        backend.free_calls.load(Ordering::Relaxed),
        allocs_before_drop - 1
    );

    #[cfg(feature = "cuda-stub")]
    {
        let stub = Arc::new(bolt_core_spi::StubDeviceBackend);
        let default_ctx = DeviceContext::with_backend(DeviceId(2), 1024, "sm_90", stub);
        let buf = GpuBuffer::from_bytes(&default_ctx, b"stub").unwrap();
        assert_eq!(buf.copy_to_host(), b"stub");
    }
}

#[test]
fn deep_plan_and_expr_drop_without_stack_overflow() {
    use bolt_core_spi::{BinaryOp, BoltError, Expr, LiteralValue, LogicalPlan, TableIdent};

    const DEPTH: usize = 50_000;

    let scan = || LogicalPlan::TableScan {
        table: TableIdent::new("t"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let check_deep_plan = |wrap: fn(LogicalPlan) -> LogicalPlan| {
        let mut plan = scan();
        for _ in 0..DEPTH {
            plan = wrap(plan);
        }
        assert!(matches!(
            plan.validate_combined_depth(),
            Err(BoltError::InvalidArgument(_))
        ));
        drop(plan);
    };
    let check_deep_expr = |wrap: fn(Expr) -> Expr| {
        let mut expr = Expr::Literal(LiteralValue::Bool(true));
        for _ in 0..DEPTH {
            expr = wrap(expr);
        }
        assert!(matches!(
            expr.validate_depth(),
            Err(BoltError::InvalidArgument(_))
        ));
        let filter_plan = LogicalPlan::Filter {
            predicate: expr,
            input: Box::new(scan()),
        };
        assert!(matches!(
            filter_plan.validate_combined_depth(),
            Err(BoltError::InvalidArgument(_))
        ));
        drop(filter_plan);
    };

    check_deep_plan(|input| LogicalPlan::Limit {
        count: 1,
        input: Box::new(input),
    });
    check_deep_plan(|left| LogicalPlan::Join {
        left: Box::new(left),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("r"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "a".into(),
        on_right: "b".into(),
    });
    check_deep_plan(|right| LogicalPlan::Join {
        left: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("l"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        right: Box::new(right),
        on_left: "a".into(),
        on_right: "b".into(),
    });

    check_deep_expr(|inner| Expr::Not(Box::new(inner)));
    check_deep_expr(|left| Expr::Binary {
        left: Box::new(left),
        op: BinaryOp::And,
        right: Box::new(Expr::Literal(LiteralValue::Bool(true))),
    });
    check_deep_expr(|right| Expr::Binary {
        left: Box::new(Expr::Literal(LiteralValue::Bool(true))),
        op: BinaryOp::And,
        right: Box::new(right),
    });
    check_deep_expr(|arg| Expr::MaskCall {
        func: "hash".into(),
        arg: Box::new(arg),
    });
    check_deep_expr(|arg| Expr::AggCall {
        func: "sum".into(),
        arg: Box::new(arg),
    });
    check_deep_expr(|expr| Expr::Alias {
        expr: Box::new(expr),
        name: "x".into(),
    });
}

#[test]
fn gpu_view_mut_reborrow_drop_does_not_sync_parent_event() {
    use bolt_core_spi::GpuBuffer;

    let ctx = test_ctx(DeviceId(7), 4096, "sm_90");
    let stream = ctx.create_stream(StreamPriority::Normal);
    let mut buf = GpuBuffer::alloc(&ctx, 64).expect("alloc buf");
    let ev = stream.record_event();
    assert!(!ev.is_complete());

    let mut vm = buf.view_mut();
    vm.bind_event(ev.clone());
    let bm = vm.as_bytes_mut();
    drop(bm);
    assert!(
        !ev.is_complete(),
        "dropping as_bytes_mut() reborrow must not prematurely synchronize parent event"
    );

    drop(vm);
    assert!(
        ev.is_complete(),
        "dropping root GpuViewMut must synchronize bound event"
    );
}

#[test]
fn synchronize_stream_and_event_propagate_fault_and_snapshot_events() {
    use bolt_core_spi::{BoltError, BoltResult, DeviceBackend};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    struct HookBackend {
        fail_sync: AtomicBool,
        on_sync: Mutex<Option<Box<dyn Fn() + Send>>>,
    }

    impl std::fmt::Debug for HookBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("HookBackend")
                .field("fail_sync", &self.fail_sync.load(Ordering::Relaxed))
                .finish()
        }
    }

    impl DeviceBackend for HookBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if let Some(hook) = self.on_sync.lock().unwrap().take() {
                hook();
            }
            if self.fail_sync.load(Ordering::Acquire) {
                return Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "simulated XID fault".into(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(HookBackend {
        fail_sync: AtomicBool::new(false),
        on_sync: Mutex::new(None),
    });
    let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
    let stream = ctx.create_stream(StreamPriority::High);

    // Record e_before, then record e_during from inside synchronize_stream().
    let e_before = stream.record_event();
    let e_during_slot = Arc::new(Mutex::new(None));
    let stream_for_hook = stream.clone();
    let slot_for_hook = Arc::clone(&e_during_slot);
    *backend.on_sync.lock().unwrap() = Some(Box::new(move || {
        let ev = stream_for_hook.record_event();
        *slot_for_hook.lock().unwrap() = Some(ev);
    }));

    stream.synchronize().expect("first sync succeeds");
    let e_during = e_during_slot
        .lock()
        .unwrap()
        .take()
        .expect("hook recorded event during sync");
    assert!(e_before.is_complete());
    assert!(
        !e_during.is_complete(),
        "event recorded during synchronize_stream must stay pending"
    );

    // Inject HardwareFault: both stream.synchronize() and event.synchronize() propagate it
    // and leave e_during incomplete.
    backend.fail_sync.store(true, Ordering::Release);
    assert!(matches!(
        stream.synchronize(),
        Err(BoltError::HardwareFault { device: 0, .. })
    ));
    assert!(
        !e_during.is_complete(),
        "failed stream.synchronize() must leave snapshot events pending"
    );
    assert!(matches!(
        e_during.synchronize(),
        Err(BoltError::HardwareFault { device: 0, .. })
    ));
    assert!(
        !e_during.is_complete(),
        "failed event.synchronize() must leave event incomplete"
    );

    // Once backend recovers, a retry completes the restored snapshot event.
    backend.fail_sync.store(false, Ordering::Release);
    stream.synchronize().expect("retry sync succeeds");
    assert!(e_during.is_complete());
}

#[test]
fn failed_view_mut_drop_and_bind_event_prevent_pool_reuse() {
    use bolt_core_spi::{BoltError, BoltResult, DeviceBackend, GpuBuffer};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Arc;

    #[derive(Debug, Default)]
    struct FaultingSyncBackend {
        next_handle: AtomicU64,
        fail_sync: AtomicBool,
        free_calls: AtomicUsize,
    }

    impl DeviceBackend for FaultingSyncBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(self.next_handle.fetch_add(1, Ordering::Relaxed) + 1)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {
            self.free_calls.fetch_add(1, Ordering::Relaxed);
        }

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if self.fail_sync.load(Ordering::Acquire) {
                return Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "sync failed".into(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(FaultingSyncBackend::default());
    let ctx = DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", backend.clone());
    let s1 = ctx.create_stream(StreamPriority::High);
    let s2 = ctx.create_stream(StreamPriority::Normal);

    // 1. bind_event must retain a failing earlier event instead of losing it;
    //    GpuViewMut::drop must retain failed events; GpuBuffer::drop must free
    //    without returning unsynchronized VRAM to the pool.
    let mut buf = GpuBuffer::alloc(&ctx, 128).expect("alloc");
    let ev1 = s1.record_event();
    let ev2 = s2.record_event();
    ev2.mark_complete();
    backend.fail_sync.store(true, Ordering::Release);
    {
        let mut vm = buf.view_mut();
        vm.bind_event(ev1.clone());
        vm.bind_event(ev2);
    }
    assert!(
        !ev1.is_complete(),
        "failed ev1 must stay incomplete after drop(vm)"
    );
    drop(buf);
    assert_eq!(ctx.pool().allocated_bytes(), 0);
    assert_eq!(
        ctx.pool().pooled_bytes(),
        0,
        "unsynchronized buffer must never be returned to free pool"
    );
    assert_eq!(backend.free_calls.load(Ordering::Relaxed), 1);

    // 2. If backend recovers before GpuBuffer::drop, retained event retries via view()
    //    and the buffer is safely pooled on drop.
    let mut buf2 = GpuBuffer::alloc(&ctx, 128).expect("alloc 2");
    let ev_retry = s1.record_event();
    backend.fail_sync.store(true, Ordering::Release);
    {
        let mut vm = buf2.view_mut();
        vm.bind_event(ev_retry.clone());
    }
    assert!(!ev_retry.is_complete());
    backend.fail_sync.store(false, Ordering::Release);
    let _v = buf2.view();
    assert!(
        ev_retry.is_complete(),
        "retained event must retry and complete on view()"
    );
    drop(buf2);
    assert_eq!(ctx.pool().pooled_bytes(), 128);
    assert_eq!(backend.free_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn peer_token_shares_default_backend_and_rejects_mixed_backends() {
    use bolt_core_spi::{BoltError, BoltResult, DeviceBackend};
    use std::sync::Arc;

    #[derive(Debug)]
    struct DummyBackend;

    impl DeviceBackend for DummyBackend {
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

    let c0 = DeviceContext::new(DeviceId(0), 1024, "sm_90");
    let c1 = DeviceContext::new(DeviceId(1), 1024, "sm_90");
    assert!(Arc::ptr_eq(c0.backend(), c1.backend()));
    #[cfg(feature = "cuda-stub")]
    assert!(PeerAccessibleToken::grant(&c0, &c1).is_ok());
    #[cfg(not(feature = "cuda-stub"))]
    assert!(matches!(
        PeerAccessibleToken::grant(&c0, &c1),
        Err(BoltError::Unsupported(_))
    ));

    let custom_a = DeviceContext::with_backend(DeviceId(0), 1024, "sm_90", Arc::new(DummyBackend));
    let custom_b = DeviceContext::with_backend(DeviceId(1), 1024, "sm_90", Arc::new(DummyBackend));
    assert!(matches!(
        PeerAccessibleToken::grant(&custom_a, &custom_b),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        PeerAccessibleToken::grant(&c0, &custom_b),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[cfg(not(feature = "cuda-stub"))]
#[test]
fn device_context_new_fails_closed_without_cuda_stub() {
    use bolt_core_spi::{BoltError, GpuBuffer};

    let c0 = DeviceContext::new(DeviceId(0), 4096, "sm_90");
    let c1 = DeviceContext::new(DeviceId(1), 4096, "sm_90");
    assert!(matches!(
        GpuBuffer::alloc(&c0, 64),
        Err(BoltError::Unsupported(_))
    ));
    assert!(matches!(
        PeerAccessibleToken::grant(&c0, &c1),
        Err(BoltError::Unsupported(_))
    ));
    let stream = c0.create_stream(StreamPriority::Normal);
    assert!(matches!(
        stream.synchronize(),
        Err(BoltError::Unsupported(_))
    ));
    // Pool reservation must be rolled back on failed alloc.
    assert_eq!(c0.pool().allocated_bytes(), 0);
}
