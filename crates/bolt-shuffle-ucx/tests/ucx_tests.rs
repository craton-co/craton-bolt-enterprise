// SPDX-License-Identifier: BUSL-1.1

#[cfg(feature = "cuda-stub")]
use bolt_core_spi::ShuffleTransportSpi;
use bolt_core_spi::{BoltError, DeviceContext, DeviceId, GpuBuffer, StageId, StreamPriority};
use bolt_shuffle_ucx::{
    PendingRdmaBorrow, ShuffleBackendKind, UcxEndpoint, UcxTransport, UcxTransportConfig,
};

fn make_transport(config: UcxTransportConfig) -> Result<UcxTransport, BoltError> {
    let ctx = DeviceContext::new(DeviceId(0), 4 * 1024 * 1024, "sm_90");
    let ep = UcxEndpoint::new("worker-0", vec![1, 2, 3, 4]);
    UcxTransport::new(ctx, ep, config)
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn rdma_path_selected_when_peermem_detected() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: true,
        prefer_nccl: false,
        tcp_fallback_enabled: true,
        peermem_detected: true,
    })
    .unwrap();
    assert_eq!(transport.backend(), ShuffleBackendKind::GpudirectRdma);

    let payload = b"rdma-zero-copy-partition";
    let src = GpuBuffer::from_bytes(transport.ctx(), payload).unwrap();
    let dst = transport
        .exchange_partitions(StageId(1), 0, src.view())
        .await
        .unwrap();

    assert_eq!(dst.copy_to_host(), payload);
    assert_eq!(transport.rdma_bytes(), payload.len() as u64);
    assert_eq!(transport.tcp_fallback_bytes(), 0);
    assert_eq!(transport.exchanges_completed(), 1);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn tcp_fallback_when_peermem_absent() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: true,
        prefer_nccl: false,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .unwrap();
    assert_eq!(transport.backend(), ShuffleBackendKind::PinnedTcpFallback);

    let payload = b"tcp-staged-partition";
    let src = GpuBuffer::from_bytes(transport.ctx(), payload).unwrap();
    let dst = transport
        .exchange_partitions(StageId(2), 3, src.view())
        .await
        .unwrap();

    assert_eq!(dst.copy_to_host(), payload);
    assert_eq!(transport.tcp_fallback_bytes(), payload.len() as u64);
    assert_eq!(transport.rdma_bytes(), 0);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn nccl_backend_selected_when_preferred() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: false,
        prefer_nccl: true,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .unwrap();
    assert_eq!(transport.backend(), ShuffleBackendKind::NcclCollective);

    let payload = b"nccl-partition";
    let src = GpuBuffer::from_bytes(transport.ctx(), payload).unwrap();
    let _ = transport
        .exchange_partitions(StageId(3), 1, src.view())
        .await
        .unwrap();
    assert_eq!(transport.nccl_bytes(), payload.len() as u64);
}

#[test]
fn unsupported_when_rdma_missing_and_fallback_disabled() {
    let err = make_transport(UcxTransportConfig {
        prefer_rdma: true,
        prefer_nccl: false,
        tcp_fallback_enabled: false,
        peermem_detected: false,
    })
    .unwrap_err();
    assert!(matches!(err, BoltError::Unsupported(_)));
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn exchange_partitions_via_spi_rejects_foreign_context() {
    let transport = make_transport(UcxTransportConfig::default()).unwrap();
    let spi: &dyn ShuffleTransportSpi = &transport;

    let other_ctx = DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90");
    let foreign = GpuBuffer::from_bytes(&other_ctx, b"bad").unwrap();
    let err = spi
        .exchange_partitions(StageId(9), 0, foreign.view())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::ContextMismatch { .. }));

    #[cfg(feature = "cuda-stub")]
    {
        let empty = GpuBuffer::alloc(transport.ctx(), 0).unwrap();
        let out = spi
            .exchange_partitions(StageId(9), 1, empty.view())
            .await
            .unwrap();
        assert!(out.is_empty());
    }
}

#[cfg(feature = "cuda-stub")]
#[test]
fn pending_rdma_borrow_requires_both_completions() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"inflight").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let handle = pending.completion_handle();

    assert!(!pending.is_complete());
    let pending = pending.try_release().unwrap_err();

    handle.store(true, std::sync::atomic::Ordering::Release);
    assert!(pending.is_rdma_complete());
    assert!(!pending.is_complete());
    let pending = pending.try_release().unwrap_err();

    pending.event().mark_complete();
    assert!(pending.is_complete());
    assert!(pending.try_release().is_ok());
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn allreduce_sum_f64_reduces_symmetrically() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: false,
        prefer_nccl: true,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .unwrap();

    let mut workers = vec![
        vec![1.0, 2.0, 3.0],
        vec![10.0, 20.0, 30.0],
        vec![0.5, -2.0, 7.0],
        vec![-1.5, 0.0, 0.0],
    ];
    transport.allreduce_sum_f64(&mut workers).await.unwrap();
    for w in &workers {
        assert_eq!(w, &[10.0, 20.0, 40.0]);
    }
    assert_eq!(transport.nccl_bytes(), 4 * 3 * 8);

    let mut empty: Vec<Vec<f64>> = Vec::new();
    transport.allreduce_sum_f64(&mut empty).await.unwrap();

    let mut mismatch = vec![vec![1.0, 2.0], vec![3.0]];
    let err = transport
        .allreduce_sum_f64(&mut mismatch)
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));
}

#[test]
fn register_peer_replaces_existing_node_and_validates() {
    let transport = make_transport(UcxTransportConfig::default()).unwrap();
    transport
        .try_register_peer(UcxEndpoint::new("worker-1", vec![1]))
        .unwrap();
    transport
        .try_register_peer(UcxEndpoint::new("worker-1", vec![2, 3]))
        .unwrap();
    assert!(transport
        .try_register_peer(UcxEndpoint::new("", vec![1]))
        .is_err());
    let peers = transport.peers();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].address_bytes, vec![2, 3]);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn allreduce_sum_f64_single_rank_fast_path_records_zero_bytes() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: false,
        prefer_nccl: true,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .unwrap();

    let mut single = vec![vec![1.5, -2.5, 42.0]];
    transport.allreduce_sum_f64(&mut single).await.unwrap();
    assert_eq!(single[0], vec![1.5, -2.5, 42.0]);
    assert_eq!(transport.nccl_bytes(), 0);
    assert_eq!(transport.exchanges_completed(), 0);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn allreduce_sum_f64_empty_buffers_skip_exchange_counting() {
    let transport = make_transport(UcxTransportConfig {
        prefer_rdma: false,
        prefer_nccl: true,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .unwrap();

    let mut empty_elems: Vec<Vec<f64>> = vec![Vec::new(), Vec::new()];
    transport.allreduce_sum_f64(&mut empty_elems).await.unwrap();
    assert_eq!(transport.nccl_bytes(), 0);
    assert_eq!(transport.exchanges_completed(), 0);

    // Length mismatch against an empty rank must still fail validation.
    let mut mismatch = vec![Vec::new(), vec![1.0]];
    let err = transport
        .allreduce_sum_f64(&mut mismatch)
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn pending_rdma_borrow_drop_waits_for_attached_driver_drain_ack() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"inflight-rdma-payload").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let drain_handle = pending.attach_driver();

    let driver_drained = Arc::new(AtomicBool::new(false));
    let driver_drained_clone = Arc::clone(&driver_drained);
    let driver = std::thread::spawn(move || {
        while !drain_handle.is_cancelled() {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        driver_drained_clone.store(true, Ordering::Release);
        drain_handle.acknowledge_drained();
    });

    // Drop must block until the background driver observes cancellation and acknowledges drain.
    drop(pending);
    assert!(
        driver_drained.load(Ordering::Acquire),
        "PendingRdmaBorrow::drop returned before attached driver acknowledged drain"
    );
    driver.join().unwrap();
}

#[test]
fn pending_rdma_borrow_prevents_mutable_alias() {
    let t = trybuild::TestCases::new();
    t.compile_fail("tests/ui/pending_rdma_alias.rs");
}

#[cfg(feature = "cuda-stub")]
#[test]
fn pending_rdma_borrow_drop_cancels_and_drains_inflight() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"inflight").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let cancel = pending.cancellation_handle();
    let done = pending.completion_handle();
    drop(pending);
    assert!(cancel.load(std::sync::atomic::Ordering::Acquire));
    assert!(done.load(std::sync::atomic::Ordering::Acquire));

    // PendingRdmaBorrow::try_new rejects mismatched DeviceContext between view and event.
    let other = DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90");
    let foreign_ev = other.create_stream(StreamPriority::Normal).record_event();
    assert!(matches!(
        PendingRdmaBorrow::try_new(buf.view(), foreign_ev),
        Err(BoltError::ContextMismatch { .. })
    ));

    // try_register_peer rejects empty/self endpoints.
    let transport = make_transport(UcxTransportConfig::default()).unwrap();
    assert!(transport
        .try_register_peer(UcxEndpoint::new("", vec![1]))
        .is_err());
    let local_id = transport.local_endpoint().node_id.clone();
    assert!(transport
        .try_register_peer(UcxEndpoint::new(local_id, vec![1]))
        .is_err());
    assert!(transport
        .try_register_peer(UcxEndpoint::new("node-1", vec![]))
        .is_err());
    assert!(transport
        .try_register_peer(UcxEndpoint::new("node-1", vec![9]))
        .is_ok());
}

#[cfg(feature = "cuda-stub")]
#[test]
fn dropping_drain_handle_without_ack_unblocks_pending_drop() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"inflight-panic-payload").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let drain_handle = pending.attach_driver();
    let drain_clone = drain_handle.clone();

    let driver_dropped = Arc::new(AtomicBool::new(false));
    let driver_dropped_clone = Arc::clone(&driver_dropped);
    let driver = std::thread::spawn(move || {
        while !drain_handle.is_cancelled() {
            std::thread::yield_now();
        }
        // Dropping one clone must not prematurely release while another handle exists.
        drop(drain_clone);
        std::thread::sleep(Duration::from_millis(20));
        driver_dropped_clone.store(true, Ordering::Release);
        drop(drain_handle);
    });

    drop(pending);
    assert!(
        driver_dropped.load(Ordering::Acquire),
        "PendingRdmaBorrow::drop returned before final RdmaDrainHandle dropped"
    );
    driver.join().unwrap();
}

#[cfg(feature = "cuda-stub")]
#[test]
fn mark_rdma_complete_notifies_drain_barrier() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"inflight-complete-payload").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let drain_handle = pending.attach_driver();

    pending.mark_rdma_complete();
    // Must not block waiting for the still-live unacknowledged drain_handle.
    drop(pending);
    assert!(!drain_handle.is_cancelled());
}

#[test]
fn select_backend_rdma_to_nccl_fallback_and_all_disabled_error() {
    let nccl_fallback = make_transport(UcxTransportConfig {
        prefer_rdma: true,
        prefer_nccl: true,
        tcp_fallback_enabled: true,
        peermem_detected: false,
    })
    .expect("RDMA->NCCL fallback");
    assert_eq!(nccl_fallback.backend(), ShuffleBackendKind::NcclCollective);

    let err = make_transport(UcxTransportConfig {
        prefer_rdma: false,
        prefer_nccl: false,
        tcp_fallback_enabled: false,
        peermem_detected: false,
    })
    .unwrap_err();
    assert!(matches!(err, BoltError::Unsupported(_)));
}

#[test]
fn ucx_transport_new_validates_local_endpoint_and_rejects_whitespace_self_peer() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");

    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new("", vec![1]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new("   ", vec![1]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new("worker-0", vec![]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));

    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new("worker-0", vec![1, 2]),
        UcxTransportConfig::default(),
    )
    .unwrap();
    for padded_self in ["worker-0 ", " worker-0", " worker-0 \t"] {
        assert!(matches!(
            transport.try_register_peer(UcxEndpoint::new(padded_self, vec![3])),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    // Remote peer node_id is trimmed and deduplicated.
    transport
        .try_register_peer(UcxEndpoint::new(" worker-2 ", vec![9]))
        .unwrap();
    let peers = transport.peers();
    assert_eq!(peers.len(), 1);
    assert_eq!(peers[0].node_id, "worker-2");
}

#[cfg(feature = "cuda-stub")]
#[test]
fn multi_handle_drain_waits_until_all_clones_acknowledge() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"multi-handle-rdma").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let h1 = pending.attach_driver();
    let h2 = h1.clone();

    let second_done = Arc::new(AtomicBool::new(false));
    let second_done_clone = Arc::clone(&second_done);
    let driver = std::thread::spawn(move || {
        while !h1.is_cancelled() {
            std::thread::yield_now();
        }
        // First handle acknowledging (even twice) must NOT unblock drop while h2 is active.
        h1.acknowledge_drained();
        h1.acknowledge_drained();
        std::thread::sleep(Duration::from_millis(25));
        second_done_clone.store(true, Ordering::Release);
        h2.acknowledge_drained();
    });

    drop(pending);
    assert!(
        second_done.load(Ordering::Acquire),
        "PendingRdmaBorrow::drop returned before second RdmaDrainHandle acknowledged"
    );
    driver.join().unwrap();
}

#[cfg(feature = "cuda-stub")]
#[test]
fn completion_handle_store_unblocks_drop_with_attached_driver() {
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"completion-handle-rdma").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let _driver_handle = pending.attach_driver();
    let completion = pending.completion_handle();
    let cancel = pending.cancellation_handle();

    let completer = std::thread::spawn(move || {
        while !cancel.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(15));
        completion.store(true, Ordering::Release);
    });

    // Must unblock promptly via wait_for + rdma_completed check instead of deadlocking.
    drop(pending);
    completer.join().unwrap();
}

#[test]
fn concurrent_completion_before_cancel_exits_cleanly_without_cancelling_or_warning() {
    use bolt_core_spi::{BoltResult, DeviceBackend};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[derive(Debug)]
    struct CompletingSyncBackend {
        target: Mutex<Option<Arc<AtomicBool>>>,
    }

    impl DeviceBackend for CompletingSyncBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if let Some(done) = self.target.lock().unwrap().take() {
                // Simulate concurrent RDMA completion arriving before drop acquires drain lock.
                done.store(true, Ordering::Release);
            }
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
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() <= tracing::Level::WARN {
                self.0.fetch_add(1, Ordering::AcqRel);
            }
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    let backend = Arc::new(CompletingSyncBackend {
        target: Mutex::new(None),
    });
    let ctx =
        DeviceContext::with_backend(DeviceId(0), 1024 * 1024, "sm_90", Arc::clone(&backend) as _);
    let buf = GpuBuffer::from_bytes(&ctx, b"race-complete-rdma").unwrap();
    let warn_count = Arc::new(AtomicUsize::new(0));
    let subscriber = WarnCounter(Arc::clone(&warn_count));

    // Case 1: completion_handle().store(true) fires concurrently before drop cancels.
    let ev1 = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending1 = PendingRdmaBorrow::new(buf.view(), ev1);
    let _driver1 = pending1.attach_driver();
    let done1 = pending1.completion_handle();
    let cancel1 = pending1.cancellation_handle();
    *backend.target.lock().unwrap() = Some(Arc::clone(&done1));
    tracing::subscriber::with_default(subscriber, || {
        drop(pending1);
    });
    assert!(done1.load(Ordering::Acquire));
    assert!(
        !cancel1.load(Ordering::Acquire),
        "must not cancel when concurrent completion_handle().store(true) finished first"
    );
    assert_eq!(warn_count.load(Ordering::Acquire), 0);

    // Case 2: completion_handle().store(true) fires inside wait_for loop -> must not emit warning.
    let ev2 = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending2 = PendingRdmaBorrow::new(buf.view(), ev2);
    let _driver2 = pending2.attach_driver();
    let done2 = pending2.completion_handle();
    let cancel2 = pending2.cancellation_handle();
    let completer = std::thread::spawn(move || {
        while !cancel2.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(15));
        done2.store(true, Ordering::Release);
    });
    let warn_count2 = Arc::new(AtomicUsize::new(0));
    let subscriber2 = WarnCounter(Arc::clone(&warn_count2));
    tracing::subscriber::with_default(subscriber2, || {
        drop(pending2);
    });
    completer.join().unwrap();
    assert_eq!(
        warn_count2.load(Ordering::Acquire),
        0,
        "must not emit dropped-before-completion warning when loop exited with is_rdma_complete()"
    );
}

#[test]
fn ucx_transport_new_trims_local_node_id() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new("  worker-0 \t", vec![1, 2]),
        UcxTransportConfig::default(),
    )
    .unwrap();
    assert_eq!(transport.local_endpoint().node_id, "worker-0");
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new("worker-0", vec![3])),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn ucx_transport_rejects_non_tab_control_chars_before_trimming() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let bad_ids = [
        "\nworker-0",
        "worker-0\n",
        "\rworker-0",
        "worker-0\r\n",
        "\u{0085}worker-0",
        "worker-0\u{0085}",
        "worker\t0",
        "  \n  ",
    ];
    for bad_id in bad_ids {
        assert!(
            matches!(
                UcxTransport::new(
                    ctx.clone(),
                    UcxEndpoint::new(bad_id, vec![1, 2]),
                    UcxTransportConfig::default(),
                ),
                Err(BoltError::InvalidArgument(_))
            ),
            "expected InvalidArgument for local node_id {bad_id:?}"
        );
    }

    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new("worker-0", vec![1, 2]),
        UcxTransportConfig::default(),
    )
    .unwrap();
    for bad_id in bad_ids {
        assert!(
            matches!(
                transport.try_register_peer(UcxEndpoint::new(bad_id, vec![3])),
                Err(BoltError::InvalidArgument(_))
            ),
            "expected InvalidArgument for peer node_id {bad_id:?}"
        );
    }

    transport
        .try_register_peer(UcxEndpoint::new("peer-0", vec![9]))
        .unwrap();
    for bad_peer in ["\npeer-0", "peer-0\n", "\rpeer-0", "peer-0\u{0085}"] {
        assert!(
            !transport.unregister_peer(bad_peer),
            "expected unregister_peer({bad_peer:?}) to return false"
        );
    }
    assert_eq!(transport.peers().len(), 1);
    assert!(transport.unregister_peer("  peer-0 \t"));
    assert!(transport.peers().is_empty());
}

#[test]
fn ucx_transport_unregister_peer_allows_reregister_at_capacity() {
    let transport = make_transport(UcxTransportConfig::default()).unwrap();
    for i in 0..bolt_shuffle_ucx::MAX_PEERS {
        transport
            .try_register_peer(UcxEndpoint::new(format!("peer-{i}"), vec![1]))
            .unwrap();
    }
    assert_eq!(transport.peers().len(), bolt_shuffle_ucx::MAX_PEERS);

    // At capacity, registering a new peer must fail.
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new("peer-overflow", vec![2])),
        Err(BoltError::InvalidArgument(_))
    ));

    // Whitespace-only or unknown peer returns false; trimmed existing peer returns true once.
    assert!(!transport.unregister_peer("   "));
    assert!(!transport.unregister_peer("nonexistent"));
    assert!(transport.unregister_peer("  peer-0 \t"));
    assert!(!transport.unregister_peer("peer-0"));
    assert_eq!(transport.peers().len(), bolt_shuffle_ucx::MAX_PEERS - 1);

    // Re-registering at capacity now succeeds.
    transport
        .try_register_peer(UcxEndpoint::new("peer-replacement", vec![3]))
        .unwrap();
    assert_eq!(transport.peers().len(), bolt_shuffle_ucx::MAX_PEERS);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn custom_ucx_driver_backend_injection_intercepts_exchange() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use bolt_core_spi::{BoltResult, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug, Default)]
    struct CountingDriverBackend {
        calls: AtomicUsize,
    }

    impl UcxDriverBackend for CountingDriverBackend {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            _stream: &bolt_core_spi::CudaStream,
            _request_id: u64,
            backend: ShuffleBackendKind,
            stage_id: StageId,
            partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            assert_eq!(backend, ShuffleBackendKind::GpudirectRdma);
            assert_eq!(stage_id, StageId(11));
            assert_eq!(partition_id, 4);
            self.calls.fetch_add(1, Ordering::Relaxed);
            // Reverse payload bytes so we prove the custom driver produced the output buffer.
            let mut bytes = view.as_slice_stub().to_vec();
            bytes.reverse();
            GpuBuffer::from_bytes(ctx, &bytes)
        }
    }

    let ctx = DeviceContext::new(DeviceId(0), 4 * 1024 * 1024, "sm_90");
    let driver = Arc::new(CountingDriverBackend::default());
    let transport = UcxTransport::with_driver(
        ctx,
        UcxEndpoint::new("worker-0", vec![1, 2, 3, 4]),
        UcxTransportConfig {
            prefer_rdma: true,
            prefer_nccl: false,
            tcp_fallback_enabled: true,
            peermem_detected: true,
        },
        driver.clone(),
    )
    .unwrap();

    let src = GpuBuffer::from_bytes(transport.ctx(), b"ucx-native-seam").unwrap();
    let dst = transport
        .exchange_partitions(StageId(11), 4, src.view())
        .await
        .unwrap();

    assert_eq!(driver.calls.load(Ordering::Relaxed), 1);
    assert_eq!(dst.copy_to_host(), b"maes-evitan-xcu");
    assert_eq!(transport.rdma_bytes(), b"ucx-native-seam".len() as u64);
    assert_eq!(transport.exchanges_completed(), 1);
}

#[test]
fn ucx_endpoint_rejects_oversized_address_bytes() {
    use bolt_shuffle_ucx::MAX_UCX_ADDRESS_BYTES;

    assert_eq!(MAX_UCX_ADDRESS_BYTES, 65_536);
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");

    // Local endpoint exceeding MAX_UCX_ADDRESS_BYTES is rejected.
    let oversized = vec![0xABu8; MAX_UCX_ADDRESS_BYTES + 1];
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new("worker-0", oversized.clone()),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));

    // Exact cap succeeds for local and remote endpoints; cap + 1 fails for remote.
    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new("worker-0", vec![1u8; MAX_UCX_ADDRESS_BYTES]),
        UcxTransportConfig::default(),
    )
    .expect("exact MAX_UCX_ADDRESS_BYTES local endpoint");

    assert!(transport
        .try_register_peer(UcxEndpoint::new(
            "worker-1",
            vec![2u8; MAX_UCX_ADDRESS_BYTES]
        ))
        .is_ok());
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new("worker-2", oversized)),
        Err(BoltError::InvalidArgument(_))
    ));
    assert_eq!(transport.peers().len(), 1);
}

#[test]
fn ucx_endpoint_rejects_oversized_node_id() {
    use bolt_shuffle_ucx::MAX_UCX_NODE_ID_BYTES;

    assert_eq!(MAX_UCX_NODE_ID_BYTES, 1024);
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");

    let oversized_id = "n".repeat(MAX_UCX_NODE_ID_BYTES + 1);
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new(oversized_id.clone(), vec![1u8; 8]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));

    let exact_id = "w".repeat(MAX_UCX_NODE_ID_BYTES);
    let padded_exact_id = format!("  {exact_id}  ");
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new(padded_exact_id.clone(), vec![1u8; 8]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));
    let padded_short_id = format!(
        "{}worker-x{}",
        " ".repeat(MAX_UCX_NODE_ID_BYTES),
        " ".repeat(8)
    );
    assert!(matches!(
        UcxTransport::new(
            ctx.clone(),
            UcxEndpoint::new(padded_short_id.clone(), vec![1u8; 8]),
            UcxTransportConfig::default()
        ),
        Err(BoltError::InvalidArgument(_))
    ));

    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new(exact_id, vec![1u8; 8]),
        UcxTransportConfig::default(),
    )
    .expect("exact MAX_UCX_NODE_ID_BYTES local node_id");
    assert_eq!(
        transport.local_endpoint().node_id.len(),
        MAX_UCX_NODE_ID_BYTES
    );

    assert!(transport
        .try_register_peer(UcxEndpoint::new(
            "p".repeat(MAX_UCX_NODE_ID_BYTES),
            vec![2u8; 8]
        ))
        .is_ok());
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new(oversized_id, vec![2u8; 8])),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new(padded_exact_id, vec![2u8; 8])),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        transport.try_register_peer(UcxEndpoint::new(padded_short_id, vec![2u8; 8])),
        Err(BoltError::InvalidArgument(_))
    ));
    assert_eq!(transport.peers().len(), 1);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn scoped_with_rdma_send_and_cancel_safe_future() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use bolt_core_spi::{BoltResult, GpuView};
    use bolt_shuffle_ucx::{RdmaSendFuture, UcxDriverBackend};

    #[derive(Debug, Default)]
    struct TrackingDriver {
        exchanges: AtomicUsize,
        fail_next: AtomicBool,
        exchanged_ids: Mutex<Vec<u64>>,
        cancelled_ids: Mutex<Vec<u64>>,
    }

    impl UcxDriverBackend for TrackingDriver {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            _stream: &bolt_core_spi::CudaStream,
            request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            self.exchanges.fetch_add(1, Ordering::Relaxed);
            self.exchanged_ids.lock().unwrap().push(request_id);
            if self.fail_next.swap(false, Ordering::AcqRel) {
                return Err(BoltError::Internal("simulated rdma failure".into()));
            }
            GpuBuffer::from_bytes(ctx, view.as_slice_stub())
        }

        fn cancel_request(&self, request_id: u64) {
            self.cancelled_ids.lock().unwrap().push(request_id);
        }
    }

    fn assert_send<T: Send>(_: &T) {}

    let ctx = DeviceContext::new(DeviceId(0), 4 * 1024 * 1024, "sm_90");
    let other_ctx = DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90");
    let driver = Arc::new(TrackingDriver::default());
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1, 2, 3]),
        UcxTransportConfig {
            prefer_rdma: true,
            prefer_nccl: false,
            tcp_fallback_enabled: true,
            peermem_detected: true,
        },
        driver.clone(),
    )
    .unwrap();

    let payload = b"scoped-and-cancel-safe";
    let src = GpuBuffer::from_bytes(&ctx, payload).unwrap();
    let foreign = GpuBuffer::from_bytes(&other_ctx, b"bad").unwrap();

    // 1. with_rdma_send happy path.
    let copied = transport
        .with_rdma_send(StageId(1), 2, src.view(), |buf| buf.copy_to_host())
        .unwrap();
    assert_eq!(copied, payload);
    assert_eq!(driver.exchanges.load(Ordering::Relaxed), 1);
    assert!(driver.cancelled_ids.lock().unwrap().is_empty());
    assert_eq!(transport.rdma_bytes(), payload.len() as u64);
    assert_eq!(transport.exchanges_completed(), 1);

    // 2. with_rdma_send foreign context rejected without calling driver or cancel.
    let err = transport
        .with_rdma_send(StageId(1), 2, foreign.view(), |_| ())
        .unwrap_err();
    assert!(matches!(err, BoltError::ContextMismatch { .. }));
    assert_eq!(driver.exchanges.load(Ordering::Relaxed), 1);
    assert!(driver.cancelled_ids.lock().unwrap().is_empty());

    // 3. with_rdma_send driver error triggers cancel_request.
    driver.fail_next.store(true, Ordering::Release);
    let err = transport
        .with_rdma_send(StageId(1), 3, src.view(), |_| ())
        .unwrap_err();
    assert!(matches!(err, BoltError::Internal(_)));
    assert_eq!(driver.cancelled_ids.lock().unwrap().len(), 1);
    assert_eq!(
        driver.cancelled_ids.lock().unwrap().last(),
        driver.exchanged_ids.lock().unwrap().last(),
        "the driver must be able to match the cancel to the exchange it was given"
    );

    // 4. exchange_partitions_cancel_safe returns a Send RdmaSendFuture.
    let fut: RdmaSendFuture<'_> =
        transport.exchange_partitions_cancel_safe(StageId(2), 0, src.view());
    assert_send(&fut);
    let out = fut.await.unwrap();
    assert_eq!(out.copy_to_host(), payload);
    assert_eq!(transport.exchanges_completed(), 2);
    assert_eq!(driver.cancelled_ids.lock().unwrap().len(), 1);

    // A failed cancel-safe exchange also cancels the id the driver was given.
    driver.fail_next.store(true, Ordering::Release);
    let failing = transport.exchange_partitions_cancel_safe(StageId(2), 0, src.view());
    let failing_id = failing.request_id();
    failing.await.unwrap_err();
    assert_eq!(
        driver.exchanged_ids.lock().unwrap().last(),
        Some(&failing_id)
    );
    assert_eq!(
        driver.cancelled_ids.lock().unwrap().last(),
        Some(&failing_id)
    );

    // 5. Dropping RdmaSendFuture before completion cancels the driver request ID.
    let dropped_fut = transport.exchange_partitions_cancel_safe(StageId(2), 1, src.view());
    let req_id = dropped_fut.request_id();
    drop(dropped_fut);
    assert_eq!(driver.cancelled_ids.lock().unwrap().last(), Some(&req_id));
    assert_eq!(transport.exchanges_completed(), 2);

    // 6. Foreign context in exchange_partitions_cancel_safe yields Err without cancel.
    let cancels_before = driver.cancelled_ids.lock().unwrap().len();
    let err = transport
        .exchange_partitions_cancel_safe(StageId(2), 2, foreign.view())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::ContextMismatch { .. }));
    assert_eq!(driver.cancelled_ids.lock().unwrap().len(), cancels_before);
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn spi_exchange_partitions_cancels_on_drop_and_driver_error() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use bolt_core_spi::{BoltResult, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug, Default)]
    struct CancelTrackingDriver {
        fail: AtomicBool,
        cancelled: Mutex<Vec<u64>>,
    }

    impl UcxDriverBackend for CancelTrackingDriver {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            _stream: &bolt_core_spi::CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            if self.fail.load(Ordering::Acquire) {
                return Err(BoltError::Internal("driver boom".into()));
            }
            GpuBuffer::from_bytes(ctx, view.as_slice_stub())
        }

        fn cancel_request(&self, request_id: u64) {
            self.cancelled.lock().unwrap().push(request_id);
        }
    }

    let ctx = DeviceContext::new(DeviceId(0), 4 * 1024 * 1024, "sm_90");
    let driver = Arc::new(CancelTrackingDriver::default());
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1, 2, 3]),
        UcxTransportConfig::default(),
        driver.clone(),
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"cancel-via-spi").unwrap();
    let spi: &dyn ShuffleTransportSpi = &transport;

    // Dropping the future returned by ShuffleTransportSpi::exchange_partitions cancels the request.
    let fut = spi.exchange_partitions(StageId(7), 0, src.view());
    drop(fut);
    assert_eq!(driver.cancelled.lock().unwrap().len(), 1);

    // Driver error inside ShuffleTransportSpi::exchange_partitions also cancels the request.
    driver.fail.store(true, Ordering::Release);
    let err = spi
        .exchange_partitions(StageId(7), 1, src.view())
        .await
        .unwrap_err();
    assert!(matches!(err, BoltError::Internal(_)));
    assert_eq!(driver.cancelled.lock().unwrap().len(), 2);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn dropping_or_acking_drain_handle_does_not_mark_rdma_complete_or_skip_next_handle() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"reuse-drain-handle").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    ev.mark_complete();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);

    // First handle acks/drops without calling mark_rdma_complete().
    let h1 = pending.attach_driver();
    h1.acknowledge_drained();
    drop(h1);
    assert!(!pending.is_rdma_complete());
    let pending = pending.try_release().unwrap_err();

    // Attaching a second handle must still be cancelled and drained by PendingRdmaBorrow::drop.
    let h2 = pending.attach_driver();
    let h2_drained = Arc::new(AtomicBool::new(false));
    let h2_drained_clone = Arc::clone(&h2_drained);
    let driver = std::thread::spawn(move || {
        while !h2.is_cancelled() {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        h2_drained_clone.store(true, Ordering::Release);
        h2.acknowledge_drained();
    });

    drop(pending);
    assert!(
        h2_drained.load(Ordering::Acquire),
        "PendingRdmaBorrow::drop skipped waiting for second attached RdmaDrainHandle"
    );
    driver.join().unwrap();
}

#[test]
fn ucx_endpoint_rejects_control_characters_in_node_id() {
    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let bad_ids = [
        "worker-0\0spoof",
        "worker-0\ninjected",
        "worker-0\r\ninjected",
        "worker-0\tmid",
        "\0\0",
        "worker-\x1b[31mred",
        "worker-\x7f",
        "worker-\u{0085}nel",
    ];
    for bad in bad_ids {
        assert!(
            matches!(
                UcxTransport::new(
                    ctx.clone(),
                    UcxEndpoint::new(bad, vec![1, 2]),
                    UcxTransportConfig::default()
                ),
                Err(BoltError::InvalidArgument(_))
            ),
            "expected InvalidArgument for local node_id {bad:?}"
        );
    }

    let transport = UcxTransport::new(
        ctx,
        UcxEndpoint::new("worker-0", vec![1, 2]),
        UcxTransportConfig::default(),
    )
    .unwrap();
    for bad in bad_ids {
        assert!(
            matches!(
                transport.try_register_peer(UcxEndpoint::new(bad, vec![3, 4])),
                Err(BoltError::InvalidArgument(_))
            ),
            "expected InvalidArgument for peer node_id {bad:?}"
        );
    }
    assert!(transport.peers().is_empty());
}

#[cfg(feature = "cuda-stub")]
#[test]
fn cloning_acknowledged_drain_handle_does_not_resurrect_active_count() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"acked-clone-rdma").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let h1 = Arc::new(pending.attach_driver());

    h1.acknowledge_drained();
    // Cloning after acknowledge_drained() must yield an already-acknowledged handle so
    // PendingRdmaBorrow::drop does not wait for a resurrected ghost handle.
    let resurrected = (*h1).clone();
    let start = Instant::now();
    drop(pending);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "cloning an acknowledged RdmaDrainHandle stalled PendingRdmaBorrow::drop"
    );
    drop(resurrected);
    drop(h1);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn completed_rdma_borrow_drop_does_not_set_cancelled() {
    use std::sync::atomic::Ordering;

    let ctx = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
    let buf = GpuBuffer::from_bytes(&ctx, b"already-complete").unwrap();

    // Case 1: completed via mark_rdma_complete().
    let ev1 = ctx.create_stream(StreamPriority::Normal).record_event();
    let p1 = PendingRdmaBorrow::new(buf.view(), ev1);
    let h1 = p1.attach_driver();
    let c1 = p1.cancellation_handle();
    p1.mark_rdma_complete();
    drop(p1);
    assert!(!h1.is_cancelled());
    assert!(!c1.load(Ordering::Acquire));

    // Case 2: completed directly via completion_handle().
    let ev2 = ctx.create_stream(StreamPriority::Normal).record_event();
    let p2 = PendingRdmaBorrow::new(buf.view(), ev2);
    let h2 = p2.attach_driver();
    let done2 = p2.completion_handle();
    let c2 = p2.cancellation_handle();
    done2.store(true, Ordering::Release);
    drop(p2);
    assert!(!h2.is_cancelled());
    assert!(!c2.load(Ordering::Acquire));
}

#[test]
fn rdma_send_future_panic_cancels_before_draining_pending_borrow() {
    use std::future::Future;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Waker};

    use bolt_core_spi::{BoltResult, DeviceBackend, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug)]
    struct SyncLogBackend(Arc<Mutex<Vec<&'static str>>>);

    impl DeviceBackend for SyncLogBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.0.lock().unwrap().push("sync");
            Ok(())
        }
    }

    #[derive(Debug)]
    struct PanickingDriver(Arc<Mutex<Vec<&'static str>>>);

    impl UcxDriverBackend for PanickingDriver {
        fn exchange_partition(
            &self,
            _ctx: &Arc<DeviceContext>,
            _stream: &bolt_core_spi::CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            _view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            panic!("simulated driver panic during poll");
        }

        fn cancel_request(&self, _request_id: u64) {
            self.0.lock().unwrap().push("cancel");
        }
    }

    let order = Arc::new(Mutex::new(Vec::new()));
    let ctx = DeviceContext::with_backend(
        DeviceId(0),
        1024 * 1024,
        "sm_90",
        Arc::new(SyncLogBackend(Arc::clone(&order))),
    );
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1, 2, 3]),
        UcxTransportConfig::default(),
        Arc::new(PanickingDriver(Arc::clone(&order))),
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"panic-cancel-order").unwrap();

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut fut =
            Box::pin(transport.exchange_partitions_cancel_safe(StageId(3), 0, src.view()));
        let waker = Waker::noop();
        let mut cx = Context::from_waker(waker);
        let _ = fut.as_mut().poll(&mut cx);
    }));
    assert!(panicked.is_err());
    assert_eq!(
        *order.lock().unwrap(),
        vec!["cancel", "sync"],
        "cancel_request must run before PendingRdmaBorrow drains/synchronizes on panic unwind"
    );
}

#[test]
fn pending_rdma_borrow_drop_still_cancels_and_drains_if_event_sync_panics() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use bolt_core_spi::{BoltResult, DeviceBackend};

    #[derive(Debug)]
    struct PanicOnSyncBackend;

    impl DeviceBackend for PanicOnSyncBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            panic!("simulated synchronize_stream panic in PendingRdmaBorrow::drop");
        }
    }

    let ctx = DeviceContext::with_backend(
        DeviceId(0),
        1024 * 1024,
        "sm_90",
        Arc::new(PanicOnSyncBackend),
    );
    let buf = GpuBuffer::from_bytes(&ctx, b"panic-sync-drain").unwrap();
    let ev = ctx.create_stream(StreamPriority::Normal).record_event();
    let pending = PendingRdmaBorrow::new(buf.view(), ev);
    let drain_handle = pending.attach_driver();
    let cancel = pending.cancellation_handle();

    let driver_drained = Arc::new(AtomicBool::new(false));
    let driver_drained_clone = Arc::clone(&driver_drained);
    let driver = std::thread::spawn(move || {
        while !drain_handle.is_cancelled() {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        driver_drained_clone.store(true, Ordering::Release);
        drain_handle.acknowledge_drained();
    });

    drop(pending);
    assert!(
        cancel.load(Ordering::Acquire),
        "rdma_cancelled must be set even when event.synchronize() panics"
    );
    assert!(
        driver_drained.load(Ordering::Acquire),
        "PendingRdmaBorrow::drop must wait for attached driver drain even when event.synchronize() panics"
    );
    driver.join().unwrap();
}

#[test]
fn panicking_cancel_request_does_not_abort_unwind_or_mask_driver_error() {
    use std::future::Future;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Waker};

    use bolt_core_spi::{BoltResult, DeviceBackend, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug)]
    struct SyncFlagBackend(Arc<AtomicBool>);

    impl DeviceBackend for SyncFlagBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.0.store(true, Ordering::Release);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct PanicCancelDriver {
        panic_exchange: AtomicBool,
    }

    impl UcxDriverBackend for PanicCancelDriver {
        fn exchange_partition(
            &self,
            _ctx: &Arc<DeviceContext>,
            _stream: &bolt_core_spi::CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            _view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            if self.panic_exchange.load(Ordering::Acquire) {
                panic!("simulated exchange_partition panic");
            }
            Err(BoltError::Internal("original exchange error".into()))
        }

        fn cancel_request(&self, _request_id: u64) {
            panic!("simulated cancel_request panic");
        }
    }

    let synced = Arc::new(AtomicBool::new(false));
    let ctx = DeviceContext::with_backend(
        DeviceId(0),
        1024 * 1024,
        "sm_90",
        Arc::new(SyncFlagBackend(Arc::clone(&synced))),
    );
    let driver = Arc::new(PanicCancelDriver {
        panic_exchange: AtomicBool::new(false),
    });
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1, 2, 3]),
        UcxTransportConfig::default(),
        driver.clone(),
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"cancel-panic").unwrap();

    // 1. RdmaSendFuture::poll preserves original exchange error if cancel_request panics.
    let mut fut = Box::pin(transport.exchange_partitions_cancel_safe(StageId(1), 0, src.view()));
    let mut cx = Context::from_waker(Waker::noop());
    let poll = fut.as_mut().poll(&mut cx);
    assert!(matches!(
        poll,
        std::task::Poll::Ready(Err(BoltError::Internal(ref msg))) if msg == "original exchange error"
    ));

    // 2. with_rdma_send preserves original exchange error if cancel_request panics in CancelOnDrop.
    let err = transport
        .with_rdma_send(StageId(1), 1, src.view(), |_| ())
        .unwrap_err();
    assert!(matches!(err, BoltError::Internal(ref msg) if msg == "original exchange error"));

    // 3. Unwinding after exchange_partition panics must not abort when cancel_request also panics,
    // and PendingRdmaBorrow must still synchronize/drain.
    driver.panic_exchange.store(true, Ordering::Release);
    synced.store(false, Ordering::Release);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let mut fut =
            Box::pin(transport.exchange_partitions_cancel_safe(StageId(1), 2, src.view()));
        let mut cx = Context::from_waker(Waker::noop());
        let _ = fut.as_mut().poll(&mut cx);
    }));
    assert!(panicked.is_err());
    assert!(
        synced.load(Ordering::Acquire),
        "PendingRdmaBorrow must still sync/drain after exchange_partition and cancel_request both panic"
    );

    synced.store(false, Ordering::Release);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = transport.with_rdma_send(StageId(1), 3, src.view(), |_| ());
    }));
    assert!(panicked.is_err());
    assert!(
        synced.load(Ordering::Acquire),
        "with_rdma_send must still sync/drain after exchange_partition and cancel_request both panic"
    );
}

#[cfg(not(feature = "cuda-stub"))]
#[tokio::test]
async fn allreduce_sum_f64_unsupported_without_cuda_stub() {
    let transport = make_transport(UcxTransportConfig::default()).unwrap();
    let mut bufs = vec![vec![1.0, 2.0], vec![3.0, 4.0]];
    let err = transport.allreduce_sum_f64(&mut bufs).await.unwrap_err();
    assert!(matches!(err, BoltError::Unsupported(_)));
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn exchange_records_event_after_driver_submits_work() {
    use std::sync::{Arc, Mutex};

    use bolt_core_spi::{BoltResult, CudaStream, DeviceBackend, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug)]
    struct OrderingBackend(Arc<Mutex<Vec<&'static str>>>);

    impl DeviceBackend for OrderingBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.0.lock().unwrap().push("sync");
            Ok(())
        }
    }

    #[derive(Debug)]
    struct RecordingDriver(Arc<Mutex<Vec<&'static str>>>);

    impl UcxDriverBackend for RecordingDriver {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            stream: &CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            let _ = stream.id();
            self.0.lock().unwrap().push("submit");
            GpuBuffer::from_bytes(ctx, view.as_slice_stub())
        }
    }

    let order = Arc::new(Mutex::new(Vec::new()));
    let ctx = DeviceContext::with_backend(
        DeviceId(0),
        1024 * 1024,
        "sm_90",
        Arc::new(OrderingBackend(Arc::clone(&order))),
    );
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1]),
        UcxTransportConfig::default(),
        Arc::new(RecordingDriver(Arc::clone(&order))),
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"ordered").unwrap();

    transport
        .with_rdma_send(StageId(1), 0, src.view(), |_| ())
        .unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["submit", "sync"]);

    order.lock().unwrap().clear();
    transport
        .exchange_partitions_cancel_safe(StageId(1), 1, src.view())
        .await
        .unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["submit", "sync"]);
}

#[test]
fn drain_handle_clone_race_with_ack_and_pending_drop_stress() {
    use bolt_core_spi::{BoltResult, DeviceBackend};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};

    #[derive(Debug)]
    struct NoopBackend;
    impl DeviceBackend for NoopBackend {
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

    let ctx = DeviceContext::with_backend(DeviceId(0), 1024 * 1024, "sm_90", Arc::new(NoopBackend));
    let buf = GpuBuffer::from_bytes(&ctx, b"stress-clone-ack").unwrap();

    for _ in 0..64 {
        let ev = ctx.create_stream(StreamPriority::Normal).record_event();
        let pending = PendingRdmaBorrow::new(buf.view(), ev);
        let root = Arc::new(pending.attach_driver());
        let start = Arc::new(Barrier::new(4));
        let done = Arc::new(AtomicBool::new(false));

        let c1_root = Arc::clone(&root);
        let c1_start = Arc::clone(&start);
        let cloner = std::thread::spawn(move || {
            c1_start.wait();
            let mut clones = Vec::with_capacity(16);
            for _ in 0..16 {
                clones.push((*c1_root).clone());
            }
            for c in clones {
                c.acknowledge_drained();
            }
        });

        let a_root = Arc::clone(&root);
        let a_start = Arc::clone(&start);
        let acker = std::thread::spawn(move || {
            a_start.wait();
            a_root.acknowledge_drained();
        });

        let c2_root = Arc::clone(&root);
        let c2_start = Arc::clone(&start);
        let cloner2 = std::thread::spawn(move || {
            c2_start.wait();
            for _ in 0..16 {
                let c = (*c2_root).clone();
                std::thread::yield_now();
                drop(c);
            }
        });

        start.wait();
        drop(pending);
        done.store(true, Ordering::Release);
        cloner.join().unwrap();
        acker.join().unwrap();
        cloner2.join().unwrap();
        assert!(done.load(Ordering::Acquire));
    }
}

#[test]
fn panicking_exchange_records_post_submit_event_before_unwind_sync() {
    use std::future::Future;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Waker};

    use bolt_core_spi::{BoltResult, CudaStream, DeviceBackend, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug)]
    struct SyncLogBackend(Arc<Mutex<Vec<&'static str>>>);

    impl DeviceBackend for SyncLogBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.0.lock().unwrap().push("sync");
            Ok(())
        }
    }

    #[derive(Debug)]
    struct SubmitThenPanicDriver {
        order: Arc<Mutex<Vec<&'static str>>>,
        submit_event: Arc<Mutex<Option<bolt_core_spi::CudaEvent>>>,
    }

    impl UcxDriverBackend for SubmitThenPanicDriver {
        fn exchange_partition(
            &self,
            _ctx: &Arc<DeviceContext>,
            stream: &CudaStream,
            _request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            _view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            let ev = stream.record_event();
            assert!(!ev.is_complete(), "event must be pending at submit");
            *self.submit_event.lock().unwrap() = Some(ev);
            self.order.lock().unwrap().push("submit");
            panic!("panic after enqueuing stream work");
        }

        fn cancel_request(&self, _request_id: u64) {
            if let Some(ev) = self.submit_event.lock().unwrap().as_ref() {
                assert!(
                    !ev.is_complete(),
                    "event must still be pending during cancel before unwind sync"
                );
            }
            self.order.lock().unwrap().push("cancel");
        }
    }

    struct EventIdVisitor(Arc<AtomicU64>);
    impl tracing::field::Visit for EventIdVisitor {
        fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
            if field.name() == "event_id" {
                self.0.fetch_max(value, Ordering::AcqRel);
            }
        }
        fn record_debug(&mut self, _field: &tracing::field::Field, _value: &dyn std::fmt::Debug) {}
    }

    struct EventIdSubscriber(Arc<AtomicU64>);
    impl tracing::Subscriber for EventIdSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut visitor = EventIdVisitor(Arc::clone(&self.0));
            event.record(&mut visitor);
        }
        fn enter(&self, _span: &tracing::span::Id) {}
        fn exit(&self, _span: &tracing::span::Id) {}
    }

    let order = Arc::new(Mutex::new(Vec::new()));
    let submit_event = Arc::new(Mutex::new(None));
    let ctx = DeviceContext::with_backend(
        DeviceId(0),
        1024 * 1024,
        "sm_90",
        Arc::new(SyncLogBackend(Arc::clone(&order))),
    );
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1]),
        UcxTransportConfig::default(),
        Arc::new(SubmitThenPanicDriver {
            order: Arc::clone(&order),
            submit_event: Arc::clone(&submit_event),
        }),
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"post-submit-panic").unwrap();

    // 1. with_rdma_send
    let dropped_event_id = Arc::new(AtomicU64::new(0));
    let sub = EventIdSubscriber(Arc::clone(&dropped_event_id));
    let panicked = tracing::subscriber::with_default(sub, || {
        tracing::callsite::rebuild_interest_cache();
        catch_unwind(AssertUnwindSafe(|| {
            let _ = transport.with_rdma_send(StageId(1), 0, src.view(), |_| ());
        }))
    });
    assert!(panicked.is_err());
    assert_eq!(*order.lock().unwrap(), vec!["submit", "cancel", "sync"]);
    let ev1 = submit_event.lock().unwrap().take().unwrap();
    assert!(
        ev1.is_complete(),
        "submit event must be completed by unwind sync"
    );
    assert!(
        dropped_event_id.load(Ordering::Acquire) > ev1.id(),
        "with_rdma_send must record a post-submit event before unwind sync (submit={}, dropped={})",
        ev1.id(),
        dropped_event_id.load(Ordering::Acquire),
    );

    // 2. RdmaSendFuture::poll
    order.lock().unwrap().clear();
    dropped_event_id.store(0, Ordering::Release);
    let sub = EventIdSubscriber(Arc::clone(&dropped_event_id));
    let panicked = tracing::subscriber::with_default(sub, || {
        tracing::callsite::rebuild_interest_cache();
        catch_unwind(AssertUnwindSafe(|| {
            let mut fut =
                Box::pin(transport.exchange_partitions_cancel_safe(StageId(1), 1, src.view()));
            let mut cx = Context::from_waker(Waker::noop());
            let _ = fut.as_mut().poll(&mut cx);
        }))
    });
    assert!(panicked.is_err());
    assert_eq!(*order.lock().unwrap(), vec!["submit", "cancel", "sync"]);
    let ev2 = submit_event.lock().unwrap().take().unwrap();
    assert!(
        ev2.is_complete(),
        "submit event must be completed by unwind sync"
    );
    assert!(
        dropped_event_id.load(Ordering::Acquire) > ev2.id(),
        "RdmaSendFuture::poll must record a post-submit event before unwind sync (submit={}, dropped={})",
        ev2.id(),
        dropped_event_id.load(Ordering::Acquire),
    );
}

#[cfg(feature = "cuda-stub")]
#[tokio::test]
async fn complete_pending_exchange_cancels_request_before_drain_on_sync_error_or_panic() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use bolt_core_spi::{BoltResult, CudaStream, DeviceBackend, GpuView};
    use bolt_shuffle_ucx::UcxDriverBackend;

    #[derive(Debug)]
    struct SyncModeBackend {
        panic_sync: AtomicBool,
        events: Arc<Mutex<Vec<String>>>,
    }

    impl DeviceBackend for SyncModeBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if self.panic_sync.load(Ordering::Acquire) {
                self.events.lock().unwrap().push("sync-panic".into());
                panic!("simulated post-submit synchronize panic");
            }
            self.events.lock().unwrap().push("sync-err".into());
            Err(BoltError::HardwareFault {
                device: device.0,
                message: "simulated post-submit sync fault".into(),
            })
        }
    }

    #[derive(Debug)]
    struct RecordingDriver {
        events: Arc<Mutex<Vec<String>>>,
        last_req_id: Arc<Mutex<Option<u64>>>,
        cancelled_ids: Arc<Mutex<Vec<u64>>>,
    }

    impl UcxDriverBackend for RecordingDriver {
        fn exchange_partition(
            &self,
            ctx: &Arc<DeviceContext>,
            _stream: &CudaStream,
            request_id: u64,
            _backend: ShuffleBackendKind,
            _stage_id: StageId,
            _partition_id: u32,
            view: GpuView<'_, u8>,
        ) -> BoltResult<GpuBuffer> {
            *self.last_req_id.lock().unwrap() = Some(request_id);
            self.events.lock().unwrap().push("submit".into());
            GpuBuffer::from_bytes(ctx, view.as_slice_stub())
        }

        fn cancel_request(&self, request_id: u64) {
            self.cancelled_ids.lock().unwrap().push(request_id);
            self.events.lock().unwrap().push("cancel".into());
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let last_req_id = Arc::new(Mutex::new(None));
    let cancelled_ids = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(SyncModeBackend {
        panic_sync: AtomicBool::new(false),
        events: Arc::clone(&events),
    });
    let driver = Arc::new(RecordingDriver {
        events: Arc::clone(&events),
        last_req_id: Arc::clone(&last_req_id),
        cancelled_ids: Arc::clone(&cancelled_ids),
    });
    let ctx = DeviceContext::with_backend(DeviceId(0), 1024 * 1024, "sm_90", backend.clone());
    let transport = UcxTransport::with_driver(
        ctx.clone(),
        UcxEndpoint::new("worker-0", vec![1]),
        UcxTransportConfig::default(),
        driver,
    )
    .unwrap();
    let src = GpuBuffer::from_bytes(&ctx, b"cancel-after-submit").unwrap();

    // 1. with_rdma_send sync Err: cancels exact request_id before PendingRdmaBorrow::drop retries sync.
    let err = transport
        .with_rdma_send(StageId(1), 0, src.view(), |_| ())
        .unwrap_err();
    assert!(matches!(err, BoltError::HardwareFault { device: 0, .. }));
    let req1 = last_req_id.lock().unwrap().unwrap();
    assert_eq!(*cancelled_ids.lock().unwrap(), vec![req1]);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["submit", "sync-err", "cancel", "sync-err"]
    );
    assert_eq!(transport.exchanges_completed(), 0);

    // 2. exchange_partitions_cancel_safe sync Err.
    events.lock().unwrap().clear();
    cancelled_ids.lock().unwrap().clear();
    let fut = transport.exchange_partitions_cancel_safe(StageId(1), 1, src.view());
    let req2 = fut.request_id();
    let err = fut.await.unwrap_err();
    assert!(matches!(err, BoltError::HardwareFault { device: 0, .. }));
    assert_eq!(*cancelled_ids.lock().unwrap(), vec![req2]);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["submit", "sync-err", "cancel", "sync-err"]
    );
    assert_eq!(transport.exchanges_completed(), 0);

    // 3. with_rdma_send sync panic: still cancels exact request_id before unwind drain.
    events.lock().unwrap().clear();
    cancelled_ids.lock().unwrap().clear();
    backend.panic_sync.store(true, Ordering::Release);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = transport.with_rdma_send(StageId(1), 2, src.view(), |_| ());
    }));
    assert!(panicked.is_err());
    let req3 = last_req_id.lock().unwrap().unwrap();
    assert_eq!(*cancelled_ids.lock().unwrap(), vec![req3]);
    assert_eq!(
        *events.lock().unwrap(),
        vec!["submit", "sync-panic", "cancel", "sync-panic"]
    );
    assert_eq!(transport.exchanges_completed(), 0);
}
