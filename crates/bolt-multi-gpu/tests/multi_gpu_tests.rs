// SPDX-License-Identifier: BUSL-1.1

#[cfg(feature = "cuda-stub")]
use std::collections::HashMap;
use std::sync::Arc;
#[cfg(feature = "cuda-stub")]
use std::time::Duration;

#[cfg(feature = "cuda-stub")]
use bolt_core_spi::{validate_kernel_view_context, GpuVec};
use bolt_core_spi::{BoltError, DeviceContext, DeviceId, StreamPriority};
#[cfg(feature = "cuda-stub")]
use bolt_multi_gpu::{
    multi_gpu_filter_sum, multi_gpu_group_by_sum, multi_gpu_group_by_sum_with_threshold,
    multi_gpu_hash_join, multi_gpu_hash_join_with_threshold, recommended_morsel_rows,
    GroupByStrategy, InterconnectKind, JoinRow, JoinStrategy, TopologyMatrix,
    DEFAULT_MAX_MORSEL_ROWS, DEFAULT_MIN_MORSEL_ROWS,
};
use bolt_multi_gpu::{partition_into_morsels, MorselScheduler};
#[cfg(feature = "cuda-stub")]
use proptest::prelude::*;

const POOL_BYTES: usize = 32 * 1024 * 1024;

#[cfg(feature = "cuda-stub")]
fn make_devices(n: u32) -> Vec<Arc<DeviceContext>> {
    (0..n)
        .map(|i| DeviceContext::new(DeviceId(i), POOL_BYTES, "sm_90"))
        .collect()
}

#[cfg(feature = "cuda-stub")]
fn ref_group_by_sum(keys: &[i64], values: &[i64]) -> HashMap<i64, i128> {
    let mut map = HashMap::new();
    for (&k, &v) in keys.iter().zip(values.iter()) {
        *map.entry(k).or_insert(0) += v as i128;
    }
    map
}

#[cfg(feature = "cuda-stub")]
fn ref_hash_join(build: (&[i64], &[i64]), probe: (&[i64], &[i64])) -> Vec<JoinRow> {
    let mut table: HashMap<i64, Vec<i64>> = HashMap::new();
    for (&k, &v) in build.0.iter().zip(build.1.iter()) {
        table.entry(k).or_default().push(v);
    }
    let mut out = Vec::new();
    for (&pk, &pv) in probe.0.iter().zip(probe.1.iter()) {
        if let Some(bvs) = table.get(&pk) {
            for &bv in bvs {
                out.push(JoinRow {
                    key: pk,
                    build_val: bv,
                    probe_val: pv,
                });
            }
        }
    }
    out.sort();
    out
}

#[cfg(feature = "cuda-stub")]
#[test]
fn topology_discovers_p2p_tokens_and_enforces_direction() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs.clone()).expect("discover topology");

    assert_eq!(topo.num_gpus(), 4);
    assert_eq!(topo.edges().count(), 12);
    assert!(topo.has_p2p(DeviceId(0), DeviceId(3)));
    assert!(topo.edge(DeviceId(0), DeviceId(0)).is_none());

    let buf0 = GpuVec::<i64>::from_slice(&devs[0], &[10, 20, 30]).expect("alloc on gpu0");
    let tok_0_to_1 = topo.peer_token(DeviceId(0), DeviceId(1)).expect("p2p 0->1");
    let tok_1_to_0 = topo.peer_token(DeviceId(1), DeviceId(0)).expect("p2p 1->0");

    // Authorized direction succeeds.
    assert!(
        validate_kernel_view_context(buf0.view().ctx_id(), devs[1].id(), Some(tok_0_to_1)).is_ok()
    );
    // Missing token fails with ContextMismatch.
    assert!(matches!(
        validate_kernel_view_context(buf0.view().ctx_id(), devs[1].id(), None),
        Err(BoltError::ContextMismatch { .. })
    ));
    // Reversed token fails with ContextMismatch.
    assert!(matches!(
        validate_kernel_view_context(buf0.view().ctx_id(), devs[1].id(), Some(tok_1_to_0)),
        Err(BoltError::ContextMismatch { .. })
    ));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn topology_host_bounce_and_validation_errors() {
    assert!(TopologyMatrix::discover(vec![]).is_err());

    let d0_a = DeviceContext::new(DeviceId(0), POOL_BYTES, "sm_90");
    let d0_b = DeviceContext::new(DeviceId(0), POOL_BYTES, "sm_90");
    assert!(TopologyMatrix::discover(vec![d0_a, d0_b]).is_err());

    let devs = make_devices(2);
    let topo = TopologyMatrix::with_interconnect(devs, |src, dst| {
        if src == DeviceId(0) && dst == DeviceId(1) {
            InterconnectKind::HostBounce
        } else {
            InterconnectKind::NvSwitch
        }
    })
    .expect("mixed topology");

    assert!(!topo.has_p2p(DeviceId(0), DeviceId(1)));
    assert!(topo.peer_token(DeviceId(0), DeviceId(1)).is_none());
    assert!(topo.has_p2p(DeviceId(1), DeviceId(0)));
    assert_eq!(
        topo.edge(DeviceId(1), DeviceId(0)).unwrap().bandwidth_gbps,
        900.0
    );
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_sizing_and_work_stealing_execution() {
    let devs = make_devices(4);
    assert!(MorselScheduler::new(vec![], StreamPriority::Normal).is_err());

    let large = recommended_morsel_rows(100_000_000, 4, 8);
    assert!((DEFAULT_MIN_MORSEL_ROWS..=DEFAULT_MAX_MORSEL_ROWS).contains(&large));
    assert_eq!(recommended_morsel_rows(100, 4, 8), 25);
    assert_eq!(recommended_morsel_rows(0, 4, 8), 1);
    // Regression: just above ideal (4_194_305 rows, 8 GPUs) must still feed all 8 GPUs.
    assert!(recommended_morsel_rows(4_194_305, 8, 16) <= 4_194_305_usize.div_ceil(8));

    let data: Vec<usize> = (0..32).collect();
    let morsels = partition_into_morsels(&data, 2);
    assert_eq!(morsels.len(), 16);

    let gate = Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
    let scheduler = MorselScheduler::new(devs, StreamPriority::High).expect("scheduler");
    let (mut out, stats) = scheduler
        .execute(morsels, |ctx, _stream, morsel| {
            // Deterministic work-stealing trigger: worker 0 pauses until peers finish >= 10 morsels.
            if ctx.device() == DeviceId(0) {
                let (lock, cvar) = &*gate;
                let guard = lock.lock().unwrap();
                let _ = cvar
                    .wait_timeout_while(guard, Duration::from_millis(200), |done| *done < 10)
                    .unwrap();
            } else {
                let (lock, cvar) = &*gate;
                let mut done = lock.lock().unwrap();
                *done += 1;
                if *done >= 10 {
                    cvar.notify_all();
                }
            }
            Ok(morsel.rows.into_iter().sum::<usize>())
        })
        .expect("execute morsels");

    out.sort();
    let expected: usize = data.iter().sum();
    assert_eq!(out.into_iter().sum::<usize>(), expected);
    assert_eq!(stats.total_morsels, 16);
    assert_eq!(stats.per_worker_executed.iter().sum::<usize>(), 16);
    assert!(
        stats.stolen_count > 0,
        "expected peers to steal from slow worker 0"
    );

    // Single-morsel execute_ranges wave on a 4-GPU scheduler (dispatches to 1 pool worker).
    let (single_out, single_stats) = scheduler
        .execute_ranges(data.len(), data.len(), |_ctx, _stream, range| {
            Ok(data[range].iter().sum::<usize>())
        })
        .expect("single-morsel range");
    assert_eq!(single_out, vec![expected]);
    assert_eq!(single_stats.total_morsels, 1);
    assert_eq!(single_stats.stolen_count, 0);
}

#[derive(Debug)]
struct NoopBackend;

impl bolt_core_spi::DeviceBackend for NoopBackend {
    fn alloc(&self, _device: DeviceId, _bytes: usize) -> bolt_core_spi::BoltResult<u64> {
        Ok(0)
    }

    fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

    fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> bolt_core_spi::BoltResult<()> {
        Ok(())
    }

    fn synchronize_stream(
        &self,
        _device: DeviceId,
        _stream_id: u64,
    ) -> bolt_core_spi::BoltResult<()> {
        Ok(())
    }
}

#[test]
fn morsel_scheduler_propagates_worker_error() {
    let devs = (0..2)
        .map(|i| {
            DeviceContext::with_backend(DeviceId(i), POOL_BYTES, "sm_90", Arc::new(NoopBackend))
        })
        .collect();
    let scheduler = MorselScheduler::new(devs, StreamPriority::Normal).expect("scheduler");
    let morsels = partition_into_morsels(&[1, 2, 3, 4], 1);

    let err = scheduler
        .execute(morsels, |_ctx, _stream, morsel| {
            if morsel.id == 2 {
                return Err(BoltError::InvalidArgument("boom".into()));
            }
            Ok(morsel.id)
        })
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(msg) if msg == "boom"));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn filter_sum_handles_empty_and_extreme_values() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let scheduler = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    let empty = multi_gpu_filter_sum(&topo, &scheduler, &[], 4, |_| true, |x| x).expect("empty");
    assert_eq!(empty.sum, 0);
    assert_eq!(empty.matched_rows, 0);

    let data = vec![i64::MAX, i64::MAX, -10, i64::MIN, 5];
    let res = multi_gpu_filter_sum(&topo, &scheduler, &data, 2, |x| x > 0, |x| x).expect("filter");
    assert_eq!(res.matched_rows, 3);
    assert_eq!(res.sum, (i64::MAX as i128) * 2 + 5);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_covers_low_and_high_cardinality_and_host_bounce() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let scheduler = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    let keys = vec![
        1,
        2,
        3,
        1,
        2,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        1,
        -1,
        i64::MIN,
        i64::MAX,
    ];
    let values = vec![
        i64::MAX,
        i64::MIN,
        30,
        i64::MAX,
        -5,
        10,
        20,
        30,
        40,
        50,
        60,
        70,
        -100,
        -42,
        i64::MIN,
        i64::MAX,
    ];
    let expected = ref_group_by_sum(&keys, &values);

    // Default threshold (< 100K distinct) -> LowCardinalityPeerReduce.
    let low = multi_gpu_group_by_sum(&topo, &scheduler, &keys, &values, 3).expect("low card");
    assert_eq!(low.strategy, GroupByStrategy::LowCardinalityPeerReduce);
    assert_eq!(low.totals, expected);

    // Low threshold override (>= 5 distinct) -> HighCardinalityRadixPartition.
    let high = multi_gpu_group_by_sum_with_threshold(&topo, &scheduler, &keys, &values, 3, 5)
        .expect("high card");
    assert_eq!(
        high.strategy,
        GroupByStrategy::HighCardinalityRadixPartition
    );
    assert_eq!(high.totals, expected);

    // HostBounce topology (no P2P tokens) still yields exact results on both paths.
    let bounce_devs = make_devices(3);
    let bounce_topo =
        TopologyMatrix::with_interconnect(bounce_devs, |_, _| InterconnectKind::HostBounce)
            .expect("bounce topo");
    let bounce_sched =
        MorselScheduler::from_topology(&bounce_topo, StreamPriority::Normal).expect("bounce sched");
    let b_low = multi_gpu_group_by_sum(&bounce_topo, &bounce_sched, &keys, &values, 4).unwrap();
    let b_high =
        multi_gpu_group_by_sum_with_threshold(&bounce_topo, &bounce_sched, &keys, &values, 4, 5)
            .unwrap();
    assert_eq!(b_low.totals, expected);
    assert_eq!(b_high.totals, expected);

    // Validation errors and empty input.
    assert!(multi_gpu_group_by_sum(&topo, &scheduler, &[1], &[1, 2], 1).is_err());
    let empty = multi_gpu_group_by_sum(&topo, &scheduler, &[], &[], 4).unwrap();
    assert!(empty.totals.is_empty());
}

#[cfg(feature = "cuda-stub")]
#[test]
fn hash_join_covers_broadcast_and_radix_and_host_bounce() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let scheduler = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    let build_k = vec![1, 2, 2, 3, 10, -5];
    let build_v = vec![100, 200, 201, 300, 1000, -50];
    let probe_k = vec![2, 4, 1, 2, -5, 99, 10];
    let probe_v = vec![10, 20, 30, 40, 50, 60, 70];
    let expected = ref_hash_join((&build_k, &build_v), (&probe_k, &probe_v));

    // Default threshold (512 MiB) -> Broadcast.
    let mut bcast = multi_gpu_hash_join(
        &topo,
        &scheduler,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        2,
    )
    .expect("broadcast join");
    assert_eq!(bcast.strategy, JoinStrategy::Broadcast);
    bcast.rows.sort();
    assert_eq!(bcast.rows, expected);

    // Tiny threshold override (16 bytes < 96 bytes) -> PartitionedRadix.
    let mut radix = multi_gpu_hash_join_with_threshold(
        &topo,
        &scheduler,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        2,
        16,
    )
    .expect("radix join");
    assert_eq!(radix.strategy, JoinStrategy::PartitionedRadix);
    radix.rows.sort();
    assert_eq!(radix.rows, expected);

    // HostBounce topology still matches reference on both paths.
    let bounce_devs = make_devices(3);
    let bounce_topo =
        TopologyMatrix::with_interconnect(bounce_devs, |_, _| InterconnectKind::HostBounce)
            .expect("bounce topo");
    let bounce_sched =
        MorselScheduler::from_topology(&bounce_topo, StreamPriority::Normal).expect("bounce sched");
    let mut bb = multi_gpu_hash_join(
        &bounce_topo,
        &bounce_sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        2,
    )
    .unwrap();
    bb.rows.sort();
    let mut br = multi_gpu_hash_join_with_threshold(
        &bounce_topo,
        &bounce_sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        2,
        16,
    )
    .unwrap();
    br.rows.sort();
    assert_eq!(bb.rows, expected);
    assert_eq!(br.rows, expected);

    // Validation errors and empty inputs.
    assert!(multi_gpu_hash_join(&topo, &scheduler, (&[1], &[]), (&[], &[]), 1).is_err());
    assert!(multi_gpu_hash_join(&topo, &scheduler, (&[], &[]), (&[1], &[]), 1).is_err());
    let empty =
        multi_gpu_hash_join(&topo, &scheduler, (&[], &[]), (&probe_k, &probe_v), 2).unwrap();
    assert!(empty.rows.is_empty());

    // Duplicate DeviceContext in MorselScheduler is rejected.
    assert!(MorselScheduler::new(
        vec![
            Arc::clone(&topo.devices()[0]),
            Arc::clone(&topo.devices()[0])
        ],
        StreamPriority::Normal
    )
    .is_err());

    // Wide rows (1024 B/row) target ~64 MiB (65,536 rows), not clamped up to 4 GiB.
    assert_eq!(
        bolt_multi_gpu::recommended_morsel_rows(100_000_000, 4, 1024),
        65_536
    );

    // Low-cardinality GROUP BY with >65,536 rows and 100 distinct keys stays on LowCardinalityPeerReduce.
    let n = 100_000usize;
    let big_keys: Vec<i64> = (0..n).map(|i| (i % 100) as i64).collect();
    let big_vals: Vec<i64> = vec![1; n];
    let gb = multi_gpu_group_by_sum(&topo, &scheduler, &big_keys, &big_vals, 25_000).unwrap();
    assert_eq!(gb.strategy, GroupByStrategy::LowCardinalityPeerReduce);
    assert_eq!(gb.totals.len(), 100);
    assert!(gb.totals.values().all(|&s| s == 1000));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_threshold_has_no_cliff_at_131072_and_honors_usize_max() {
    let devs = make_devices(2);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let scheduler = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    // 140,000 rows (> 131,072) with 40,000 distinct keys (< 100,000 default threshold)
    // must NOT jump to HighCardinalityRadixPartition.
    let n = 140_000usize;
    let keys: Vec<i64> = (0..n).map(|i| (i % 40_000) as i64).collect();
    let vals: Vec<i64> = vec![1; n];
    let default_res = multi_gpu_group_by_sum(&topo, &scheduler, &keys, &vals, 35_000).unwrap();
    assert_eq!(
        default_res.strategy,
        GroupByStrategy::LowCardinalityPeerReduce
    );
    assert_eq!(default_res.totals.len(), 40_000);
    assert_eq!(default_res.totals.values().sum::<i128>(), n as i128);

    // Explicit `usize::MAX` threshold must ALWAYS force LowCardinalityPeerReduce even on 140,000 unique keys.
    let unique_keys: Vec<i64> = (0..n as i64).collect();
    let forced = multi_gpu_group_by_sum_with_threshold(
        &topo,
        &scheduler,
        &unique_keys,
        &vals,
        35_000,
        usize::MAX,
    )
    .unwrap();
    assert_eq!(forced.strategy, GroupByStrategy::LowCardinalityPeerReduce);
    assert_eq!(forced.totals.len(), n);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn hash_join_broadcast_works_with_scheduler_subset_and_single_morsel() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs.clone()).expect("topology");
    // Scheduler uses only a subset of topology devices (GPUs 1 and 2, excluding root GPU 0).
    let subset_sched = MorselScheduler::new(
        vec![Arc::clone(&devs[1]), Arc::clone(&devs[2])],
        StreamPriority::Normal,
    )
    .expect("subset scheduler");

    let build_k = vec![1, 2, 3, 2];
    let build_v = vec![10, 20, 30, 21];
    let probe_k = vec![2, 3, 9, 1];
    let probe_v = vec![100, 200, 300, 400];
    let expected = ref_hash_join((&build_k, &build_v), (&probe_k, &probe_v));

    // Single-morsel probe (morsel_rows >= probe.len()).
    let mut single = multi_gpu_hash_join(
        &topo,
        &subset_sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        16,
    )
    .expect("single-morsel subset broadcast");
    assert_eq!(single.strategy, JoinStrategy::Broadcast);
    single.rows.sort();
    assert_eq!(single.rows, expected);

    // Multi-morsel probe across both subset GPUs.
    let mut multi = multi_gpu_hash_join(
        &topo,
        &subset_sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        1,
    )
    .expect("multi-morsel subset broadcast");
    assert_eq!(multi.strategy, JoinStrategy::Broadcast);
    multi.rows.sort();
    assert_eq!(multi.rows, expected);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn radix_group_by_and_hash_join_respect_scheduler_subset() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs.clone()).expect("topology");
    let subset_sched = MorselScheduler::new(
        vec![Arc::clone(&devs[1]), Arc::clone(&devs[2])],
        StreamPriority::Normal,
    )
    .expect("subset scheduler");

    let keys: Vec<i64> = (0..64).map(|i| i % 24).collect();
    let values: Vec<i64> = (0..64).map(|i| i * 3 - 10).collect();
    let expected_gb = ref_group_by_sum(&keys, &values);

    let gb = multi_gpu_group_by_sum_with_threshold(&topo, &subset_sched, &keys, &values, 8, 4)
        .expect("subset radix group_by");
    assert_eq!(gb.strategy, GroupByStrategy::HighCardinalityRadixPartition);
    assert_eq!(gb.totals, expected_gb);

    let build_k: Vec<i64> = (0..32).map(|i| i % 16).collect();
    let build_v: Vec<i64> = (0..32).map(|i| 100 + i).collect();
    let probe_k: Vec<i64> = (0..48).map(|i| (i * 5) % 20).collect();
    let probe_v: Vec<i64> = (0..48).map(|i| 1000 + i).collect();
    let expected_join = ref_hash_join((&build_k, &build_v), (&probe_k, &probe_v));

    let mut join = multi_gpu_hash_join_with_threshold(
        &topo,
        &subset_sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        8,
        0,
    )
    .expect("subset radix join");
    assert_eq!(join.strategy, JoinStrategy::PartitionedRadix);
    join.rows.sort();
    assert_eq!(join.rows, expected_join);

    assert_eq!(devs[0].pool().alloc_count(), 0, "excluded GPU 0 touched");
    assert_eq!(devs[3].pool().alloc_count(), 0, "excluded GPU 3 touched");
    assert!(
        devs[1].pool().alloc_count() + devs[2].pool().alloc_count() > 0,
        "scheduled GPUs 1 & 2 unused"
    );
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_worker_panic_aborts_peers_immediately() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let devs = make_devices(2);
    let scheduler = MorselScheduler::new(devs, StreamPriority::Normal).expect("scheduler");
    let worker0_executed = Arc::new(AtomicUsize::new(0));
    let w0_count = Arc::clone(&worker0_executed);

    // 40 morsels across 2 workers: worker 1 panics on its very first morsel,
    // which must trip PanicAbortGuard immediately so worker 0 stops early.
    let err = scheduler
        .execute_ranges(40, 1, move |ctx, _stream, _range| {
            if ctx.device() == DeviceId(1) {
                panic!("simulated worker 1 panic");
            }
            w0_count.fetch_add(1, Ordering::Relaxed);
            std::thread::sleep(Duration::from_millis(10));
            Ok(())
        })
        .unwrap_err();

    assert!(matches!(err, BoltError::Internal(msg) if msg.contains("panicked")));
    assert!(
        worker0_executed.load(Ordering::Relaxed) < 20,
        "worker 0 should abort early after worker 1 panics, executed {}",
        worker0_executed.load(Ordering::Relaxed)
    );

    // Scheduler remains healthy after a worker panic and can execute subsequent waves.
    let (out, stats) = scheduler
        .execute_ranges(4, 1, |_ctx, _stream, range| Ok(range.start))
        .expect("scheduler recovers after worker panic");
    assert_eq!(out.len(), 4);
    assert_eq!(stats.total_morsels, 4);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_reuses_worker_threads_and_cached_streams() {
    use std::collections::HashSet;
    use std::thread::ThreadId;

    let devs = make_devices(3);
    let scheduler = MorselScheduler::new(devs, StreamPriority::High).expect("scheduler");

    let run_wave = || -> HashMap<DeviceId, (ThreadId, u64)> {
        // Use a small barrier-like delay or enough morsels so every worker executes at least one.
        let gate = Arc::new((
            std::sync::Mutex::new(HashSet::new()),
            std::sync::Condvar::new(),
        ));
        let (items, _) = scheduler
            .execute_ranges(12, 1, |ctx, stream, _range| {
                let (lock, cvar) = &*gate;
                let mut seen = lock.lock().unwrap();
                seen.insert(ctx.device());
                if seen.len() == 3 {
                    cvar.notify_all();
                } else {
                    let _ = cvar
                        .wait_timeout_while(seen, Duration::from_millis(100), |s| s.len() < 3)
                        .unwrap();
                }
                Ok((ctx.device(), std::thread::current().id(), stream.id()))
            })
            .expect("wave");
        let mut by_dev = HashMap::new();
        for (dev, tid, sid) in items {
            if let Some(&(prev_tid, prev_sid)) = by_dev.get(&dev) {
                assert_eq!(tid, prev_tid, "same device must stay on one worker thread");
                assert_eq!(sid, prev_sid, "same device must reuse one cached stream");
            }
            by_dev.insert(dev, (tid, sid));
        }
        assert_eq!(by_dev.len(), 3, "all 3 workers should participate");
        by_dev
    };

    let wave1 = run_wave();
    let wave2 = run_wave();
    assert_eq!(
        wave1, wave2,
        "repeated execute_ranges calls must reuse the same worker threads and cached streams"
    );

    // Single-morsel fast path also reuses device 0's cached stream.
    let (single, _) = scheduler
        .execute_ranges(1, 1, |ctx, stream, _range| Ok((ctx.device(), stream.id())))
        .expect("single morsel");
    assert_eq!(single, vec![(DeviceId(0), wave1[&DeviceId(0)].1)]);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn csr_hash_join_handles_heavy_duplicate_keys() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    let build_k: Vec<i64> = (0..120)
        .map(|i| match i % 5 {
            0 => i64::MIN,
            1 => i64::MAX,
            2 => -7,
            3 => 42,
            _ => 0,
        })
        .collect();
    let build_v: Vec<i64> = (0..120).map(|i| i * 10 - 500).collect();
    let probe_k = vec![42, 999, i64::MIN, -7, 0, i64::MAX, 42, -999];
    let probe_v = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let expected = ref_hash_join((&build_k, &build_v), (&probe_k, &probe_v));

    let mut bcast = multi_gpu_hash_join_with_threshold(
        &topo,
        &sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        3,
        usize::MAX,
    )
    .expect("csr broadcast join");
    assert_eq!(bcast.strategy, JoinStrategy::Broadcast);
    bcast.rows.sort();
    assert_eq!(bcast.rows, expected);

    let mut radix = multi_gpu_hash_join_with_threshold(
        &topo,
        &sched,
        (&build_k, &build_v),
        (&probe_k, &probe_v),
        3,
        0,
    )
    .expect("csr radix join");
    assert_eq!(radix.strategy, JoinStrategy::PartitionedRadix);
    radix.rows.sort();
    assert_eq!(radix.rows, expected);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_hll_threshold_above_sample_cap() {
    let devs = make_devices(2);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    let threshold = 300_000usize;
    let n = 350_000usize;
    let vals = vec![1i64; n];

    // Periodic keys: 200,000 distinct (< 300,000) -> LowCardinalityPeerReduce.
    let low_keys: Vec<i64> = (0..n).map(|i| (i % 200_000) as i64).collect();
    let low =
        multi_gpu_group_by_sum_with_threshold(&topo, &sched, &low_keys, &vals, 87_500, threshold)
            .expect("hll below threshold");
    assert_eq!(low.strategy, GroupByStrategy::LowCardinalityPeerReduce);
    assert_eq!(low.totals.len(), 200_000);

    // Periodic keys: 350,000 distinct (> 300,000) -> HighCardinalityRadixPartition.
    let high_keys: Vec<i64> = (0..n as i64).collect();
    let high =
        multi_gpu_group_by_sum_with_threshold(&topo, &sched, &high_keys, &vals, 87_500, threshold)
            .expect("hll above threshold");
    assert_eq!(
        high.strategy,
        GroupByStrategy::HighCardinalityRadixPartition
    );
    assert_eq!(high.totals.len(), n);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_peer_reduce_works_with_scheduler_subset_excluding_gpu0() {
    let devs = make_devices(4);
    let topo = TopologyMatrix::discover(devs.clone()).expect("topology");
    let subset_sched = MorselScheduler::new(
        vec![Arc::clone(&devs[1]), Arc::clone(&devs[2])],
        StreamPriority::Normal,
    )
    .expect("subset scheduler");

    let keys: Vec<i64> = (0..64).map(|i| i % 8).collect();
    let values: Vec<i64> = (0..64).map(|i| i * 5 - 20).collect();
    let expected = ref_group_by_sum(&keys, &values);

    let res = multi_gpu_group_by_sum(&topo, &subset_sched, &keys, &values, 8)
        .expect("subset peer-reduce group_by");
    assert_eq!(res.strategy, GroupByStrategy::LowCardinalityPeerReduce);
    assert_eq!(res.totals, expected);
    assert_eq!(devs[0].pool().alloc_count(), 0, "excluded GPU 0 touched");
    assert_eq!(devs[3].pool().alloc_count(), 0, "excluded GPU 3 touched");
    assert!(
        devs[1].pool().alloc_count() + devs[2].pool().alloc_count() > 0,
        "scheduled GPUs 1 & 2 unused"
    );
}

#[cfg(feature = "cuda-stub")]
#[test]
fn single_gpu_scheduler_and_operators_cover_inline_paths() {
    let devs = make_devices(1);
    let topo = TopologyMatrix::discover(devs).expect("single-gpu topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::Low).expect("sched");
    assert_eq!(sched.num_workers(), 1);
    assert_eq!(sched.stream_priority(), StreamPriority::Low);

    // Empty morsels & empty ranges on 1-GPU scheduler.
    assert!(partition_into_morsels::<i64>(&[], 4).is_empty());
    let (empty_m, empty_m_stats) = sched
        .execute(Vec::<bolt_multi_gpu::Morsel<i64>>::new(), |_, _, _| Ok(0))
        .expect("empty execute");
    assert!(empty_m.is_empty());
    assert_eq!(empty_m_stats.total_morsels, 0);
    assert_eq!(empty_m_stats.per_worker_executed, vec![0]);

    let (empty_r, empty_r_stats) = sched
        .execute_ranges(0, 4, |_, _, _| Ok(0))
        .expect("empty execute_ranges");
    assert!(empty_r.is_empty());
    assert_eq!(empty_r_stats.total_morsels, 0);

    // Single-morsel and multi-morsel execute() on 1-GPU scheduler.
    let single_morsel = partition_into_morsels(&[10i64, 20], 4);
    assert_eq!(single_morsel[0].len(), 2);
    assert!(!single_morsel[0].is_empty());
    let (one_out, one_stats) = sched
        .execute(single_morsel, |_, _, m| Ok(m.rows.iter().sum::<i64>()))
        .expect("1-morsel execute");
    assert_eq!(one_out, vec![30]);
    assert_eq!(one_stats.per_worker_executed, vec![1]);

    let multi_morsels = partition_into_morsels(&[1i64, 2, 3, 4, 5, 6], 2);
    let (multi_out, multi_stats) = sched
        .execute(multi_morsels, |_, _, m| Ok(m.rows.iter().sum::<i64>()))
        .expect("multi-morsel 1-gpu execute");
    assert_eq!(multi_out, vec![3, 7, 11]);
    assert_eq!(multi_stats.total_morsels, 3);
    assert_eq!(multi_stats.per_worker_executed, vec![3]);
    assert_eq!(multi_stats.stolen_count, 0);

    // Multi-morsel execute_ranges() on 1-GPU scheduler.
    let (range_out, range_stats) = sched
        .execute_ranges(10, 3, |_, _, r| Ok(r.len()))
        .expect("multi-morsel 1-gpu execute_ranges");
    assert_eq!(range_out, vec![3, 3, 3, 1]);
    assert_eq!(range_stats.per_worker_executed, vec![4]);

    // Operators on 1-GPU scheduler (exercises run_per_worker inline fast path too).
    let data = vec![1i64, -2, 3, 4, 5];
    let fsum = multi_gpu_filter_sum(&topo, &sched, &data, 2, |x| x > 0, |x| x * 2).unwrap();
    assert_eq!(fsum.sum, 26);
    assert_eq!(fsum.matched_rows, 4);

    let keys = vec![1i64, 2, 1, 3, 2, 4];
    let vals = vec![10i64, 20, 30, 40, 50, 60];
    let expected_gb = ref_group_by_sum(&keys, &vals);
    let gb_low = multi_gpu_group_by_sum(&topo, &sched, &keys, &vals, 2).unwrap();
    assert_eq!(gb_low.totals, expected_gb);
    let gb_high = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &vals, 2, 2).unwrap();
    assert_eq!(
        gb_high.strategy,
        GroupByStrategy::HighCardinalityRadixPartition
    );
    assert_eq!(gb_high.totals, expected_gb);

    let expected_join = ref_hash_join((&keys, &vals), (&keys, &vals));
    let mut j_bcast =
        multi_gpu_hash_join(&topo, &sched, (&keys, &vals), (&keys, &vals), 2).unwrap();
    j_bcast.rows.sort();
    assert_eq!(j_bcast.rows, expected_join);
    let mut j_radix =
        multi_gpu_hash_join_with_threshold(&topo, &sched, (&keys, &vals), (&keys, &vals), 2, 0)
            .unwrap();
    j_radix.rows.sort();
    assert_eq!(j_radix.rows, expected_join);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn inline_fast_paths_synchronize_stream_on_error() {
    use std::sync::Mutex;

    // 1. Multi-GPU scheduler, single-morsel wave (dispatches to 1 pool worker, not inline).
    let multi_sched = MorselScheduler::new(make_devices(2), StreamPriority::Normal).unwrap();

    let recorded = Mutex::new(None);
    let err = multi_sched
        .execute_ranges(
            4,
            16,
            |_ctx, stream, _range| -> bolt_core_spi::BoltResult<()> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                Err(BoltError::InvalidArgument("single-range-err".into()))
            },
        )
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(m) if m == "single-range-err"));
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "single-morsel execute_ranges must synchronize stream on Err"
    );

    let recorded = Mutex::new(None);
    let err = multi_sched
        .execute(
            partition_into_morsels(&[1i64, 2], 4),
            |_ctx, stream, _m| -> bolt_core_spi::BoltResult<()> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                Err(BoltError::InvalidArgument("single-item-err".into()))
            },
        )
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(m) if m == "single-item-err"));
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "single-morsel execute must synchronize stream on Err"
    );

    // 2. Single-GPU scheduler, multi-morsel inline fast path (execute_ranges & execute).
    let single_sched = MorselScheduler::new(make_devices(1), StreamPriority::Normal).unwrap();

    let recorded = Mutex::new(None);
    let err = single_sched
        .execute_ranges(
            10,
            3,
            |_ctx, stream, range| -> bolt_core_spi::BoltResult<usize> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                if range.start == 3 {
                    return Err(BoltError::InvalidArgument("single-worker-range-err".into()));
                }
                Ok(range.len())
            },
        )
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(m) if m == "single-worker-range-err"));
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "single-worker execute_ranges must synchronize stream on Err"
    );

    let recorded = Mutex::new(None);
    let err = single_sched
        .execute(
            partition_into_morsels(&[1i64, 2, 3, 4], 1),
            |_ctx, stream, m| -> bolt_core_spi::BoltResult<usize> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                if m.id == 1 {
                    return Err(BoltError::InvalidArgument("single-worker-item-err".into()));
                }
                Ok(m.id)
            },
        )
        .unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(m) if m == "single-worker-item-err"));
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "single-worker execute must synchronize stream on Err"
    );
}

#[cfg(feature = "cuda-stub")]
#[test]
fn single_gpu_morsel_scheduler_synchronizes_stream_on_panic() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::Mutex;

    let scheduler = MorselScheduler::new(make_devices(1), StreamPriority::Normal).unwrap();

    let recorded = Mutex::new(None);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = scheduler.execute_ranges(
            4,
            2,
            |_ctx, stream, _range| -> bolt_core_spi::BoltResult<()> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                panic!("simulated 1-gpu execute_ranges panic");
            },
        );
    }));
    assert!(panicked.is_err());
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "SyncOnDrop must synchronize streams[0] when 1-GPU execute_ranges panics"
    );

    let recorded = Mutex::new(None);
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let morsels = partition_into_morsels(&[1i64, 2, 3, 4], 2);
        let _ = scheduler.execute(
            morsels,
            |_ctx, stream, _m| -> bolt_core_spi::BoltResult<()> {
                *recorded.lock().unwrap() = Some(stream.record_event());
                panic!("simulated 1-gpu execute panic");
            },
        );
    }));
    assert!(panicked.is_err());
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "SyncOnDrop must synchronize streams[0] when 1-GPU execute panics"
    );

    // Inline lock is released on unwind so subsequent waves continue cleanly.
    let (out, stats) = scheduler
        .execute_ranges(4, 2, |_ctx, _stream, range| Ok(range.len()))
        .expect("1-gpu scheduler recovers after panic");
    assert_eq!(out, vec![2, 2]);
    assert_eq!(stats.total_morsels, 2);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn validate_topology_and_scheduler_rejects_foreign_device_context() {
    let topo = TopologyMatrix::discover(make_devices(2)).expect("topology");
    let foreign_sched = MorselScheduler::new(make_devices(2), StreamPriority::Normal).unwrap();

    let err =
        multi_gpu_filter_sum(&topo, &foreign_sched, &[1, 2, 3], 2, |_| true, |x| x).unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let err = multi_gpu_group_by_sum(&topo, &foreign_sched, &[1, 2], &[3, 4], 1).unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let err =
        multi_gpu_hash_join(&topo, &foreign_sched, (&[1], &[2]), (&[1], &[3]), 1).unwrap_err();
    assert!(matches!(err, BoltError::InvalidArgument(_)));
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_auto_handles_periodic_stride_aligned_keys_and_zero_threshold() {
    let devs = make_devices(2);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    // Threshold == 0 always forces HighCardinalityRadixPartition even with 1 distinct key.
    let zero_res = multi_gpu_group_by_sum_with_threshold(
        &topo,
        &sched,
        &[42, 42, 42, 42],
        &[1, 2, 3, 4],
        2,
        0,
    )
    .expect("zero threshold");
    assert_eq!(
        zero_res.strategy,
        GroupByStrategy::HighCardinalityRadixPartition
    );
    assert_eq!(zero_res.totals.get(&42), Some(&10));

    // Periodic stride-aligned adversarial pattern:
    // n = 200_000, threshold = 10_000 => sample_cap = 65_536 => stride = 3.
    // Every index divisible by 3 has key 0; all other indices have unique keys.
    // Fixed `step_by(3)` would see only 1 distinct key; jittered sampling detects high cardinality.
    let n = 200_000usize;
    let keys: Vec<i64> = (0..n)
        .map(|i| if i % 3 == 0 { 0 } else { i as i64 })
        .collect();
    let vals = vec![1i64; n];
    let res = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &vals, 50_000, 10_000)
        .expect("periodic stride group_by");
    assert_eq!(res.strategy, GroupByStrategy::HighCardinalityRadixPartition);
    assert_eq!(res.totals.values().sum::<i128>(), n as i128);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn skew_aware_low_ndv_routes_group_by_to_peer_reduce_and_join_to_broadcast() {
    // 2 workers and 2 keys: the estimate is 2.0001, equality must still count as skewed.
    for workers in [4, 2] {
        let devs = make_devices(workers);
        let topo = TopologyMatrix::discover(devs).expect("topology");
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

        // 100,000 rows with only 2 distinct keys (<= workers): extreme low-NDV skew.
        let n = 100_000usize;
        let keys: Vec<i64> = (0..n).map(|i| (i % 2) as i64).collect();
        let vals: Vec<i64> = vec![1; n];

        // Even with threshold = 1, GROUP BY stays on LowCardinalityPeerReduce (local pre-aggregation).
        let gb = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &vals, 16_384, 1)
            .expect("skewed group_by");
        assert_eq!(gb.strategy, GroupByStrategy::LowCardinalityPeerReduce);
        assert_eq!(gb.totals.get(&0), Some(&((n / 2) as i128)));
        assert_eq!(gb.totals.get(&1), Some(&((n / 2) as i128)));

        // Build table exceeds broadcast_threshold_bytes (1 KiB), yet extreme low-NDV skew routes
        // the join to Broadcast instead of sending all rows to 2 hot radix partitions.
        let probe_k = vec![0i64, 1, 2];
        let probe_v = vec![10i64, 20, 30];
        let join = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&keys, &vals),
            (&probe_k, &probe_v),
            16_384,
            1024,
        )
        .expect("skewed hash_join");
        assert_eq!(join.strategy, JoinStrategy::Broadcast);
        assert_eq!(join.rows.len(), n);
    }
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_synchronizes_stream_on_worker_panic() {
    use std::sync::Mutex;

    let devs = make_devices(2);
    let scheduler = MorselScheduler::new(devs, StreamPriority::Normal).expect("scheduler");
    let recorded = Mutex::new(None);

    let err = scheduler
        .execute_ranges(16, 1, |ctx, stream, _range| {
            if ctx.device() == DeviceId(1) {
                let mut guard = recorded.lock().unwrap();
                if guard.is_none() {
                    *guard = Some(stream.record_event());
                }
                drop(guard);
                panic!("simulated worker panic after stream work");
            }
            std::thread::sleep(Duration::from_millis(5));
            Ok(())
        })
        .unwrap_err();

    assert!(matches!(err, BoltError::Internal(msg) if msg.contains("panicked")));
    assert!(
        recorded.lock().unwrap().as_ref().unwrap().is_complete(),
        "panicking worker must synchronize its CudaStream before returning Err"
    );
}

#[cfg(feature = "cuda-stub")]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn prop_filter_sum_matches_reference(
        data in proptest::collection::vec(-1_000_000i64..1_000_000, 0..200),
        morsel_rows in 1usize..32,
        cutoff in -500_000i64..500_000,
    ) {
        let devs = make_devices(3);
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let res = multi_gpu_filter_sum(
            &topo,
            &sched,
            &data,
            morsel_rows,
            |v| v >= cutoff,
            |v| v.wrapping_mul(3),
        ).unwrap();

        let (expected_sum, expected_count) = data.iter().fold((0i128, 0usize), |(s, c), &v| {
            if v >= cutoff {
                (s + v.wrapping_mul(3) as i128, c + 1)
            } else {
                (s, c)
            }
        });
        prop_assert_eq!(res.sum, expected_sum);
        prop_assert_eq!(res.matched_rows, expected_count);
    }

    #[test]
    fn prop_group_by_matches_reference_both_paths(
        pairs in proptest::collection::vec((-50i64..50, -10_000i64..10_000), 0..200),
        morsel_rows in 1usize..32,
    ) {
        let devs = make_devices(3);
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let (keys, values): (Vec<i64>, Vec<i64>) = pairs.into_iter().unzip();
        let expected = ref_group_by_sum(&keys, &values);

        let low = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &values, morsel_rows, usize::MAX).unwrap();
        let high = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &values, morsel_rows, 1).unwrap();

        prop_assert_eq!(low.totals, expected.clone());
        prop_assert_eq!(high.totals, expected);
    }

    #[test]
    fn prop_hash_join_matches_reference_both_paths(
        build in proptest::collection::vec((-20i64..20, -1000i64..1000), 0..60),
        probe in proptest::collection::vec((-20i64..20, -1000i64..1000), 0..80),
        morsel_rows in 1usize..24,
    ) {
        let devs = make_devices(3);
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let (bk, bv): (Vec<i64>, Vec<i64>) = build.into_iter().unzip();
        let (pk, pv): (Vec<i64>, Vec<i64>) = probe.into_iter().unzip();
        let expected = ref_hash_join((&bk, &bv), (&pk, &pv));

        let mut bcast = multi_gpu_hash_join_with_threshold(
            &topo, &sched, (&bk, &bv), (&pk, &pv), morsel_rows, usize::MAX
        ).unwrap();
        bcast.rows.sort();

        let mut radix = multi_gpu_hash_join_with_threshold(
            &topo, &sched, (&bk, &bv), (&pk, &pv), morsel_rows, 0
        ).unwrap();
        radix.rows.sort();

        prop_assert_eq!(bcast.rows, expected.clone());
        prop_assert_eq!(radix.rows, expected);
    }
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_handles_concurrent_waves_without_global_lock() {
    let devs = make_devices(4);
    let scheduler = Arc::new(MorselScheduler::new(devs, StreamPriority::Normal).expect("sched"));
    let mut handles = Vec::new();
    for wave in 0..4usize {
        let sched = Arc::clone(&scheduler);
        handles.push(std::thread::spawn(move || {
            let (partials, stats) = sched
                .execute_ranges(256, 16, |_ctx, _stream, range| {
                    Ok(range.map(|i| (i + wave) as u64).sum::<u64>())
                })
                .expect("concurrent wave");
            assert_eq!(stats.total_morsels, 16);
            let got: u64 = partials.into_iter().sum();
            let expected: u64 = (0..256).map(|i| (i + wave) as u64).sum();
            assert_eq!(got, expected);
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_concurrent_single_and_multi_morsel_waves_isolate_stream0() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let devs = make_devices(4);
    let scheduler = Arc::new(MorselScheduler::new(devs, StreamPriority::Normal).expect("sched"));
    let stream0_in_flight = Arc::new(AtomicUsize::new(0));
    let max_stream0_concurrency = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for t in 0..8usize {
        let sched = Arc::clone(&scheduler);
        let in_flight = Arc::clone(&stream0_in_flight);
        let max_conc = Arc::clone(&max_stream0_concurrency);
        handles.push(std::thread::spawn(move || {
            for iter in 0..25usize {
                let record_stream0 = |ctx: &DeviceContext| {
                    if ctx.device() == DeviceId(0) {
                        let cur = in_flight.fetch_add(1, Ordering::AcqRel) + 1;
                        max_conc.fetch_max(cur, Ordering::AcqRel);
                        std::thread::yield_now();
                        in_flight.fetch_sub(1, Ordering::AcqRel);
                    }
                };
                match (t + iter) % 3 {
                    0 => {
                        let (out, stats) = sched
                            .execute_ranges(1, 1, |ctx, _stream, r| {
                                record_stream0(ctx);
                                Ok(r.len())
                            })
                            .expect("1-morsel range wave");
                        assert_eq!(out, vec![1]);
                        assert_eq!(stats.total_morsels, 1);
                    }
                    1 => {
                        let morsels = partition_into_morsels(&[42i64], 4);
                        let (out, stats) = sched
                            .execute(morsels, |ctx, _stream, m| {
                                record_stream0(ctx);
                                Ok(m.rows[0])
                            })
                            .expect("1-morsel item wave");
                        assert_eq!(out, vec![42]);
                        assert_eq!(stats.total_morsels, 1);
                    }
                    _ => {
                        let (out, stats) = sched
                            .execute_ranges(16, 4, |ctx, _stream, r| {
                                record_stream0(ctx);
                                Ok(r.len())
                            })
                            .expect("multi-morsel wave");
                        assert_eq!(stats.total_morsels, 4);
                        assert_eq!(out.into_iter().sum::<usize>(), 16);
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }
    assert_eq!(
        max_stream0_concurrency.load(Ordering::Acquire),
        1,
        "concurrent 1-morsel and multi-morsel waves must never collide on streams[0]"
    );
}

#[cfg(feature = "cuda-stub")]
#[test]
fn group_by_1m_rows_105k_distinct_avoids_coupon_collector_bias() {
    let devs = make_devices(2);
    let topo = TopologyMatrix::discover(devs).expect("topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).expect("sched");

    // 1M rows cycling over 105,000 distinct keys at threshold = 100,000:
    // stride sampling (sample_cap=200k, stride=5) sees only ~89k distinct keys due to
    // coupon-collector collisions; HLL must route this to HighCardinalityRadixPartition.
    let n = 1_000_000usize;
    let distinct = 105_000usize;
    let keys: Vec<i64> = (0..n).map(|i| (i % distinct) as i64).collect();
    let vals = vec![1i64; n];

    let res = multi_gpu_group_by_sum_with_threshold(&topo, &sched, &keys, &vals, 250_000, 100_000)
        .expect("1M group_by");
    assert_eq!(res.strategy, GroupByStrategy::HighCardinalityRadixPartition);
    assert_eq!(res.totals.len(), distinct);
    assert_eq!(res.totals.values().sum::<i128>(), n as i128);
}

#[cfg(feature = "cuda-stub")]
#[test]
fn morsel_scheduler_steals_from_nvswitch_and_nvlink_before_host_bounce() {
    use std::sync::{Condvar, Mutex};

    let devs = make_devices(4);
    let topo = TopologyMatrix::with_interconnect(devs, |src, dst| {
        if dst == DeviceId(0) {
            match src {
                DeviceId(1) => InterconnectKind::HostBounce,
                DeviceId(2) => InterconnectKind::PcieP2P,
                DeviceId(3) => InterconnectKind::NvSwitch,
                _ => InterconnectKind::NvLink,
            }
        } else {
            InterconnectKind::NvLink
        }
    })
    .expect("topology");
    let sched = MorselScheduler::from_topology(&topo, StreamPriority::High).expect("sched");

    // 8 morsels across 4 workers:
    //   worker 0: [0, 4]
    //   worker 1 (HostBounce -> 0): [1, 5]
    //   worker 2 (PcieP2P    -> 0): [2, 6]
    //   worker 3 (NvSwitch   -> 0): [3, 7]
    let morsels = partition_into_morsels(&[0usize, 1, 2, 3, 4, 5, 6, 7], 1);
    let sync = Arc::new((Mutex::new((0usize, Vec::<usize>::new())), Condvar::new()));
    let sync_ref = Arc::clone(&sync);

    let (_, stats) = sched
        .execute(morsels, move |ctx, _stream, morsel| {
            let (lock, cv) = &*sync_ref;
            match ctx.device() {
                DeviceId(0) => {
                    if morsel.id == 4 {
                        // Wait until workers 1, 2, 3 have popped their first morsel so only
                        // [5], [6], [7] remain in their deques before GPU 0 begins stealing.
                        let guard = lock.lock().unwrap();
                        let _ = cv
                            .wait_timeout_while(guard, Duration::from_secs(2), |s| s.0 < 3)
                            .unwrap();
                    } else if morsel.id >= 5 {
                        let mut guard = lock.lock().unwrap();
                        guard.1.push(morsel.id);
                        if guard.1.len() == 3 {
                            cv.notify_all();
                        }
                    }
                }
                _ => {
                    let mut guard = lock.lock().unwrap();
                    guard.0 += 1;
                    cv.notify_all();
                    let _ = cv
                        .wait_timeout_while(guard, Duration::from_secs(2), |s| s.1.len() < 3)
                        .unwrap();
                }
            }
            Ok(morsel.id)
        })
        .expect("topology-weighted steal");

    assert_eq!(stats.stolen_count, 3);
    let steal_order = sync.0.lock().unwrap().1.clone();
    assert_eq!(
        steal_order,
        vec![7, 6, 5],
        "worker 0 must steal from NvSwitch (7), then PcieP2P (6), then HostBounce (5)"
    );
}
