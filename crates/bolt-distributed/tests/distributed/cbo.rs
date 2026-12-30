// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{
    ClusterTopology, ExecutionTier, Expr, LogicalPlan, QueryId, StageId, StreamPriority, TableIdent,
};
use bolt_distributed::{
    BandwidthProfile, ColumnStats, Coordinator, CostWeights, DistributedCbo,
    DistributedPhysicalPlanner, ExchangeKind, JoinStrategy, ResourcePool, TableStats,
};
use proptest::prelude::*;

use crate::common::{node, stats};

#[test]
fn cbo_exact_four_term_cost_formula() {
    let weights = CostWeights {
        w_vram: 2.0,
        w_nvlink: 3.0,
        w_net: 5.0,
        w_pcie: 7.0,
    };
    let bw = BandwidthProfile {
        hbm_bps: 1_000.0,
        nvlink_bps: 200.0,
        rdma_bps: 50.0,
        pcie_bps: 25.0,
    };
    let cbo = DistributedCbo::new(weights, bw);

    let cv = cbo.cost_vector(4_000, 600, 250, 100);
    assert!((cv.hbm_sec - 4.0).abs() < 1e-12);
    assert!((cv.nvlink_sec - 3.0).abs() < 1e-12);
    assert!((cv.rdma_sec - 5.0).abs() < 1e-12);
    assert!((cv.pcie_sec - 4.0).abs() < 1e-12);

    // 2*4 + 3*3 + 5*5 + 7*4 = 8 + 9 + 25 + 28 = 70
    let total = cbo.total_cost(4_000, 600, 250, 100);
    assert!((total - 70.0).abs() < 1e-12);
    assert!((cv.total(&weights) - total).abs() < 1e-12);

    // Zero bytes always yields zero even with zero bandwidth.
    let zero_bw = BandwidthProfile {
        hbm_bps: 0.0,
        nvlink_bps: 0.0,
        rdma_bps: 0.0,
        pcie_bps: 0.0,
    };
    let zero_cbo = DistributedCbo::new(CostWeights::default(), zero_bw);
    assert_eq!(zero_cbo.total_cost(0, 0, 0, 0), 0.0);
    assert!(zero_cbo.total_cost(1, 0, 0, 0).is_infinite());

    assert!(stats(10, 5, 0.25).validate().is_ok());
    assert!(stats(10, 5, 1.5).validate().is_err());
    assert!(stats(10, 5, -0.1).validate().is_err());
    assert!(stats(10, 5, f64::NAN).validate().is_err());
}

#[test]
fn cbo_selects_expected_join_strategies_and_tiers() {
    let cbo = DistributedCbo::default();

    // Small build table fits broadcast cap -> Broadcast on multi-node RDMA cluster.
    let small_build = stats(100_000, 100_000, 0.0); // 6.4 MB at 64 B/row
    let big_probe = stats(50_000_000, 10_000_000, 0.0); // 3.2 GB at 64 B/row
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 4, 80, true, 450.0),
            node("w2", 4, 80, true, 450.0),
        ],
    };
    let d_bcast = cbo.estimate_join(&small_build, &big_probe, 64, &rdma_cluster);
    assert_eq!(d_bcast.strategy, JoinStrategy::Broadcast);
    assert_eq!(d_bcast.tier, ExecutionTier::GpuDistributed);

    // Large build table exceeds 512 MiB cap on single-node multi-GPU -> NvLinkShuffle.
    let large_build = stats(20_000_000, 5_000_000, 0.0); // 1.28 GB
    let single_node_multi_gpu = ClusterTopology {
        nodes: vec![node("local", 4, 80, false, 450.0)],
    };
    let d_nvlink = cbo.estimate_join(&large_build, &big_probe, 64, &single_node_multi_gpu);
    assert_eq!(d_nvlink.strategy, JoinStrategy::NvLinkShuffle);
    assert_eq!(d_nvlink.tier, ExecutionTier::Gpu);

    // Large build table on multi-node RDMA cluster -> RdmaPartitioned.
    let d_rdma = cbo.estimate_join(&large_build, &big_probe, 64, &rdma_cluster);
    assert_eq!(d_rdma.strategy, JoinStrategy::RdmaPartitioned);
    assert_eq!(d_rdma.tier, ExecutionTier::GpuDistributed);

    // Large build table exceeding tiny VRAM triggers GpuOutOfCore.
    let tiny_vram_rdma = ClusterTopology {
        nodes: vec![node("w1", 1, 1, true, 450.0), node("w2", 1, 1, true, 450.0)],
    };
    let d_ooc = cbo.estimate_join(&large_build, &big_probe, 64, &tiny_vram_rdma);
    assert_eq!(d_ooc.strategy, JoinStrategy::RdmaPartitioned);
    assert_eq!(d_ooc.tier, ExecutionTier::GpuOutOfCore);

    // Multi-node cluster without RDMA falls back to HostHybrid / Hybrid.
    let non_rdma = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, false, 450.0),
            node("w2", 2, 80, false, 450.0),
        ],
    };
    let d_hybrid = cbo.estimate_join(&large_build, &big_probe, 64, &non_rdma);
    assert_eq!(d_hybrid.strategy, JoinStrategy::HostHybrid);
    assert_eq!(d_hybrid.tier, ExecutionTier::Hybrid);

    // Zero GPUs falls back to HostHybrid / Host.
    let cpu_only = ClusterTopology {
        nodes: vec![node("cpu1", 0, 0, false, 0.0)],
    };
    let d_host = cbo.estimate_join(&small_build, &big_probe, 64, &cpu_only);
    assert_eq!(d_host.strategy, JoinStrategy::HostHybrid);
    assert_eq!(d_host.tier, ExecutionTier::Host);

    // High null fraction reduces effective build size below broadcast threshold.
    let mostly_null_build = stats(20_000_000, 100, 0.99); // ~12.8 MB non-null
    let d_null = cbo.estimate_join(&mostly_null_build, &big_probe, 64, &rdma_cluster);
    assert_eq!(d_null.strategy, JoinStrategy::Broadcast);
}

proptest! {
    #[test]
    fn cbo_cost_is_non_negative_and_monotonic(
        scan in 0u64..10_000_000_000,
        p2p in 0u64..10_000_000_000,
        shuffle in 0u64..10_000_000_000,
        spill in 0u64..10_000_000_000,
        delta in 0u64..1_000_000,
    ) {
        let cbo = DistributedCbo::default();
        let base = cbo.total_cost(scan, p2p, shuffle, spill);
        let higher = cbo.total_cost(
            scan.saturating_add(delta),
            p2p.saturating_add(delta),
            shuffle.saturating_add(delta),
            spill.saturating_add(delta),
        );
        prop_assert!(base >= 0.0);
        prop_assert!(higher >= base);
    }
}

#[test]
fn cbo_single_gpu_large_join_stays_on_gpu_and_respects_nvlink_and_weights() {
    let cbo = DistributedCbo::default();
    let large_build = stats(20_000_000, 5_000_000, 0.0); // 1.28 GB (> 512 MiB broadcast cap)
    let large_probe = stats(50_000_000, 10_000_000, 0.0); // 3.2 GB

    // Single-node, single-GPU (80 GB VRAM): stays on GPU, NOT HostHybrid.
    let single_gpu = ClusterTopology {
        nodes: vec![node("gpu0", 1, 80, false, 0.0)],
    };
    let d_gpu = cbo.estimate_join(&large_build, &large_probe, 64, &single_gpu);
    assert_ne!(d_gpu.strategy, JoinStrategy::HostHybrid);
    assert_eq!(d_gpu.tier, ExecutionTier::Gpu);
    assert_eq!(d_gpu.cost.pcie_sec, 0.0);

    // Single-GPU exceeding 2 GB VRAM spills to GpuOutOfCore instead of HostHybrid.
    let small_vram_gpu = ClusterTopology {
        nodes: vec![node("gpu0", 1, 2, false, 0.0)],
    };
    let d_ooc = cbo.estimate_join(&large_build, &large_probe, 64, &small_vram_gpu);
    assert_ne!(d_ooc.strategy, JoinStrategy::HostHybrid);
    assert_eq!(d_ooc.tier, ExecutionTier::GpuOutOfCore);

    // Actual NodeInfo::nvlink_bandwidth_gbps scales NVLink shuffle cost.
    let fast_nvlink = ClusterTopology {
        nodes: vec![node("fast", 4, 80, false, 900.0)],
    };
    let slow_nvlink = ClusterTopology {
        nodes: vec![node("slow", 4, 80, false, 150.0)],
    };
    let d_fast = cbo.estimate_join(&large_build, &large_probe, 64, &fast_nvlink);
    let d_slow = cbo.estimate_join(&large_build, &large_probe, 64, &slow_nvlink);
    assert_eq!(d_fast.strategy, JoinStrategy::NvLinkShuffle);
    assert_eq!(d_slow.strategy, JoinStrategy::NvLinkShuffle);
    assert!(d_fast.cost.nvlink_sec < d_slow.cost.nvlink_sec);

    // NaN / negative CostWeights are sanitized and never produce NaN or negative cost.
    let bad_cbo = DistributedCbo::new(
        CostWeights {
            w_vram: f64::NAN,
            w_nvlink: -5.0,
            w_net: f64::INFINITY,
            w_pcie: -1.0,
        },
        BandwidthProfile::default(),
    );
    let d_sanitized = bad_cbo.estimate_join(&large_build, &large_probe, 64, &single_gpu);
    assert!(d_sanitized.weighted_cost.is_finite() && d_sanitized.weighted_cost >= 0.0);
    let cpu_only = ClusterTopology {
        nodes: vec![node("cpu", 0, 0, false, 0.0)],
    };
    let d_cpu = bad_cbo.estimate_join(&large_build, &large_probe, 64, &cpu_only);
    assert!(d_cpu.weighted_cost.is_finite() && d_cpu.weighted_cost >= 0.0);
}

#[test]
fn cbo_single_node_non_nvlink_large_join_and_extreme_skew_and_pool_validation() {
    let cbo = DistributedCbo::default();
    let large_build = stats(20_000_000, 5_000_000, 0.0); // 1.28 GB (> 512 MiB)
    let large_probe = stats(50_000_000, 10_000_000, 0.0); // 3.2 GB

    // Single-node multi-GPU without NVLink: large join emits HashPartitioned (NOT Broadcast)
    // and planner lowers it to HashPartitionExchange.
    let pcie_multi_gpu = ClusterTopology {
        nodes: vec![node("gpu-box", 4, 80, false, 0.0)],
    };
    let d_pcie = cbo.estimate_join(&large_build, &large_probe, 64, &pcie_multi_gpu);
    assert_eq!(d_pcie.strategy, JoinStrategy::HashPartitioned);
    assert_eq!(d_pcie.tier, ExecutionTier::Gpu);
    assert!(d_pcie.cost.pcie_sec > 0.0);

    let join_plan = LogicalPlan::Join {
        left: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("a"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("b"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("a", TableStats::new(large_build.clone(), 64))
        .with_table_stats("b", TableStats::new(large_probe.clone(), 64));
    let pcie_dag = planner
        .build_stage_dag(&join_plan, &pcie_multi_gpu)
        .unwrap();
    assert_eq!(
        pcie_dag.root_stage().unwrap().exchange,
        ExchangeKind::HashPartitionExchange
    );

    // Extreme skew (ndv == 1 && row_count > 1) increases shuffle cost across PCIe, NVLink, and RDMA.
    let skewed_build = stats(20_000_000, 1, 0.0);
    let d_pcie_skew = cbo.estimate_join(&skewed_build, &large_probe, 64, &pcie_multi_gpu);
    assert!(d_pcie_skew.cost.pcie_sec > d_pcie.cost.pcie_sec);

    let nvlink_cluster = ClusterTopology {
        nodes: vec![node("nv-box", 4, 80, false, 450.0)],
    };
    let d_nv = cbo.estimate_join(&large_build, &large_probe, 64, &nvlink_cluster);
    let d_nv_skew = cbo.estimate_join(&skewed_build, &large_probe, 64, &nvlink_cluster);
    assert!(d_nv_skew.cost.nvlink_sec > d_nv.cost.nvlink_sec);

    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let d_rdma = cbo.estimate_join(&large_build, &large_probe, 64, &rdma_cluster);
    let d_rdma_skew = cbo.estimate_join(&skewed_build, &large_probe, 64, &rdma_cluster);
    assert!(d_rdma_skew.cost.rdma_sec > d_rdma.cost.rdma_sec);

    // ResourcePool::validate rejects empty name, out-of-range/NaN vram_fraction, and max_concurrency == 0.
    let valid_pool = ResourcePool {
        name: "ok".into(),
        vram_fraction: 0.5,
        priority: StreamPriority::Normal,
        max_concurrency: 4,
        preemptible: false,
    };
    assert!(valid_pool.validate().is_ok());

    for bad in [
        ResourcePool {
            name: "   ".into(),
            ..valid_pool.clone()
        },
        ResourcePool {
            vram_fraction: 0.0,
            ..valid_pool.clone()
        },
        ResourcePool {
            vram_fraction: -0.2,
            ..valid_pool.clone()
        },
        ResourcePool {
            vram_fraction: 1.5,
            ..valid_pool.clone()
        },
        ResourcePool {
            vram_fraction: f64::NAN,
            ..valid_pool.clone()
        },
        ResourcePool {
            vram_fraction: f64::INFINITY,
            ..valid_pool.clone()
        },
        ResourcePool {
            max_concurrency: 0,
            ..valid_pool
        },
    ] {
        assert!(matches!(
            bad.validate(),
            Err(bolt_core_spi::BoltError::InvalidArgument(_))
        ));
    }
}

#[test]
fn cbo_non_nvlink_medium_join_stays_on_gpu_and_rdma_charges_intra_node_pcie() {
    let cbo = DistributedCbo::default();
    // 500 MiB build (<= 512 MiB broadcast cap) + 500 MiB probe on 8 PCIe GPUs without NVLink:
    // Broadcast PCIe = 3500 MiB, HostHybrid = 2000 MiB, HashPartitioned PCIe = 875 MiB.
    let med_build = stats(8_192_000, 1_000_000, 0.0); // ~524 MB (< 512 MiB = 536_870_912 B)
    let med_probe = stats(8_192_000, 1_000_000, 0.0);
    let pcie_8gpu = ClusterTopology {
        nodes: vec![node("gpu-box", 8, 80, false, 0.0)],
    };
    let decision = cbo.estimate_join(&med_build, &med_probe, 64, &pcie_8gpu);
    assert_eq!(decision.strategy, JoinStrategy::HashPartitioned);
    assert_eq!(decision.tier, ExecutionTier::Gpu);

    // Multi-node RDMA cluster with 2 GPUs/node and NO NVLink must charge PCIe for intra-node peers.
    let large = stats(20_000_000, 5_000_000, 0.0);
    let rdma_no_nvlink = ClusterTopology {
        nodes: vec![node("w1", 2, 80, true, 0.0), node("w2", 2, 80, true, 0.0)],
    };
    let d_rdma = cbo.estimate_join(&large, &large, 64, &rdma_no_nvlink);
    assert_eq!(d_rdma.strategy, JoinStrategy::RdmaPartitioned);
    assert!(
        d_rdma.cost.pcie_sec > 0.0,
        "multi-node RDMA without NVLink must charge intra-node PCIe shuffle"
    );
    assert_eq!(d_rdma.cost.nvlink_sec, 0.0);
}

#[test]
fn cbo_null_overflow_and_single_gpu_nvlink_and_limit_ndv_and_redispatch_outbox_cleanup() {
    // 1. All-null table with u64::MAX rows and width returns 0 (never NaN).
    let all_null = ColumnStats::new(0, 1.0, vec![], vec![], u64::MAX);
    assert_eq!(all_null.estimated_bytes(u64::MAX), 0);

    // 2. Single-GPU node's low nvlink_bandwidth_gbps does not skew multi-GPU node NVLink cost.
    let cbo = DistributedCbo::default();
    let large_build = stats(20_000_000, 5_000_000, 0.0);
    let large_probe = stats(50_000_000, 10_000_000, 0.0);
    let uniform_nvlink = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 1, 80, true, 450.0),
        ],
    };
    let skew_single_gpu = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 1, 80, true, 50.0),
        ],
    };
    let d1 = cbo.estimate_join(&large_build, &large_probe, 64, &uniform_nvlink);
    let d2 = cbo.estimate_join(&large_build, &large_probe, 64, &skew_single_gpu);
    assert!((d1.cost.nvlink_sec - d2.cost.nvlink_sec).abs() < 1e-12);

    // 3. Limit clamps ndv_hll_estimate to row_count so downstream Join cardinality isn't deflated.
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats(
            "big",
            TableStats::new(stats(10_000_000, 10_000_000, 0.0), 64),
        )
        .with_table_stats("dim", TableStats::new(stats(100_000, 100_000, 0.0), 64));
    let join_after_limit = LogicalPlan::Sort {
        by: vec!["id".into()],
        input: Box::new(LogicalPlan::Join {
            left: Box::new(LogicalPlan::Limit {
                count: 10,
                input: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::new("big"),
                    projection: None,
                    snapshot: None,
                    branch: None,
                }),
            }),
            right: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("dim"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
            on_left: "id".into(),
            on_right: "id".into(),
        }),
    };
    let dag = planner
        .build_stage_dag(&join_after_limit, &rdma_cluster)
        .unwrap();
    // With clamped left ndv=10 and right rows=100k, ndv=100k: out_rows = 10 * 100k / 100k = 10.
    // (Without clamping, denom would be 10M -> out_rows = 1.)
    let expected_cost = planner.cbo.total_cost(0, 0, 10 * 128, 0);
    let actual_cost = dag.root_stage().unwrap().estimated_cost;
    assert!(
        (actual_cost - expected_cost).abs() < 1e-12,
        "expected Join output 10 rows (cost {expected_cost}), got {actual_cost}"
    );

    // 4. redispatch_failed_worker_stages removes undelivered DispatchStage from failed worker's outbox.
    let coord = Coordinator::new();
    for id in ["w1", "w2", "w3"] {
        coord
            .register_worker(node(id, 2, 80, true, 450.0), 1_000)
            .unwrap();
    }
    let stage = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w1".into(), "w2".into()],
        estimated_cost: 1.0,
    };
    coord.dispatch_stage(QueryId(777), stage).unwrap();
    // Do NOT drain w2's outbox before redispatching w2 -> w3.
    let moved = coord.redispatch_failed_worker_stages("w2").unwrap();
    assert_eq!(moved, vec![(QueryId(777), StageId(0), "w3".to_string())]);
    assert!(
        coord.drain_outbox("w2").is_empty(),
        "stale DispatchStage must be removed from failed worker's outbox"
    );
    assert_eq!(coord.drain_outbox("w3").len(), 1);
}

#[test]
fn cbo_and_planner_scale_near_u64_max_shuffle_bytes_without_downward_saturation() {
    let cbo = DistributedCbo::default();
    // Pick build == probe ~= u64::MAX / 5 so scan_bytes ~= 0.4 * u64::MAX:
    // `scan_bytes * 2` fits in u64 (HostHybrid doesn't saturate), while
    // `scan_bytes * 3` overflows u64 and previously saturated downward to u64::MAX / 4.
    let fifth = stats((u64::MAX / 5) / 64, 1_000_000, 0.0);
    let q_bytes = fifth.estimated_bytes(64);
    let scan_bytes = q_bytes.saturating_add(q_bytes);
    assert!(scan_bytes.checked_mul(2).is_some());
    assert!(scan_bytes.checked_mul(3).is_none());
    let expected_three_quarters = ((scan_bytes as u128 * 3) / 4) as u64;

    // 1. Single-node 4-GPU NVLink shuffle: 3/4 * scan_bytes, not u64::MAX / 4.
    let nvlink_4 = ClusterTopology {
        nodes: vec![node("nv", 4, 80, false, 450.0)],
    };
    let d_nv = cbo.estimate_join(&fifth, &fifth, 64, &nvlink_4);
    assert_eq!(d_nv.strategy, JoinStrategy::NvLinkShuffle);
    let expected_nv_sec = expected_three_quarters as f64 / 450_000_000_000.0;
    assert!(
        (d_nv.cost.nvlink_sec - expected_nv_sec).abs() / expected_nv_sec < 1e-12,
        "expected nvlink_sec ~{expected_nv_sec}, got {}",
        d_nv.cost.nvlink_sec
    );

    // 2. Single-node 4-GPU PCIe shuffle (no NVLink): 3/4 * scan_bytes PCIe shuffle + spill.
    let pcie_4 = ClusterTopology {
        nodes: vec![node("pcie", 4, 80, false, 0.0)],
    };
    let d_pcie = cbo.estimate_join(&fifth, &fifth, 64, &pcie_4);
    assert_eq!(d_pcie.strategy, JoinStrategy::HashPartitioned);
    let total_vram = 4u64 * 80 * 1024 * 1024 * 1024;
    let spill = scan_bytes - total_vram;
    let expected_pcie_sec =
        expected_three_quarters.saturating_add(spill) as f64 / cbo.bandwidth.pcie_bps;
    assert!(
        (d_pcie.cost.pcie_sec - expected_pcie_sec).abs() / expected_pcie_sec < 1e-12,
        "expected pcie_sec ~{expected_pcie_sec}, got {}",
        d_pcie.cost.pcie_sec
    );

    // 3. Multi-node 4-node RDMA cluster (1 GPU/node): 3/4 * scan_bytes RDMA shuffle.
    let rdma_4 = ClusterTopology {
        nodes: vec![
            node("w1", 1, 80, true, 450.0),
            node("w2", 1, 80, true, 450.0),
            node("w3", 1, 80, true, 450.0),
            node("w4", 1, 80, true, 450.0),
        ],
    };
    let d_rdma = cbo.estimate_join(&fifth, &fifth, 64, &rdma_4);
    assert_eq!(d_rdma.strategy, JoinStrategy::RdmaPartitioned);
    let expected_rdma_sec = expected_three_quarters as f64 / cbo.bandwidth.rdma_bps;
    assert!(
        (d_rdma.cost.rdma_sec - expected_rdma_sec).abs() / expected_rdma_sec < 1e-12,
        "expected rdma_sec ~{expected_rdma_sec}, got {}",
        d_rdma.cost.rdma_sec
    );

    // 4. Planner grouped Aggregate over 4 RDMA nodes with u64::MAX input bytes: 3/4 * u64::MAX.
    let huge = stats(u64::MAX, 1_000_000, 0.0);
    let planner =
        DistributedPhysicalPlanner::default().with_table_stats("huge", TableStats::new(huge, 64));
    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("k".into())],
        aggr_exprs: vec![Expr::AggCall {
            func: "count".into(),
            arg: Box::new(Expr::Column("k".into())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("huge"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let dag = planner.build_stage_dag(&agg_plan, &rdma_4).unwrap();
    let agg_cost = dag.root_stage().unwrap().estimated_cost;
    let expected_agg_sec = ((u64::MAX as u128 * 3) / 4) as u64 as f64 / cbo.bandwidth.rdma_bps;
    assert!(
        (agg_cost - expected_agg_sec).abs() / expected_agg_sec < 1e-12,
        "expected agg shuffle cost ~{expected_agg_sec}, got {agg_cost}"
    );
}

#[test]
fn cbo_host_hybrid_fallback_does_not_saturate_downward_at_u64_max() {
    let cbo = DistributedCbo::default();
    let max_stats = stats(u64::MAX, 1_000_000, 0.0);
    // Single-node 4-GPU NVLink cluster with huge inputs where scan_bytes == u64::MAX.
    // HostHybrid fallback's 2x PCIe penalty must be computed in f64 so it stays strictly
    // more expensive than NvLinkShuffle instead of saturating to u64::MAX.
    let nvlink_4 = ClusterTopology {
        nodes: vec![node("nv", 4, 80, false, 450.0)],
    };
    let decision = cbo.estimate_join(&max_stats, &max_stats, 64, &nvlink_4);
    assert_eq!(decision.strategy, JoinStrategy::NvLinkShuffle);
    assert_ne!(decision.strategy, JoinStrategy::HostHybrid);
}

#[test]
fn cbo_huge_nvlink_gbps_does_not_overflow_to_infinite_cost() {
    let cbo = DistributedCbo::default();
    let build = stats(20_000_000, 5_000_000, 0.0);
    let probe = stats(50_000_000, 10_000_000, 0.0);
    let cluster = ClusterTopology {
        nodes: vec![node("gpu", 4, 80, false, f64::MAX)],
    };
    let decision = cbo.estimate_join(&build, &probe, 64, &cluster);
    assert!(decision.weighted_cost.is_finite());
    assert!(decision.cost.nvlink_sec.is_finite());
}

#[test]
fn cbo_broadcast_join_non_rdma_multi_node_returns_hybrid_tier() {
    let cbo = DistributedCbo::default();
    let small_build = stats(100_000, 100_000, 0.0); // 6.4 MB
    let probe = stats(1_000_000, 1_000_000, 0.0); // 64 MB

    let non_rdma = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, false, 450.0),
            node("w2", 2, 80, false, 450.0),
        ],
    };
    let d_non_rdma = cbo.estimate_join(&small_build, &probe, 64, &non_rdma);
    assert_eq!(d_non_rdma.strategy, JoinStrategy::Broadcast);
    assert_eq!(d_non_rdma.tier, ExecutionTier::Hybrid);

    let rdma = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let d_rdma = cbo.estimate_join(&small_build, &probe, 64, &rdma);
    assert_eq!(d_rdma.strategy, JoinStrategy::Broadcast);
    assert_eq!(d_rdma.tier, ExecutionTier::GpuDistributed);
}

#[test]
fn cbo_rdma_extreme_skew_scales_intra_node_bytes() {
    let cbo = DistributedCbo::default();
    let uniform = stats(20_000_000, 5_000_000, 0.0);
    let skewed = stats(20_000_000, 1, 0.0);
    let probe = stats(50_000_000, 10_000_000, 0.0);

    // Multi-node RDMA cluster with 2 GPUs/node and NVLink.
    let rdma_nvlink = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let d_uniform = cbo.estimate_join(&uniform, &probe, 64, &rdma_nvlink);
    let d_skew = cbo.estimate_join(&skewed, &probe, 64, &rdma_nvlink);
    assert_eq!(d_uniform.strategy, JoinStrategy::RdmaPartitioned);
    assert_eq!(d_skew.strategy, JoinStrategy::RdmaPartitioned);
    assert!(
        d_skew.cost.nvlink_sec > d_uniform.cost.nvlink_sec,
        "extreme skew on multi-node RDMA with NVLink must scale intra-node nvlink cost"
    );

    // Multi-node RDMA cluster with 2 GPUs/node and NO NVLink (intra-node uses PCIe).
    let rdma_no_nvlink = ClusterTopology {
        nodes: vec![node("w1", 2, 80, true, 0.0), node("w2", 2, 80, true, 0.0)],
    };
    let p_uniform = cbo.estimate_join(&uniform, &probe, 64, &rdma_no_nvlink);
    let p_skew = cbo.estimate_join(&skewed, &probe, 64, &rdma_no_nvlink);
    assert!(
        p_skew.cost.pcie_sec > p_uniform.cost.pcie_sec,
        "extreme skew on multi-node RDMA without NVLink must scale intra-node pcie cost"
    );
}

#[test]
fn cbo_all_null_join_side_does_not_trigger_extreme_skew_inflation() {
    let cbo = DistributedCbo::default();
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let non_skewed_build = stats(20_000_000, 1_000_000, 0.0);
    let non_skewed_probe = stats(20_000_000, 1_000_000, 0.0);
    let baseline = cbo.estimate_join(&non_skewed_build, &non_skewed_probe, 64, &rdma_cluster);
    assert_eq!(baseline.strategy, JoinStrategy::RdmaPartitioned);

    // An all-null build side with ndv=1 and row_count>1 contributes 0 bytes and must not inflate shuffle.
    let all_null_build = stats(1_000_000, 1, 1.0);
    let non_skewed_large_probe = stats(40_000_000, 1_000_000, 0.0);
    let with_all_null =
        cbo.estimate_join(&all_null_build, &non_skewed_large_probe, 64, &rdma_cluster);
    let without_skew_flag = cbo.estimate_join(
        &stats(0, 0, 0.0),
        &non_skewed_large_probe,
        64,
        &rdma_cluster,
    );
    // Broadcast would copy 0 bytes; force hash-partitioned comparison by using a 1-node NVLink cluster
    // with broadcast threshold 0? Wait: build_bytes == 0 always allows broadcast! Use row_width > 0 on
    // probe and check NVLink/RDMA directly using a 2-node RDMA cluster where probe is skewed vs all-null:
    let nvlink_cluster = ClusterTopology {
        nodes: vec![node("w1", 2, 80, true, 450.0)],
    };
    let probe_all_null = stats(1_000_000, 1, 1.0);
    let big_build = stats(20_000_000, 1_000_000, 0.0);
    let big_cbo = DistributedCbo::default().with_broadcast_threshold(0);
    let all_null_nv = big_cbo.estimate_join(&big_build, &probe_all_null, 64, &nvlink_cluster);
    let empty_nv = big_cbo.estimate_join(&big_build, &stats(0, 0, 0.0), 64, &nvlink_cluster);
    assert_eq!(all_null_nv.strategy, JoinStrategy::NvLinkShuffle);
    assert_eq!(all_null_nv.cost, empty_nv.cost);
    assert_eq!(with_all_null.cost, without_skew_flag.cost);
}

#[test]
fn cbo_rdma_intra_node_bytes_weighted_by_local_same_node_peers() {
    let cbo = DistributedCbo::default();
    let large = stats(20_000_000, 5_000_000, 0.0); // 1.28 GB each -> scan_bytes = 2.56 GB
    let scan_bytes = 2 * large.estimated_bytes(64);

    // Uniform 2 nodes x 2 GPUs (total = 4 GPUs): self = 1/4, intra = (2*1 + 2*1)/16 = 1/4, inter = 1/2.
    let uniform_2x2 = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let d_2x2 = cbo.estimate_join(&large, &large, 64, &uniform_2x2);
    assert_eq!(d_2x2.strategy, JoinStrategy::RdmaPartitioned);
    let expected_2x2_nvlink = (scan_bytes / 4) as f64 / 450_000_000_000.0;
    assert!(
        (d_2x2.cost.nvlink_sec - expected_2x2_nvlink).abs() < 1e-12,
        "expected 2x2 intra-node nvlink_sec {expected_2x2_nvlink} (1/4), got {}",
        d_2x2.cost.nvlink_sec
    );

    // Asymmetric 1 node x 4 GPUs + 1 node x 1 GPU (total = 5 GPUs, no NVLink):
    // intra = (4*3 + 1*0) / 25 = 12/25 (not global-peer (5 - 2)/5 = 15/25).
    let asym = ClusterTopology {
        nodes: vec![node("w1", 4, 80, true, 0.0), node("w2", 1, 80, true, 0.0)],
    };
    let d_asym = cbo.estimate_join(&large, &large, 64, &asym);
    assert_eq!(d_asym.strategy, JoinStrategy::RdmaPartitioned);
    let expected_asym_intra = (scan_bytes as u128 * 12 / 25) as u64;
    let expected_asym_pcie = expected_asym_intra as f64 / cbo.bandwidth.pcie_bps;
    assert!(
        (d_asym.cost.pcie_sec - expected_asym_pcie).abs() < 1e-12,
        "expected asymmetric intra-node pcie_sec {expected_asym_pcie} (12/25), got {}",
        d_asym.cost.pcie_sec
    );
}
