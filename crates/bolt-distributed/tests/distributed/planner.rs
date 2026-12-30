// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::plan::{BinaryOp, LiteralValue};
use bolt_core_spi::{
    ClusterTopology, ExecutionTier, Expr, LogicalPlan, PhysicalPlannerSpi, QueryId, StageId,
    StreamPriority, TableIdent, TenantId,
};
use bolt_distributed::{
    BandwidthProfile, ControlMessage, ControlResponse, Coordinator, CostWeights, DistributedCbo,
    DistributedPhysicalPlanner, ExchangeKind, JoinSide, JoinStrategy, ResourcePool, StageDag,
    TableStats, WfqScheduler, DEFAULT_MAX_STAGE_PAYLOAD_BYTES,
};

use crate::common::{node, stats};

#[test]
fn planner_fragments_dag_compactly_and_implements_spi() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };

    let filtered_left = LogicalPlan::Projection {
        exprs: vec![
            Expr::Column("order_id".into()),
            Expr::Column("amount".into()),
        ],
        input: Box::new(LogicalPlan::Filter {
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("amount".into())),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(LiteralValue::Int64(100))),
            },
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("iceberg", "sales", "orders"),
                projection: Some(vec!["order_id".into(), "amount".into()]),
                snapshot: None,
                branch: None,
            }),
        }),
    };
    let right_scan = LogicalPlan::TableScan {
        table: TableIdent::qualified("iceberg", "sales", "customers"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let plan = LogicalPlan::Limit {
        count: 50,
        input: Box::new(LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("id".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "sum".into(),
                arg: Box::new(Expr::Column("amount".into())),
            }],
            input: Box::new(LogicalPlan::Join {
                left: Box::new(filtered_left),
                right: Box::new(right_scan),
                on_left: "order_id".into(),
                on_right: "id".into(),
            }),
        }),
    };

    let planner = DistributedPhysicalPlanner::default();
    let dag = planner
        .build_stage_dag(&plan, &cluster)
        .expect("stage DAG builds");

    // Left (scan+filter+proj fused = 1), Right (scan = 1), Join (1), Agg (1), Limit (1) = 5 stages.
    assert_eq!(dag.stages.len(), 5);
    assert_eq!(dag.edges.len(), 4);
    assert_eq!(dag.tier, ExecutionTier::GpuDistributed);
    assert_eq!(
        dag.root_stage().unwrap().exchange,
        ExchangeKind::SingleGatherExchange
    );
    // Range filter (amount > 100, 0.33 selectivity) makes left side smaller than right,
    // so CBO chooses BroadcastExchange for the join; grouped aggregate still hash-partitions.
    assert_eq!(
        dag.stages[2].exchange,
        ExchangeKind::BroadcastExchange {
            build: JoinSide::Left
        }
    );
    assert_eq!(dag.stages[3].exchange, ExchangeKind::HashPartitionExchange);

    // Every stage fragment stays well under 10 KiB and round-trips through JSON.
    for stage in &dag.stages {
        let bytes = stage.to_json_bytes().expect("stage serializes");
        assert!(
            bytes.len() <= DEFAULT_MAX_STAGE_PAYLOAD_BYTES,
            "stage payload too large: {} bytes",
            bytes.len()
        );
        let decoded = bolt_distributed::QueryStage::from_json_bytes(&bytes).expect("deserializes");
        assert_eq!(decoded.stage_id, stage.stage_id);
        assert_eq!(decoded.plan, stage.plan);
        assert_eq!(decoded.exchange, stage.exchange);
        assert_eq!(decoded.target_nodes, stage.target_nodes);
        assert!((decoded.estimated_cost - stage.estimated_cost).abs() < 1e-12);
    }

    let dag_bytes = dag.to_json_bytes().expect("DAG serializes");
    let decoded_dag = StageDag::from_json_bytes(&dag_bytes).unwrap();
    assert_eq!(decoded_dag.stages.len(), dag.stages.len());
    assert_eq!(decoded_dag.edges, dag.edges);
    assert_eq!(decoded_dag.tier, dag.tier);
    assert!((decoded_dag.total_cost - dag.total_cost).abs() < 1e-12);

    // Enforcing a tiny payload cap fails cleanly.
    let strict_planner = DistributedPhysicalPlanner::default().with_max_stage_payload_bytes(16);
    assert!(strict_planner.build_stage_dag(&plan, &cluster).is_err());

    // PhysicalPlannerSpi returns None when cluster has no nodes.
    let spi: &dyn PhysicalPlannerSpi = &planner;
    assert!(spi
        .plan_distributed(&plan, &ClusterTopology::default())
        .unwrap()
        .is_none());

    let exec_plan = spi
        .plan_distributed(&plan, &cluster)
        .unwrap()
        .expect("plan produced");
    assert_eq!(exec_plan.execution_tier(), ExecutionTier::GpuDistributed);
    assert_eq!(exec_plan.stage_count(), 5);
    assert!(exec_plan.estimated_cost() > 0.0);
    assert!(exec_plan.describe().contains("StageDag"));
}

#[test]
fn planner_fragments_with_exchange_scan_and_scheduler_prevents_dup_and_hol() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let plan = LogicalPlan::Limit {
        count: 10,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let dag = DistributedPhysicalPlanner::default()
        .build_stage_dag(&plan, &cluster)
        .unwrap();
    // Root Limit stage references StageId(0) via ExchangeScan instead of cloning TableScan.
    assert!(matches!(
        &dag.root_stage().unwrap().plan,
        LogicalPlan::Limit { input, .. } if matches!(input.as_ref(), LogicalPlan::ExchangeScan { stage_id: StageId(0) })
    ));

    // WfqScheduler rejects duplicate queued QueryId and avoids HoL blocking.
    let sched = WfqScheduler::new(100);
    sched
        .register_pool(ResourcePool {
            name: "p".into(),
            vram_fraction: 1.0,
            priority: StreamPriority::Normal,
            max_concurrency: 4,
            preemptible: false,
        })
        .unwrap();
    sched.enqueue(QueryId(1), TenantId(1), "p", 60).unwrap();
    assert!(sched.enqueue(QueryId(1), TenantId(1), "p", 10).is_err());
    sched.enqueue(QueryId(2), TenantId(1), "p", 60).unwrap();
    sched.enqueue(QueryId(3), TenantId(1), "p", 30).unwrap();
    let a1 = sched.try_admit().unwrap();
    assert_eq!(a1.query.query_id, QueryId(1));
    // Query 2 (60B) doesn't fit remaining 40B, so Query 3 (30B) is admitted without HoL blocking.
    let a2 = sched.try_admit().unwrap();
    assert_eq!(a2.query.query_id, QueryId(3));

    // Coordinator authenticates worker tokens and fails closed on unauthenticated handle_message.
    let coord = Coordinator::new();
    coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "secret-w1", 10)
        .unwrap();
    assert!(coord
        .handle_authenticated_message(
            "w1",
            "wrong",
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 10.0,
                active_stages: 0,
            },
            20,
        )
        .is_err());
    assert!(coord
        .handle_authenticated_message(
            "w1",
            "secret-w1",
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 10.0,
                active_stages: 0,
            },
            20,
        )
        .is_ok());

    // Worker token cannot send coordinator-only CancelQuery or DispatchStage.
    assert!(matches!(
        coord.handle_authenticated_message(
            "w1",
            "secret-w1",
            ControlMessage::CancelQuery {
                query_id: QueryId(99),
                reason: "spoofed".into(),
            },
            25,
        ),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Unregistering a worker during an active stage cancels affected queries and notifies peers.
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10)
        .unwrap();
    coord
        .register_worker(node("w2", 1, 80, true, 450.0), 10)
        .unwrap();
    let planner = DistributedPhysicalPlanner::default();
    let dag = planner
        .build_stage_dag(
            &LogicalPlan::TableScan {
                table: TableIdent::new("t"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            &coord.cluster_topology(),
        )
        .unwrap();
    coord
        .handle_message(
            ControlMessage::DispatchStage {
                query_id: QueryId(500),
                stage: std::sync::Arc::new(dag.stages[0].clone()),
            },
            30,
        )
        .unwrap();
    let _ = coord.drain_outbox("w1");
    let b = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: QueryId(500),
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            31,
        )
        .unwrap();
    assert!(matches!(
        b,
        ControlResponse::BarrierStatus {
            released: false,
            ..
        }
    ));
    assert!(coord.unregister_worker("w2"));
    assert!(coord.is_cancelled(QueryId(500)));
    let w1_msgs = coord.drain_outbox("w1");
    assert!(matches!(
        w1_msgs.as_slice(),
        [ControlMessage::CancelQuery {
            query_id: QueryId(500),
            ..
        }]
    ));
    // Subsequent barrier from w1 sees Conflict (cancelled), not silent release.
    assert!(matches!(
        coord.handle_message(
            ControlMessage::StageBarrier {
                query_id: QueryId(500),
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            32,
        ),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // WfqScheduler::cancel_queued removes pending queries cleanly.
    assert!(sched.cancel_queued(QueryId(2)));
    assert!(!sched.cancel_queued(QueryId(2)));
    assert_eq!(sched.queued_len(), 0);
}

#[test]
fn planner_and_cbo_exclude_zero_gpu_nodes_and_use_registered_table_stats() {
    let mixed_cluster = ClusterTopology {
        nodes: vec![
            node("cpu-coord", 0, 0, false, 0.0),
            node("gpu-1", 4, 80, false, 450.0),
        ],
    };
    let large_build = stats(20_000_000, 5_000_000, 0.0);
    let large_probe = stats(50_000_000, 10_000_000, 0.0);

    // CBO ignores 0-GPU node so single GPU node still picks NvLinkShuffle (not HostHybrid).
    let d = DistributedCbo::default().estimate_join(&large_build, &large_probe, 64, &mixed_cluster);
    assert_eq!(d.strategy, JoinStrategy::NvLinkShuffle);
    assert_eq!(d.tier, ExecutionTier::Gpu);

    // Planner excludes 0-GPU node from target_nodes and returns None on CPU-only cluster.
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let planner = DistributedPhysicalPlanner::default();
    let dag = planner.build_stage_dag(&scan, &mixed_cluster).unwrap();
    assert_eq!(dag.stages[0].target_nodes, vec!["gpu-1".to_string()]);
    assert_eq!(dag.tier, ExecutionTier::Gpu);

    let cpu_only = ClusterTopology {
        nodes: vec![node("cpu-only", 0, 0, false, 0.0)],
    };
    let spi: &dyn PhysicalPlannerSpi = &planner;
    assert!(spi.plan_distributed(&scan, &cpu_only).unwrap().is_none());

    // Registered asymmetric table stats drive CBO Join strategy:
    // small dimension table (6.4 MB) joined with large fact table (3.2 GB) -> BroadcastExchange,
    // whereas two large tables -> HashPartitionExchange.
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let join_plan = LogicalPlan::Join {
        left: Box::new(LogicalPlan::TableScan {
            table: TableIdent::qualified("iceberg", "sales", "dim_customers"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::qualified("iceberg", "sales", "fact_orders"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "id".into(),
        on_right: "customer_id".into(),
    };
    let mut asym_planner = DistributedPhysicalPlanner::default();
    asym_planner.register_table_stats(
        "iceberg.sales.dim_customers",
        TableStats::new(stats(100_000, 100_000, 0.0), 64),
    );
    asym_planner.register_table_stats(
        "iceberg.sales.fact_orders",
        TableStats::new(stats(50_000_000, 10_000_000, 0.0), 64),
    );
    let asym_dag = asym_planner
        .build_stage_dag(&join_plan, &rdma_cluster)
        .unwrap();
    assert_eq!(
        asym_dag.root_stage().unwrap().exchange,
        ExchangeKind::BroadcastExchange {
            build: JoinSide::Left
        }
    );

    let sym_planner = DistributedPhysicalPlanner::default()
        .with_table_stats("dim_customers", TableStats::new(large_build, 64))
        .with_table_stats("fact_orders", TableStats::new(large_probe, 64));
    let sym_dag = sym_planner
        .build_stage_dag(&join_plan, &rdma_cluster)
        .unwrap();
    assert_eq!(
        sym_dag.root_stage().unwrap().exchange,
        ExchangeKind::HashPartitionExchange
    );
}

#[test]
fn limit_has_nonzero_gather_cost_on_multi_node_topology() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default().with_table_stats(
        "orders",
        TableStats::new(stats(1_000_000, 100_000, 0.0), 64),
    );
    let plan = LogicalPlan::Limit {
        count: 10_000,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    let root = dag.root_stage().unwrap();
    assert!(
        root.estimated_cost > 0.0,
        "expected Limit gather cost > 0 on multi-node cluster, got {}",
        root.estimated_cost
    );

    let single_node = ClusterTopology {
        nodes: vec![node("solo", 1, 80, false, 450.0)],
    };
    let single_dag = planner.build_stage_dag(&plan, &single_node).unwrap();
    assert_eq!(single_dag.root_stage().unwrap().estimated_cost, 0.0);
}

#[test]
fn planner_sort_exchange_scan_deep_plan_and_non_rdma_pcie_costs() {
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let non_rdma_cluster = ClusterTopology {
        nodes: vec![node("w1", 2, 80, false, 0.0), node("w2", 2, 80, false, 0.0)],
    };
    let single_node = ClusterTopology {
        nodes: vec![node("solo", 1, 80, false, 0.0)],
    };
    let tiny_vram_cluster = ClusterTopology {
        nodes: vec![node("w1", 1, 1, true, 0.0), node("w2", 1, 1, true, 0.0)],
    };

    let planner = DistributedPhysicalPlanner::new(DistributedCbo::default())
        .with_scan_estimate(1_000_000, 64);

    // Empty / CPU-only cluster rejected by build_stage_dag.
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    assert!(matches!(
        planner.build_stage_dag(&scan, &ClusterTopology::default()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // ExchangeScan lowers cleanly as a leaf stage.
    let exchange_plan = LogicalPlan::ExchangeScan {
        stage_id: StageId(7),
    };
    let ex_dag = planner
        .build_stage_dag(&exchange_plan, &single_node)
        .unwrap();
    assert_eq!(ex_dag.stages.len(), 1);
    assert_eq!(
        ex_dag.stages[0].exchange,
        ExchangeKind::SingleGatherExchange
    );

    // Sort lowering: multi-node RDMA vs non-RDMA PCIe vs single-node vs GpuOutOfCore.
    let sort_plan = LogicalPlan::Sort {
        by: vec!["ts".into()],
        input: Box::new(scan.clone()),
    };
    let sort_rdma = planner.build_stage_dag(&sort_plan, &rdma_cluster).unwrap();
    let sort_pcie = planner
        .build_stage_dag(&sort_plan, &non_rdma_cluster)
        .unwrap();
    let sort_single = planner.build_stage_dag(&sort_plan, &single_node).unwrap();
    assert_eq!(
        sort_rdma.root_stage().unwrap().exchange,
        ExchangeKind::SingleGatherExchange
    );
    assert!(sort_rdma.root_stage().unwrap().estimated_cost > 0.0);
    assert!(sort_pcie.root_stage().unwrap().estimated_cost > 0.0);
    // RDMA (50 GB/s) and PCIe (64 GB/s) produce distinct transfer costs.
    assert!(
        (sort_rdma.root_stage().unwrap().estimated_cost
            - sort_pcie.root_stage().unwrap().estimated_cost)
            .abs()
            > 1e-9
    );
    assert_eq!(sort_single.root_stage().unwrap().estimated_cost, 0.0);

    // Non-RDMA Aggregate (global empty group_by -> SingleGatherExchange) and Limit use PCIe branch.
    let agg_plan = LogicalPlan::Aggregate {
        group_by: Vec::new(),
        aggr_exprs: vec![Expr::AggCall {
            func: "count".into(),
            arg: Box::new(Expr::Column("id".into())),
        }],
        input: Box::new(scan.clone()),
    };
    let agg_pcie = planner
        .build_stage_dag(&agg_plan, &non_rdma_cluster)
        .unwrap();
    assert_eq!(
        agg_pcie.root_stage().unwrap().exchange,
        ExchangeKind::SingleGatherExchange
    );
    assert_eq!(
        agg_pcie.root_stage().unwrap().target_nodes,
        vec!["w1".to_string()]
    );
    assert!(agg_pcie.root_stage().unwrap().estimated_cost > 0.0);

    let limit_plan = LogicalPlan::Limit {
        count: 50_000,
        input: Box::new(scan.clone()),
    };
    let limit_pcie = planner
        .build_stage_dag(&limit_plan, &non_rdma_cluster)
        .unwrap();
    assert!(limit_pcie.root_stage().unwrap().estimated_cost > 0.0);

    // Oversized Sort & Aggregate trigger GpuOutOfCore tier.
    let big_planner = DistributedPhysicalPlanner::default().with_scan_estimate(100_000_000, 64);
    let ooc_sort = big_planner
        .build_stage_dag(&sort_plan, &tiny_vram_cluster)
        .unwrap();
    assert_eq!(ooc_sort.tier, ExecutionTier::GpuOutOfCore);
    let ooc_agg = big_planner
        .build_stage_dag(&agg_plan, &tiny_vram_cluster)
        .unwrap();
    assert_eq!(ooc_agg.tier, ExecutionTier::GpuOutOfCore);

    // Deeply nested plan exceeding MAX_LOGICAL_PLAN_DEPTH is rejected before lowering.
    let mut deep = scan;
    for _ in 0..(bolt_core_spi::plan::MAX_LOGICAL_PLAN_DEPTH + 4) {
        deep = LogicalPlan::Filter {
            predicate: Expr::Literal(LiteralValue::Bool(true)),
            input: Box::new(deep),
        };
    }
    assert!(matches!(
        planner.build_stage_dag(&deep, &single_node),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn planner_rejects_duplicate_empty_nodes_zero_pcie_and_reduces_global_agg_stats() {
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("fact"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let planner = DistributedPhysicalPlanner::default();

    // Duplicate GPU node_id rejected.
    let dup_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w1", 2, 80, true, 450.0),
        ],
    };
    assert!(matches!(
        planner.build_stage_dag(&scan, &dup_cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Empty GPU node_id rejected.
    let empty_id_cluster = ClusterTopology {
        nodes: vec![node("   ", 2, 80, true, 450.0)],
    };
    assert!(matches!(
        planner.build_stage_dag(&scan, &empty_id_cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Zero pcie_bps with spilling join must not collapse INFINITY - INFINITY to 0.0.
    let zero_pcie_cbo = DistributedCbo::new(
        CostWeights::default(),
        BandwidthProfile {
            pcie_bps: 0.0,
            ..BandwidthProfile::default()
        },
    );
    let zero_pcie_planner =
        DistributedPhysicalPlanner::new(zero_pcie_cbo).with_scan_estimate(50_000_000, 64);
    let tiny_cluster = ClusterTopology {
        nodes: vec![node("w1", 1, 1, false, 0.0)],
    };
    let join_plan = LogicalPlan::Join {
        left: Box::new(scan.clone()),
        right: Box::new(scan.clone()),
        on_left: "id".into(),
        on_right: "id".into(),
    };
    assert!(matches!(
        zero_pcie_planner.build_stage_dag(&join_plan, &tiny_cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Global aggregate (group_by empty) reduces output to 1 row so parent Join uses BroadcastExchange.
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let huge_planner = DistributedPhysicalPlanner::default().with_scan_estimate(50_000_000, 64); // 3.2 GB
    let agg_join = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Aggregate {
            group_by: Vec::new(),
            aggr_exprs: vec![Expr::AggCall {
                func: "sum".into(),
                arg: Box::new(Expr::Column("v".into())),
            }],
            input: Box::new(scan.clone()),
        }),
        right: Box::new(scan),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let dag = huge_planner
        .build_stage_dag(&agg_join, &rdma_cluster)
        .unwrap();
    assert_eq!(
        dag.root_stage().unwrap().exchange,
        ExchangeKind::BroadcastExchange {
            build: JoinSide::Left
        }
    );
}

#[test]
fn planner_propagates_filter_selectivity_grouped_agg_ndv_and_join_cardinality() {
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
        .with_table_stats(
            "fact",
            TableStats::new(stats(50_000_000, 10_000_000, 0.0), 64),
        )
        .with_table_stats("dim", TableStats::new(stats(100_000, 100_000, 0.0), 64))
        .with_table_stats("events", TableStats::new(stats(50_000_000, 1_000, 0.0), 64));

    let big_scan = LogicalPlan::TableScan {
        table: TableIdent::new("big"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let fact_scan = LogicalPlan::TableScan {
        table: TableIdent::new("fact"),
        projection: None,
        snapshot: None,
        branch: None,
    };

    // Unfiltered 640 MB table joined with 3.2 GB fact -> HashPartitionExchange.
    let raw_join = LogicalPlan::Join {
        left: Box::new(big_scan.clone()),
        right: Box::new(fact_scan.clone()),
        on_left: "id".into(),
        on_right: "big_id".into(),
    };
    let raw_dag = planner.build_stage_dag(&raw_join, &rdma_cluster).unwrap();
    assert_eq!(
        raw_dag.root_stage().unwrap().exchange,
        ExchangeKind::HashPartitionExchange
    );

    // Equality filter (sel = 0.01) reduces `big` from 640 MB to 6.4 MB -> BroadcastExchange.
    let eq_filtered_join = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Filter {
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("k".into())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(42))),
            },
            input: Box::new(big_scan.clone()),
        }),
        right: Box::new(fact_scan.clone()),
        on_left: "id".into(),
        on_right: "big_id".into(),
    };
    let eq_dag = planner
        .build_stage_dag(&eq_filtered_join, &rdma_cluster)
        .unwrap();
    assert_eq!(
        eq_dag.root_stage().unwrap().exchange,
        ExchangeKind::BroadcastExchange {
            build: JoinSide::Left
        }
    );

    // AND selectivity (0.33 * 0.33) < OR selectivity (0.33 + 0.33 - 0.1089) < unfiltered.
    let gt_pred = Expr::Binary {
        left: Box::new(Expr::Column("a".into())),
        op: BinaryOp::Gt,
        right: Box::new(Expr::Literal(LiteralValue::Int64(10))),
    };
    let lt_pred = Expr::Binary {
        left: Box::new(Expr::Column("b".into())),
        op: BinaryOp::Lt,
        right: Box::new(Expr::Literal(LiteralValue::Int64(20))),
    };
    let sort_cost = |plan: LogicalPlan| {
        planner
            .build_stage_dag(
                &LogicalPlan::Sort {
                    by: vec!["a".into()],
                    input: Box::new(plan),
                },
                &rdma_cluster,
            )
            .unwrap()
            .root_stage()
            .unwrap()
            .estimated_cost
    };
    let cost_and = sort_cost(LogicalPlan::Filter {
        predicate: Expr::Binary {
            left: Box::new(gt_pred.clone()),
            op: BinaryOp::And,
            right: Box::new(lt_pred.clone()),
        },
        input: Box::new(big_scan.clone()),
    });
    let cost_or = sort_cost(LogicalPlan::Filter {
        predicate: Expr::Binary {
            left: Box::new(gt_pred),
            op: BinaryOp::Or,
            right: Box::new(lt_pred),
        },
        input: Box::new(big_scan.clone()),
    });
    let cost_raw = sort_cost(big_scan);
    assert!(cost_and < cost_or && cost_or < cost_raw);

    // Grouped aggregate reduces 50M rows (ndv=1_000) to 1_000 rows so parent Join broadcasts.
    let grouped_agg_join = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("region".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "count".into(),
                arg: Box::new(Expr::Column("id".into())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
        right: Box::new(fact_scan),
        on_left: "region".into(),
        on_right: "region".into(),
    };
    let agg_dag = planner
        .build_stage_dag(&grouped_agg_join, &rdma_cluster)
        .unwrap();
    assert_eq!(
        agg_dag.root_stage().unwrap().exchange,
        ExchangeKind::BroadcastExchange {
            build: JoinSide::Left
        }
    );

    // Join cardinality: dim (100k, ndv 100k) x big (10M, ndv 10M) -> 100k rows (not 10M).
    let join_sort = LogicalPlan::Sort {
        by: vec!["id".into()],
        input: Box::new(LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("dim"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
            right: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("big"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
            on_left: "id".into(),
            on_right: "dim_id".into(),
        }),
    };
    let join_sort_dag = planner.build_stage_dag(&join_sort, &rdma_cluster).unwrap();
    let expected_gather_bytes = 100_000u64 * 128;
    let expected_cost = planner.cbo.total_cost(0, 0, expected_gather_bytes, 0);
    let actual_cost = join_sort_dag.root_stage().unwrap().estimated_cost;
    assert!(
        (actual_cost - expected_cost).abs() < 1e-9,
        "expected join output 100k rows (cost {expected_cost}), got {actual_cost}"
    );
}

#[test]
fn planner_avoids_exchange_scan_stage_id_collision_and_self_cycle() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default();

    // Filter over external ExchangeScan(0) must allocate stage_id > 0 (no self-cycle)
    // and still fuse the Filter predicate into that allocated stage.
    let filtered_exchange = LogicalPlan::Filter {
        predicate: Expr::Literal(LiteralValue::Bool(true)),
        input: Box::new(LogicalPlan::ExchangeScan {
            stage_id: StageId(0),
        }),
    };
    let dag = planner
        .build_stage_dag(&filtered_exchange, &cluster)
        .expect("filtered ExchangeScan lowers cleanly");
    assert_eq!(dag.stages.len(), 1);
    assert!(
        dag.stages[0].stage_id.0 > 0,
        "allocated stage_id {:?} must not collide with external ExchangeScan(0)",
        dag.stages[0].stage_id
    );
    assert!(
        matches!(
            &dag.stages[0].plan,
            LogicalPlan::Filter { input, .. }
                if matches!(input.as_ref(), LogicalPlan::ExchangeScan { stage_id: StageId(0) })
        ),
        "expected Filter wrapping original ExchangeScan(0), got {:?}",
        dag.stages[0].plan
    );

    // Join with external ExchangeScan(5) starts new stage IDs above 5.
    let join_exchange = LogicalPlan::Join {
        left: Box::new(LogicalPlan::ExchangeScan {
            stage_id: StageId(5),
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("dim"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "id".into(),
        on_right: "id".into(),
    };
    let join_dag = planner
        .build_stage_dag(&join_exchange, &cluster)
        .expect("join with ExchangeScan lowers cleanly");
    for stage in &join_dag.stages {
        assert!(
            stage.stage_id.0 > 5,
            "stage {:?} must exceed external ExchangeScan(5)",
            stage.stage_id
        );
    }

    // External ExchangeScan(u64::MAX) fails cleanly instead of overflowing.
    let max_exchange = LogicalPlan::ExchangeScan {
        stage_id: StageId(u64::MAX),
    };
    assert!(matches!(
        planner.build_stage_dag(&max_exchange, &cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // External ExchangeScan(u64::MAX - 1) needing 2 stages fails cleanly instead of wrapping.
    let near_max = LogicalPlan::Limit {
        count: 1,
        input: Box::new(LogicalPlan::ExchangeScan {
            stage_id: StageId(u64::MAX - 1),
        }),
    };
    assert!(matches!(
        planner.build_stage_dag(&near_max, &cluster),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
}

#[test]
fn planner_stage_json_round_trip_depth_ceiling() {
    let cluster = ClusterTopology {
        nodes: vec![node("w1", 1, 80, true, 450.0)],
    };
    let planner = DistributedPhysicalPlanner::default().with_max_stage_payload_bytes(1024 * 1024);

    // Moderate nesting depth round-trips cleanly through QueryStage JSON helpers.
    let make_nested = |depth: usize| {
        let mut plan = LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        for _ in 0..depth {
            plan = LogicalPlan::Filter {
                predicate: Expr::Literal(LiteralValue::Bool(true)),
                input: Box::new(plan),
            };
        }
        plan
    };

    // Each LogicalPlan::Filter adds 2 JSON object levels in serde_json's externally-tagged
    // representation, so depth 40 (~80+ JSON levels) stays under serde_json's 128 default limit.
    let ok_dag = planner
        .build_stage_dag(&make_nested(40), &cluster)
        .expect("depth 40 plan lowers cleanly");
    let ok_bytes = ok_dag.stages[0].to_json_bytes().expect("serializes");
    let decoded = bolt_distributed::QueryStage::from_json_bytes(&ok_bytes)
        .expect("depth 40 round-trips within serde_json default recursion limit");
    assert_eq!(decoded, ok_dag.stages[0]);

    // Depth 100 and MAX_LOGICAL_PLAN_DEPTH - 1 round-trip cleanly via disable_recursion_limit()
    // followed by validate_combined_depth().
    let depth_100 = planner
        .build_stage_dag(&make_nested(100), &cluster)
        .expect("depth 100 plan lowers cleanly");
    let d100_stage_bytes = depth_100.stages[0].to_json_bytes().expect("serializes");
    assert_eq!(
        bolt_distributed::QueryStage::from_json_bytes(&d100_stage_bytes)
            .expect("depth 100 QueryStage round-trips"),
        depth_100.stages[0]
    );
    let d100_dag_bytes = depth_100.to_json_bytes().expect("serializes");
    assert_eq!(
        StageDag::from_json_bytes(&d100_dag_bytes).expect("depth 100 StageDag round-trips"),
        depth_100
    );

    let max_valid_plan = make_nested(bolt_core_spi::plan::MAX_LOGICAL_PLAN_DEPTH - 1);
    let deep_dag = planner
        .build_stage_dag(&max_valid_plan, &cluster)
        .expect("MAX_LOGICAL_PLAN_DEPTH plan passes validate_depth");
    let deep_bytes = deep_dag.stages[0].to_json_bytes().expect("serializes");
    let decoded_deep = bolt_distributed::QueryStage::from_json_bytes(&deep_bytes)
        .expect("MAX_LOGICAL_PLAN_DEPTH round-trips cleanly");
    assert_eq!(decoded_deep, deep_dag.stages[0]);

    // Depth exceeding MAX_LOGICAL_PLAN_DEPTH is rejected by validate_combined_depth().
    let too_deep = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: make_nested(bolt_core_spi::plan::MAX_LOGICAL_PLAN_DEPTH + 2),
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 0.0,
    };
    let too_deep_bytes = too_deep.to_json_bytes().expect("serializes");
    assert!(bolt_distributed::QueryStage::from_json_bytes(&too_deep_bytes).is_err());

    // Hostile deeply-nested raw JSON (> MAX_JSON_NESTING) is rejected before serde parses.
    let hostile = format!("{}{}", "[".repeat(600), "]".repeat(600));
    assert!(matches!(
        bolt_distributed::QueryStage::from_json_bytes(hostile.as_bytes()),
        Err(bolt_core_spi::BoltError::Serialization(_))
    ));
}

#[test]
fn planner_post_filter_join_credits_pre_filter_child_spill() {
    // Cluster has 10 GiB VRAM.
    let vram_gb = 10u64;
    let total_vram = vram_gb * 1024 * 1024 * 1024;
    let cluster = ClusterTopology {
        nodes: vec![node("gpu0", 1, vram_gb, false, 0.0)],
    };
    // Left table = 16 GiB (pre-filter spill = 6 GiB).
    // Range filter (0.33 selectivity) drops post-filter left_bytes to ~5.28 GiB (< 10 GiB VRAM).
    // Right table = 6 GiB (no spill).
    // Join sees 5.28 + 6 = 11.28 GiB -> 1.28 GiB spill, which is ALREADY covered by left's 6 GiB
    // pre-filter scan spill! Join stage must credit pre-filter spill (so pcie_sec == 0).
    let left_rows = (16u64 * 1024 * 1024 * 1024) / 64;
    let right_rows = (6u64 * 1024 * 1024 * 1024) / 64;
    assert!(left_rows * 64 > total_vram);
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats(
            "left_t",
            TableStats::new(stats(left_rows, left_rows, 0.0), 64),
        )
        .with_table_stats(
            "right_t",
            TableStats::new(stats(right_rows, right_rows, 0.0), 64),
        );
    let plan = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Filter {
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("k".into())),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(LiteralValue::Int64(0))),
            },
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("left_t"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("right_t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    assert_eq!(dag.stages.len(), 3);
    // Single-GPU join has hbm_sec excluded, 0 NVLink, 0 RDMA, and pcie_sec fully credited
    // by the left child's pre-filter 6 GiB scan spill.
    assert_eq!(
        dag.stages[2].estimated_cost, 0.0,
        "join stage must credit pre-filter scan spill instead of post-filter left_bytes"
    );
}

#[test]
fn planner_build_stage_dag_with_workers_steers_away_from_unhealthy_hot_low_vram_nodes() {
    use bolt_distributed::WorkerState;

    let w_dead = node("dead", 2, 80, true, 450.0);
    let w_hot = node("hot", 2, 80, true, 450.0);
    let w_low = node("low_vram", 2, 80, true, 450.0);
    let w_best = node("best", 2, 80, true, 450.0);
    let cluster = ClusterTopology {
        nodes: vec![w_dead.clone(), w_hot.clone(), w_low.clone(), w_best.clone()],
    };
    let workers = vec![
        WorkerState {
            node: w_dead,
            free_vram_bytes: 160 * 1024 * 1024 * 1024,
            sm_utilization_pct: 0.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: false,
            worker_epoch: 1,
        },
        WorkerState {
            node: w_hot,
            free_vram_bytes: 150 * 1024 * 1024 * 1024,
            sm_utilization_pct: 95.0,
            active_stages: 4,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
        WorkerState {
            node: w_low,
            free_vram_bytes: 10 * 1024 * 1024 * 1024, // < 25% of 160 GiB
            sm_utilization_pct: 5.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
        WorkerState {
            node: w_best,
            free_vram_bytes: 140 * 1024 * 1024 * 1024,
            sm_utilization_pct: 15.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
    ];

    let plan = LogicalPlan::Limit {
        count: 10,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let planner = DistributedPhysicalPlanner::default();
    let dag = planner
        .build_stage_dag_with_workers(&plan, &cluster, &workers)
        .expect("telemetry-aware DAG builds");

    // Unhealthy node excluded completely.
    assert!(!dag.stages[0].target_nodes.contains(&"dead".to_string()));
    assert_eq!(dag.stages[0].target_nodes.len(), 3);
    // Gather root chooses healthiest/coolest/high-VRAM node ("best"), NOT dead/hot/low_vram.
    assert_eq!(
        dag.root_stage().unwrap().target_nodes,
        vec!["best".to_string()]
    );
    assert_eq!(dag.stages[0].target_nodes[0], "best");

    // All unhealthy workers returns Conflict.
    let all_dead: Vec<WorkerState> = workers
        .into_iter()
        .map(|mut w| {
            w.healthy = false;
            w
        })
        .collect();
    assert!(matches!(
        planner.build_stage_dag_with_workers(&plan, &cluster, &all_dead),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
}

#[test]
fn stage_and_dag_from_json_bytes_validate_costs_duplicates_and_cycles() {
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let bad_stage = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: scan.clone(),
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: -1.0,
    };
    let bad_stage_bytes = bad_stage.to_json_bytes().unwrap();
    assert!(bolt_distributed::QueryStage::from_json_bytes(&bad_stage_bytes).is_err());

    let s0 = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: scan.clone(),
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    };
    let s1 = bolt_distributed::QueryStage {
        stage_id: StageId(1),
        plan: scan,
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    };

    // Duplicate stage_id rejected.
    let dup_dag = StageDag {
        stages: vec![s0.clone(), s0.clone()],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(StageDag::from_json_bytes(&dup_dag.to_json_bytes().unwrap()).is_err());

    // Negative total_cost rejected.
    let neg_dag = StageDag {
        stages: vec![s0.clone()],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: -0.5,
    };
    assert!(StageDag::from_json_bytes(&neg_dag.to_json_bytes().unwrap()).is_err());

    // Dangling edge rejected.
    let dangling_dag = StageDag {
        stages: vec![s0.clone()],
        edges: vec![(StageId(0), StageId(99))],
        tier: ExecutionTier::Gpu,
        total_cost: 1.0,
    };
    assert!(StageDag::from_json_bytes(&dangling_dag.to_json_bytes().unwrap()).is_err());

    // Cyclic edges rejected.
    let cyclic_dag = StageDag {
        stages: vec![s0.clone(), s1],
        edges: vec![(StageId(0), StageId(1)), (StageId(1), StageId(0))],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(StageDag::from_json_bytes(&cyclic_dag.to_json_bytes().unwrap()).is_err());

    // Empty or invalid target_nodes rejected in both QueryStage and StageDag.
    for bad_targets in [vec![], vec!["".to_string()], vec![" w1 ".to_string()]] {
        let mut bad_stage = s0.clone();
        bad_stage.target_nodes = bad_targets;
        assert!(
            bolt_distributed::QueryStage::from_json_bytes(&bad_stage.to_json_bytes().unwrap())
                .is_err(),
            "QueryStage::from_json_bytes must reject {:?}",
            bad_stage.target_nodes
        );
        let bad_dag = StageDag {
            stages: vec![bad_stage],
            edges: vec![],
            tier: ExecutionTier::Gpu,
            total_cost: 1.0,
        };
        assert!(
            StageDag::from_json_bytes(&bad_dag.to_json_bytes().unwrap()).is_err(),
            "StageDag::from_json_bytes must reject invalid target_nodes"
        );
    }
}

#[test]
fn planner_lookup_prefers_quoted_name_and_skips_cross_schema_unqualified_fallback() {
    let cluster = ClusterTopology {
        nodes: vec![node("w1", 1, 80, false, 0.0)],
    };
    let cbo = DistributedCbo::default();
    let default_rows = 10u64;
    let small_rows = 100u64;
    let large_rows = 100_000u64;
    let row_bytes = 64u64;
    let cost_for_rows = |rows: u64| cbo.total_cost(rows * row_bytes, 0, 0, 0);

    let t_left_dot = TableIdent::qualified("a.b", "c", "t");
    let t_right_dot = TableIdent::qualified("a", "b.c", "t");
    assert_eq!(t_left_dot.full_name(), t_right_dot.full_name());

    let planner = DistributedPhysicalPlanner::new(cbo.clone())
        .with_scan_estimate(default_rows, row_bytes)
        .with_table_stats(
            t_left_dot.quoted_name(),
            TableStats::new(stats(small_rows, small_rows, 0.0), row_bytes),
        )
        .with_table_stats(
            t_right_dot.quoted_name(),
            TableStats::new(stats(large_rows, large_rows, 0.0), row_bytes),
        )
        // Also register the colliding full_name(); quoted_name() must win.
        .with_table_stats(
            t_left_dot.full_name(),
            TableStats::new(stats(999_999, 999_999, 0.0), row_bytes),
        );

    let scan_cost = |p: &DistributedPhysicalPlanner, table: TableIdent| {
        let dag = p
            .build_stage_dag(
                &LogicalPlan::TableScan {
                    table,
                    projection: None,
                    snapshot: None,
                    branch: None,
                },
                &cluster,
            )
            .unwrap();
        dag.stages[0].estimated_cost
    };

    assert!((scan_cost(&planner, t_left_dot) - cost_for_rows(small_rows)).abs() < 1e-12);
    assert!((scan_cost(&planner, t_right_dot) - cost_for_rows(large_rows)).abs() < 1e-12);

    // Cross-schema unqualified fallback must be skipped when a qualified key is registered
    // (either for the same table in another schema or for a different qualified table).
    let mixed_same_table = DistributedPhysicalPlanner::new(cbo.clone())
        .with_scan_estimate(default_rows, row_bytes)
        .with_table_stats(
            "orders",
            TableStats::new(stats(small_rows, small_rows, 0.0), row_bytes),
        )
        .with_table_stats(
            "other.sales.orders",
            TableStats::new(stats(large_rows, large_rows, 0.0), row_bytes),
        );
    assert!(
        (scan_cost(
            &mixed_same_table,
            TableIdent::qualified("iceberg", "sales", "orders")
        ) - cost_for_rows(default_rows))
        .abs()
            < 1e-12
    );
    // Unqualified lookup still resolves to the unqualified key.
    assert!(
        (scan_cost(&mixed_same_table, TableIdent::new("orders")) - cost_for_rows(small_rows)).abs()
            < 1e-12
    );

    let mixed_other_table = DistributedPhysicalPlanner::new(cbo.clone())
        .with_scan_estimate(default_rows, row_bytes)
        .with_table_stats(
            "orders",
            TableStats::new(stats(small_rows, small_rows, 0.0), row_bytes),
        )
        .with_table_stats(
            "other.sales.customers",
            TableStats::new(stats(large_rows, large_rows, 0.0), row_bytes),
        );
    assert!(
        (scan_cost(
            &mixed_other_table,
            TableIdent::qualified("iceberg", "sales", "orders")
        ) - cost_for_rows(default_rows))
        .abs()
            < 1e-12
    );
}

#[test]
fn duplicate_target_nodes_are_valid_in_a_redispatched_stage_but_not_in_a_plan() {
    let dup_stage = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w1".into(), "w1".into()],
        estimated_cost: 1.0,
    };
    let decoded =
        bolt_distributed::QueryStage::from_json_bytes(&dup_stage.to_json_bytes().unwrap()).unwrap();
    assert_eq!(decoded, dup_stage);
    let dup_dag = StageDag {
        stages: vec![dup_stage],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: 1.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&dup_dag.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn planner_post_filter_join_does_not_credit_scan_spill_against_pcie_shuffle() {
    // Single-node, 4 GPUs x 10 GiB = 40 GiB total VRAM, NO NVLink.
    let cluster = ClusterTopology {
        nodes: vec![node("gpu-box", 4, 10, false, 0.0)],
    };
    let gib = 1024u64 * 1024 * 1024;
    let left_rows = (60 * gib) / 64; // 60 GiB -> 20 GiB pre-filter scan spill
    let right_rows = (20 * gib) / 64; // 20 GiB -> 0 scan spill
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats(
            "left_t",
            TableStats::new(stats(left_rows, left_rows, 0.0), 64),
        )
        .with_table_stats(
            "right_t",
            TableStats::new(stats(right_rows, right_rows, 0.0), 64),
        );
    let plan = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Filter {
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("k".into())),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(LiteralValue::Int64(0))),
            },
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("left_t"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("right_t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    let join_stage = dag.root_stage().unwrap();
    assert_eq!(join_stage.exchange, ExchangeKind::HashPartitionExchange);

    // Post-filter left (~19.8 GiB) + right (20 GiB) = ~39.8 GiB <= 40 GiB VRAM (0 join spill).
    // Inter-GPU PCIe shuffle is 3/4 * post_filter_scan_bytes; pre-filter scan spill must NOT reduce it.
    let post_left_rows = ((left_rows as f64) * 0.33).round() as u64;
    let post_scan_bytes = (post_left_rows + right_rows) * 64;
    assert!(post_scan_bytes <= 40 * gib);
    let expected_pcie_shuffle = ((post_scan_bytes as u128 * 3) / 4) as u64;
    let expected_cost = planner.cbo.total_cost(0, 0, 0, expected_pcie_shuffle);
    assert!(
        (join_stage.estimated_cost - expected_cost).abs() < 1e-9,
        "expected full PCIe shuffle cost {expected_cost}, got {}",
        join_stage.estimated_cost
    );
}

#[test]
fn planner_aggregate_clears_input_null_fraction_for_downstream_stages() {
    let rdma_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats(
            "sparse_events",
            TableStats::new(stats(10_000_000, 10_000_000, 0.99), 64),
        )
        .with_table_stats("all_null", TableStats::new(stats(1_000, 0, 1.0), 64))
        .with_table_stats(
            "fact",
            TableStats::new(stats(50_000_000, 10_000_000, 0.0), 64),
        );

    // Grouped aggregate on 10M distinct keys produces 10M rows (~640 MB > 512 MiB broadcast cap).
    // Inheriting input null_fraction=0.99 would falsely shrink it to 6.4 MB and pick BroadcastExchange.
    let grouped_join = LogicalPlan::Join {
        left: Box::new(LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("k".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "count".into(),
                arg: Box::new(Expr::Column("k".into())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("sparse_events"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("fact"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let dag = planner
        .build_stage_dag(&grouped_join, &rdma_cluster)
        .unwrap();
    assert_eq!(
        dag.root_stage().unwrap().exchange,
        ExchangeKind::HashPartitionExchange
    );

    // Global COUNT(*) over an all-null table still produces 1 row (nonzero gather cost on 2 nodes).
    let count_sort = LogicalPlan::Sort {
        by: vec!["c".into()],
        input: Box::new(LogicalPlan::Aggregate {
            group_by: Vec::new(),
            aggr_exprs: vec![Expr::AggCall {
                func: "count".into(),
                arg: Box::new(Expr::Column("k".into())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("all_null"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
    };
    let count_dag = planner.build_stage_dag(&count_sort, &rdma_cluster).unwrap();
    let expected_cost = planner.cbo.total_cost(0, 0, 64, 0);
    assert!(
        (count_dag.root_stage().unwrap().estimated_cost - expected_cost).abs() < 1e-12,
        "expected 1-row global aggregate gather cost {expected_cost}, got {}",
        count_dag.root_stage().unwrap().estimated_cost
    );
}

#[test]
fn limit_multi_node_gather_cost_scales_by_node_count_capped_by_input() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 1, 80, true, 450.0),
            node("w2", 1, 80, true, 450.0),
            node("w3", 1, 80, true, 450.0),
        ],
    };
    let row_bytes = 64u64;
    let planner = DistributedPhysicalPlanner::default().with_table_stats(
        "events",
        TableStats::new(stats(1_000, 1_000, 0.0), row_bytes),
    );
    let make_limit = |count: usize| LogicalPlan::Limit {
        count,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };

    // 3 nodes * 100 rows * 64B = 19,200B (< 64,000B input).
    let dag_small = planner.build_stage_dag(&make_limit(100), &cluster).unwrap();
    let expected_small = planner.cbo.total_cost(0, 0, 100 * row_bytes * 3, 0);
    assert!(
        (dag_small.root_stage().unwrap().estimated_cost - expected_small).abs() < 1e-12,
        "expected multi-node Limit cost for 3*100 rows ({expected_small}), got {}",
        dag_small.root_stage().unwrap().estimated_cost
    );

    // 3 nodes * 500 rows * 64B = 96,000B (> 64,000B input) -> capped at input_bytes.
    let dag_capped = planner.build_stage_dag(&make_limit(500), &cluster).unwrap();
    let expected_capped = planner.cbo.total_cost(0, 0, 1_000 * row_bytes, 0);
    assert!(
        (dag_capped.root_stage().unwrap().estimated_cost - expected_capped).abs() < 1e-12,
        "expected multi-node Limit cost capped at input_bytes ({expected_capped}), got {}",
        dag_capped.root_stage().unwrap().estimated_cost
    );
}

#[test]
fn planner_non_rdma_multi_node_agg_sort_limit_merge_hybrid_tier() {
    let non_rdma = ClusterTopology {
        nodes: vec![node("w1", 2, 80, false, 0.0), node("w2", 2, 80, false, 0.0)],
    };
    let rdma = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let single = ClusterTopology {
        nodes: vec![node("solo", 1, 80, false, 0.0)],
    };
    let planner = DistributedPhysicalPlanner::default().with_scan_estimate(1_000, 64);
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let plans = [
        LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("k".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "count".into(),
                arg: Box::new(Expr::Column("v".into())),
            }],
            input: Box::new(scan.clone()),
        },
        LogicalPlan::Sort {
            by: vec!["ts".into()],
            input: Box::new(scan.clone()),
        },
        LogicalPlan::Limit {
            count: 100,
            input: Box::new(scan),
        },
    ];
    for plan in &plans {
        assert_eq!(
            planner.build_stage_dag(plan, &non_rdma).unwrap().tier,
            ExecutionTier::Hybrid
        );
        assert_eq!(
            planner.build_stage_dag(plan, &rdma).unwrap().tier,
            ExecutionTier::GpuDistributed
        );
        assert_eq!(
            planner.build_stage_dag(plan, &single).unwrap().tier,
            ExecutionTier::Gpu
        );
    }
}

#[test]
fn planner_quoted_unqualified_table_with_dot_does_not_disable_fallback() {
    let cluster = ClusterTopology {
        nodes: vec![node("w1", 1, 80, false, 0.0)],
    };
    let cbo = DistributedCbo::default();
    let default_rows = 10u64;
    let fallback_rows = 200u64;
    let row_bytes = 64u64;
    let expected_fallback = cbo.total_cost(fallback_rows * row_bytes, 0, 0, 0);

    let planner = DistributedPhysicalPlanner::new(cbo)
        .with_scan_estimate(default_rows, row_bytes)
        .with_table_stats(
            "orders",
            TableStats::new(stats(fallback_rows, fallback_rows, 0.0), row_bytes),
        )
        // Quoted unqualified table containing a literal dot is NOT a qualified schema.table entry.
        .with_table_stats(
            TableIdent::new("raw.events").quoted_name(),
            TableStats::new(stats(50, 50, 0.0), row_bytes),
        );

    let dag = planner
        .build_stage_dag(
            &LogicalPlan::TableScan {
                table: TableIdent::qualified("iceberg", "sales", "orders"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            &cluster,
        )
        .unwrap();
    assert!(
        (dag.stages[0].estimated_cost - expected_fallback).abs() < 1e-12,
        "literal dot in quoted unqualified name must not disable fallback: expected {expected_fallback}, got {}",
        dag.stages[0].estimated_cost
    );
}

#[test]
fn dag_from_json_bytes_validates_total_cost_sum_duplicate_edges_and_negative_zero() {
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let s0 = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: scan.clone(),
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.5,
    };
    let s1 = bolt_distributed::QueryStage {
        stage_id: StageId(1),
        plan: LogicalPlan::ExchangeScan {
            stage_id: StageId(0),
        },
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 2.5,
    };

    // Mismatched total_cost rejected.
    let bad_sum = StageDag {
        stages: vec![s0.clone(), s1.clone()],
        edges: vec![(StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 9.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&bad_sum.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Duplicate (src, dst) edge rejected.
    let dup_edge = StageDag {
        stages: vec![s0, s1],
        edges: vec![(StageId(0), StageId(1)), (StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 4.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&dup_edge.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Negative zero (-0.0) rejected in both QueryStage and StageDag.
    let neg_zero_stage = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: scan,
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: -0.0,
    };
    assert!(matches!(
        bolt_distributed::QueryStage::from_json_bytes(&neg_zero_stage.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    let neg_zero_dag = StageDag {
        stages: vec![bolt_distributed::QueryStage {
            estimated_cost: 0.0,
            ..neg_zero_stage
        }],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: -0.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&neg_zero_dag.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn planner_host_tier_scan_omits_hbm_cost() {
    let cluster = ClusterTopology {
        nodes: vec![node("cpu-gpu0", 1, 0, false, 0.0)],
    };
    let rows = 1_000u64;
    let row_bytes = 64u64;
    let scan_bytes = rows * row_bytes;
    let planner = DistributedPhysicalPlanner::default().with_scan_estimate(rows, row_bytes);
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    assert_eq!(dag.tier, ExecutionTier::Host);
    let expected = planner.cbo.total_cost(0, 0, 0, scan_bytes);
    assert!(
        (dag.stages[0].estimated_cost - expected).abs() < 1e-12,
        "Host-tier scan must charge PCIe only ({expected}), got {}",
        dag.stages[0].estimated_cost
    );
}

#[test]
fn planner_zero_byte_non_rdma_exchange_keeps_gpu_distributed_tier() {
    let cluster = ClusterTopology {
        nodes: vec![node("w1", 2, 80, false, 0.0), node("w2", 2, 80, false, 0.0)],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("empty_t", TableStats::new(stats(0, 0, 0.0), 64));
    let plan = LogicalPlan::Limit {
        count: 0,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("empty_t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    assert_eq!(dag.stages[1].estimated_cost, 0.0);
    assert_eq!(dag.tier, ExecutionTier::GpuDistributed);
}

#[test]
fn build_stage_dag_with_workers_deduplicates_by_highest_epoch_then_heartbeat() {
    use bolt_distributed::WorkerState;

    let w1 = node("w1", 2, 80, true, 450.0);
    let w2 = node("w2", 2, 80, true, 450.0);
    let cluster = ClusterTopology {
        nodes: vec![w1.clone(), w2.clone()],
    };
    // Stale entry (epoch 1, unhealthy) appears AFTER fresher entry (epoch 2, healthy) for w1.
    // For w2, older heartbeat (epoch 2, ts 50, unhealthy) appears AFTER newer (epoch 2, ts 200, healthy).
    let workers = vec![
        WorkerState {
            node: w1.clone(),
            free_vram_bytes: 160 * 1024 * 1024 * 1024,
            sm_utilization_pct: 5.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 2,
        },
        WorkerState {
            node: w1,
            free_vram_bytes: 0,
            sm_utilization_pct: 100.0,
            active_stages: 10,
            last_heartbeat_ms: 999,
            healthy: false,
            worker_epoch: 1,
        },
        WorkerState {
            node: w2.clone(),
            free_vram_bytes: 160 * 1024 * 1024 * 1024,
            sm_utilization_pct: 5.0,
            active_stages: 0,
            last_heartbeat_ms: 200,
            healthy: true,
            worker_epoch: 2,
        },
        WorkerState {
            node: w2,
            free_vram_bytes: 0,
            sm_utilization_pct: 100.0,
            active_stages: 10,
            last_heartbeat_ms: 50,
            healthy: false,
            worker_epoch: 2,
        },
    ];
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let dag = DistributedPhysicalPlanner::default()
        .build_stage_dag_with_workers(&plan, &cluster, &workers)
        .expect("fresher healthy duplicate entries must win");
    assert_eq!(dag.stages[0].target_nodes.len(), 2);
}

#[test]
fn build_stage_dag_with_workers_clamps_inflated_free_vram_sort_key() {
    use bolt_distributed::WorkerState;

    let w1 = node("w1", 1, 80, true, 450.0);
    let w2 = node("w2", 1, 160, true, 450.0);
    let cluster = ClusterTopology {
        nodes: vec![w1.clone(), w2.clone()],
    };
    let workers = vec![
        WorkerState {
            node: w1,
            free_vram_bytes: 500 * 1024 * 1024 * 1024, // inflated above 80 GiB capacity
            sm_utilization_pct: 0.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
        WorkerState {
            node: w2,
            free_vram_bytes: 160 * 1024 * 1024 * 1024,
            sm_utilization_pct: 0.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
    ];
    let plan = LogicalPlan::Limit {
        count: 10,
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
    };
    let dag = DistributedPhysicalPlanner::default()
        .build_stage_dag_with_workers(&plan, &cluster, &workers)
        .unwrap();
    assert_eq!(
        dag.root_stage().unwrap().target_nodes,
        vec!["w2".to_string()],
        "inflated free_vram_bytes must be clamped to total_node_vram when sorting"
    );
}

#[test]
fn limit_gather_exceeding_total_vram_merges_gpu_out_of_core() {
    let make_small_node = |id: &str| bolt_core_spi::NodeInfo {
        node_id: id.into(),
        endpoint: format!("grpc://{id}:50051"),
        gpus: vec![bolt_core_spi::DeviceId(0)],
        vram_bytes_per_gpu: 5_000, // 2 nodes -> total_vram = 10_000 bytes
        rdma_capable: true,
        nvlink_bandwidth_gbps: 450.0,
    };
    let cluster = ClusterTopology {
        nodes: vec![make_small_node("w1"), make_small_node("w2")],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("left_t", TableStats::new(stats(100, 50, 0.0), 40)) // 4_000 B
        .with_table_stats("right_t", TableStats::new(stats(100, 50, 0.0), 40)); // 4_000 B
    let join_plan = LogicalPlan::Join {
        left: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("left_t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        right: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("right_t"),
            projection: None,
            snapshot: None,
            branch: None,
        }),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let join_dag = planner.build_stage_dag(&join_plan, &cluster).unwrap();
    assert_ne!(
        join_dag.tier,
        ExecutionTier::GpuOutOfCore,
        "precondition: join itself (8_000 B <= 10_000 B) must not already be GpuOutOfCore"
    );

    // Join output stats: 200 rows * 80 B = 16_000 B > 10_000 B total_vram.
    let limit_plan = LogicalPlan::Limit {
        count: 200,
        input: Box::new(join_plan),
    };
    let limit_dag = planner.build_stage_dag(&limit_plan, &cluster).unwrap();
    assert_eq!(limit_dag.tier, ExecutionTier::GpuOutOfCore);
}

#[test]
fn build_stage_dag_with_workers_prefers_unhealthy_on_exact_epoch_and_heartbeat_tie() {
    use bolt_distributed::WorkerState;

    let w1 = node("w1", 1, 80, true, 450.0);
    let cluster = ClusterTopology {
        nodes: vec![w1.clone()],
    };
    let healthy = WorkerState {
        node: w1.clone(),
        free_vram_bytes: 80 * 1024 * 1024 * 1024,
        sm_utilization_pct: 0.0,
        active_stages: 0,
        last_heartbeat_ms: 100,
        healthy: true,
        worker_epoch: 2,
    };
    let unhealthy = WorkerState {
        node: w1,
        free_vram_bytes: 0,
        sm_utilization_pct: 100.0,
        active_stages: 1,
        last_heartbeat_ms: 100,
        healthy: false,
        worker_epoch: 2,
    };
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let planner = DistributedPhysicalPlanner::default();

    for workers in [
        vec![healthy.clone(), unhealthy.clone()],
        vec![unhealthy, healthy],
    ] {
        let res = planner.build_stage_dag_with_workers(&plan, &cluster, &workers);
        assert!(
            matches!(res, Err(bolt_core_spi::BoltError::Conflict(_))),
            "exact (epoch, heartbeat) tie must fail closed by preferring unhealthy, got {res:?}"
        );
    }
}

#[test]
fn ungrouped_aggregate_estimates_one_row_on_empty_input() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("empty_tbl", TableStats::new(stats(0, 0, 0.0), 64));
    let plan = LogicalPlan::Sort {
        by: vec!["c".into()],
        input: Box::new(LogicalPlan::Aggregate {
            group_by: Vec::new(),
            aggr_exprs: vec![Expr::AggCall {
                func: "count".into(),
                arg: Box::new(Expr::Column("id".into())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("empty_tbl"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        }),
    };
    let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
    let expected_cost = planner.cbo.total_cost(0, 0, 64, 0);
    let actual_cost = dag.root_stage().unwrap().estimated_cost;
    assert!(
        (actual_cost - expected_cost).abs() < 1e-12,
        "expected 1-row ungrouped aggregate cost {expected_cost} on 0-row input, got {actual_cost}"
    );
}

fn table_scan(name: &str) -> LogicalPlan {
    LogicalPlan::TableScan {
        table: TableIdent::new(name),
        projection: None,
        snapshot: None,
        branch: None,
    }
}

#[test]
fn null_key_rows_are_charged_for_scan_and_gather_but_not_for_joins() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("sparse", TableStats::new(stats(1_000_000, 1_000, 0.9), 64))
        .with_table_stats("dense", TableStats::new(stats(200_000, 1_000, 0.0), 64));
    let sort = LogicalPlan::Sort {
        by: vec!["ts".into()],
        input: Box::new(table_scan("sparse")),
    };
    let dag = planner.build_stage_dag(&sort, &cluster).unwrap();
    let full = 1_000_000 * 64;
    let scan_cost = planner.cbo.total_cost(full, 0, 0, 0);
    let sort_cost = planner.cbo.total_cost(0, 0, full, 0);
    assert!((dag.stages[0].estimated_cost - scan_cost).abs() < 1e-12);
    assert!((dag.stages[1].estimated_cost - sort_cost).abs() < 1e-12);

    // Only 100k `sparse` rows can match, so it still ships less than the 200k-row `dense` side.
    let join = LogicalPlan::Join {
        left: Box::new(table_scan("dense")),
        right: Box::new(table_scan("sparse")),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let join_dag = planner.build_stage_dag(&join, &cluster).unwrap();
    let decision = planner.cbo.estimate_join(
        &stats(1_000_000, 1_000, 0.9),
        &stats(200_000, 1_000, 0.0),
        64,
        &cluster,
    );
    let mut expected = decision.cost;
    expected.hbm_sec = 0.0;
    assert!(
        (join_dag.stages[2].estimated_cost - expected.total(&planner.cbo.weights)).abs() < 1e-12
    );
}

#[test]
fn limit_is_applied_on_every_producer_node_and_again_after_the_gather() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let plan = LogicalPlan::Limit {
        count: 10,
        input: Box::new(LogicalPlan::Filter {
            predicate: Expr::Literal(LiteralValue::Bool(true)),
            input: Box::new(table_scan("t")),
        }),
    };
    let dag = DistributedPhysicalPlanner::default()
        .build_stage_dag(&plan, &cluster)
        .unwrap();
    assert_eq!(dag.stages.len(), 2);
    // The partial limit sits above the filter, otherwise it would drop matching rows.
    assert_eq!(dag.stages[0].plan, plan);
    assert_eq!(
        dag.stages[1].plan,
        LogicalPlan::Limit {
            count: 10,
            input: Box::new(LogicalPlan::ExchangeScan {
                stage_id: StageId(0)
            }),
        }
    );
}

#[test]
fn payload_cap_bounds_the_plan_fragment_not_the_cluster_size() {
    let cluster = ClusterTopology {
        nodes: (0..1_000)
            .map(|i| node(&format!("bolt-worker-{i:04}"), 1, 80, true, 450.0))
            .collect(),
    };
    let planner = DistributedPhysicalPlanner::default();
    let dag = planner
        .build_stage_dag(&table_scan("events"), &cluster)
        .expect("a small plan must fit the default cap on any cluster size");
    assert_eq!(dag.stages[0].target_nodes.len(), 1_000);

    let wide = LogicalPlan::Projection {
        exprs: (0..1_000)
            .map(|i| Expr::Column(format!("column_{i}")))
            .collect(),
        input: Box::new(table_scan("events")),
    };
    assert!(matches!(
        planner.build_stage_dag(&wide, &cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn broadcast_join_names_its_build_side_and_routes_each_input() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("dim", TableStats::new(stats(1_000, 1_000, 0.0), 64))
        .with_table_stats(
            "fact",
            TableStats::new(stats(50_000_000, 10_000_000, 0.0), 64),
        );
    let join = |left: LogicalPlan, right: LogicalPlan| LogicalPlan::Join {
        left: Box::new(left),
        right: Box::new(right),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let exchanges = |plan: &LogicalPlan| -> Vec<ExchangeKind> {
        let dag = planner.build_stage_dag(plan, &cluster).unwrap();
        // Whatever the planner emits must survive the validated wire format.
        assert_eq!(
            StageDag::from_json_bytes(&dag.to_json_bytes().unwrap()).unwrap(),
            dag
        );
        dag.stages.iter().map(|s| s.exchange).collect()
    };
    use ExchangeKind::*;

    let small_left = join(table_scan("dim"), table_scan("fact"));
    let build_left = BroadcastExchange {
        build: JoinSide::Left,
    };
    assert_eq!(
        exchanges(&small_left),
        [ReplicateExchange, LocalExchange, build_left]
    );
    let small_right = join(table_scan("fact"), table_scan("dim"));
    let build_right = BroadcastExchange {
        build: JoinSide::Right,
    };
    assert_eq!(
        exchanges(&small_right),
        [LocalExchange, ReplicateExchange, build_right]
    );
    // A partitioned join hash-partitions both inputs.
    assert_eq!(
        exchanges(&join(table_scan("fact"), table_scan("fact"))),
        [HashPartitionExchange; 3]
    );
    // An input stage that reads other stages keeps the exchange of its own inputs.
    let agg = LogicalPlan::Aggregate {
        group_by: Vec::new(),
        aggr_exprs: vec![Expr::Column("v".into())],
        input: Box::new(table_scan("dim")),
    };
    assert_eq!(
        exchanges(&join(agg, table_scan("fact"))),
        [
            SingleGatherExchange,
            SingleGatherExchange,
            LocalExchange,
            build_left
        ]
    );
}

#[test]
fn stage_decoding_rejects_exchanges_that_do_not_fit_the_plan() {
    let stage = |plan: LogicalPlan, exchange| bolt_distributed::QueryStage {
        stage_id: StageId(1),
        plan,
        exchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    };
    let join = LogicalPlan::Join {
        left: Box::new(table_scan("a")),
        right: Box::new(table_scan("b")),
        on_left: "k".into(),
        on_right: "k".into(),
    };
    let build = ExchangeKind::BroadcastExchange {
        build: JoinSide::Right,
    };
    let good = stage(join.clone(), build);
    let json = String::from_utf8(good.to_json_bytes().unwrap()).unwrap();
    assert_eq!(
        bolt_distributed::QueryStage::from_json_bytes(json.as_bytes()).unwrap(),
        good
    );

    // The old format does not say which side to broadcast, so it must not be guessed.
    let old = json.replace(
        r#"{"BroadcastExchange":{"build":"Right"}}"#,
        r#""BroadcastExchange""#,
    );
    assert_ne!(old, json);
    assert!(matches!(
        bolt_distributed::QueryStage::from_json_bytes(old.as_bytes()),
        Err(bolt_core_spi::BoltError::Serialization(_))
    ));

    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10)
        .unwrap();
    for bad in [
        stage(table_scan("a"), build),
        stage(join.clone(), ExchangeKind::ReplicateExchange),
        stage(join, ExchangeKind::LocalExchange),
    ] {
        assert!(matches!(
            bolt_distributed::QueryStage::from_json_bytes(&bad.to_json_bytes().unwrap()),
            Err(bolt_core_spi::BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            coord.dispatch_stage(QueryId(1), bad),
            Err(bolt_core_spi::BoltError::InvalidArgument(_))
        ));
    }
}

#[test]
fn heterogeneous_zero_vram_worker_never_gets_zero_spill_gpu_distributed() {
    use bolt_distributed::WorkerState;

    let w_full = node("w1", 2, 80, true, 450.0);
    let w_zero = node("w2", 2, 80, true, 450.0);
    let cbo_cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 0, true, 450.0),
        ],
    };
    let build = stats(1_000_000, 1_000_000, 0.0);
    let probe = stats(10_000_000, 10_000_000, 0.0);
    let decision = DistributedCbo::default().estimate_join(&build, &probe, 64, &cbo_cluster);
    // Must not schedule a 0-spill GPU-only RdmaPartitioned join onto a 0-VRAM node.
    assert!(
        decision.tier != ExecutionTier::GpuDistributed || decision.cost.pcie_sec > 0.0,
        "unexpected 0-spill GpuDistributed decision with 0-VRAM node: {decision:?}"
    );
    if decision.strategy == JoinStrategy::RdmaPartitioned {
        assert_eq!(decision.tier, ExecutionTier::GpuOutOfCore);
        assert!(decision.cost.pcie_sec > 0.0);
    }

    // Broadcast edge case: build_bytes == 0, probe_bytes > 0 with 0-VRAM node.
    let empty_build = stats(0, 0, 0.0);
    let bcast_decision =
        DistributedCbo::default().estimate_join(&empty_build, &probe, 64, &cbo_cluster);
    if bcast_decision.strategy == JoinStrategy::Broadcast {
        assert_eq!(bcast_decision.tier, ExecutionTier::GpuOutOfCore);
        assert!(bcast_decision.cost.pcie_sec > 0.0);
    }

    // build_stage_dag_with_workers excludes 0-free-VRAM healthy worker when another has VRAM.
    let full_cluster = ClusterTopology {
        nodes: vec![w_full.clone(), w_zero.clone()],
    };
    let workers = vec![
        WorkerState {
            node: w_full,
            free_vram_bytes: 160 * 1024 * 1024 * 1024,
            sm_utilization_pct: 5.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
        WorkerState {
            node: w_zero,
            free_vram_bytes: 0,
            sm_utilization_pct: 5.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        },
    ];
    let plan = LogicalPlan::Join {
        left: Box::new(table_scan("dim")),
        right: Box::new(table_scan("fact")),
        on_left: "id".into(),
        on_right: "id".into(),
    };
    let dag = DistributedPhysicalPlanner::default()
        .build_stage_dag_with_workers(&plan, &full_cluster, &workers)
        .unwrap();
    for stage in &dag.stages {
        assert_eq!(
            stage.target_nodes,
            vec!["w1".to_string()],
            "0-free-VRAM worker w2 must be excluded when w1 has VRAM"
        );
    }
}

#[test]
fn dag_from_json_bytes_rejects_invalid_exchange_scan_references() {
    let scan_stage = |id: u64| bolt_distributed::QueryStage {
        stage_id: StageId(id),
        plan: table_scan("events"),
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    };
    let ex_stage = |id: u64, dep: u64| bolt_distributed::QueryStage {
        stage_id: StageId(id),
        plan: LogicalPlan::Limit {
            count: 5,
            input: Box::new(LogicalPlan::ExchangeScan {
                stage_id: StageId(dep),
            }),
        },
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    };

    // Valid upstream reference succeeds.
    let ok = StageDag {
        stages: vec![scan_stage(0), ex_stage(1, 0)],
        edges: vec![(StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(StageDag::from_json_bytes(&ok.to_json_bytes().unwrap()).is_ok());

    // Missing stage_id rejected.
    let missing = StageDag {
        stages: vec![scan_stage(0), ex_stage(1, 99)],
        edges: vec![(StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&missing.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Existing stage but missing edge rejected.
    let no_edge = StageDag {
        stages: vec![scan_stage(0), ex_stage(1, 0)],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&no_edge.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Self-reference rejected.
    let self_ref = StageDag {
        stages: vec![ex_stage(0, 0)],
        edges: vec![],
        tier: ExecutionTier::Gpu,
        total_cost: 1.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&self_ref.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Downstream reference rejected (edge goes 0 -> 1, stage 0 reads ExchangeScan(1)).
    let downstream = StageDag {
        stages: vec![ex_stage(0, 1), scan_stage(1)],
        edges: vec![(StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&downstream.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Spurious unreferenced edge rejected even when all stages and endpoints exist.
    let spurious = StageDag {
        stages: vec![scan_stage(0), scan_stage(1)],
        edges: vec![(StageId(0), StageId(1))],
        tier: ExecutionTier::Gpu,
        total_cost: 2.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&spurious.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Extra spurious edge alongside a valid referenced edge rejected.
    let extra_spurious = StageDag {
        stages: vec![scan_stage(0), ex_stage(1, 0), scan_stage(2)],
        edges: vec![(StageId(0), StageId(1)), (StageId(0), StageId(2))],
        tier: ExecutionTier::Gpu,
        total_cost: 3.0,
    };
    assert!(matches!(
        StageDag::from_json_bytes(&extra_spurious.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn dag_from_json_bytes_rejects_mismatched_broadcast_producer_exchanges() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 2, 80, true, 450.0),
            node("w2", 2, 80, true, 450.0),
        ],
    };
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("dim", TableStats::new(stats(1_000, 1_000, 0.0), 64))
        .with_table_stats(
            "fact",
            TableStats::new(stats(50_000_000, 10_000_000, 0.0), 64),
        );
    let join = |left: LogicalPlan, right: LogicalPlan| LogicalPlan::Join {
        left: Box::new(left),
        right: Box::new(right),
        on_left: "k".into(),
        on_right: "k".into(),
    };

    for (plan, expected_build) in [
        (join(table_scan("dim"), table_scan("fact")), JoinSide::Left),
        (join(table_scan("fact"), table_scan("dim")), JoinSide::Right),
    ] {
        let valid = planner.build_stage_dag(&plan, &cluster).unwrap();
        assert_eq!(
            valid.root_stage().unwrap().exchange,
            ExchangeKind::BroadcastExchange {
                build: expected_build
            }
        );
        assert_eq!(
            StageDag::from_json_bytes(&valid.to_json_bytes().unwrap()).unwrap(),
            valid
        );

        // Swapping producer ExchangeKinds (ReplicateExchange <-> LocalExchange) must fail.
        let mut swapped = valid.clone();
        swapped.stages[0].exchange = valid.stages[1].exchange;
        swapped.stages[1].exchange = valid.stages[0].exchange;
        assert!(
            matches!(
                StageDag::from_json_bytes(&swapped.to_json_bytes().unwrap()),
                Err(bolt_core_spi::BoltError::InvalidArgument(_))
            ),
            "swapped producer exchanges for build={expected_build:?} must be rejected"
        );

        // Replacing a leaf producer with HashPartitionExchange or SingleGatherExchange must fail.
        for bad_ex in [
            ExchangeKind::HashPartitionExchange,
            ExchangeKind::SingleGatherExchange,
        ] {
            let mut tampered = valid.clone();
            tampered.stages[0].exchange = bad_ex;
            assert!(
                matches!(
                    StageDag::from_json_bytes(&tampered.to_json_bytes().unwrap()),
                    Err(bolt_core_spi::BoltError::InvalidArgument(_))
                ),
                "leaf producer using {bad_ex:?} for build={expected_build:?} must be rejected"
            );
        }
    }

    // Non-leaf producer keeps its own exchange, while its sibling leaf producer is still checked.
    let agg = LogicalPlan::Aggregate {
        group_by: Vec::new(),
        aggr_exprs: vec![Expr::Column("v".into())],
        input: Box::new(table_scan("dim")),
    };
    let valid_agg_join = planner
        .build_stage_dag(&join(agg, table_scan("fact")), &cluster)
        .unwrap();
    assert_eq!(
        StageDag::from_json_bytes(&valid_agg_join.to_json_bytes().unwrap()).unwrap(),
        valid_agg_join
    );
    let mut bad_right_leaf = valid_agg_join;
    bad_right_leaf.stages[2].exchange = ExchangeKind::ReplicateExchange;
    assert!(matches!(
        StageDag::from_json_bytes(&bad_right_leaf.to_json_bytes().unwrap()),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn unknown_ndv_stays_unknown_instead_of_becoming_one_distinct_value() {
    let cluster = ClusterTopology {
        nodes: vec![
            node("w1", 1, 80, true, 450.0),
            node("w2", 1, 80, true, 450.0),
        ],
    };
    let stats = |ndv, rows| {
        TableStats::new(
            bolt_distributed::ColumnStats::new(ndv, 0.0, Vec::new(), Vec::new(), rows),
            64,
        )
    };
    let join = |left, right| LogicalPlan::Join {
        left: Box::new(left),
        right: Box::new(right),
        on_left: "k".into(),
        on_right: "k".into(),
    };

    // NDV 0 means "not collected": the 100M-row GROUP BY may return 100M groups (6.4 GB), so it
    // must not be broadcast as if it were one row.
    let planner = DistributedPhysicalPlanner::default()
        .with_table_stats("huge", stats(0, 100_000_000))
        .with_table_stats("fact", stats(100_000_000, 200_000_000));
    let grouped = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("k".into())],
        aggr_exprs: Vec::new(),
        input: Box::new(table_scan("huge")),
    };
    let dag = planner
        .build_stage_dag(&join(grouped, table_scan("fact")), &cluster)
        .unwrap();
    assert_eq!(
        dag.root_stage().unwrap().exchange,
        ExchangeKind::HashPartitionExchange
    );

    // A join with one unknown side must cost the next join as the known side does, not as skewed.
    let next_join_cost = |ndv| {
        let planner = DistributedPhysicalPlanner::default()
            .with_table_stats("a", stats(ndv, 50_000_000))
            .with_table_stats("b", stats(50_000_000, 50_000_000));
        let plan = join(join(table_scan("a"), table_scan("b")), table_scan("b"));
        let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
        dag.root_stage().unwrap().estimated_cost
    };
    assert_eq!(next_join_cost(0), next_join_cost(50_000_000));
}
