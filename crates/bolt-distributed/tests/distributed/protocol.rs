// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{ClusterTopology, LogicalPlan, QueryId, StageId, TableIdent};
use bolt_distributed::{
    ControlMessage, ControlResponse, Coordinator, DistributedPhysicalPlanner, ExchangeKind,
};

use crate::common::node;

#[test]
fn coordinator_dispatch_heartbeat_barrier_and_cancel_lifecycle() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 2, 80, true, 450.0), 100)
        .unwrap();
    coord
        .register_worker(node("w2", 2, 80, true, 450.0), 100)
        .unwrap();
    assert_eq!(coord.cluster_topology().nodes.len(), 2);

    let planner = DistributedPhysicalPlanner::default();
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("events"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let dag = planner
        .build_stage_dag(&plan, &coord.cluster_topology())
        .unwrap();
    let stage = std::sync::Arc::new(dag.stages[0].clone());
    let qid = QueryId(42);

    // Dispatch stage to w1 and w2.
    let resp = coord
        .handle_message(
            ControlMessage::DispatchStage {
                query_id: qid,
                stage: std::sync::Arc::clone(&stage),
            },
            110,
        )
        .unwrap();
    assert!(matches!(
        resp,
        ControlResponse::StageAccepted {
            query_id: QueryId(42),
            stage_id: StageId(0),
            ..
        }
    ));
    assert_eq!(coord.drain_outbox("w1").len(), 1);
    assert_eq!(coord.drain_outbox("w2").len(), 1);

    // Unexpected node rejected at barrier.
    assert!(coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "unknown".into(),
                partition: None,
            },
            115,
        )
        .is_err());

    // Barrier releases only once both targets arrive.
    let b1 = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            120,
        )
        .unwrap();
    assert_eq!(
        b1,
        ControlResponse::BarrierStatus {
            query_id: qid,
            stage_id: StageId(0),
            arrived: 1,
            expected: 2,
            released: false,
        }
    );

    let b2 = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w2".into(),
                partition: None,
            },
            125,
        )
        .unwrap();
    assert_eq!(
        b2,
        ControlResponse::BarrierStatus {
            query_id: qid,
            stage_id: StageId(0),
            arrived: 2,
            expected: 2,
            released: true,
        }
    );

    // Heartbeat updates telemetry and rejects invalid SM% values.
    assert!(coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 1_000,
                sm_utilization_pct: 150.0,
                active_stages: 1,
            },
            130,
        )
        .is_err());

    // Stale worker detection removes w2 from healthy topology until next heartbeat.
    let stale = coord.mark_stale_workers(5_000, 1_000);
    assert_eq!(stale, vec!["w1".to_string(), "w2".to_string()]);
    assert!(coord.cluster_topology().nodes.is_empty());

    // Dispatch fails while worker is unhealthy.
    assert!(coord
        .handle_message(
            ControlMessage::DispatchStage {
                query_id: QueryId(77),
                stage: stage.clone(),
            },
            5_001,
        )
        .is_err());

    // Cancel propagates to both dispatched workers' outboxes and HeartbeatAck.
    let cancel_ack = coord
        .handle_message(
            ControlMessage::CancelQuery {
                query_id: qid,
                reason: "client disconnect".into(),
            },
            5_010,
        )
        .unwrap();
    assert_eq!(
        cancel_ack,
        ControlResponse::CancelAck {
            query_id: qid,
            notified_nodes: vec!["w1".into(), "w2".into()],
        }
    );
    assert!(coord.is_cancelled(qid));
    assert_eq!(coord.drain_outbox("w1").len(), 1);
    assert_eq!(coord.drain_outbox("w2").len(), 1);

    let hb_ack = coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100_000,
                sm_utilization_pct: 42.5,
                active_stages: 0,
            },
            5_020,
        )
        .unwrap();
    assert_eq!(
        hb_ack,
        ControlResponse::HeartbeatAck {
            node_id: "w1".into(),
            cancelled_queries: vec![qid],
        }
    );
    let w1 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w1")
        .unwrap();
    assert!(w1.healthy);
    assert_eq!(w1.free_vram_bytes, 100_000);
    assert!((w1.sm_utilization_pct - 42.5).abs() < 1e-6);

    // Late barrier or dispatch for cancelled query is rejected.
    assert!(coord
        .handle_message(
            ControlMessage::DispatchStage {
                query_id: qid,
                stage,
            },
            5_025,
        )
        .is_err());
    assert!(coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            5_025,
        )
        .is_err());

    assert!(coord.unregister_worker("w2"));
    assert!(!coord.unregister_worker("w2"));
}

#[test]
fn coordinator_auth_fail_closed_stale_hb_drain_and_active_redispatch() {
    let coord = Coordinator::new();

    // Reject empty/whitespace node_id and auth tokens.
    assert!(matches!(
        coord.register_worker(node("   ", 1, 80, true, 450.0), 10),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.register_worker_with_token(node("", 1, 80, true, 450.0), "tok", 10),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.register_worker_with_token(node("w1", 1, 80, true, 450.0), "  ", 10),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Once any worker token is configured, unauthenticated handle_message fails closed.
    coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "tok-w1", 100)
        .unwrap();
    assert!(matches!(
        coord.handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 5.0,
                active_stages: 0,
            },
            110,
        ),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));

    // Out-of-order heartbeat must NOT resurrect a stale worker.
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 1_000)
        .unwrap();
    assert_eq!(
        coord.mark_stale_workers(5_000, 1_000),
        vec!["w1".to_string()]
    );
    // Delayed heartbeat with timestamp < last_heartbeat_ms (1_000) is ignored.
    coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 10.0,
                active_stages: 0,
            },
            500,
        )
        .unwrap();
    assert!(coord.cluster_topology().nodes.is_empty());
    // Fresh heartbeat with timestamp >= last_heartbeat_ms marks worker healthy again.
    coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 200,
                sm_utilization_pct: 15.0,
                active_stages: 0,
            },
            5_100,
        )
        .unwrap();
    assert_eq!(coord.cluster_topology().nodes.len(), 1);

    // Active stage re-dispatch is rejected with Conflict.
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
    let stage = std::sync::Arc::new(dag.stages[0].clone());
    coord
        .handle_message(
            ControlMessage::DispatchStage {
                query_id: QueryId(700),
                stage: std::sync::Arc::clone(&stage),
            },
            5_110,
        )
        .unwrap();
    assert!(matches!(
        coord.handle_message(
            ControlMessage::DispatchStage {
                query_id: QueryId(700),
                stage,
            },
            5_115,
        ),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // worker_cancelled drains once delivered in HeartbeatAck.
    coord
        .handle_message(
            ControlMessage::CancelQuery {
                query_id: QueryId(700),
                reason: "done".into(),
            },
            5_120,
        )
        .unwrap();
    let ack1 = coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 200,
                sm_utilization_pct: 0.0,
                active_stages: 0,
            },
            5_130,
        )
        .unwrap();
    assert_eq!(
        ack1,
        ControlResponse::HeartbeatAck {
            node_id: "w1".into(),
            cancelled_queries: vec![QueryId(700)],
        }
    );
    let ack2 = coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 200,
                sm_utilization_pct: 0.0,
                active_stages: 0,
            },
            5_140,
        )
        .unwrap();
    assert_eq!(
        ack2,
        ControlResponse::HeartbeatAck {
            node_id: "w1".into(),
            cancelled_queries: Vec::new(),
        }
    );
}

#[test]
fn register_worker_rejected_when_tokens_configured() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "tok-w1", 100)
        .unwrap();
    assert!(matches!(
        coord.register_worker(node("w2", 1, 80, true, 450.0), 110),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));
}

#[test]
fn coordinator_authenticated_e2e_latch_token_overwrite_stale_cutoff_and_complete_query() {
    // Coordinator::with_auth_required() enforces auth even before any worker registers.
    let coord = Coordinator::with_auth_required();
    assert!(matches!(
        coord.register_worker(node("w1", 2, 80, true, 450.0), 1_000),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));
    assert!(matches!(
        coord.handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 5.0,
                active_stages: 0,
            },
            1_000,
        ),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));

    // Register workers with tokens; same token re-registration succeeds, different token rejected.
    coord
        .register_worker_with_token(node("w1", 2, 80, true, 450.0), "tok-w1", 1_000)
        .unwrap();
    coord
        .register_worker_with_token(node("w1", 2, 80, true, 450.0), "tok-w1", 1_010)
        .unwrap();
    assert!(matches!(
        coord.register_worker_with_token(node("w1", 2, 80, true, 450.0), "tok-hijack", 1_020),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    coord
        .register_worker_with_token(node("w2", 2, 80, true, 450.0), "tok-w2", 1_000)
        .unwrap();

    // Build a stage and dispatch as coordinator (works while auth is active).
    let planner = DistributedPhysicalPlanner::default();
    let dag = planner
        .build_stage_dag(
            &LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            &coord.cluster_topology(),
        )
        .unwrap();
    let stage = std::sync::Arc::new(dag.stages[0].clone());
    let qid = QueryId(900);

    // Worker cannot spoof DispatchStage or act on behalf of another worker.
    assert!(matches!(
        coord.handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::DispatchStage {
                query_id: qid,
                stage: std::sync::Arc::clone(&stage),
            },
            1_050,
        ),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(matches!(
        coord.handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::Heartbeat {
                node_id: "w2".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 5.0,
                active_stages: 0,
            },
            1_050,
        ),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(matches!(
        coord.handle_authenticated_message(
            "ghost",
            "tok-w1",
            ControlMessage::Heartbeat {
                node_id: "ghost".into(),
                free_vram_bytes: 100,
                sm_utilization_pct: 5.0,
                active_stages: 0,
            },
            1_050,
        ),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Coordinator dispatches stage, workers complete barrier and heartbeat with auth tokens.
    let accepted = coord.dispatch_stage(qid, stage.clone()).unwrap();
    assert!(matches!(
        accepted,
        ControlResponse::StageAccepted {
            query_id: QueryId(900),
            stage_id: StageId(0),
            ..
        }
    ));
    assert_eq!(coord.drain_outbox("w1").len(), 1);
    assert_eq!(coord.drain_outbox("w2").len(), 1);

    let b1 = coord
        .handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            1_100,
        )
        .unwrap();
    assert!(matches!(
        b1,
        ControlResponse::BarrierStatus {
            arrived: 1,
            expected: 2,
            released: false,
            ..
        }
    ));
    let b2 = coord
        .handle_authenticated_message(
            "w2",
            "tok-w2",
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w2".into(),
                partition: None,
            },
            1_110,
        )
        .unwrap();
    assert!(matches!(
        b2,
        ControlResponse::BarrierStatus {
            arrived: 2,
            expected: 2,
            released: true,
            ..
        }
    ));

    // Coordinator cancels query and workers see cancellation in HeartbeatAck.
    let cancel_ack = coord.cancel_query(qid, "operator cancelled");
    assert_eq!(
        cancel_ack,
        ControlResponse::CancelAck {
            query_id: qid,
            notified_nodes: vec!["w1".into(), "w2".into()],
        }
    );
    let hb = coord
        .handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 500,
                sm_utilization_pct: 20.0,
                active_stages: 0,
            },
            1_200,
        )
        .unwrap();
    assert_eq!(
        hb,
        ControlResponse::HeartbeatAck {
            node_id: "w1".into(),
            cancelled_queries: vec![qid],
        }
    );

    // Delayed heartbeat older than mark_stale_workers cutoff cannot resurrect a stale worker
    // even when its timestamp is greater than the worker's last_heartbeat_ms.
    let stale = coord.mark_stale_workers(5_000, 1_000); // cutoff = 4_000
    assert_eq!(stale, vec!["w1".to_string(), "w2".to_string()]);
    assert!(coord.cluster_topology().nodes.is_empty());
    coord
        .handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 500,
                sm_utilization_pct: 10.0,
                active_stages: 0,
            },
            2_500, // > last_heartbeat_ms (1_200), but < cutoff (4_000)
        )
        .unwrap();
    assert!(
        coord.cluster_topology().nodes.is_empty(),
        "delayed heartbeat before stale cutoff must not resurrect worker"
    );
    // Fresh heartbeat >= cutoff resurrects w1.
    coord
        .handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 600,
                sm_utilization_pct: 12.0,
                active_stages: 0,
            },
            4_500,
        )
        .unwrap();
    assert_eq!(coord.cluster_topology().nodes.len(), 1);

    // complete_query releases tracked stage/barrier/query_nodes state.
    let qid2 = QueryId(901);
    let single_stage = bolt_distributed::QueryStage {
        target_nodes: vec!["w1".into()],
        ..(*stage).clone()
    };
    coord.dispatch_stage(qid2, single_stage).unwrap();
    let _ = coord.drain_outbox("w1");
    coord.complete_query(qid2);
    assert!(matches!(
        coord.handle_authenticated_message(
            "w1",
            "tok-w1",
            ControlMessage::StageBarrier {
                query_id: qid2,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            4_600,
        ),
        Err(bolt_core_spi::BoltError::NotFound(_))
    ));
    let post_complete_cancel = coord.cancel_query(qid2, "late");
    assert_eq!(
        post_complete_cancel,
        ControlResponse::CancelAck {
            query_id: qid2,
            notified_nodes: Vec::new(),
        }
    );

    // Unregistering all workers must NOT downgrade Coordinator back to unauthenticated mode.
    assert!(coord.unregister_worker("w1"));
    assert!(coord.unregister_worker("w2"));
    assert!(matches!(
        coord.register_worker(node("w3", 1, 80, true, 450.0), 5_000),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));
    assert!(matches!(
        coord.handle_message(
            ControlMessage::CancelQuery {
                query_id: QueryId(999),
                reason: "unauth".into(),
            },
            5_000,
        ),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));
}

#[test]
fn coordinator_bounds_query_nodes_when_complete_query_omitted() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10)
        .unwrap();
    let stage = DistributedPhysicalPlanner::default()
        .build_stage_dag(
            &LogicalPlan::TableScan {
                table: TableIdent::new("t"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            &coord.cluster_topology(),
        )
        .unwrap()
        .stages
        .into_iter()
        .next()
        .unwrap();

    // Keep QueryId(1) active (barrier never released) while completing > 16_384 newer queries
    // without calling complete_query.
    coord
        .dispatch_stage(QueryId(1), stage.clone())
        .expect("dispatch active query");
    let _ = coord.drain_outbox("w1");

    const TOTAL_COMPLETED: u64 = 16_384 + 64;
    for q in 2..=(TOTAL_COMPLETED + 1) {
        let qid = QueryId(q);
        coord.dispatch_stage(qid, stage.clone()).unwrap();
        let barrier = coord
            .handle_message(
                ControlMessage::StageBarrier {
                    query_id: qid,
                    stage_id: stage.stage_id,
                    node_id: "w1".into(),
                    partition: None,
                },
                100 + q,
            )
            .unwrap();
        assert!(matches!(
            barrier,
            ControlResponse::BarrierStatus { released: true, .. }
        ));
        if q % 2048 == 0 {
            let _ = coord.drain_outbox("w1");
        }
    }
    let _ = coord.drain_outbox("w1");

    // Oldest barrier-released query (QueryId(2)) was evicted from query_nodes.
    let evicted_ack = coord.cancel_query(QueryId(2), "late cancel");
    assert_eq!(
        evicted_ack,
        ControlResponse::CancelAck {
            query_id: QueryId(2),
            notified_nodes: vec![],
        }
    );

    // Active query (QueryId(1)) was NOT evicted despite being the oldest.
    let active_ack = coord.cancel_query(QueryId(1), "cancel active");
    assert_eq!(
        active_ack,
        ControlResponse::CancelAck {
            query_id: QueryId(1),
            notified_nodes: vec!["w1".to_string()],
        }
    );

    // Most recent barrier-released query is still retained in query_nodes.
    let newest = QueryId(TOTAL_COMPLETED + 1);
    let newest_ack = coord.cancel_query(newest, "cancel newest");
    assert_eq!(
        newest_ack,
        ControlResponse::CancelAck {
            query_id: newest,
            notified_nodes: vec!["w1".to_string()],
        }
    );
}

#[test]
fn coordinator_redispatch_failed_worker_stages_replaces_worker_and_errors_without_replacement() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 2, 80, true, 450.0), 1_000)
        .unwrap();
    coord
        .register_worker(node("w2", 2, 80, true, 450.0), 1_000)
        .unwrap();
    coord
        .register_worker(node("w3", 2, 80, true, 450.0), 1_000)
        .unwrap();

    let stage = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w1".into(), "w2".into()],
        estimated_cost: 1.0,
    };
    let qid = QueryId(100);
    coord.dispatch_stage(qid, stage).unwrap();
    let _ = coord.drain_outbox("w1");
    let _ = coord.drain_outbox("w2");
    assert!(coord.drain_outbox("w3").is_empty());

    // w1 arrives at barrier; w2 then fails and is re-dispatched onto healthy w3.
    let b1 = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            1_010,
        )
        .unwrap();
    assert!(matches!(
        b1,
        ControlResponse::BarrierStatus {
            arrived: 1,
            expected: 2,
            released: false,
            ..
        }
    ));

    let redispatched = coord
        .redispatch_failed_worker_stages("w2")
        .expect("should redispatch failed w2 stage to w3");
    assert_eq!(redispatched, vec![(qid, StageId(0), "w3".to_string())]);

    // w3 receives DispatchStage with updated target_nodes.
    let w3_msgs = coord.drain_outbox("w3");
    assert_eq!(w3_msgs.len(), 1);
    match &w3_msgs[0] {
        ControlMessage::DispatchStage { query_id, stage } => {
            assert_eq!(*query_id, qid);
            assert!(stage.target_nodes.contains(&"w3".to_string()));
            assert!(!stage.target_nodes.contains(&"w2".to_string()));
        }
        other => panic!("expected DispatchStage, got {other:?}"),
    }

    // Late barrier from failed w2 is rejected; w3 arrival releases the barrier.
    assert!(matches!(
        coord.handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w2".into(),
                partition: None,
            },
            1_020,
        ),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    let b2 = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w3".into(),
                partition: None,
            },
            1_025,
        )
        .unwrap();
    assert_eq!(
        b2,
        ControlResponse::BarrierStatus {
            query_id: qid,
            stage_id: StageId(0),
            arrived: 2,
            expected: 2,
            released: true,
        }
    );

    // When no other healthy worker exists, redispatch returns Conflict and leaves stage intact.
    assert!(coord.unregister_worker("w1"));
    let qid2 = QueryId(101);
    let stage2 = bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w3".into()],
        estimated_cost: 1.0,
    };
    coord.dispatch_stage(qid2, stage2).unwrap();
    assert!(matches!(
        coord.redispatch_failed_worker_stages("w3"),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(coord
        .cluster_topology()
        .nodes
        .iter()
        .any(|n| n.node_id == "w3"));
}

#[test]
fn multi_node_dispatch_shares_arc_query_stage_across_outboxes() {
    use std::sync::Arc;

    let coord = Coordinator::new();
    for id in ["w1", "w2", "w3"] {
        coord
            .register_worker(node(id, 2, 80, true, 450.0), 1_000)
            .unwrap();
    }

    let stage = Arc::new(bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("shared_orders"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w1".into(), "w2".into(), "w3".into()],
        estimated_cost: 42.0,
    });
    let qid = QueryId(999);
    coord.dispatch_stage(qid, Arc::clone(&stage)).unwrap();

    let extract_stage = |node: &str| -> Arc<bolt_distributed::QueryStage> {
        let msgs = coord.drain_outbox(node);
        assert_eq!(msgs.len(), 1);
        match &msgs[0] {
            ControlMessage::DispatchStage {
                query_id,
                stage: dispatched,
            } => {
                assert_eq!(*query_id, qid);
                Arc::clone(dispatched)
            }
            other => panic!("expected DispatchStage for {node}, got {other:?}"),
        }
    };

    let s1 = extract_stage("w1");
    let s2 = extract_stage("w2");
    let s3 = extract_stage("w3");
    assert!(Arc::ptr_eq(&stage, &s1));
    assert!(Arc::ptr_eq(&s1, &s2));
    assert!(Arc::ptr_eq(&s1, &s3));

    // ControlMessage::DispatchStage remains serde-serializable.
    let wire = ControlMessage::DispatchStage {
        query_id: qid,
        stage: s1,
    };
    let json = serde_json::to_string(&wire).expect("serialize DispatchStage");
    let decoded: ControlMessage = serde_json::from_str(&json).expect("deserialize DispatchStage");
    assert_eq!(decoded, wire);
}

#[test]
fn coordinator_rejects_stale_worker_registration_timestamp() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10_000)
        .unwrap();
    let stale = coord.mark_stale_workers(20_000, 5_000); // cutoff = 15_000
    assert_eq!(stale, vec!["w1".to_string()]);

    let err = coord
        .register_worker(node("w2", 1, 80, true, 450.0), 14_999)
        .expect_err("registration before stale cutoff must be rejected");
    assert!(matches!(err, bolt_core_spi::BoltError::Conflict(_)));

    // Registration at exact cutoff is allowed.
    coord
        .register_worker(node("w2", 1, 80, true, 450.0), 15_000)
        .expect("registration at exact stale cutoff should succeed");

    // Same rule applies to register_worker_with_token.
    let auth_coord = Coordinator::with_auth_required();
    auth_coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "tok-1", 10_000)
        .unwrap();
    let stale = auth_coord.mark_stale_workers(20_000, 5_000); // cutoff = 15_000
    assert_eq!(stale, vec!["w1".to_string()]);

    let err = auth_coord
        .register_worker_with_token(node("w2", 1, 80, true, 450.0), "tok-2", 14_999)
        .expect_err("auth registration before stale cutoff must be rejected");
    assert!(matches!(err, bolt_core_spi::BoltError::Conflict(_)));

    auth_coord
        .register_worker_with_token(node("w2", 1, 80, true, 450.0), "tok-2", 15_000)
        .expect("auth registration at exact stale cutoff should succeed");
}

#[test]
fn coordinator_caps_active_dispatched_stages() {
    use std::sync::Arc;

    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 1_000)
        .unwrap();
    let make_stage = |id: u64| {
        Arc::new(bolt_distributed::QueryStage {
            stage_id: StageId(id),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("t"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        })
    };

    for i in 0..bolt_distributed::MAX_ACTIVE_STAGES {
        coord
            .dispatch_stage(QueryId(1), make_stage(i as u64))
            .expect("stage within active cap should succeed");
        if i % 2048 == 0 {
            let _ = coord.drain_outbox("w1");
        }
    }
    let _ = coord.drain_outbox("w1");
    let err = coord
        .dispatch_stage(
            QueryId(1),
            make_stage(bolt_distributed::MAX_ACTIVE_STAGES as u64),
        )
        .expect_err("stage exceeding MAX_ACTIVE_STAGES must be rejected");
    assert!(
        matches!(&err, bolt_core_spi::BoltError::Conflict(msg) if msg.contains("active dispatched stage limit")),
        "unexpected error: {err:?}"
    );
}

#[test]
fn coordinator_dual_token_rotation_accepts_both_then_drops_old_on_commit() {
    let coord = Coordinator::with_auth_required();
    coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "token-v1", 100)
        .unwrap();

    let hb = || ControlMessage::Heartbeat {
        node_id: "w1".into(),
        free_vram_bytes: 1_000,
        sm_utilization_pct: 10.0,
        active_stages: 0,
    };

    // Validation and error paths.
    assert!(matches!(
        coord.rotate_worker_token("  ", "token-v2"),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.rotate_worker_token("w1", "   "),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.rotate_worker_token("unknown", "token-v2"),
        Err(bolt_core_spi::BoltError::NotFound(_))
    ));
    assert!(matches!(
        coord.commit_token_rotation("unknown"),
        Err(bolt_core_spi::BoltError::NotFound(_))
    ));
    assert!(matches!(
        coord.commit_token_rotation("w1"),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Begin rotation: both old and new tokens authenticate; unrelated token is rejected.
    coord.rotate_worker_token("w1", "token-v2").unwrap();
    assert!(coord
        .handle_authenticated_message("w1", "token-v1", hb(), 110)
        .is_ok());
    assert!(coord
        .handle_authenticated_message("w1", "token-v2", hb(), 120)
        .is_ok());
    assert!(matches!(
        coord.handle_authenticated_message("w1", "token-bad", hb(), 125),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Commit promotes v2 to current and drops v1.
    coord.commit_token_rotation("w1").unwrap();
    assert!(coord
        .handle_authenticated_message("w1", "token-v2", hb(), 130)
        .is_ok());
    assert!(matches!(
        coord.handle_authenticated_message("w1", "token-v1", hb(), 135),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Second commit with no pending rotation fails with Conflict.
    assert!(matches!(
        coord.commit_token_rotation("w1"),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Unregistering mid-rotation discards any staged next token.
    coord.rotate_worker_token("w1", "token-v3").unwrap();
    assert!(coord.unregister_worker("w1"));
    coord
        .register_worker_with_token(node("w1", 1, 80, true, 450.0), "token-v4", 140)
        .unwrap();
    assert!(matches!(
        coord.commit_token_rotation("w1"),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(matches!(
        coord.handle_authenticated_message("w1", "token-v3", hb(), 145),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
}

#[test]
fn coordinator_concurrent_stress_deadlock_free_and_consistent() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    let make_stage = |stage_id: u64, targets: Vec<String>| {
        Arc::new(bolt_distributed::QueryStage {
            stage_id: StageId(stage_id),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::HashPartitionExchange,
            target_nodes: targets,
            estimated_cost: 1.0,
        })
    };

    // Scenario A: unauthenticated concurrent heartbeats, dispatch, barriers, outbox drains, cancels.
    let coord = Coordinator::new();
    let worker_ids: Vec<String> = (0..6).map(|i| format!("w{i}")).collect();
    for id in &worker_ids {
        coord
            .register_worker(node(id, 2, 80, true, 450.0), 100)
            .unwrap();
    }

    const QUERIES: u64 = 120;
    let done = AtomicBool::new(false);

    thread::scope(|s| {
        // Heartbeat workers continuously.
        for (idx, id) in worker_ids.iter().enumerate() {
            let coord = &coord;
            let done = &done;
            s.spawn(move || {
                let mut tick = 200u64;
                while !done.load(Ordering::Relaxed) || tick < 250 {
                    let ack = coord
                        .handle_message(
                            ControlMessage::Heartbeat {
                                node_id: id.clone(),
                                free_vram_bytes: 1_000_000 + tick,
                                sm_utilization_pct: ((tick + idx as u64) % 100) as f32,
                                active_stages: (tick % 4) as usize,
                            },
                            tick,
                        )
                        .expect("heartbeat succeeds");
                    if let ControlResponse::HeartbeatAck {
                        cancelled_queries, ..
                    } = ack
                    {
                        for qid in cancelled_queries {
                            assert!(qid.0 % 3 == 0, "unexpected cancelled query {qid:?}");
                        }
                    }
                    tick += 1;
                }
            });
        }

        // Continuously drain outboxes and verify message invariants.
        for id in &worker_ids {
            let coord = &coord;
            let done = &done;
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    for msg in coord.drain_outbox(id) {
                        match msg {
                            ControlMessage::CancelQuery { query_id, .. } => {
                                assert!(
                                    query_id.0 % 3 == 0,
                                    "unexpected CancelQuery for {query_id:?}"
                                );
                            }
                            ControlMessage::DispatchStage { stage, .. } => {
                                assert!(stage.target_nodes.contains(id));
                            }
                            _ => panic!("unexpected outbox message: {msg:?}"),
                        }
                    }
                    thread::yield_now();
                }
            });
        }

        // Read-only topology / worker snapshots.
        {
            let coord = &coord;
            let done = &done;
            let expected_workers = worker_ids.len();
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    let topo = coord.cluster_topology();
                    assert_eq!(topo.nodes.len(), expected_workers);
                    assert_eq!(coord.workers().len(), expected_workers);
                    thread::yield_now();
                }
            });
        }

        // Dispatch stages, arrive at barriers, cancel every 3rd query, complete the rest.
        let dispatch_workers = &worker_ids;
        for q in 1..=QUERIES {
            let qid = QueryId(q);
            let t0 = dispatch_workers[(q as usize) % dispatch_workers.len()].clone();
            let t1 = dispatch_workers[(q as usize + 1) % dispatch_workers.len()].clone();
            let stage = make_stage(0, vec![t0.clone(), t1.clone()]);
            coord
                .handle_message(
                    ControlMessage::DispatchStage {
                        query_id: qid,
                        stage,
                    },
                    10_000 + q,
                )
                .expect("dispatch succeeds");

            if q % 3 == 0 {
                let ack = coord
                    .handle_message(
                        ControlMessage::CancelQuery {
                            query_id: qid,
                            reason: "stress cancel".into(),
                        },
                        10_000 + q,
                    )
                    .expect("cancel succeeds");
                assert!(matches!(ack, ControlResponse::CancelAck { .. }));
            } else {
                let b1 = coord
                    .handle_message(
                        ControlMessage::StageBarrier {
                            query_id: qid,
                            stage_id: StageId(0),
                            node_id: t0,
                            partition: None,
                        },
                        10_000 + q,
                    )
                    .expect("first barrier arrives");
                assert!(matches!(
                    b1,
                    ControlResponse::BarrierStatus {
                        arrived: 1,
                        expected: 2,
                        released: false,
                        ..
                    }
                ));
                let b2 = coord
                    .handle_message(
                        ControlMessage::StageBarrier {
                            query_id: qid,
                            stage_id: StageId(0),
                            node_id: t1,
                            partition: None,
                        },
                        10_000 + q,
                    )
                    .expect("second barrier releases");
                assert!(matches!(
                    b2,
                    ControlResponse::BarrierStatus {
                        arrived: 2,
                        expected: 2,
                        released: true,
                        ..
                    }
                ));
                coord.complete_query(qid);
            }
        }

        done.store(true, Ordering::Relaxed);
    });

    for q in 1..=QUERIES {
        assert_eq!(coord.is_cancelled(QueryId(q)), q % 3 == 0);
    }
    for id in &worker_ids {
        for msg in coord.drain_outbox(id) {
            if let ControlMessage::CancelQuery { query_id, .. } = msg {
                assert!(query_id.0 % 3 == 0);
            }
        }
        assert!(coord.drain_outbox(id).is_empty());
    }

    // Scenario B: authenticated mode with concurrent auth heartbeats, barriers,
    // dispatches, cancels, stale marking, redispatch, and register/unregister races.
    let auth_coord = Coordinator::with_auth_required();
    let auth_workers = ["a0", "a1", "a2", "a3"];
    for id in auth_workers {
        auth_coord
            .register_worker_with_token(node(id, 2, 80, true, 450.0), format!("tok-{id}"), 1_000)
            .unwrap();
    }
    let auth_done = AtomicBool::new(false);

    thread::scope(|s| {
        for id in auth_workers {
            let coord = &auth_coord;
            let done = &auth_done;
            s.spawn(move || {
                let tok = format!("tok-{id}");
                let mut tick = 2_000u64;
                while !done.load(Ordering::Relaxed) || tick < 2_040 {
                    // Unauthenticated messages must always fail closed.
                    assert!(matches!(
                        coord.handle_message(
                            ControlMessage::Heartbeat {
                                node_id: id.into(),
                                free_vram_bytes: 500,
                                sm_utilization_pct: 10.0,
                                active_stages: 0,
                            },
                            tick,
                        ),
                        Err(bolt_core_spi::BoltError::PermissionDenied(_))
                    ));
                    coord
                        .handle_authenticated_message(
                            id,
                            &tok,
                            ControlMessage::Heartbeat {
                                node_id: id.into(),
                                free_vram_bytes: 500,
                                sm_utilization_pct: 10.0,
                                active_stages: 0,
                            },
                            tick,
                        )
                        .expect("auth heartbeat succeeds");
                    let _ = coord.drain_outbox(id);
                    tick += 1;
                }
            });
        }

        // Concurrent stale marking & redispatch probing.
        {
            let coord = &auth_coord;
            let done = &auth_done;
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    let _ = coord.mark_stale_workers(1_500, 1_000);
                    let _ = coord.redispatch_failed_worker_stages("a3");
                    thread::yield_now();
                }
            });
        }

        // Transient worker register/unregister race must not deadlock or leave auth downgraded.
        {
            let coord = &auth_coord;
            let done = &auth_done;
            s.spawn(move || {
                let mut ts = 2_000u64;
                while !done.load(Ordering::Relaxed) {
                    let _ = coord.register_worker_with_token(
                        node("transient", 1, 80, true, 450.0),
                        "tok-tmp",
                        ts,
                    );
                    let _ = coord.unregister_worker("transient");
                    assert!(matches!(
                        coord.register_worker(node("rogue", 1, 80, true, 450.0), ts),
                        Err(bolt_core_spi::BoltError::PermissionDenied(_))
                    ));
                    ts += 1;
                    thread::yield_now();
                }
            });
        }

        // Concurrent authenticated barriers and coordinator dispatches/cancels.
        for q in 1..=80u64 {
            let qid = QueryId(10_000 + q);
            let stage = make_stage(0, vec!["a0".into(), "a1".into()]);
            if auth_coord.dispatch_stage(qid, stage).is_ok() {
                if q % 2 == 0 {
                    auth_coord.cancel_query(qid, "auth stress cancel");
                } else {
                    for id in ["a0", "a1"] {
                        let _ = auth_coord.handle_authenticated_message(
                            id,
                            &format!("tok-{id}"),
                            ControlMessage::StageBarrier {
                                query_id: qid,
                                stage_id: StageId(0),
                                node_id: id.into(),
                                partition: None,
                            },
                            3_000 + q,
                        );
                    }
                    auth_coord.complete_query(qid);
                }
            }
        }

        auth_done.store(true, Ordering::Relaxed);
    });

    // Ensure transient worker has no leaked outbox entry after unregister.
    assert!(auth_coord.drain_outbox("transient").is_empty());
}

#[test]
fn coordinator_rejects_out_of_order_reregistration_and_enforces_lease_epochs() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 1, 100)
        .unwrap();
    coord
        .heartbeat_with_epoch("w1", 1, 50_000, 12.0, 1, 200)
        .unwrap();

    // Out-of-order re-registration with now_ms < last_heartbeat_ms is rejected.
    assert!(matches!(
        coord.register_worker(node("w1", 2, 80, true, 450.0), 199),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(matches!(
        coord.register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 2, 199),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Re-registration with stale lease epoch (< 1) is rejected.
    assert!(matches!(
        coord.register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 0, 250),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Advancing epoch succeeds and stale-epoch heartbeat cannot resurrect or mutate worker.
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 2, 250)
        .unwrap();
    let stale_workers = coord.mark_stale_workers(2_000, 1_000);
    assert_eq!(stale_workers, vec!["w1".to_string()]);
    let ack = coord
        .heartbeat_with_epoch("w1", 1, 1234, 5.0, 0, 2_100)
        .unwrap();
    assert!(matches!(ack, ControlResponse::HeartbeatAck { .. }));
    let w1 = coord.workers().into_iter().next().unwrap();
    assert_eq!(w1.worker_epoch, 2);
    assert!(
        !w1.healthy,
        "stale epoch heartbeat must not resurrect worker"
    );

    // Current-epoch heartbeat restores health and updates telemetry.
    coord
        .heartbeat_with_epoch("w1", 2, 9999, 25.0, 0, 2_100)
        .unwrap();
    let w1 = coord.workers().into_iter().next().unwrap();
    assert!(w1.healthy);
    assert_eq!(w1.free_vram_bytes, 9999);

    // Unregistering retains highest seen epoch so stale re-registration is rejected.
    assert!(coord.unregister_worker("w1"));
    assert!(matches!(
        coord.register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 1, 3_000),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 2, 3_000)
        .unwrap();

    // Leading/trailing whitespace in node_id is rejected consistently.
    assert!(matches!(
        coord.register_worker(node(" w2", 1, 80, true, 450.0), 3_000),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.register_worker(node("w2 ", 1, 80, true, 450.0), 3_000),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    let planner = DistributedPhysicalPlanner::default();
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("t"),
        projection: None,
        snapshot: None,
        branch: None,
    };
    let padded_cluster = ClusterTopology {
        nodes: vec![node("w1 ", 1, 80, true, 450.0)],
    };
    assert!(matches!(
        planner.build_stage_dag(&scan, &padded_cluster),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
}

#[test]
fn coordinator_outbox_never_evicts_cancel_query_for_dispatch_stage() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 100)
        .unwrap();
    let stage = std::sync::Arc::new(bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::SingleGatherExchange,
        target_nodes: vec!["w1".into()],
        estimated_cost: 1.0,
    });

    // Fill w1's cancel_outbox with 4096 CancelQuery messages without draining.
    for i in 0..4096u64 {
        let qid = QueryId(i);
        coord
            .dispatch_stage(qid, std::sync::Arc::clone(&stage))
            .unwrap();
        coord.cancel_query(qid, "fill");
    }

    // Dispatching another stage succeeds, never evicts CancelQuery, and is NOT silently dropped.
    coord
        .dispatch_stage(QueryId(99_999), std::sync::Arc::clone(&stage))
        .unwrap();
    let drained = coord.drain_outbox("w1");
    assert_eq!(drained.len(), 4097);
    assert!(drained[..4096]
        .iter()
        .all(|m| matches!(m, ControlMessage::CancelQuery { .. })));
    assert!(matches!(
        &drained[4096],
        ControlMessage::DispatchStage { query_id, .. } if *query_id == QueryId(99_999)
    ));

    // Fill dispatch_outbox to capacity; next dispatch must fail with Conflict BEFORE mutating stages.dispatched.
    for i in 100_000..104_096u64 {
        coord
            .dispatch_stage(QueryId(i), std::sync::Arc::clone(&stage))
            .unwrap();
    }
    let err = coord
        .dispatch_stage(QueryId(200_000), std::sync::Arc::clone(&stage))
        .expect_err("full dispatch_outbox must return Conflict");
    assert!(matches!(err, bolt_core_spi::BoltError::Conflict(_)));
    let barrier_err = coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: QueryId(200_000),
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            101,
        )
        .expect_err("rejected stage must not be inserted into stages.dispatched");
    assert!(matches!(barrier_err, bolt_core_spi::BoltError::NotFound(_)));

    // CancelQuery still succeeds while dispatch_outbox is full and drains ahead of DispatchStage.
    coord.cancel_query(QueryId(100_000), "urgent cancel");
    let drained = coord.drain_outbox("w1");
    assert!(matches!(
        &drained[0],
        ControlMessage::CancelQuery { query_id, .. } if *query_id == QueryId(100_000)
    ));
    assert_eq!(drained.len(), 4096); // 1 CancelQuery + 4095 remaining DispatchStage

    // After draining, the previously rejected query can be dispatched cleanly.
    coord.dispatch_stage(QueryId(200_000), stage).unwrap();
}

#[test]
fn heartbeat_with_token_and_epoch_enforces_auth_rotation_and_fencing() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_token_and_epoch(node("w1", 2, 80, true, 450.0), "tok-v1", 5, 100)
        .unwrap();

    // Unauthenticated heartbeat_with_epoch fails closed pointing to heartbeat_with_token_and_epoch.
    let err = coord
        .heartbeat_with_epoch("w1", 5, 1_000, 10.0, 0, 110)
        .expect_err("auth required");
    assert!(
        matches!(&err, bolt_core_spi::BoltError::PermissionDenied(msg) if msg.contains("heartbeat_with_token_and_epoch")),
        "unexpected error: {err:?}"
    );

    // Invalid token rejected.
    assert!(matches!(
        coord.heartbeat_with_token_and_epoch("w1", "bad-tok", 5, 1_000, 10.0, 0, 110),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Whitespace node_id rejected.
    assert!(matches!(
        coord.heartbeat_with_token_and_epoch(" w1 ", "tok-v1", 5, 1_000, 10.0, 0, 110),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Mark worker stale and verify stale epoch cannot resurrect it.
    assert_eq!(coord.mark_stale_workers(2_000, 500), vec!["w1".to_string()]);
    let stale_ack = coord
        .heartbeat_with_token_and_epoch("w1", "tok-v1", 4, 1_234, 9.0, 1, 2_100)
        .unwrap();
    assert!(matches!(stale_ack, ControlResponse::HeartbeatAck { .. }));
    let w1 = coord.workers().into_iter().next().unwrap();
    assert!(!w1.healthy);
    assert_ne!(w1.free_vram_bytes, 1_234);

    // Valid token + current epoch restores health and updates telemetry.
    coord
        .heartbeat_with_token_and_epoch("w1", "tok-v1", 5, 5_000, 20.0, 2, 2_100)
        .unwrap();
    let w1 = coord.workers().into_iter().next().unwrap();
    assert!(w1.healthy);
    assert_eq!(w1.free_vram_bytes, 5_000);
    assert_eq!(w1.active_stages, 2);

    // Out-of-order now_ms does not mutate telemetry.
    coord
        .heartbeat_with_token_and_epoch("w1", "tok-v1", 5, 999, 1.0, 0, 2_099)
        .unwrap();
    let w1 = coord.workers().into_iter().next().unwrap();
    assert_eq!(w1.free_vram_bytes, 5_000);

    // Staged token rotation accepts both old and new tokens; commit drops old token.
    coord.rotate_worker_token("w1", "tok-v2").unwrap();
    coord
        .heartbeat_with_token_and_epoch("w1", "tok-v1", 5, 6_000, 25.0, 1, 2_200)
        .unwrap();
    coord
        .heartbeat_with_token_and_epoch("w1", "tok-v2", 5, 7_000, 30.0, 1, 2_300)
        .unwrap();
    coord.commit_token_rotation("w1").unwrap();
    assert!(matches!(
        coord.heartbeat_with_token_and_epoch("w1", "tok-v1", 5, 8_000, 35.0, 0, 2_400),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    coord
        .heartbeat_with_token_and_epoch("w1", "tok-v2", 5, 8_000, 35.0, 0, 2_400)
        .unwrap();
    let w1 = coord.workers().into_iter().next().unwrap();
    assert_eq!(w1.free_vram_bytes, 8_000);
}

#[test]
fn redispatch_fails_atomically_when_replacement_dispatch_outbox_is_full() {
    let coord = Coordinator::new();
    for id in ["w1", "w2"] {
        coord
            .register_worker(node(id, 1, 80, true, 450.0), 100)
            .unwrap();
    }
    let stage = |target: &str| {
        std::sync::Arc::new(bolt_distributed::QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec![target.into()],
            estimated_cost: 1.0,
        })
    };

    // Dispatch one stage on w1, then fill w2's dispatch_outbox.
    let s1 = stage("w1");
    let s2 = stage("w2");
    coord.dispatch_stage(QueryId(1), s1).unwrap();
    for i in 10..4106u64 {
        coord
            .dispatch_stage(QueryId(i), std::sync::Arc::clone(&s2))
            .unwrap();
    }

    let err = coord
        .redispatch_failed_worker_stages("w1")
        .expect_err("full replacement dispatch_outbox must return Conflict");
    assert!(matches!(err, bolt_core_spi::BoltError::Conflict(_)));

    // w1 remains healthy and still owns QueryId(1) with its outbox message intact.
    let w1 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w1")
        .unwrap();
    assert!(w1.healthy);
    assert_eq!(coord.drain_outbox("w1").len(), 1);
}

#[test]
fn register_worker_with_token_and_epoch_enforces_fencing_and_auth() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_token_and_epoch(node("w1", 2, 80, true, 450.0), "tok-w1", 5, 100)
        .expect("initial authenticated epoch registration");
    assert_eq!(coord.workers()[0].worker_epoch, 5);

    // Latches auth on: unauthenticated registration must now fail.
    assert!(matches!(
        coord.register_worker_with_epoch(node("w2", 1, 80, true, 450.0), 1, 100),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));

    // Reject wrong token even with a higher epoch.
    assert!(matches!(
        coord.register_worker_with_token_and_epoch(node("w1", 2, 80, true, 450.0), "wrong", 6, 110),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // Reject empty token.
    assert!(matches!(
        coord.register_worker_with_token_and_epoch(node("w1", 2, 80, true, 450.0), "  ", 6, 110),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Reject stale epoch while registered.
    assert!(matches!(
        coord.register_worker_with_token_and_epoch(
            node("w1", 2, 80, true, 450.0),
            "tok-w1",
            4,
            110
        ),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Unregister and verify historical epoch fencing still blocks stale epoch 4.
    assert!(coord.unregister_worker("w1"));
    assert!(matches!(
        coord.register_worker_with_token_and_epoch(
            node("w1", 2, 80, true, 450.0),
            "tok-w1",
            4,
            120
        ),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));

    // Re-register with higher epoch succeeds and preserves new epoch.
    coord
        .register_worker_with_token_and_epoch(node("w1", 2, 80, true, 450.0), "tok-w1", 6, 120)
        .expect("re-register with higher epoch");
    assert_eq!(coord.workers()[0].worker_epoch, 6);
}

#[test]
fn worker_epochs_evicts_oldest_fifo_beyond_max_workers() {
    let coord = Coordinator::new();
    // Churn 4096 unique workers (MAX_WORKERS) with positive epochs so historical map is full.
    for i in 0..4096usize {
        let id = format!("churn-{i}");
        coord
            .register_worker_with_epoch(node(&id, 1, 80, true, 450.0), 10, 100)
            .expect("register churn worker");
        assert!(coord.unregister_worker(&id));
    }

    // Worker 4096 must evict the oldest historical epoch ("churn-0") instead of being dropped.
    coord
        .register_worker_with_epoch(node("churn-4096", 1, 80, true, 450.0), 20, 100)
        .expect("register worker 4096");
    assert!(coord.unregister_worker("churn-4096"));

    // Newest evicted worker MUST still enforce its epoch floor (20).
    assert!(matches!(
        coord.register_worker_with_epoch(node("churn-4096", 1, 80, true, 450.0), 19, 100),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    // Oldest evicted worker ("churn-0") was evicted FIFO, so epoch 0 is now accepted.
    coord
        .register_worker_with_epoch(node("churn-0", 1, 80, true, 450.0), 0, 100)
        .expect("evicted oldest worker loses historical epoch floor");
}

#[test]
fn cancel_query_purges_queued_dispatch_stage_for_cancelled_query_only() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10)
        .unwrap();
    let make_stage = |id: u64| {
        std::sync::Arc::new(bolt_distributed::QueryStage {
            stage_id: StageId(id),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        })
    };

    coord.dispatch_stage(QueryId(1), make_stage(0)).unwrap();
    coord.dispatch_stage(QueryId(1), make_stage(1)).unwrap();
    coord.dispatch_stage(QueryId(2), make_stage(0)).unwrap();
    coord.cancel_query(QueryId(1), "user cancel");

    let drained = coord.drain_outbox("w1");
    assert!(
        !drained
            .iter()
            .any(|m| matches!(m, ControlMessage::DispatchStage { query_id, .. } if *query_id == QueryId(1))),
        "queued DispatchStage messages for cancelled query must be purged"
    );
    assert!(drained.iter().any(
        |m| matches!(m, ControlMessage::DispatchStage { query_id, .. } if *query_id == QueryId(2))
    ));
    assert!(drained.iter().any(
        |m| matches!(m, ControlMessage::CancelQuery { query_id, .. } if *query_id == QueryId(1))
    ));
}

#[test]
fn redispatch_keeps_failed_worker_in_query_nodes_for_cancel_propagation() {
    let coord = Coordinator::new();
    for id in ["w1", "w2", "w3"] {
        coord
            .register_worker(node(id, 2, 80, true, 450.0), 1_000)
            .unwrap();
    }
    let make_stage = |id: u64| bolt_distributed::QueryStage {
        stage_id: StageId(id),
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

    let qid = QueryId(501);
    // Stage 0 completes on w1 and w2.
    coord.dispatch_stage(qid, make_stage(0)).unwrap();
    let _ = coord.drain_outbox("w1");
    let _ = coord.drain_outbox("w2");
    coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w1".into(),
                partition: None,
            },
            1_010,
        )
        .unwrap();
    coord
        .handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: "w2".into(),
                partition: None,
            },
            1_011,
        )
        .unwrap();

    // Stage 1 is dispatched to w1 and w2; w2 stalls and Stage 1 is redispatched to w3.
    coord.dispatch_stage(qid, make_stage(1)).unwrap();
    let _ = coord.drain_outbox("w1");
    let _ = coord.drain_outbox("w2");
    let moved = coord.redispatch_failed_worker_stages("w2").unwrap();
    assert_eq!(moved, vec![(qid, StageId(1), "w3".to_string())]);

    // Cancelling the query must still notify w2 (alongside w1 and w3) so Stage 0 state is dropped.
    let ack = coord.cancel_query(qid, "user cancel");
    assert_eq!(
        ack,
        ControlResponse::CancelAck {
            query_id: qid,
            notified_nodes: vec!["w1".into(), "w2".into(), "w3".into()],
        }
    );
    assert!(coord
        .drain_outbox("w2")
        .iter()
        .any(|m| matches!(m, ControlMessage::CancelQuery { query_id, .. } if *query_id == qid)));
}

#[test]
fn validate_node_id_rejects_control_characters() {
    let coord = Coordinator::new();
    for bad_id in [
        "w1\0evil",
        "w1\nw2",
        "w1\rw2",
        "w1\tw2",
        "w1\x1b[31m",
        "w1\x7f",
    ] {
        assert!(
            matches!(
                coord.register_worker(node(bad_id, 1, 80, true, 450.0), 10),
                Err(bolt_core_spi::BoltError::InvalidArgument(_))
            ),
            "register_worker must reject control char in {bad_id:?}"
        );
        assert!(
            matches!(
                coord.heartbeat_with_token_and_epoch(bad_id, "tok", 0, 100, 10.0, 0, 10),
                Err(bolt_core_spi::BoltError::InvalidArgument(_))
            ),
            "heartbeat must reject control char in {bad_id:?}"
        );
        let stage = bolt_distributed::QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("t"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec![bad_id.into()],
            estimated_cost: 1.0,
        };
        assert!(
            matches!(
                bolt_distributed::QueryStage::from_json_bytes(&stage.to_json_bytes().unwrap()),
                Err(bolt_core_spi::BoltError::InvalidArgument(_))
            ),
            "QueryStage::from_json_bytes must reject control char in {bad_id:?}"
        );
    }
}

#[test]
fn coordinator_auth_errors_are_unified_and_reregister_accepts_staged_token() {
    let coord = Coordinator::new();
    let w1 = node("w1", 1, 80, true, 450.0);
    coord
        .register_worker_with_token(w1.clone(), "tok-v1", 100)
        .unwrap();

    let hb = |id: &str| ControlMessage::Heartbeat {
        node_id: id.into(),
        free_vram_bytes: 1_000,
        sm_utilization_pct: 10.0,
        active_stages: 0,
    };

    let err_wrong_tok = coord
        .handle_authenticated_message("w1", "wrong-tok", hb("w1"), 110)
        .unwrap_err();
    let err_unknown_same_id = format!("{err_wrong_tok}");
    let err_unknown = coord
        .handle_authenticated_message("w-missing", "wrong-tok", hb("w-missing"), 110)
        .unwrap_err();
    assert!(matches!(
        err_wrong_tok,
        bolt_core_spi::BoltError::SecurityViolation(_)
    ));
    assert!(matches!(
        err_unknown,
        bolt_core_spi::BoltError::SecurityViolation(_)
    ));
    assert_eq!(
        err_unknown_same_id.replace("'w1'", "'<id>'"),
        format!("{err_unknown}").replace("'w-missing'", "'<id>'"),
        "unknown worker and wrong token must produce indistinguishable auth failure messages"
    );

    // Stage rotation: v1 active, v2 staged. Re-registering with v2 must succeed without
    // prematurely revoking v1 or breaking commit_token_rotation.
    coord.rotate_worker_token("w1", "tok-v2").unwrap();
    coord
        .register_worker_with_token(w1.clone(), "tok-v2", 120)
        .unwrap();
    assert!(matches!(
        coord.register_worker_with_token(w1, "tok-v3", 130),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(coord
        .handle_authenticated_message("w1", "tok-v1", hb("w1"), 130)
        .is_ok());
    assert!(coord
        .handle_authenticated_message("w1", "tok-v2", hb("w1"), 140)
        .is_ok());

    coord.commit_token_rotation("w1").unwrap();
    assert!(matches!(
        coord.handle_authenticated_message("w1", "tok-v1", hb("w1"), 150),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(coord
        .handle_authenticated_message("w1", "tok-v2", hb("w1"), 160)
        .is_ok());
}

#[test]
fn unepoched_heartbeat_cannot_resurrect_fenced_worker() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 1, 100)
        .unwrap();
    assert_eq!(coord.mark_stale_workers(2_000, 500), vec!["w1".to_string()]);
    let ack = coord
        .handle_message(
            ControlMessage::Heartbeat {
                node_id: "w1".into(),
                free_vram_bytes: 123,
                sm_utilization_pct: 5.0,
                active_stages: 0,
            },
            2_100,
        )
        .unwrap();
    assert_eq!(
        ack,
        ControlResponse::HeartbeatAck {
            node_id: "w1".into(),
            cancelled_queries: Vec::new(),
        }
    );
    let w1 = coord.workers().into_iter().next().unwrap();
    assert!(
        !w1.healthy,
        "un-epoched heartbeat must not resurrect fenced worker"
    );
    assert_ne!(w1.free_vram_bytes, 123);

    // Same invariant holds for authenticated token+epoch workers.
    let auth_coord = Coordinator::new();
    auth_coord
        .register_worker_with_token_and_epoch(node("w2", 1, 80, true, 450.0), "tok-w2", 3, 100)
        .unwrap();
    assert_eq!(
        auth_coord.mark_stale_workers(2_000, 500),
        vec!["w2".to_string()]
    );
    let auth_ack = auth_coord
        .handle_authenticated_message(
            "w2",
            "tok-w2",
            ControlMessage::Heartbeat {
                node_id: "w2".into(),
                free_vram_bytes: 456,
                sm_utilization_pct: 7.0,
                active_stages: 1,
            },
            2_100,
        )
        .unwrap();
    assert_eq!(
        auth_ack,
        ControlResponse::HeartbeatAck {
            node_id: "w2".into(),
            cancelled_queries: Vec::new(),
        }
    );
    let w2 = auth_coord.workers().into_iter().next().unwrap();
    assert!(
        !w2.healthy,
        "un-epoched authenticated heartbeat must not resurrect fenced worker"
    );
    assert_ne!(w2.free_vram_bytes, 456);
}

#[test]
fn dispatch_stage_rejects_duplicate_target_nodes() {
    let coord = Coordinator::new();
    coord
        .register_worker(node("w1", 1, 80, true, 450.0), 10)
        .unwrap();
    let dup_stage = std::sync::Arc::new(bolt_distributed::QueryStage {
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
    });
    assert!(matches!(
        coord.dispatch_stage(QueryId(1), dup_stage),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(coord.drain_outbox("w1").is_empty());
}

#[test]
fn reject_attaching_first_token_to_existing_unauthenticated_worker_once_auth_required() {
    let coord = Coordinator::new();
    let w1 = node("w1", 1, 80, true, 450.0);
    let w2 = node("w2", 1, 80, true, 450.0);

    // w1 registered before auth was latched on.
    coord.register_worker(w1.clone(), 100).unwrap();
    // w2 latches require_auth = true.
    coord.register_worker_with_token(w2, "tok-w2", 100).unwrap();

    // Attaching a first-time token to already-registered unauthenticated w1 must fail.
    assert!(matches!(
        coord.register_worker_with_token(w1.clone(), "tok-hijack", 110),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // After explicit unregister, re-registering w1 with a token succeeds.
    assert!(coord.unregister_worker("w1"));
    coord
        .register_worker_with_token(w1, "tok-w1", 120)
        .expect("re-registering with token after unregister should succeed");
}

#[test]
fn redispatch_updates_queued_dispatch_stage_in_surviving_target_outbox() {
    use std::sync::Arc;

    let coord = Coordinator::new();
    for id in ["w1", "w2", "w3"] {
        coord
            .register_worker(node(id, 2, 80, true, 450.0), 1_000)
            .unwrap();
    }

    let stage = Arc::new(bolt_distributed::QueryStage {
        stage_id: StageId(0),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: vec!["w1".into(), "w2".into()],
        estimated_cost: 1.0,
    });
    let qid = QueryId(777);
    coord.dispatch_stage(qid, stage).unwrap();
    // Do NOT drain w1's outbox before redispatch so the stale DispatchStage is still queued.

    let moved = coord.redispatch_failed_worker_stages("w2").unwrap();
    assert_eq!(moved, vec![(qid, StageId(0), "w3".to_string())]);

    let extract = |id: &str| {
        let msgs = coord.drain_outbox(id);
        assert_eq!(msgs.len(), 1, "expected 1 DispatchStage for {id}");
        match &msgs[0] {
            ControlMessage::DispatchStage { stage, .. } => Arc::clone(stage),
            other => panic!("expected DispatchStage for {id}, got {other:?}"),
        }
    };
    let s1 = extract("w1");
    let s3 = extract("w3");
    assert!(
        Arc::ptr_eq(&s1, &s3),
        "survivor and replacement must share updated Arc<QueryStage>"
    );
    assert!(s1.target_nodes.contains(&"w3".to_string()));
    assert!(!s1.target_nodes.contains(&"w2".to_string()));
    assert!(coord.drain_outbox("w2").is_empty());
}

#[test]
fn redispatched_worker_cannot_resurrect_with_same_timestamp_and_epoch() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 3, 1_000)
        .unwrap();
    coord
        .register_worker_with_epoch(node("w2", 2, 80, true, 450.0), 3, 1_000)
        .unwrap();

    // Redispatch with no active stages still marks w1 unhealthy.
    assert!(coord
        .redispatch_failed_worker_stages("w1")
        .unwrap()
        .is_empty());
    let w1 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w1")
        .unwrap();
    assert!(!w1.healthy);

    // Same timestamp (1_000) and same epoch (3) must NOT resurrect w1.
    coord
        .heartbeat_with_epoch("w1", 3, 500, 10.0, 0, 1_000)
        .unwrap();
    let w1 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w1")
        .unwrap();
    assert!(
        !w1.healthy,
        "same ts & epoch heartbeat must not resurrect redispatched worker"
    );

    // Strictly newer timestamp (1_001) with same epoch resurrects w1.
    coord
        .heartbeat_with_epoch("w1", 3, 600, 12.0, 0, 1_001)
        .unwrap();
    let w1 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w1")
        .unwrap();
    assert!(w1.healthy);
    assert_eq!(w1.free_vram_bytes, 600);

    // Higher epoch at the same timestamp also resurrects a redispatched worker.
    assert!(coord
        .redispatch_failed_worker_stages("w2")
        .unwrap()
        .is_empty());
    coord
        .heartbeat_with_epoch("w2", 3, 700, 10.0, 0, 1_000)
        .unwrap();
    assert!(
        !coord
            .workers()
            .into_iter()
            .find(|w| w.node.node_id == "w2")
            .unwrap()
            .healthy,
        "same ts & epoch heartbeat must not resurrect w2"
    );
    coord
        .heartbeat_with_epoch("w2", 4, 800, 10.0, 0, 1_000)
        .unwrap();
    let w2 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w2")
        .unwrap();
    assert!(w2.healthy);
    assert_eq!(w2.worker_epoch, 4);
    assert_eq!(w2.free_vram_bytes, 800);
}

#[test]
fn unepoched_reregistration_cannot_resurrect_fenced_unhealthy_worker() {
    let coord = Coordinator::new();
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 3, 1_000)
        .unwrap();

    // Case A: stale worker with positive lease epoch cannot be resurrected without an explicit epoch,
    // even at a strictly newer timestamp.
    assert_eq!(coord.mark_stale_workers(2_000, 500), vec!["w1".to_string()]);
    assert!(matches!(
        coord.register_worker(node("w1", 2, 80, true, 450.0), 2_100),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(
        !coord
            .workers()
            .into_iter()
            .find(|w| w.node.node_id == "w1")
            .unwrap()
            .healthy,
        "un-epoched re-registration must not resurrect stale epoched worker"
    );
    coord
        .register_worker_with_epoch(node("w1", 2, 80, true, 450.0), 3, 2_100)
        .unwrap();
    assert!(
        coord
            .workers()
            .into_iter()
            .find(|w| w.node.node_id == "w1")
            .unwrap()
            .healthy
    );

    // Case B: redispatched unhealthy worker with positive lease epoch also requires an explicit epoch
    // even at a strictly newer timestamp.
    assert!(coord
        .redispatch_failed_worker_stages("w1")
        .unwrap()
        .is_empty());
    assert!(matches!(
        coord.register_worker(node("w1", 2, 80, true, 450.0), 2_200),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(
        !coord
            .workers()
            .into_iter()
            .find(|w| w.node.node_id == "w1")
            .unwrap()
            .healthy
    );

    // Case C: healthy epoched worker metadata refresh without explicit epoch still succeeds
    // and preserves its existing epoch.
    coord
        .register_worker_with_epoch(node("w2", 2, 80, true, 450.0), 2, 2_200)
        .unwrap();
    coord
        .register_worker(node("w2", 2, 160, true, 450.0), 2_300)
        .unwrap();
    let w2 = coord
        .workers()
        .into_iter()
        .find(|w| w.node.node_id == "w2")
        .unwrap();
    assert!(w2.healthy);
    assert_eq!(w2.worker_epoch, 2);
    assert_eq!(w2.node.vram_bytes_per_gpu, 160 * 1024 * 1024 * 1024);
}

fn scan_stage(stage_id: u64, targets: &[&str]) -> bolt_distributed::QueryStage {
    bolt_distributed::QueryStage {
        stage_id: StageId(stage_id),
        plan: LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        },
        exchange: ExchangeKind::HashPartitionExchange,
        target_nodes: targets.iter().map(|t| t.to_string()).collect(),
        estimated_cost: 1.0,
    }
}

fn cluster_of(ids: &[&str]) -> Coordinator {
    let coord = Coordinator::new();
    for id in ids {
        coord
            .register_worker_with_epoch(node(id, 1, 80, true, 450.0), 1, 100)
            .unwrap();
    }
    coord
}

fn arrive(
    coord: &Coordinator,
    query_id: QueryId,
    stage_id: u64,
    node_id: &str,
) -> bolt_core_spi::BoltResult<ControlResponse> {
    coord.handle_message(
        ControlMessage::StageBarrier {
            query_id,
            stage_id: StageId(stage_id),
            node_id: node_id.into(),
            partition: None,
        },
        200,
    )
}

fn is_released(resp: &ControlResponse) -> bool {
    matches!(resp, ControlResponse::BarrierStatus { released: true, .. })
}

fn cancels(coord: &Coordinator, node_id: &str) -> Vec<QueryId> {
    coord
        .drain_outbox(node_id)
        .into_iter()
        .filter_map(|m| match m {
            ControlMessage::CancelQuery { query_id, .. } => Some(query_id),
            _ => None,
        })
        .collect()
}

#[test]
fn released_barrier_answers_every_target_again_until_the_query_ends() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2"]))
        .unwrap();
    assert!(!is_released(&arrive(&coord, qid, 0, "w1").unwrap()));
    assert!(is_released(&arrive(&coord, qid, 0, "w2").unwrap()));
    // w1 learns it by asking again; w2 may retry after a lost reply.
    let again = arrive(&coord, qid, 0, "w1").unwrap();
    assert_eq!(again, arrive(&coord, qid, 0, "w2").unwrap());
    assert!(is_released(&again));
    assert!(matches!(
        arrive(&coord, qid, 0, "w3"),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    coord.complete_query(qid);
    assert!(matches!(
        arrive(&coord, qid, 0, "w1"),
        Err(bolt_core_spi::BoltError::NotFound(_))
    ));
}

#[test]
fn worker_restart_with_higher_epoch_cancels_its_queries() {
    let by_registration = |coord: &Coordinator| {
        coord
            .register_worker_with_epoch(node("w1", 1, 80, true, 450.0), 2, 200)
            .unwrap();
    };
    let by_heartbeat = |coord: &Coordinator| {
        coord
            .heartbeat_with_epoch("w1", 2, 1_000, 0.0, 0, 200)
            .unwrap();
    };
    for restart in [&by_registration as &dyn Fn(&Coordinator), &by_heartbeat] {
        let coord = cluster_of(&["w1", "w2"]);
        let (active, finished, other) = (QueryId(1), QueryId(2), QueryId(3));
        coord
            .dispatch_stage(active, scan_stage(0, &["w1", "w2"]))
            .unwrap();
        coord
            .dispatch_stage(finished, scan_stage(0, &["w1"]))
            .unwrap();
        coord.dispatch_stage(other, scan_stage(0, &["w2"])).unwrap();
        arrive(&coord, finished, 0, "w1").unwrap();
        let _ = coord.drain_outbox("w1");
        let _ = coord.drain_outbox("w2");

        // Same epoch is only a refresh.
        coord
            .register_worker_with_epoch(node("w1", 1, 80, true, 450.0), 1, 150)
            .unwrap();
        assert!(!coord.is_cancelled(active));

        restart(&coord);
        assert!(coord.is_cancelled(active));
        assert!(
            coord.is_cancelled(finished),
            "its stage output died with the worker"
        );
        assert!(!coord.is_cancelled(other));
        assert_eq!(cancels(&coord, "w2"), vec![active]);
        assert!(matches!(
            coord.dispatch_stage(active, scan_stage(1, &["w2"])),
            Err(bolt_core_spi::BoltError::Conflict(_))
        ));
    }
}

#[test]
fn unregister_cancels_queries_whose_finished_output_lived_on_the_worker() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let (lost, moved, done) = (QueryId(1), QueryId(2), QueryId(3));
    for qid in [lost, done] {
        coord
            .dispatch_stage(qid, scan_stage(0, &["w1", "w2"]))
            .unwrap();
        arrive(&coord, qid, 0, "w1").unwrap();
        arrive(&coord, qid, 0, "w2").unwrap();
    }
    coord.complete_query(done);
    coord
        .dispatch_stage(moved, scan_stage(0, &["w1", "w2"]))
        .unwrap();
    coord.redispatch_failed_worker_stages("w1").unwrap();
    let _ = coord.drain_outbox("w2");

    assert!(coord.unregister_worker("w1"));
    assert!(coord.is_cancelled(lost));
    assert_eq!(cancels(&coord, "w2"), vec![lost]);
    assert!(!coord.is_cancelled(moved), "nothing of it is left on w1");
    assert!(!coord.is_cancelled(done));
}

#[test]
fn redispatch_resends_the_stage_to_peers_that_already_collected_it() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2"]))
        .unwrap();
    assert_eq!(coord.drain_outbox("w1").len(), 1);

    coord.redispatch_failed_worker_stages("w2").unwrap();
    for id in ["w1", "w3"] {
        match coord.drain_outbox(id).as_slice() {
            [ControlMessage::DispatchStage { stage, .. }] => {
                assert_eq!(stage.target_nodes, ["w1", "w3"], "stale peer list on {id}");
            }
            other => panic!("expected one DispatchStage on {id}, got {other:?}"),
        }
    }
    assert!(coord.drain_outbox("w2").is_empty());
}

#[test]
fn survivor_takes_a_second_partition_when_no_spare_worker_exists() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2", "w3"]))
        .unwrap();
    arrive(&coord, qid, 0, "w1").unwrap();

    let moved = coord.redispatch_failed_worker_stages("w2").unwrap();
    assert_eq!(moved, vec![(qid, StageId(0), "w1".to_string())]);
    match coord.drain_outbox("w1").as_slice() {
        [ControlMessage::DispatchStage { stage, .. }] => {
            assert_eq!(stage.target_nodes, ["w1", "w1", "w3"]);
        }
        other => panic!("expected one DispatchStage, got {other:?}"),
    }

    let arrive_partition = |node_id: &str, partition| {
        coord.handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: node_id.into(),
                partition,
            },
            200,
        )
    };
    // A late retry of w1's first arrival must not count as its second partition.
    assert!(matches!(
        arrive_partition("w1", None),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(matches!(
        arrive_partition("w1", Some(2)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(!is_released(&arrive_partition("w1", Some(0)).unwrap()));
    assert!(!is_released(&arrive_partition("w3", None).unwrap()));
    let last = arrive_partition("w1", Some(1)).unwrap();
    assert!(
        matches!(
            last,
            ControlResponse::BarrierStatus {
                arrived: 3,
                expected: 3,
                released: true,
                ..
            }
        ),
        "{last:?}"
    );
}

#[test]
fn both_partitions_of_a_failed_worker_are_spread_over_the_survivors() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2", "w3"]))
        .unwrap();
    coord.redispatch_failed_worker_stages("w2").unwrap(); // w1 now runs partitions 0 and 1
    coord
        .register_worker_with_epoch(node("w4", 1, 80, true, 450.0), 1, 100)
        .unwrap();
    let moved = coord.redispatch_failed_worker_stages("w1").unwrap();
    assert_eq!(
        moved,
        vec![
            (qid, StageId(0), "w4".to_string()),
            (qid, StageId(0), "w3".to_string())
        ]
    );
}

#[test]
fn stage_barrier_without_partition_still_decodes() {
    let msg: ControlMessage =
        serde_json::from_str(r#"{"StageBarrier":{"query_id":1,"stage_id":0,"node_id":"w1"}}"#)
            .unwrap();
    assert!(matches!(
        msg,
        ControlMessage::StageBarrier {
            partition: None,
            ..
        }
    ));
}

#[test]
fn outbox_messages_are_sent_again_until_acknowledged() {
    let coord = cluster_of(&["w1", "w2"]);
    coord
        .dispatch_stage(QueryId(1), scan_stage(0, &["w1"]))
        .unwrap();
    let first = coord.poll_outbox("w1", 0).unwrap();
    assert_eq!(first.messages.len(), 1);
    // The reply was lost: the worker still knows only 0.
    assert_eq!(coord.poll_outbox("w1", 0).unwrap(), first);

    // A message queued after the lost reply is not confirmed by acknowledging the first batch.
    coord
        .dispatch_stage(QueryId(2), scan_stage(0, &["w1"]))
        .unwrap();
    coord.cancel_query(QueryId(1), "stop");
    let second = coord.poll_outbox("w1", first.last_seq).unwrap();
    assert!(matches!(
        second.messages.as_slice(),
        [
            ControlMessage::CancelQuery {
                query_id: QueryId(1),
                ..
            },
            ControlMessage::DispatchStage {
                query_id: QueryId(2),
                ..
            }
        ]
    ));
    let done = coord.poll_outbox("w1", second.last_seq).unwrap();
    assert!(done.messages.is_empty());

    assert!(matches!(
        coord.poll_outbox("w1", done.last_seq + 1),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.poll_outbox("ghost", 0),
        Err(bolt_core_spi::BoltError::NotFound(_))
    ));
}

#[test]
fn released_stage_is_not_sent_again_and_a_redispatch_survives_an_old_ack() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord.dispatch_stage(qid, scan_stage(0, &["w1"])).unwrap();
    coord.poll_outbox("w1", 0).unwrap();
    arrive(&coord, qid, 0, "w1").unwrap();
    assert!(coord.poll_outbox("w1", 0).unwrap().messages.is_empty());

    coord
        .dispatch_stage(qid, scan_stage(1, &["w1", "w2"]))
        .unwrap();
    let old = coord.poll_outbox("w1", 0).unwrap();
    coord.redispatch_failed_worker_stages("w2").unwrap();
    // Confirming the old target list must not drop the new one.
    let new = coord.poll_outbox("w1", old.last_seq).unwrap();
    assert!(matches!(
        new.messages.as_slice(),
        [ControlMessage::DispatchStage { stage, .. }] if stage.target_nodes == ["w1", "w3"]
    ));
}

#[test]
fn poll_outbox_rejected_when_auth_required() {
    let coord = Coordinator::with_auth_required();
    let w1 = node("w1", 1, 80, true, 450.0);
    coord.register_worker_with_token(w1, "tok-w1", 100).unwrap();
    coord
        .dispatch_stage(QueryId(1), scan_stage(0, &["w1"]))
        .unwrap();
    assert!(matches!(
        coord.poll_outbox("w1", 0),
        Err(bolt_core_spi::BoltError::PermissionDenied(_))
    ));
    // Wrong token rejected, valid token succeeds.
    assert!(matches!(
        coord.poll_outbox_with_token("w1", "wrong-tok", 0),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    let batch = coord.poll_outbox_with_token("w1", "tok-w1", 0).unwrap();
    assert_eq!(batch.messages.len(), 1);
    let done = coord
        .poll_outbox_with_token("w1", "tok-w1", batch.last_seq)
        .unwrap();
    assert!(done.messages.is_empty());

    // Rotated token works during transition and old token stops working after commit.
    coord.rotate_worker_token("w1", "tok-w1-next").unwrap();
    assert!(coord
        .poll_outbox_with_token("w1", "tok-w1-next", done.last_seq)
        .is_ok());
    coord.commit_token_rotation("w1").unwrap();
    assert!(matches!(
        coord.poll_outbox_with_token("w1", "tok-w1", done.last_seq),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(coord
        .poll_outbox_with_token("w1", "tok-w1-next", done.last_seq)
        .is_ok());
}

#[test]
fn reject_attaching_first_token_to_existing_tokenless_worker_before_auth_latch() {
    let coord = Coordinator::new();
    let w1 = node("w1", 1, 80, true, 450.0);
    coord.register_worker(w1.clone(), 100).unwrap();
    // Even before any worker enables auth (require_auth == false), hijacking w1 must fail.
    assert!(matches!(
        coord.register_worker_with_token(w1.clone(), "tok-hijack", 110),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));
    assert!(coord.unregister_worker("w1"));
    coord
        .register_worker_with_token(w1, "tok-w1", 120)
        .expect("re-registering with token after unregister should succeed");
}

#[test]
fn register_worker_and_cancel_query_enforce_input_bounds() {
    use bolt_core_spi::DeviceId;

    let coord = Coordinator::new();
    // node_id > 1024 bytes rejected.
    let mut bad_id = node("w", 1, 80, true, 450.0);
    bad_id.node_id = "w".repeat(1025);
    assert!(matches!(
        coord.register_worker(bad_id, 100),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // endpoint > 2048 bytes rejected.
    let mut bad_ep = node("w-ep", 1, 80, true, 450.0);
    bad_ep.endpoint = "x".repeat(2049);
    assert!(matches!(
        coord.register_worker(bad_ep, 100),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Duplicate GPU IDs rejected.
    let mut dup_gpu = node("w-dup", 1, 80, true, 450.0);
    dup_gpu.gpus = vec![DeviceId(0), DeviceId(0)];
    assert!(matches!(
        coord.register_worker(dup_gpu, 100),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // gpus.len() > 1024 rejected.
    let mut many_gpus = node("w-many", 1, 80, true, 450.0);
    many_gpus.gpus = (0..1025).map(DeviceId).collect();
    assert!(matches!(
        coord.register_worker(many_gpus, 100),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));

    // Valid boundary worker accepts cancel reason and truncates > 4096 bytes on UTF-8 boundary.
    let ok_node = node("w-ok", 1, 80, true, 450.0);
    coord.register_worker(ok_node, 100).unwrap();
    coord
        .dispatch_stage(QueryId(77), scan_stage(0, &["w-ok"]))
        .unwrap();
    let long_reason = "é".repeat(3000); // 6000 UTF-8 bytes
    coord.cancel_query(QueryId(77), long_reason);
    let msgs = coord.drain_outbox("w-ok");
    assert_eq!(msgs.len(), 1);
    match &msgs[0] {
        ControlMessage::CancelQuery { reason, .. } => {
            assert!(reason.len() <= 4096, "reason len {} > 4096", reason.len());
            assert_eq!(reason.len(), 4096);
        }
        other => panic!("expected CancelQuery, got {other:?}"),
    }
}

#[test]
fn complete_query_purges_across_multiple_active_stages_and_workers() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    coord
        .dispatch_stage(QueryId(10), scan_stage(0, &["w1", "w2"]))
        .unwrap();
    coord
        .dispatch_stage(QueryId(10), scan_stage(1, &["w2", "w3"]))
        .unwrap();
    coord
        .dispatch_stage(QueryId(20), scan_stage(0, &["w1", "w3"]))
        .unwrap();
    coord.complete_query(QueryId(10));
    assert!(matches!(
        coord.drain_outbox("w1").as_slice(),
        [ControlMessage::DispatchStage {
            query_id: QueryId(20),
            ..
        }]
    ));
    assert!(coord.drain_outbox("w2").is_empty());
    assert!(matches!(
        coord.drain_outbox("w3").as_slice(),
        [ControlMessage::DispatchStage {
            query_id: QueryId(20),
            ..
        }]
    ));
}

#[test]
fn released_stage_barrier_retry_validates_partition() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    let send = |node_id: &str, partition| {
        coord.handle_message(
            ControlMessage::StageBarrier {
                query_id: qid,
                stage_id: StageId(0),
                node_id: node_id.into(),
                partition,
            },
            200,
        )
    };

    // Normal 2-worker stage released.
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2"]))
        .unwrap();
    assert!(!is_released(&send("w1", Some(0)).unwrap()));
    assert!(is_released(&send("w2", Some(1)).unwrap()));

    // Out-of-range and mismatched partition indices must be rejected on retry.
    assert!(matches!(
        send("w1", Some(999)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        send("w1", Some(1)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        send("w3", Some(0)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    // Valid retries succeed with released: true.
    for p in [None, Some(0)] {
        assert!(matches!(
            send("w1", p),
            Ok(ControlResponse::BarrierStatus {
                arrived: 2,
                expected: 2,
                released: true,
                ..
            })
        ));
    }

    // Redispatched stage where w1 owns partitions 0 and 1: retry must also validate ownership.
    let qid2 = QueryId(2);
    let send2 = |node_id: &str, partition| {
        coord.handle_message(
            ControlMessage::StageBarrier {
                query_id: qid2,
                stage_id: StageId(0),
                node_id: node_id.into(),
                partition,
            },
            210,
        )
    };
    coord
        .dispatch_stage(qid2, scan_stage(0, &["w1", "w2", "w3"]))
        .unwrap();
    coord.redispatch_failed_worker_stages("w2").unwrap(); // ["w1", "w1", "w3"]
    assert!(!is_released(&send2("w1", Some(0)).unwrap()));
    assert!(!is_released(&send2("w1", Some(1)).unwrap()));
    assert!(is_released(&send2("w3", Some(2)).unwrap()));

    assert!(matches!(
        send2("w1", None),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(matches!(
        send2("w1", Some(2)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        send2("w1", Some(999)),
        Err(bolt_core_spi::BoltError::InvalidArgument(_))
    ));
    assert!(is_released(&send2("w1", Some(1)).unwrap()));
}

#[test]
fn late_barrier_for_a_moved_partition_does_not_finish_another_one() {
    let coord = cluster_of(&["w1", "w2", "w3"]);
    let qid = QueryId(1);
    coord
        .dispatch_stage(qid, scan_stage(0, &["w1", "w2"]))
        .unwrap();
    // w1 stalls and loses partition 0 to w3, comes back, then takes partition 1 from w2.
    coord.redispatch_failed_worker_stages("w1").unwrap();
    coord
        .heartbeat_with_epoch("w1", 1, 1_000, 0.0, 0, 200)
        .unwrap();
    let moved = coord.redispatch_failed_worker_stages("w2").unwrap();
    assert_eq!(moved, vec![(qid, StageId(0), "w1".to_string())]);

    // This may still be the report for partition 0.
    assert!(matches!(
        arrive(&coord, qid, 0, "w1"),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    assert!(!is_released(&arrive(&coord, qid, 0, "w3").unwrap()));
    let named = ControlMessage::StageBarrier {
        query_id: qid,
        stage_id: StageId(0),
        node_id: "w1".into(),
        partition: Some(1),
    };
    assert!(is_released(&coord.handle_message(named, 200).unwrap()));
}
