// SPDX-License-Identifier: BUSL-1.1

use std::collections::BTreeMap;
use std::sync::Arc;

use bolt_core_spi::{BoltError, DeviceId, QueryId, StageId};
use bolt_ha::{
    GpuHealthSample, GpuHealthWatchdog, HealthVerdict, LineageRecoveryCoordinator, NodeRole,
    RaftCluster, RaftCommand, StageExecutionState, DEFAULT_POLL_INTERVAL_MS,
};

#[test]
fn raft_3_node_election_replication_and_failover() {
    let mut cluster = RaftCluster::new(3).expect("3-node cluster");
    assert_eq!(cluster.quorum_size(), 2);

    let term1 = cluster.elect_leader(1).expect("node 1 elected");
    assert_eq!(term1, 1);
    assert_eq!(cluster.leader_id(), Some(1));
    assert_eq!(cluster.node(1).unwrap().role(), NodeRole::Leader);
    assert_eq!(cluster.node(2).unwrap().role(), NodeRole::Follower);
    assert_eq!(cluster.node(3).unwrap().role(), NodeRole::Follower);

    let cmds = [
        RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "10.0.0.1:50051".into(),
        },
        RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "10.0.0.2:50051".into(),
        },
        RaftCommand::SetResourcePool {
            pool: "analytics".into(),
            weight: 4,
            max_vram_bytes: 80 * 1024 * 1024 * 1024,
        },
        RaftCommand::UpdateCatalogEntry {
            key: "db.orders".into(),
            value: "snap-42".into(),
        },
        RaftCommand::UpdateCacheTopology {
            key: "part-0".into(),
            nodes: vec!["w1".into(), "w2".into()],
        },
    ];
    for (i, cmd) in cmds.into_iter().enumerate() {
        let idx = cluster.propose(cmd).expect("propose succeeds");
        assert_eq!(idx, (i + 1) as u64);
    }

    // All replicas hold identical committed state.
    let expected = cluster.state().unwrap().clone();
    for id in 1..=3 {
        assert_eq!(cluster.node(id).unwrap().state(), &expected);
    }

    // Fail the leader and elect node 2 in a strictly higher term.
    cluster.fail_node(1).unwrap();
    assert_eq!(cluster.leader_id(), None);
    let term2 = cluster.elect_leader(2).expect("node 2 failover election");
    assert!(term2 > term1);
    assert_eq!(cluster.leader_id(), Some(2));

    let idx = cluster
        .propose(RaftCommand::RemoveNode {
            node_id: "w2".into(),
        })
        .expect("new leader commits");
    assert_eq!(idx, 6);
    assert!(!cluster.state().unwrap().nodes.contains_key("w2"));

    // Recover former leader; it steps down and catches up to the new state.
    cluster.recover_node(1).unwrap();
    let old_leader = cluster.node(1).unwrap();
    assert_eq!(old_leader.role(), NodeRole::Follower);
    assert_eq!(old_leader.current_term(), term2);
    assert_eq!(old_leader.state(), cluster.state().unwrap());
}

#[test]
fn raft_5_node_survives_two_failures_and_blocks_without_quorum() {
    let mut cluster = RaftCluster::new(5).expect("5-node cluster");
    assert_eq!(cluster.quorum_size(), 3);

    let term1 = cluster.elect_leader(1).expect("node 1 elected");
    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "t".into(),
            value: "v1".into(),
        })
        .unwrap();

    // Two failures still leave quorum (3/5).
    cluster.fail_node(1).unwrap();
    cluster.fail_node(2).unwrap();
    let term2 = cluster.elect_leader(3).expect("node 3 wins with 3/5 alive");
    assert!(term2 > term1);
    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "t".into(),
            value: "v2".into(),
        })
        .unwrap();
    assert_eq!(
        cluster.state().unwrap().catalog_entries.get("t"),
        Some(&"v2".to_string())
    );

    // Third failure drops cluster below quorum (2/5).
    cluster.fail_node(4).unwrap();
    let err = cluster.propose(RaftCommand::UpdateCatalogEntry {
        key: "t".into(),
        value: "v3".into(),
    });
    assert!(err.is_err());
    // Linearizable cluster.state() rejects reads without quorum; local state keeps committed v2.
    assert!(cluster.state().is_err());
    assert_eq!(
        cluster.node(3).unwrap().state().catalog_entries.get("t"),
        Some(&"v2".to_string())
    );

    cluster.fail_node(3).unwrap();
    assert!(cluster.elect_leader(5).is_err());
    assert_eq!(cluster.leader_id(), None);
}

#[test]
fn raft_validates_size_and_rejects_lagging_candidate() {
    assert!(RaftCluster::new(2).is_err());
    assert!(RaftCluster::new(4).is_err());

    let mut cluster = RaftCluster::new(3).unwrap();
    cluster.elect_leader(1).unwrap();
    cluster.fail_node(3).unwrap();
    cluster
        .propose(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();

    // Node 3 rejoins lagging behind {1, 2} and cannot steal leadership.
    cluster.fail_node(1).unwrap();
    cluster.recover_node(3).unwrap();
    assert!(cluster.elect_leader(3).is_err());

    // Up-to-date node 2 wins and brings node 3 up to date.
    cluster.elect_leader(2).unwrap();
    assert_eq!(cluster.node(3).unwrap().state(), cluster.state().unwrap());
}

#[test]
fn watchdog_detects_ecc_thermal_nvlink_and_fatal_xids() {
    let wd = GpuHealthWatchdog::new();
    assert_eq!(wd.poll_interval_ms(), DEFAULT_POLL_INTERVAL_MS);

    let healthy = GpuHealthSample {
        device: DeviceId(0),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 65,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert_eq!(wd.evaluate(&healthy), HealthVerdict::Healthy);

    let warm = GpuHealthSample {
        temp_celsius: 84,
        ..healthy.clone()
    };
    assert!(matches!(wd.evaluate(&warm), HealthVerdict::Warning(_)));

    let non_fatal_xid = GpuHealthSample {
        xid_code: Some(13),
        ..healthy.clone()
    };
    assert!(matches!(
        wd.evaluate(&non_fatal_xid),
        HealthVerdict::Warning(_)
    ));

    // Fatal conditions each trigger cordoning.
    let ecc = GpuHealthSample {
        device: DeviceId(1),
        ecc_uncorrectable_errors: 2,
        temp_celsius: 60,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert!(matches!(wd.evaluate(&ecc), HealthVerdict::Cordoned { .. }));
    assert!(wd.is_cordoned(DeviceId(1)));

    let hot = GpuHealthSample {
        device: DeviceId(2),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 92,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert!(matches!(wd.evaluate(&hot), HealthVerdict::Cordoned { .. }));

    let nvlink = GpuHealthSample {
        device: DeviceId(3),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 60,
        nvlink_down_lanes: 1,
        xid_code: None,
    };
    assert!(matches!(
        wd.evaluate(&nvlink),
        HealthVerdict::Cordoned { .. }
    ));

    for (idx, xid) in [31u32, 48, 79].into_iter().enumerate() {
        let dev = DeviceId(10 + idx as u32);
        let sample = GpuHealthSample {
            device: dev,
            ecc_uncorrectable_errors: 0,
            temp_celsius: 60,
            nvlink_down_lanes: 0,
            xid_code: Some(xid),
        };
        assert!(matches!(
            wd.evaluate(&sample),
            HealthVerdict::Cordoned { .. }
        ));
        assert!(wd.cordon_reason(dev).unwrap().contains(&xid.to_string()));
    }

    // Cordoned devices stay cordoned on healthy samples until explicitly uncordoned.
    let recovered = GpuHealthSample {
        device: DeviceId(1),
        ..healthy
    };
    assert!(matches!(
        wd.evaluate(&recovered),
        HealthVerdict::Cordoned { .. }
    ));
    assert!(wd.uncordon(DeviceId(1)));
    assert!(!wd.uncordon(DeviceId(1)));
    assert_eq!(wd.evaluate(&recovered), HealthVerdict::Healthy);
}

#[test]
fn lineage_recovery_retries_only_failed_partitions_and_completes() {
    let workers = vec![DeviceId(0), DeviceId(1), DeviceId(2)];
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(workers, Arc::clone(&wd));

    let qid = QueryId(42);
    let stage1 = StageId(1);
    let stage2 = StageId(2);
    let expected_shuffle = vec![
        "shuffle://q42/s1/p0".to_string(),
        "shuffle://q42/s1/p1".to_string(),
    ];
    coord.record_shuffle_outputs(qid, stage1, expected_shuffle.clone());

    // Inject a single Xid 48 fault on GPU 1 during its first partition execution.
    let mut injected = false;
    let mut run_counts: BTreeMap<u32, u32> = BTreeMap::new();
    let results = coord
        .execute_stage_with_recovery(qid, stage2, 4, &[stage1], |attempt| {
            *run_counts.entry(attempt.partition_id).or_insert(0) += 1;
            assert_eq!(attempt.upstream_shuffle_outputs, expected_shuffle);
            if !injected && attempt.assigned_device == DeviceId(1) {
                injected = true;
                let verdict = wd.evaluate(&GpuHealthSample {
                    device: DeviceId(1),
                    ecc_uncorrectable_errors: 0,
                    temp_celsius: 70,
                    nvlink_down_lanes: 0,
                    xid_code: Some(48),
                });
                let reason = match verdict {
                    HealthVerdict::Cordoned { reason } => reason,
                    other => panic!("expected cordon, got {other:?}"),
                };
                return Err((DeviceId(1), reason));
            }
            Ok(())
        })
        .expect("query completes transparently via stage retry");

    assert_eq!(results.len(), 4);
    assert!(coord.is_stage_completed(qid, stage2));
    assert!(coord.is_query_completed(qid));
    assert!(wd.is_cordoned(DeviceId(1)));

    // Partition 0 completed on first attempt and was never re-run.
    assert_eq!(run_counts.get(&0), Some(&1));
    assert_eq!(coord.attempts_for(qid, stage2, 0).len(), 1);

    // The faulted partition (1) ran twice: Failed on GPU 1, Completed on surviving worker.
    let p1_attempts = coord.attempts_for(qid, stage2, 1);
    assert_eq!(p1_attempts.len(), 2);
    assert_eq!(p1_attempts[0].assigned_device, DeviceId(1));
    assert_eq!(p1_attempts[0].state, StageExecutionState::Failed);
    assert_ne!(p1_attempts[1].assigned_device, DeviceId(1));
    assert_eq!(p1_attempts[1].state, StageExecutionState::Completed);
    assert_eq!(p1_attempts[1].upstream_shuffle_outputs, expected_shuffle);
}

#[test]
fn lineage_recovery_handle_worker_fault_skips_completed_partitions() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
    let qid = QueryId(7);
    let s1 = StageId(1);
    let s2 = StageId(2);
    coord.record_shuffle_outputs(qid, s1, vec!["shuffle://q7/s1/p0".into()]);

    let a0 = coord.schedule_partition(qid, s2, 0, &[s1]).unwrap();
    coord.complete_partition(qid, s2, 0).unwrap();
    let _a1 = coord.schedule_partition(qid, s2, 1, &[s1]).unwrap();

    let retries = coord
        .handle_worker_fault(qid, s2, &[0, 1], DeviceId(1), "ECC failure", &[s1])
        .unwrap();

    // Only partition 1 is retried; completed partition 0 keeps a single attempt.
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].partition_id, 1);
    assert_eq!(retries[0].attempt, 2);
    assert_eq!(retries[0].assigned_device, a0.assigned_device);
    assert_eq!(coord.attempts_for(qid, s2, 0).len(), 1);
    assert_eq!(
        retries[0].upstream_shuffle_outputs,
        vec!["shuffle://q7/s1/p0".to_string()]
    );
}

#[test]
fn lineage_recovery_fails_cleanly_when_all_workers_exhausted() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord =
        LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd));

    let err = coord
        .execute_stage_with_recovery(QueryId(99), StageId(1), 2, &[], |attempt| {
            Err((attempt.assigned_device, "Xid 79 fallen off the bus".into()))
        })
        .expect_err("must fail cleanly with zero healthy workers");

    assert!(matches!(err, BoltError::HardwareFault { .. }));
    assert!(wd.is_cordoned(DeviceId(0)));
    assert!(wd.is_cordoned(DeviceId(1)));
    assert!(coord.healthy_workers().is_empty());
}

#[test]
fn raft_rule5_safety_and_recovery_retry_cap_and_watchdog_root_cause() {
    use bolt_ha::{LogEntry, RaftNode};

    // 1. Raft Figure 2 Rule 5: heartbeat with prev_log_index=1 must NOT commit stale entries 2..3.
    let mut follower = RaftNode::new(2);
    assert!(!follower.become_leader()); // Only a Candidate can become Leader.
    follower.start_election();
    assert!(follower.become_leader());
    follower
        .append_leader_entry(RaftCommand::RemoveNode {
            node_id: "a".into(),
        })
        .unwrap();
    follower
        .append_leader_entry(RaftCommand::RemoveNode {
            node_id: "b".into(),
        })
        .unwrap();
    follower
        .append_leader_entry(RaftCommand::RemoveNode {
            node_id: "c".into(),
        })
        .unwrap();
    // Simulate Term-2 leader sending empty heartbeat at prev_log_index=1, leader_commit=3.
    assert!(follower.append_entries(2, 1, 1, &[], 3));
    assert_eq!(follower.commit_index(), 1);
    // Non-contiguous or committed-log truncation rejected.
    let bad_trunc = LogEntry {
        index: 1,
        term: 99,
        command: RaftCommand::RemoveNode {
            node_id: "x".into(),
        },
    };
    assert!(!follower.append_entries(99, 0, 0, &[bad_trunc], 1));

    // 2. Recovery retry cap terminates even when healthy workers remain.
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(
        vec![
            DeviceId(0),
            DeviceId(1),
            DeviceId(2),
            DeviceId(3),
            DeviceId(4),
        ],
        Arc::clone(&wd),
    )
    .with_max_retries(3);
    let err = coord
        .execute_stage_with_recovery(QueryId(100), StageId(1), 1, &[], |attempt| {
            Err((attempt.assigned_device, "persistent kernel fault".into()))
        })
        .unwrap_err();
    assert!(matches!(err, BoltError::HardwareFault { .. }));
    assert!(!coord.healthy_workers().is_empty());

    // 3. Watchdog preserves original Xid 79 root cause across subsequent thermal faults.
    wd.evaluate(&GpuHealthSample {
        device: DeviceId(5),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 60,
        nvlink_down_lanes: 0,
        xid_code: Some(79),
    });
    wd.evaluate(&GpuHealthSample {
        device: DeviceId(5),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 99,
        nvlink_down_lanes: 0,
        xid_code: None,
    });
    assert!(wd.cordon_reason(DeviceId(5)).unwrap().contains("Xid 79"));
}

#[test]
fn raft_section_542_advance_commit_rejects_previous_term_and_non_leader() {
    use bolt_ha::RaftNode;

    let mut node = RaftNode::new(1);
    node.start_election(); // term 1
    assert!(node.become_leader());
    node.append_leader_entry(RaftCommand::AddNode {
        node_id: "w1".into(),
        endpoint: "ep1".into(),
    })
    .unwrap();
    assert_eq!(node.log_term_at(1), Some(1));

    // Non-leader cannot advance_commit.
    node.step_down(1);
    node.advance_commit(1);
    assert_eq!(node.commit_index(), 0);

    // Re-elected in term 2: cannot directly commit a term-1 entry via advance_commit (Raft §5.4.2).
    node.start_election(); // term 2
    assert!(node.become_leader());
    node.advance_commit(1);
    assert_eq!(node.commit_index(), 0);
    assert!(node.state().nodes.is_empty());

    // Once a term-2 entry is appended, advancing to index 2 commits both 1 and 2.
    node.append_leader_entry(RaftCommand::AddNode {
        node_id: "w2".into(),
        endpoint: "ep2".into(),
    })
    .unwrap();
    node.advance_commit(2);
    assert_eq!(node.commit_index(), 2);
    assert_eq!(node.last_applied(), 2);
    assert_eq!(node.state().nodes.len(), 2);
}

#[test]
fn raft_atomic_append_entries_rollback_on_non_contiguous_batch() {
    use bolt_ha::{LogEntry, RaftNode};

    let mut node = RaftNode::new(1);
    node.start_election(); // term 1
    assert!(node.become_leader());
    node.append_leader_entry(RaftCommand::AddNode {
        node_id: "orig1".into(),
        endpoint: "ep1".into(),
    })
    .unwrap();
    node.append_leader_entry(RaftCommand::AddNode {
        node_id: "orig2".into(),
        endpoint: "ep2".into(),
    })
    .unwrap();
    let original_log = node.log().to_vec();

    // First entry conflicts at index 1 (would truncate), second entry is non-contiguous (index 99).
    let bad_batch = vec![
        LogEntry {
            index: 1,
            term: 2,
            command: RaftCommand::RemoveNode {
                node_id: "orig1".into(),
            },
        },
        LogEntry {
            index: 99,
            term: 2,
            command: RaftCommand::RemoveNode {
                node_id: "orig2".into(),
            },
        },
    ];
    assert!(!node.append_entries(2, 0, 0, &bad_batch, 0));
    // Log must remain completely untouched (no partial truncation).
    assert_eq!(node.log(), original_log.as_slice());
}

#[test]
fn raft_losing_candidate_steps_down_even_on_equal_term() {
    let mut cluster = RaftCluster::new(3).unwrap();
    cluster.elect_leader(1).unwrap();
    cluster.fail_node(3).unwrap();
    cluster
        .propose(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();

    // Fail nodes 1 and 2 so node 3 is alone (no peer has a higher term, max_peer_term == term).
    cluster.fail_node(1).unwrap();
    cluster.fail_node(2).unwrap();
    cluster.recover_node(3).unwrap();
    assert!(cluster.elect_leader(3).is_err());
    assert_eq!(cluster.node(3).unwrap().role(), NodeRole::Follower);
}

#[test]
fn raft_wal_restart_recovery_and_snapshot_compaction() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("node1.wal");

    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open fresh WAL");
        node.start_election(); // term 1
        assert!(node.become_leader());
        for i in 1..=4 {
            node.append_leader_entry(RaftCommand::AddNode {
                node_id: format!("w{i}"),
                endpoint: format!("10.0.0.{i}:50051"),
            })
            .unwrap();
        }
        node.advance_commit(4);
        assert_eq!(node.last_applied(), 4);
        assert_eq!(node.log().len(), 4);

        // Compact entries 1..=3 into a snapshot, leaving entry 4 in the log.
        node.compact_snapshot(3).expect("compact snapshot");
        assert_eq!(node.snapshot_index(), 3);
        assert_eq!(node.snapshot_term(), 1);
        assert_eq!(node.log().len(), 1);
        assert_eq!(node.log()[0].index, 4);

        // Append one more entry after compaction.
        node.append_leader_entry(RaftCommand::UpdateCatalogEntry {
            key: "tbl".into(),
            value: "v1".into(),
        })
        .unwrap();
        assert_eq!(node.last_log_index(), 5);
    }

    // Reopen from WAL and verify term, vote, snapshot, state, and suffix log survived restart.
    let mut recovered = RaftNode::open_wal(1, &wal_path).expect("reopen WAL");
    assert_eq!(recovered.current_term(), 1);
    assert_eq!(recovered.voted_for(), Some(1));
    assert_eq!(recovered.snapshot_index(), 3);
    assert_eq!(recovered.snapshot_term(), 1);
    assert_eq!(recovered.commit_index(), 3);
    assert_eq!(recovered.last_applied(), 3);
    assert_eq!(recovered.state().nodes.len(), 3);
    assert!(!recovered.state().nodes.contains_key("w4"));
    assert_eq!(recovered.log().len(), 2);
    assert_eq!(recovered.log()[0].index, 4);
    assert_eq!(recovered.log()[1].index, 5);

    // Committing up to index 5 applies the recovered suffix entries cleanly.
    recovered.start_election(); // term 2
    assert!(recovered.become_leader());
    recovered
        .append_leader_entry(RaftCommand::RemoveNode {
            node_id: "w1".into(),
        })
        .unwrap();
    recovered.advance_commit(6);
    assert_eq!(recovered.last_applied(), 6);
    assert!(!recovered.state().nodes.contains_key("w1"));
    assert!(recovered.state().nodes.contains_key("w4"));
    assert_eq!(
        recovered.state().catalog_entries.get("tbl"),
        Some(&"v1".to_string())
    );
}

#[test]
fn recovery_does_not_burn_retry_on_queued_cordoned_partition_with_max_retries_1() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(
        vec![DeviceId(0), DeviceId(1), DeviceId(0)], // duplicate worker deduplicated
        Arc::clone(&wd),
    )
    .with_max_retries(1);
    assert_eq!(coord.healthy_workers(), vec![DeviceId(0), DeviceId(1)]);

    // 4 partitions scheduled round-robin: p0->d0, p1->d1, p2->d0, p3->d1.
    // p0 faults on d0 (cordons d0). p2 was queued on d0 and never ran; it must be
    // reassigned to d1 WITHOUT burning its 1 retry!
    let mut p0_faulted = false;
    let completed = coord
        .execute_stage_with_recovery(QueryId(1), StageId(1), 4, &[], |attempt| {
            if attempt.partition_id == 0 && !p0_faulted {
                p0_faulted = true;
                return Err((attempt.assigned_device, "Xid 48".into()));
            }
            Ok(())
        })
        .expect("stage completes without burning retries on queued p2");

    assert_eq!(completed.len(), 4);
    // p2 never ran on d0, so it has only 1 attempt (on d1), not a failed attempt 1.
    let p2_attempts = coord.attempts_for(QueryId(1), StageId(1), 2);
    assert_eq!(p2_attempts.len(), 1);
    assert_eq!(p2_attempts[0].assigned_device, DeviceId(1));
    assert_eq!(p2_attempts[0].state, StageExecutionState::Completed);
}

#[test]
fn recovery_handle_worker_fault_is_atomic_and_validates_ownership_and_completion() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord =
        LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
            .with_max_retries(1);
    let qid = QueryId(55);
    let s1 = StageId(1);

    // Stage completion respects registered partition count.
    coord.register_stage(qid, s1, 2);
    let a0 = coord.schedule_partition(qid, s1, 0, &[]).unwrap();
    assert_eq!(a0.assigned_device, DeviceId(0));
    // Reject duplicate concurrent Running schedule.
    assert!(matches!(
        coord.schedule_partition(qid, s1, 0, &[]),
        Err(BoltError::Conflict(_))
    ));
    let a1 = coord.schedule_partition(qid, s1, 1, &[]).unwrap();
    assert_eq!(a1.assigned_device, DeviceId(1));

    // Unknown partition in batch must fail atomically without mutating partition 0 or cordoning.
    let err = coord
        .handle_worker_fault(qid, s1, &[0, 999], DeviceId(0), "fault", &[])
        .unwrap_err();
    assert!(matches!(err, BoltError::NotFound(_)));
    assert_eq!(
        coord.attempts_for(qid, s1, 0)[0].state,
        StageExecutionState::Running
    );
    assert!(!wd.is_cordoned(DeviceId(0)));

    // Ownership mismatch (partition 1 is on DeviceId(1), not DeviceId(0)) must fail atomically.
    let err = coord
        .handle_worker_fault(qid, s1, &[0, 1], DeviceId(0), "fault", &[])
        .unwrap_err();
    assert!(matches!(err, BoltError::Conflict(_)));
    assert_eq!(
        coord.attempts_for(qid, s1, 0)[0].state,
        StageExecutionState::Running
    );
    assert!(!wd.is_cordoned(DeviceId(0)));

    // Completing only 1 of 2 registered partitions must NOT report stage/query completed.
    coord.complete_partition(qid, s1, 0).unwrap();
    assert!(!coord.is_stage_completed(qid, s1));
    assert!(!coord.is_query_completed(qid));
    coord.complete_partition(qid, s1, 1).unwrap();
    assert!(coord.is_stage_completed(qid, s1));
    assert!(coord.is_query_completed(qid));

    // Evicting the query clears all attempts and stage registrations.
    coord.evict_query(qid);
    assert!(coord.attempts_for(qid, s1, 0).is_empty());
    assert!(!coord.is_stage_completed(qid, s1));
}

#[test]
fn watchdog_combines_thermal_and_non_fatal_xid_warnings_and_expanded_fatal_xids() {
    let wd = GpuHealthWatchdog::new();

    // Combined thermal warning + non-fatal Xid must report BOTH.
    let combined = GpuHealthSample {
        device: DeviceId(0),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 85,
        nvlink_down_lanes: 0,
        xid_code: Some(13),
    };
    match wd.evaluate(&combined) {
        HealthVerdict::Warning(msg) => {
            assert!(msg.contains("thermal"), "missing thermal warning: {msg}");
            assert!(msg.contains("Xid 13"), "missing Xid warning: {msg}");
        }
        other => panic!("expected combined Warning, got {other:?}"),
    }

    // Expanded Ampere/Hopper fatal Xids (63, 64, 74, 94, 95) all cordon.
    for (idx, xid) in [63u32, 64, 74, 94, 95].into_iter().enumerate() {
        let dev = DeviceId(20 + idx as u32);
        let verdict = wd.evaluate(&GpuHealthSample {
            device: dev,
            ecc_uncorrectable_errors: 0,
            temp_celsius: 65,
            nvlink_down_lanes: 0,
            xid_code: Some(xid),
        });
        assert!(matches!(verdict, HealthVerdict::Cordoned { .. }));
        assert!(wd.is_cordoned(dev));
    }

    // remove_device clears both cordoned status and last_verdict.
    wd.remove_device(DeviceId(20));
    assert!(!wd.is_cordoned(DeviceId(20)));
    assert_eq!(wd.last_verdict(DeviceId(20)), None);
}

#[test]
fn raft_stale_term_at_snapshot_index_receives_snapshot_and_catches_up() {
    let mut cluster = RaftCluster::new(5).expect("5-node cluster");
    let term1 = cluster.elect_leader(1).expect("node 1 elected");
    cluster
        .propose(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();

    // Isolate {1, 5} so index 2 (term 1) is replicated to node 5 but never committed.
    for id in [2, 3, 4] {
        cluster.fail_node(id).unwrap();
    }
    assert!(cluster
        .propose(RaftCommand::AddNode {
            node_id: "stale".into(),
            endpoint: "ep-stale".into(),
        })
        .is_err());
    assert_eq!(cluster.node(5).unwrap().last_log_index(), 2);
    assert_eq!(cluster.node(5).unwrap().log_term_at(2), Some(term1));

    // Partition {1, 5}, elect node 2 in term 2, commit index 2 with term 2, and compact snapshot at 2.
    cluster.fail_node(1).unwrap();
    cluster.fail_node(5).unwrap();
    for id in [2, 3, 4] {
        cluster.recover_node(id).unwrap();
    }
    let term2 = cluster.elect_leader(2).expect("node 2 elected");
    assert!(term2 > term1);
    let idx2 = cluster
        .propose(RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "ep2".into(),
        })
        .unwrap();
    assert_eq!(idx2, 2);
    cluster.compact_node_snapshot(2, 2).expect("compact at 2");
    cluster
        .propose(RaftCommand::AddNode {
            node_id: "w3".into(),
            endpoint: "ep3".into(),
        })
        .unwrap();

    // Node 5 has last_log_index() == leader.snapshot_index() (2) with stale term 1 != 2.
    // Recovering it must install the snapshot and catch up to entry 3.
    cluster.recover_node(5).unwrap();
    let expected = cluster.state().unwrap().clone();
    let n5 = cluster.node(5).unwrap();
    assert_eq!(n5.snapshot_index(), 2);
    assert_eq!(n5.snapshot_term(), term2);
    assert_eq!(n5.last_log_index(), 3);
    assert_eq!(n5.state(), &expected);
    assert!(!n5.state().nodes.contains_key("stale"));
}

#[test]
fn raft_wal_replay_rejects_out_of_order_append_gap() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("gap.wal");
    let lines = [
        r#"{"Append":{"index":1,"term":1,"command":{"AddNode":{"node_id":"w1","endpoint":"ep1"}}}}"#,
        r#"{"Append":{"index":3,"term":1,"command":{"AddNode":{"node_id":"w3","endpoint":"ep3"}}}}"#,
    ];
    std::fs::write(&wal_path, lines.join("\n") + "\n").expect("write WAL");

    let err = RaftNode::open_wal(1, &wal_path).expect_err("WAL gap must be rejected");
    assert!(
        err.to_string().contains("non-contiguous"),
        "unexpected error: {err}"
    );
}

#[test]
fn raft_install_snapshot_does_not_rollback_committed_state() {
    use bolt_ha::{RaftClusterState, RaftNode};

    let mut node = RaftNode::new(1);
    node.start_election(); // term 1
    assert!(node.become_leader());
    for i in 1..=3 {
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: format!("w{i}"),
            endpoint: format!("10.0.0.{i}:50051"),
        })
        .unwrap();
    }
    node.advance_commit(3);
    assert_eq!(node.commit_index(), 3);
    assert_eq!(node.last_applied(), 3);
    assert_eq!(node.state().nodes.len(), 3);

    // Stale term is rejected.
    assert!(!node.install_snapshot(0, 5, 0, RaftClusterState::default()));

    // Snapshot at index <= commit_index must be ignored so committed state is never rolled back.
    let stale_state = RaftClusterState::default();
    assert!(node.install_snapshot(2, 2, 1, stale_state));
    assert_eq!(node.current_term(), 2);
    assert_eq!(node.role(), NodeRole::Follower);
    assert_eq!(node.commit_index(), 3);
    assert_eq!(node.last_applied(), 3);
    assert_eq!(node.snapshot_index(), 0);
    assert_eq!(node.state().nodes.len(), 3);
    assert!(node.state().nodes.contains_key("w3"));
}

#[test]
fn raft_append_entries_handles_follower_compacted_ahead_of_leader() {
    use bolt_ha::{LogEntry, RaftNode};

    let mut follower = RaftNode::new(2);
    follower.start_election(); // term 1
    assert!(follower.become_leader());
    for i in 1..=3 {
        follower
            .append_leader_entry(RaftCommand::AddNode {
                node_id: format!("w{i}"),
                endpoint: format!("10.0.0.{i}:50051"),
            })
            .unwrap();
    }
    follower.advance_commit(3);
    follower.compact_snapshot(3).expect("compact at 3");
    assert_eq!(follower.snapshot_index(), 3);
    assert!(follower.log().is_empty());

    // Leader sends an overlapping batch starting at prev_log_index = 1 (< snapshot_index 3)
    // and extending past snapshot_index with entries 4 and 5.
    let overlapping = vec![
        LogEntry {
            index: 2,
            term: 1,
            command: RaftCommand::AddNode {
                node_id: "w2".into(),
                endpoint: "10.0.0.2:50051".into(),
            },
        },
        LogEntry {
            index: 3,
            term: 1,
            command: RaftCommand::AddNode {
                node_id: "w3".into(),
                endpoint: "10.0.0.3:50051".into(),
            },
        },
        LogEntry {
            index: 4,
            term: 1,
            command: RaftCommand::AddNode {
                node_id: "w4".into(),
                endpoint: "10.0.0.4:50051".into(),
            },
        },
        LogEntry {
            index: 5,
            term: 1,
            command: RaftCommand::AddNode {
                node_id: "w5".into(),
                endpoint: "10.0.0.5:50051".into(),
            },
        },
    ];
    assert!(follower.append_entries(2, 1, 1, &overlapping, 5));
    assert_eq!(follower.log().len(), 2);
    assert_eq!(follower.log()[0].index, 4);
    assert_eq!(follower.log()[1].index, 5);
    assert_eq!(follower.commit_index(), 5);
    assert_eq!(follower.state().nodes.len(), 5);

    // Mismatched term at snapshot_index boundary must be rejected.
    let bad_boundary = vec![LogEntry {
        index: 3,
        term: 99,
        command: RaftCommand::RemoveNode {
            node_id: "w3".into(),
        },
    }];
    assert!(!follower.append_entries(2, 2, 1, &bad_boundary, 3));

    // Heartbeat strictly behind snapshot_index is accepted as a no-op.
    assert!(follower.append_entries(2, 1, 1, &[], 2));
    assert_eq!(follower.commit_index(), 5);

    // Invalid prev_log_term at index 0 is rejected.
    assert!(!follower.append_entries(2, 0, 99, &[], 0));
}

#[test]
fn raft_wal_truncate_replay_and_corrupt_json_rejection() {
    use bolt_ha::{LogEntry, RaftNode};

    let dir = tempfile::tempdir().expect("tempdir");
    let trunc_path = dir.path().join("trunc.wal");

    {
        let mut node = RaftNode::open_wal(1, &trunc_path).expect("open WAL");
        node.start_election(); // term 1
        assert!(node.become_leader());
        for i in 1..=3 {
            node.append_leader_entry(RaftCommand::AddNode {
                node_id: format!("orig{i}"),
                endpoint: format!("ep{i}"),
            })
            .unwrap();
        }
        // Term-2 leader overwrites uncommitted entries 2 and 3, writing Truncate + Append to WAL.
        let replacement = vec![
            LogEntry {
                index: 2,
                term: 2,
                command: RaftCommand::AddNode {
                    node_id: "new2".into(),
                    endpoint: "ep-new2".into(),
                },
            },
            LogEntry {
                index: 3,
                term: 2,
                command: RaftCommand::AddNode {
                    node_id: "new3".into(),
                    endpoint: "ep-new3".into(),
                },
            },
        ];
        assert!(node.append_entries(2, 1, 1, &replacement, 3));
        assert_eq!(node.log().len(), 3);
    }

    let recovered = RaftNode::open_wal(1, &trunc_path).expect("reopen after truncate");
    assert_eq!(recovered.current_term(), 2);
    assert_eq!(recovered.log().len(), 3);
    assert_eq!(recovered.log()[1].term, 2);
    assert_eq!(
        recovered.log()[1].command,
        RaftCommand::AddNode {
            node_id: "new2".into(),
            endpoint: "ep-new2".into(),
        }
    );
    assert_eq!(recovered.log()[2].term, 2);

    // Corrupt JSON line in WAL must return an error.
    let corrupt_path = dir.path().join("corrupt.wal");
    std::fs::write(&corrupt_path, "{not-valid-json\n").expect("write corrupt WAL");
    let err = RaftNode::open_wal(1, &corrupt_path).expect_err("corrupt WAL must fail");
    assert!(
        err.to_string().contains("corrupt WAL"),
        "unexpected error: {err}"
    );
}

#[test]
fn raft_cluster_edge_cases_and_accessors() {
    use bolt_ha::RaftNode;

    let mut cluster = RaftCluster::new(3).unwrap();
    assert_eq!(cluster.node_count(), 3);
    assert_eq!(cluster.alive_nodes(), vec![1, 2, 3]);
    assert!(cluster.is_alive(1));
    assert_eq!(cluster.node(1).unwrap().id(), 1);
    assert!(cluster.node(1).unwrap().snapshot_state().nodes.is_empty());

    // Error paths for unknown/unavailable nodes and missing leader.
    assert!(matches!(cluster.fail_node(99), Err(BoltError::NotFound(_))));
    assert!(matches!(
        cluster.recover_node(99),
        Err(BoltError::NotFound(_))
    ));
    assert!(matches!(
        cluster.elect_leader(99),
        Err(BoltError::NotFound(_))
    ));
    assert!(matches!(
        cluster.propose(RaftCommand::RemoveNode {
            node_id: "x".into()
        }),
        Err(BoltError::Conflict(_))
    ));

    cluster.fail_node(3).unwrap();
    assert!(!cluster.is_alive(3));
    assert!(matches!(
        cluster.elect_leader(3),
        Err(BoltError::Conflict(_))
    ));

    // Compact snapshot error when up_to_index > last_applied, and no-op when <= snapshot_index.
    cluster.elect_leader(1).unwrap();
    assert!(cluster.compact_node_snapshot(1, 5).is_err());
    cluster.compact_node_snapshot(1, 0).unwrap();

    // Standalone RaftNode error paths: follower append_leader_entry & stale RequestVote.
    let mut node = RaftNode::new(7);
    assert!(matches!(
        node.append_leader_entry(RaftCommand::RemoveNode {
            node_id: "x".into()
        }),
        Err(BoltError::Conflict(_))
    ));
    node.start_election(); // term 1
    assert!(!node.request_vote(0, 2, 0, 0));
}

#[test]
fn watchdog_with_thresholds_clamps_inverted_and_exposes_diagnostics() {
    let default_wd = GpuHealthWatchdog::default();
    assert_eq!(default_wd.poll_interval_ms(), DEFAULT_POLL_INTERVAL_MS);

    // Inverted thresholds (95, 80) clamp warning threshold to cordon threshold (80).
    let inverted = GpuHealthWatchdog::with_thresholds(95, 80);
    let below = GpuHealthSample {
        device: DeviceId(0),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 79,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert_eq!(inverted.evaluate(&below), HealthVerdict::Healthy);

    let at_cordon = GpuHealthSample {
        temp_celsius: 80,
        ..below
    };
    assert!(matches!(
        inverted.evaluate(&at_cordon),
        HealthVerdict::Cordoned { .. }
    ));
    assert_eq!(inverted.cordoned_devices().len(), 1);
    assert!(matches!(
        inverted.last_verdict(DeviceId(0)),
        Some(HealthVerdict::Cordoned { .. })
    ));

    // Custom ordered thresholds (70, 85).
    let custom = GpuHealthWatchdog::with_thresholds(70, 85);
    let warn_sample = GpuHealthSample {
        device: DeviceId(1),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 75,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert!(matches!(
        custom.evaluate(&warn_sample),
        HealthVerdict::Warning(_)
    ));
}

#[test]
fn recovery_error_cleanup_duplicate_fault_retry_cap_and_zero_partitions() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(
        vec![DeviceId(0), DeviceId(1), DeviceId(2)],
        Arc::clone(&wd),
    )
    .with_max_retries(1);
    assert!(Arc::ptr_eq(coord.watchdog(), &wd));
    assert!(coord.shuffle_outputs(QueryId(1), StageId(1)).is_empty());

    // 1. partition_count == 0 completes immediately with empty results.
    let empty = coord
        .execute_stage_with_recovery(QueryId(1), StageId(1), 0, &[], |_| {
            panic!("should not run any partitions")
        })
        .expect("zero-partition stage succeeds");
    assert!(empty.is_empty());
    assert!(coord.is_stage_completed(QueryId(1), StageId(1)));

    // 2. execute_stage_with_recovery marks ALL remaining Running partitions Failed on error.
    let qid = QueryId(2);
    let stage = StageId(1);
    let err = coord
        .execute_stage_with_recovery(qid, stage, 3, &[], |attempt| {
            Err((attempt.assigned_device, "fatal kernel fault".into()))
        })
        .expect_err("stage must fail after max retries");
    assert!(matches!(err, BoltError::HardwareFault { .. }));
    for pid in 0..3 {
        let attempts = coord.attempts_for(qid, stage, pid);
        assert!(!attempts.is_empty());
        assert_ne!(
            attempts.last().unwrap().state,
            StageExecutionState::Running,
            "partition {pid} remained wedged in Running"
        );
        assert_eq!(attempts.last().unwrap().state, StageExecutionState::Failed);
    }

    // 3. Duplicate handle_worker_fault on an already-Failed partition is rejected.
    let failed_dev = coord
        .attempts_for(qid, stage, 0)
        .last()
        .unwrap()
        .assigned_device;
    let dup_err = coord
        .handle_worker_fault(qid, stage, &[0], failed_dev, "duplicate fault", &[])
        .expect_err("already-Failed partition must be rejected");
    assert!(matches!(dup_err, BoltError::Conflict(_)));

    // 4. Unstarted queued attempt 2 is exempt, so p0 runs 1 remaining retry before direct
    // schedule_partition enforces max_retries_per_partition (1 initial + 1 retry = 2 started).
    wd.uncordon(DeviceId(0));
    wd.uncordon(DeviceId(1));
    wd.uncordon(DeviceId(2));
    assert_eq!(coord.attempts_for(qid, stage, 0).len(), 2);
    let retry = coord
        .schedule_partition(qid, stage, 0, &[])
        .expect("unstarted queued retry must not burn retry budget");
    assert_eq!(retry.attempt, 3);
    let retry_err = coord
        .handle_worker_fault(qid, stage, &[0], retry.assigned_device, "retry fault", &[])
        .expect_err("second actual execution hits max_retries");
    assert!(matches!(retry_err, BoltError::HardwareFault { .. }));
    wd.uncordon(retry.assigned_device);
    let cap_err = coord
        .schedule_partition(qid, stage, 0, &[])
        .expect_err("direct schedule_partition must enforce max_retries_per_partition");
    assert!(matches!(cap_err, BoltError::Conflict(_)));

    // 5. complete_partition error paths: unknown partition and already-Failed partition.
    assert!(matches!(
        coord.complete_partition(QueryId(999), StageId(1), 0),
        Err(BoltError::NotFound(_))
    ));
    assert!(matches!(
        coord.complete_partition(qid, stage, 0),
        Err(BoltError::Conflict(_))
    ));
}

#[test]
fn raft_append_leader_batch_group_commit_and_validation() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("batch.wal");

    let batch1 = vec![
        RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "10.0.0.1:50051".into(),
        },
        RaftCommand::SetResourcePool {
            pool: "analytics".into(),
            weight: 4,
            max_vram_bytes: 80 * 1024 * 1024 * 1024,
        },
        RaftCommand::UpdateCatalogEntry {
            key: "db.orders".into(),
            value: "v1".into(),
        },
    ];
    let batch2 = vec![
        RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "10.0.0.2:50051".into(),
        },
        RaftCommand::UpdateCacheTopology {
            key: "part-0".into(),
            nodes: vec!["w1".into(), "w2".into()],
        },
    ];

    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open fresh WAL");

        // Non-leader rejects both non-empty and empty batches.
        assert!(matches!(
            node.append_leader_batch(batch1.clone()),
            Err(BoltError::Conflict(_))
        ));
        assert!(matches!(
            node.append_leader_batch(Vec::new()),
            Err(BoltError::Conflict(_))
        ));

        node.start_election(); // term 1
        assert!(node.become_leader());

        // Empty batch on leader is a no-op.
        let empty = node
            .append_leader_batch(Vec::new())
            .expect("empty batch succeeds for leader");
        assert!(empty.is_empty());
        assert_eq!(node.last_log_index(), 0);

        // First group-commit batch gets contiguous indices 1..=3.
        let entries1 = node
            .append_leader_batch(batch1.clone())
            .expect("batch1 group-commit");
        assert_eq!(entries1.len(), 3);
        for (i, entry) in entries1.iter().enumerate() {
            assert_eq!(entry.index, (i + 1) as u64);
            assert_eq!(entry.term, 1);
            assert_eq!(entry.command, batch1[i]);
        }
        assert_eq!(node.last_log_index(), 3);

        // Second group-commit batch continues contiguously at 4..=5.
        let entries2 = node
            .append_leader_batch(batch2.clone())
            .expect("batch2 group-commit");
        assert_eq!(entries2.len(), 2);
        assert_eq!(entries2[0].index, 4);
        assert_eq!(entries2[1].index, 5);
        assert_eq!(node.last_log_index(), 5);
        assert_eq!(node.log().len(), 5);
    }

    // Reopen from WAL and verify all 5 group-committed entries survived durably.
    let mut recovered = RaftNode::open_wal(1, &wal_path).expect("reopen WAL");
    assert_eq!(recovered.current_term(), 1);
    assert_eq!(recovered.voted_for(), Some(1));
    assert_eq!(recovered.last_log_index(), 5);
    assert_eq!(recovered.log().len(), 5);

    let expected_cmds: Vec<RaftCommand> = batch1.into_iter().chain(batch2).collect();
    for (i, (entry, expected)) in recovered.log().iter().zip(&expected_cmds).enumerate() {
        assert_eq!(entry.index, (i + 1) as u64);
        assert_eq!(entry.term, 1);
        assert_eq!(&entry.command, expected);
    }

    // Committing recovered entries applies the full batch state cleanly.
    recovered.start_election(); // term 2
    assert!(recovered.become_leader());
    recovered
        .append_leader_batch(vec![RaftCommand::RemoveNode {
            node_id: "w2".into(),
        }])
        .expect("term-2 batch");
    recovered.advance_commit(6);
    assert_eq!(recovered.last_applied(), 6);
    assert!(recovered.state().nodes.contains_key("w1"));
    assert!(!recovered.state().nodes.contains_key("w2"));
    assert_eq!(
        recovered.state().catalog_entries.get("db.orders"),
        Some(&"v1".to_string())
    );
}

#[test]
fn raft_term_overflow_wal_zero_index_and_recovery_cordon_on_retry_cap() {
    use bolt_ha::RaftNode;

    // 1. start_election at u64::MAX must not panic or wrap term to 0.
    let mut node = RaftNode::new(1);
    node.step_down(u64::MAX);
    node.start_election();
    assert_eq!(node.current_term(), u64::MAX);
    assert_eq!(node.role(), NodeRole::Follower);

    // 2. WAL replay must reject invalid 0-based log index.
    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("zero_idx.wal");
    std::fs::write(
        &wal_path,
        "{\"Append\":{\"index\":0,\"term\":1,\"command\":{\"RemoveNode\":{\"node_id\":\"x\"}}}}\n",
    )
    .expect("write WAL");
    let err = RaftNode::open_wal(1, &wal_path).expect_err("index 0 must be rejected");
    assert!(
        err.to_string().contains("invalid log index 0"),
        "unexpected error: {err}"
    );

    // 3. handle_worker_fault cordons the faulted device even when max_retries_per_partition is hit.
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(
        vec![DeviceId(0), DeviceId(1), DeviceId(2)],
        Arc::clone(&wd),
    )
    .with_max_retries(1);
    let qid = QueryId(77);
    let s1 = StageId(1);
    let a1 = coord.schedule_partition(qid, s1, 0, &[]).unwrap();
    assert_eq!(a1.assigned_device, DeviceId(0));
    let retries = coord
        .handle_worker_fault(qid, s1, &[0], DeviceId(0), "Xid 48", &[])
        .unwrap();
    let retry_dev = retries[0].assigned_device;
    assert_ne!(retry_dev, DeviceId(0));

    // Final retry faults on retry_dev: must return HardwareFault AND cordon retry_dev.
    let err = coord
        .handle_worker_fault(qid, s1, &[0], retry_dev, "Xid 79", &[])
        .expect_err("retry cap exceeded");
    assert!(matches!(
        err,
        BoltError::HardwareFault { device, .. } if device == retry_dev.0
    ));
    assert!(
        wd.is_cordoned(retry_dev),
        "faulted device on final retry must be cordoned"
    );
}

#[test]
fn raft_propose_batch_and_voter_membership_changes() {
    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, RaftTransport, RequestVoteRequest,
        RequestVoteResponse,
    };

    // Compile-time check that RaftTransport is object-safe and exported.
    fn _assert_transport_object_safe(_: &dyn RaftTransport) {}
    let _rv_req = RequestVoteRequest {
        term: 1,
        candidate_id: 1,
        last_log_index: 0,
        last_log_term: 0,
    };
    let _rv_resp = RequestVoteResponse {
        term: 1,
        vote_granted: true,
    };
    let _ae_req = AppendEntriesRequest {
        term: 1,
        leader_id: 1,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    };
    let _ae_resp = AppendEntriesResponse {
        term: 1,
        success: true,
    };

    let mut cluster = RaftCluster::new(3).expect("3-node cluster");
    assert!(matches!(
        cluster.propose_batch(vec![RaftCommand::AddVoter { node_id: 4 }]),
        Err(BoltError::Conflict(_))
    ));

    cluster.elect_leader(1).expect("node 1 elected");
    assert!(cluster
        .propose_batch(Vec::new())
        .expect("empty batch succeeds")
        .is_empty());

    let indices = cluster
        .propose_batch(vec![
            RaftCommand::AddVoter { node_id: 4 },
            RaftCommand::UpdateCatalogEntry {
                key: "batch.k".into(),
                value: "v1".into(),
            },
        ])
        .expect("propose_batch commits");
    assert_eq!(indices, vec![1, 2]);

    for id in 1..=3 {
        let st = cluster.node(id).unwrap().state();
        assert_eq!(st.voters, [1, 2, 3, 4].into());
        assert_eq!(st.catalog_entries.get("batch.k"), Some(&"v1".to_string()));
    }

    let remove_indices = cluster
        .propose_batch(vec![RaftCommand::RemoveVoter { node_id: 4 }])
        .expect("remove voter commits");
    assert_eq!(remove_indices, vec![3]);
    for id in 1..=3 {
        let st = cluster.node(id).unwrap().state();
        assert!(!st.voters.contains(&4));
        assert!(st.voters.contains(&1));
    }

    // Losing quorum rejects propose_batch.
    cluster.fail_node(2).unwrap();
    cluster.fail_node(3).unwrap();
    assert!(matches!(
        cluster.propose_batch(vec![RaftCommand::AddVoter { node_id: 5 }]),
        Err(BoltError::Conflict(_))
    ));
}

#[test]
fn watchdog_fast_path_preserves_cordon_on_warning_and_fatal_samples() {
    let wd = GpuHealthWatchdog::new();
    let dev = DeviceId(7);

    let ecc = GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 1,
        temp_celsius: 60,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    let first = wd.evaluate(&ecc);
    assert!(matches!(first, HealthVerdict::Cordoned { ref reason } if reason.contains("ECC")));

    // Subsequent warning and fatal samples hit the read-lock fast path and preserve original reason.
    let warning = GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 0,
        temp_celsius: 85,
        nvlink_down_lanes: 0,
        xid_code: Some(13),
    };
    let fatal_thermal = GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 0,
        temp_celsius: 96,
        nvlink_down_lanes: 2,
        xid_code: Some(79),
    };
    assert_eq!(wd.evaluate(&warning), first);
    assert_eq!(wd.evaluate(&fatal_thermal), first);
    assert_eq!(wd.last_verdict(dev), Some(first));
}

#[test]
fn raft_replication_shares_arc_log_entries_across_peers() {
    use bolt_ha::{AppendEntriesRequest, RaftNode};

    let mut cluster = RaftCluster::new(3).expect("3-node cluster");
    cluster.elect_leader(1).expect("node 1 elected");

    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "db.shared".into(),
            value: "v1".into(),
        })
        .expect("propose single");
    cluster
        .propose_batch(vec![
            RaftCommand::AddNode {
                node_id: "w1".into(),
                endpoint: "10.0.0.1:9000".into(),
            },
            RaftCommand::UpdateCacheTopology {
                key: "part-0".into(),
                nodes: vec!["w1".into(), "w2".into()],
            },
        ])
        .expect("propose batch");

    let leader = cluster.node(1).expect("leader");
    assert_eq!(leader.log().len(), 3);
    for peer_id in [2, 3] {
        let follower = cluster.node(peer_id).expect("follower");
        assert_eq!(follower.log().len(), 3);
        for i in 0..3 {
            assert!(
                Arc::ptr_eq(&leader.log()[i], &follower.log()[i]),
                "entry {i} should share the same Arc<LogEntry> between leader and peer {peer_id}"
            );
        }
    }

    // Ergonomic RPC wrapper: handle_append_entries applies AppendEntriesRequest cleanly.
    let mut rpc_follower = RaftNode::new(9);
    let resp = rpc_follower.handle_append_entries(AppendEntriesRequest {
        term: leader.current_term(),
        leader_id: 1,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: leader.log().iter().map(|e| (**e).clone()).collect(),
        leader_commit: leader.commit_index(),
    });
    assert!(resp.success);
    assert_eq!(resp.term, leader.current_term());
    assert_eq!(rpc_follower.log().len(), 3);
    assert_eq!(
        rpc_follower.state().catalog_entries.get("db.shared"),
        Some(&"v1".to_string())
    );
}

#[test]
fn raft_rejects_future_term_entries_snapshots_and_wal_regressions() {
    use bolt_ha::{LogEntry, RaftClusterState, RaftNode};

    // 1. AppendEntries and install_snapshot must reject future terms (> RPC term)
    //    so a corrupt leader cannot poison last_log_term and stall elections.
    let mut node = RaftNode::new(1);
    let future_entry = LogEntry {
        index: 1,
        term: 99,
        command: RaftCommand::AddNode {
            node_id: "poison".into(),
            endpoint: "ep".into(),
        },
    };
    assert!(!node.append_entries(2, 0, 0, &[future_entry], 0));
    assert_eq!(node.current_term(), 0);
    assert!(node.log().is_empty());

    assert!(!node.install_snapshot(2, 5, 99, RaftClusterState::default()));
    assert_eq!(node.current_term(), 0);
    assert_eq!(node.snapshot_index(), 0);
    assert_eq!(node.snapshot_term(), 0);

    // 2. WAL replay rejects Meta term regression.
    let dir = tempfile::tempdir().expect("tempdir");
    let term_reg_path = dir.path().join("term_reg.wal");
    let term_lines = [
        r#"{"Meta":{"current_term":3,"voted_for":1}}"#,
        r#"{"Meta":{"current_term":2,"voted_for":2}}"#,
    ];
    std::fs::write(&term_reg_path, term_lines.join("\n") + "\n").expect("write WAL");
    let err = RaftNode::open_wal(1, &term_reg_path).expect_err("term regression must fail");
    assert!(err.to_string().contains("term regression"), "{err}");

    // 3. WAL replay rejects Truncate below snapshot_index.
    let trunc_path = dir.path().join("trunc_below_snap.wal");
    let trunc_lines = [
        r#"{"Snapshot":{"snapshot_index":5,"snapshot_term":2,"state":{"nodes":{},"resource_pools":{},"catalog_entries":{},"cache_topology":{},"voters":[]}}}"#,
        r#"{"Truncate":{"up_to_index":3}}"#,
    ];
    std::fs::write(&trunc_path, trunc_lines.join("\n") + "\n").expect("write WAL");
    let err = RaftNode::open_wal(1, &trunc_path).expect_err("truncate below snapshot must fail");
    assert!(err.to_string().contains("below snapshot_index"), "{err}");
}

#[test]
fn raft_wal_crc32_framing_bitflip_rejection_and_torn_tail_recovery() {
    use bolt_ha::{RaftNode, RaftWal};

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("crc.wal");

    // 1. WAL writes must use compact binary v1 framing:
    //    [b"BRW2" magic][u32 payload_len_le][tag+payload][u32 crc32_le].
    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open fresh WAL");
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "10.0.0.1:50051".into(),
        })
        .unwrap();
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "10.0.0.2:50051".into(),
        })
        .unwrap();
    }

    let raw = std::fs::read(&wal_path).expect("read WAL");
    assert!(!raw.is_empty());
    let mut pos = 0usize;
    let mut frame_count = 0usize;
    while pos < raw.len() {
        assert_eq!(
            &raw[pos..pos + 4],
            b"BRW2",
            "expected binary v2 magic at {pos}"
        );
        let payload_len =
            u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().expect("len bytes")) as usize;
        let frame_end = pos + 8 + payload_len + 4;
        assert!(frame_end <= raw.len(), "frame exceeds WAL length");
        pos = frame_end;
        frame_count += 1;
    }
    assert!(frame_count >= 3);

    // 2. Single bit-flip in a binary payload must be rejected by CRC32.
    let flipped_path = dir.path().join("flipped.wal");
    let mut flipped = raw.clone();
    let w1_pos = flipped
        .windows(2)
        .position(|w| w == b"w1")
        .expect("payload contains w1");
    flipped[w1_pos + 1] = b'9';
    std::fs::write(&flipped_path, &flipped).expect("write flipped WAL");
    let err = RaftNode::open_wal(1, &flipped_path).expect_err("bit-flip must fail CRC check");
    assert!(
        err.to_string().to_lowercase().contains("crc"),
        "expected CRC mismatch error, got: {err}"
    );
    // Torn-tail recovery must ALSO refuse mid-file CRC corruption.
    assert!(RaftWal::open_recovering_torn_tail(&flipped_path).is_err());

    // 3. Torn trailing binary frame is truncated cleanly by open_recovering_torn_tail.
    let torn_path = dir.path().join("torn.wal");
    let mut torn = raw.clone();
    torn.extend_from_slice(&[0x01, 0x20, 0x00, 0x00, 0x00, 0x02, 0x03]);
    std::fs::write(&torn_path, &torn).expect("write torn WAL");
    assert!(RaftNode::open_wal(1, &torn_path).is_err());
    drop(RaftWal::open_recovering_torn_tail(&torn_path).expect("recover torn tail"));
    let recovered = RaftNode::open_wal(1, &torn_path).expect("reopen after torn-tail recovery");
    assert_eq!(recovered.log().len(), 2);
    assert_eq!(recovered.current_term(), 1);
}

#[test]
fn recovery_guards_huge_partition_count_when_no_healthy_workers() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    wd.cordon(DeviceId(0), "down");
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], wd);

    // Without healthy workers, requesting a huge partition_count must fail cleanly
    // instead of attempting a multi-gigabyte VecDeque/Vec pre-allocation.
    let err = coord
        .execute_stage_with_recovery(QueryId(99), StageId(1), u32::MAX, &[], |_| Ok(()))
        .expect_err("must fail cleanly without allocating u32::MAX slots");
    assert!(
        err.to_string().contains("no healthy workers"),
        "unexpected error: {err}"
    );
}

#[test]
fn raft_pre_vote_prevents_term_bump_and_checks_log_freshness() {
    use bolt_ha::RaftNode;

    // 1. Standalone RaftNode::request_pre_vote never mutates term or voted_for.
    let mut node = RaftNode::new(1);
    node.start_election(); // term 1, voted_for = Some(1)
    assert!(node.become_leader());
    node.append_leader_entry(RaftCommand::AddNode {
        node_id: "w1".into(),
        endpoint: "ep1".into(),
    })
    .unwrap();
    let prev_term = node.current_term();
    let prev_vote = node.voted_for();

    // Reject stale next_term <= current_term.
    assert!(!node.request_pre_vote(1, 2, 1, 1));
    // Reject lagging log even with higher next_term.
    assert!(!node.request_pre_vote(2, 2, 0, 0));
    // Accept up-to-date log with strictly higher next_term.
    assert!(node.request_pre_vote(2, 2, 1, 1));
    // Term and voted_for must remain completely untouched.
    assert_eq!(node.current_term(), prev_term);
    assert_eq!(node.voted_for(), prev_vote);

    // 2. Partitioned node using elect_leader_with_pre_vote does not bump its term.
    let mut cluster = RaftCluster::new(3).expect("3-node cluster");
    let term1 = cluster.elect_leader(1).expect("node 1 elected");
    cluster.fail_node(3).unwrap();
    cluster
        .propose(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();

    // Isolate node 3 alone: pre-vote fails and node 3 stays at term1, Follower (no term bump).
    cluster.fail_node(1).unwrap();
    cluster.fail_node(2).unwrap();
    cluster.recover_node(3).unwrap();
    assert!(cluster.elect_leader_with_pre_vote(3).is_err());
    assert_eq!(cluster.node(3).unwrap().current_term(), term1);
    assert_eq!(cluster.node(3).unwrap().role(), NodeRole::Follower);

    // Recover {1, 2}; lagging node 3 fails pre-vote without bumping anyone's term.
    cluster.recover_node(1).unwrap();
    cluster.recover_node(2).unwrap();
    assert!(cluster.elect_leader_with_pre_vote(3).is_err());
    assert_eq!(cluster.node(1).unwrap().current_term(), term1);
    assert_eq!(cluster.node(2).unwrap().current_term(), term1);
    assert_eq!(cluster.node(3).unwrap().current_term(), term1);

    // Up-to-date node 2 wins pre-vote + election cleanly.
    let term2 = cluster
        .elect_leader_with_pre_vote(2)
        .expect("node 2 wins with pre-vote");
    assert_eq!(term2, term1 + 1);
    assert_eq!(cluster.leader_id(), Some(2));
}

#[test]
fn raft_dynamic_voter_quorum_updates_from_committed_membership() {
    let mut cluster = RaftCluster::new(5).expect("5-node cluster");
    assert_eq!(cluster.quorum_size(), 3);
    cluster.elect_leader(1).expect("node 1 elected");

    // Restrict committed voters to {1, 2, 3}: quorum drops from 3 to 2.
    for node_id in [5, 4] {
        cluster
            .propose(RaftCommand::RemoveVoter { node_id })
            .expect("shrink to a 3-voter group");
    }
    assert_eq!(cluster.quorum_size(), 2);

    // Failing non-voters {4, 5} and one voter {3} still leaves 2/3 voters alive.
    cluster.fail_node(4).unwrap();
    cluster.fail_node(5).unwrap();
    cluster.fail_node(3).unwrap();
    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "dyn".into(),
            value: "ok".into(),
        })
        .expect("2/3 voters still commit");

    // Failing a second voter leaves only 1/3 voters alive -> no quorum.
    cluster.fail_node(2).unwrap();
    assert!(cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "dyn".into(),
            value: "blocked".into(),
        })
        .is_err());

    // Recover non-voters 4 and 5: they do NOT satisfy voter quorum!
    cluster.recover_node(4).unwrap();
    cluster.recover_node(5).unwrap();
    assert!(cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "dyn".into(),
            value: "still-blocked".into(),
        })
        .is_err());
    assert!(cluster.elect_leader(4).is_err());
}

#[test]
fn raft_driver_schedules_pre_vote_election_and_heartbeats() {
    use bolt_ha::{AppendEntriesRequest, DriverAction, RaftDriver, RaftNode, RequestVoteResponse};

    let mut driver = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1);
    assert!(driver.tick().is_empty());
    assert!(driver.tick().is_empty());

    // 3rd tick reaches election timeout -> emits Pre-Vote without bumping term.
    let actions = driver.tick();
    assert_eq!(actions.len(), 1);
    assert_eq!(driver.node().current_term(), 0);
    let pre_vote_term = match &actions[0] {
        DriverAction::SendPreVote { targets, req } => {
            assert_eq!(targets, &vec![2, 3]);
            req.term
        }
        other => panic!("expected SendPreVote, got {other:?}"),
    };
    assert_eq!(pre_vote_term, 1);

    // Majority pre-vote transitions to Candidate and emits RequestVote.
    let vote_action = driver
        .step_pre_vote_responses(&[(
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )])
        .expect("should advance to RequestVote");
    assert_eq!(driver.node().role(), NodeRole::Candidate);
    assert_eq!(driver.node().current_term(), 1);
    assert!(matches!(vote_action, DriverAction::SendRequestVote { .. }));

    // Majority vote transitions to Leader and emits immediate heartbeat.
    let hb_actions = driver
        .step_vote_responses(&[(
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )])
        .expect("should become Leader");
    assert_eq!(driver.node().role(), NodeRole::Leader);
    assert!(matches!(hb_actions[0], DriverAction::SendHeartbeat { .. }));

    // Heartbeat interval = 1 tick emits heartbeat on next tick.
    assert!(matches!(
        driver.tick()[0],
        DriverAction::SendHeartbeat { .. }
    ));

    // Receiving valid AppendEntries steps leader down and resets election timer.
    let resp = driver.on_append_entries(AppendEntriesRequest {
        term: 2,
        leader_id: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(resp.success);
    assert_eq!(driver.node().role(), NodeRole::Follower);
    assert!(driver.tick().is_empty());
    assert!(driver.tick().is_empty());
    assert!(matches!(driver.tick()[0], DriverAction::SendPreVote { .. }));
}

#[test]
fn watchdog_thermal_warning_hysteresis_damps_flapping_but_cordons_fatal_immediately() {
    let wd = GpuHealthWatchdog::new().with_thermal_warning_samples(3);
    assert_eq!(wd.thermal_warning_samples(), 3);
    let dev = DeviceId(0);
    let cool = GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 0,
        temp_celsius: 65,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    let warm = GpuHealthSample {
        temp_celsius: 84,
        ..cool.clone()
    };

    // 2 warm samples then 1 cool sample resets streak: never warns.
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&cool), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);

    // 3rd consecutive warm sample emits thermal Warning.
    assert!(matches!(wd.evaluate(&warm), HealthVerdict::Warning(_)));

    // Cooling back down returns Healthy and resets the hysteresis counter.
    assert_eq!(wd.evaluate(&cool), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);

    // Fatal conditions still cordon IMMEDIATELY on the first sample.
    let ecc = GpuHealthSample {
        device: DeviceId(1),
        ecc_uncorrectable_errors: 1,
        ..cool.clone()
    };
    assert!(matches!(wd.evaluate(&ecc), HealthVerdict::Cordoned { .. }));

    let xid = GpuHealthSample {
        device: DeviceId(2),
        xid_code: Some(79),
        ..cool.clone()
    };
    assert!(matches!(wd.evaluate(&xid), HealthVerdict::Cordoned { .. }));

    let nvlink = GpuHealthSample {
        device: DeviceId(3),
        nvlink_down_lanes: 1,
        ..cool
    };
    assert!(matches!(
        wd.evaluate(&nvlink),
        HealthVerdict::Cordoned { .. }
    ));
}

#[test]
fn raft_driver_rejects_duplicate_unknown_and_stale_term_votes() {
    use bolt_ha::{RaftDriver, RaftNode, RequestVoteResponse};

    // Duplicate peer IDs in constructor must be deduplicated (3-node cluster, quorum = 2).
    let mut driver = RaftDriver::new(RaftNode::new(1), vec![2, 2, 3, 1], 3, 1);

    // Self-vote and unknown peer ID must not grant pre-vote quorum.
    let fake_pre = [
        (
            1,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
        (
            99,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
    ];
    assert!(driver.step_pre_vote_responses(&fake_pre).is_none());
    assert_eq!(driver.node().role(), NodeRole::Follower);

    // Real peer grants pre-vote -> transitions to Candidate at term 1.
    let valid_pre = [(
        2,
        RequestVoteResponse {
            term: 1,
            vote_granted: true,
        },
    )];
    assert!(driver.step_pre_vote_responses(&valid_pre).is_some());
    assert_eq!(driver.node().role(), NodeRole::Candidate);
    assert_eq!(driver.node().current_term(), 1);

    // Stale-term vote grant (term 0 < current_term 1) must NOT elect a leader.
    let stale_vote = [(
        2,
        RequestVoteResponse {
            term: 0,
            vote_granted: true,
        },
    )];
    assert!(driver.step_vote_responses(&stale_vote).is_none());
    assert_eq!(driver.node().role(), NodeRole::Follower);

    // Duplicate grant from a single peer in a 5-node cluster (quorum = 3) must NOT win.
    let mut d5 = RaftDriver::new(RaftNode::new(1), vec![2, 3, 4, 5], 3, 1);
    let dup_pre = [
        (
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
        (
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
    ];
    assert!(d5.step_pre_vote_responses(&dup_pre).is_none());
    assert_eq!(d5.node().role(), NodeRole::Follower);

    // Two distinct peers grant pre-vote -> Candidate, then two distinct peers grant vote -> Leader.
    let good_pre = [
        (
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
        (
            3,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
    ];
    assert!(d5.step_pre_vote_responses(&good_pre).is_some());
    assert!(d5.step_vote_responses(&good_pre).is_some());
    assert_eq!(d5.node().role(), NodeRole::Leader);

    // Delayed pre-vote response must NOT demote an active Leader or bump its term.
    assert!(d5.step_pre_vote_responses(&good_pre).is_none());
    assert_eq!(d5.node().role(), NodeRole::Leader);
    assert_eq!(d5.node().current_term(), 1);
}

#[test]
fn raft_wal_rejects_conflicting_vote_in_same_term() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("equivocate.wal");
    let lines = [
        r#"{"Meta":{"current_term":2,"voted_for":1}}"#,
        r#"{"Meta":{"current_term":2,"voted_for":2}}"#,
    ];
    std::fs::write(&wal_path, lines.join("\n") + "\n").expect("write WAL");
    let err = RaftNode::open_wal(1, &wal_path).expect_err("conflicting vote must fail");
    assert!(err.to_string().contains("conflicting voted_for"), "{err}");

    // Clearing voted_for in the same term must also fail.
    let clear_path = dir.path().join("clear_vote.wal");
    let clear_lines = [
        r#"{"Meta":{"current_term":2,"voted_for":1}}"#,
        r#"{"Meta":{"current_term":2,"voted_for":null}}"#,
    ];
    std::fs::write(&clear_path, clear_lines.join("\n") + "\n").expect("write WAL");
    let err = RaftNode::open_wal(1, &clear_path).expect_err("cleared vote must fail");
    assert!(err.to_string().contains("conflicting voted_for"), "{err}");

    // None -> Some(1) transition in the same term remains valid.
    let valid_path = dir.path().join("valid_vote.wal");
    let valid_lines = [
        r#"{"Meta":{"current_term":2,"voted_for":null}}"#,
        r#"{"Meta":{"current_term":2,"voted_for":1}}"#,
    ];
    std::fs::write(&valid_path, valid_lines.join("\n") + "\n").expect("write WAL");
    let node = RaftNode::open_wal(1, &valid_path).expect("valid vote transition");
    assert_eq!(node.current_term(), 2);
    assert_eq!(node.voted_for(), Some(1));
}

#[test]
fn recovery_rejects_self_cycle_and_deduplicates_upstream_stages() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
    let qid = QueryId(10);
    let s1 = StageId(1);
    let s2 = StageId(2);
    coord.record_shuffle_outputs(qid, s1, vec!["shuffle://q10/s1/p0".into()]);

    // Self-cycle rejected cleanly across schedule_partition, execute_stage_with_recovery, and handle_worker_fault.
    assert!(matches!(
        coord.schedule_partition(qid, s2, 0, &[s2]),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.execute_stage_with_recovery(qid, s2, 0, &[s2], |_| Ok(())),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        coord.handle_worker_fault(qid, s2, &[0], DeviceId(0), "fault", &[s2]),
        Err(BoltError::InvalidArgument(_))
    ));

    // Duplicate upstream StageId entries must not duplicate shuffle output URIs.
    let attempt = coord.schedule_partition(qid, s2, 0, &[s1, s1]).unwrap();
    assert_eq!(
        attempt.upstream_shuffle_outputs,
        vec!["shuffle://q10/s1/p0".to_string()]
    );
}

#[test]
fn watchdog_manual_cordon_clears_thermal_warning_streak() {
    let wd = GpuHealthWatchdog::new().with_thermal_warning_samples(3);
    let dev = DeviceId(0);
    let warm = GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 0,
        temp_celsius: 84,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
    wd.cordon(dev, "manual maintenance");
    assert!(wd.uncordon(dev));
    // After uncordon, 1 warm sample must start at streak 1 (Healthy), not carry over 2 -> 3 (Warning).
    assert_eq!(wd.evaluate(&warm), HealthVerdict::Healthy);
}

#[test]
fn raft_leader_self_removal_steps_down_and_last_voter_stays() {
    let mut cluster = RaftCluster::new(3).expect("3-node cluster");
    cluster.elect_leader(1).expect("node 1 elected");

    // Removing the current leader (node 1) from voters must step it down immediately.
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 1 })
        .expect("remove leader voter");
    assert_eq!(
        cluster.leader_id(),
        None,
        "leader removed from voters must clear leader_id"
    );
    assert_eq!(
        cluster.node(1).unwrap().role(),
        NodeRole::Follower,
        "leader removed from voters must step down to Follower"
    );

    assert!(
        cluster.elect_leader(1).is_err(),
        "removed node 1 must not be electable"
    );

    // Elect node 2 (still a voter) and remove voter 3; the last voter cannot be removed.
    cluster.elect_leader(2).expect("node 2 elected");
    cluster.propose(catalog_entry(0, 0).command).unwrap();
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 3 })
        .expect("remove voter 3");
    assert!(cluster
        .propose(RaftCommand::RemoveVoter { node_id: 2 })
        .is_err());
    assert_eq!(cluster.leader_id(), Some(2));
}

#[test]
fn raft_empty_voter_set_in_old_log_does_not_restore_all_nodes_as_voters() {
    use bolt_ha::{LogEntry, RaftDriver, RaftNode};

    // Older versions could commit the removal of the last voter.
    let entries = [
        RaftCommand::AddVoter { node_id: 1 },
        RaftCommand::RemoveVoter { node_id: 1 },
    ]
    .into_iter()
    .zip(1..)
    .map(|(command, index)| LogEntry {
        index,
        term: 1,
        command,
    })
    .collect::<Vec<_>>();
    let mut node = RaftNode::new(1);
    assert!(node.append_entries(1, 0, 0, &entries, 2));
    let mut driver = RaftDriver::new(node, vec![2, 3], 1, 1);
    assert!(driver.tick().is_empty());
    assert!(driver
        .step_pre_vote_responses(&[granted(2, 2), granted(3, 2)])
        .is_none());
}

#[test]
fn raft_wal_rejects_oversized_newline_less_record() {
    use bolt_ha::{RaftNode, RaftWal};

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("oversized.wal");
    // 16 MiB + 1 byte without trailing newline.
    let huge = vec![b'A'; 16 * 1024 * 1024 + 1];
    std::fs::write(&path, &huge).expect("write oversized WAL");

    let err = RaftNode::open_wal(1, &path).expect_err("oversized WAL line must fail");
    assert!(
        err.to_string().contains("exceeds max size"),
        "unexpected error: {err}"
    );
    // Even torn-tail recovery must reject oversized records instead of truncating blindly.
    assert!(RaftWal::open_recovering_torn_tail(&path).is_err());
}

#[test]
fn raft_driver_resets_timer_on_prev_log_mismatch_not_on_stale_term() {
    use bolt_ha::{AppendEntriesRequest, DriverAction, RaftDriver, RaftNode};

    // Node 1 already has entry at index 1 in term 2.
    let mut node = RaftNode::new(1);
    node.start_election(); // term 1
    node.step_down(2); // term 2

    let mut driver = RaftDriver::new(node, vec![2, 3], 3, 1);
    assert!(driver.tick().is_empty()); // ticks = 1
    assert!(driver.tick().is_empty()); // ticks = 2

    // Stale term (1 < 2) rejection must NOT reset election timer.
    let stale_resp = driver.on_append_entries(AppendEntriesRequest {
        term: 1,
        leader_id: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(!stale_resp.success);
    // Next tick hits timeout (3) -> emits SendPreVote.
    assert!(matches!(
        driver.tick().as_slice(),
        [DriverAction::SendPreVote { .. }]
    ));

    // Advance to ticks = 2 again, then send valid current-term AppendEntries with prev_log_index mismatch.
    assert!(driver.tick().is_empty()); // ticks = 1
    assert!(driver.tick().is_empty()); // ticks = 2
    let mismatch_resp = driver.on_append_entries(AppendEntriesRequest {
        term: 2,
        leader_id: 2,
        prev_log_index: 5,
        prev_log_term: 2,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(!mismatch_resp.success);
    // Timer MUST have been reset, so next two ticks emit nothing.
    assert!(
        driver.tick().is_empty(),
        "prev_log_index mismatch from valid current-term leader must reset election timer"
    );
    assert!(driver.tick().is_empty());
    assert!(matches!(
        driver.tick().as_slice(),
        [DriverAction::SendPreVote { .. }]
    ));
}

#[test]
fn raft_node_open_wal_recovering_torn_tail_single_pass() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("single_pass.wal");
    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open fresh WAL");
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "10.0.0.1:50051".into(),
        })
        .unwrap();
        node.append_leader_entry(RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v".into(),
        })
        .unwrap();
    }

    // Append an incomplete trailing binary frame.
    let mut raw = std::fs::read(&wal_path).expect("read WAL");
    raw.extend_from_slice(&[0x01, 0x10, 0x00, 0x00, 0x00, 0x02, 0x03]);
    std::fs::write(&wal_path, &raw).expect("write torn WAL");

    // Recover and construct the replica in a single pass.
    let recovered =
        RaftNode::open_wal_recovering_torn_tail(1, &wal_path).expect("single-pass recovery");
    assert_eq!(recovered.current_term(), 1);
    assert_eq!(recovered.voted_for(), Some(1));
    assert_eq!(recovered.log().len(), 2);
    drop(recovered);

    // Subsequent clean open succeeds because the torn tail was truncated on disk.
    let reopened = RaftNode::open_wal(1, &wal_path).expect("reopen clean WAL");
    assert_eq!(reopened.log().len(), 2);
}

#[test]
fn recovery_max_partitions_cap_multi_hop_cycles_and_atomic_cordon() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord =
        LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
            .with_max_partitions_per_stage(4);
    assert_eq!(coord.max_partitions_per_stage(), 4);

    // Exceeding max_partitions_per_stage fails cleanly with InvalidArgument.
    let err = coord
        .execute_stage_with_recovery(QueryId(1), StageId(1), 5, &[], |_| Ok(()))
        .expect_err("must reject partition_count > max_partitions_per_stage");
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    // Multi-hop cycle rejection: s2 depends on s1, s3 depends on s2 -> s1 depending on s3 is rejected.
    let qid = QueryId(20);
    let (s1, s2, s3) = (StageId(1), StageId(2), StageId(3));
    coord.register_stage_dependencies(qid, s2, &[s1]).unwrap();
    coord.register_stage_dependencies(qid, s3, &[s2]).unwrap();
    let cycle_err = coord
        .register_stage_dependencies(qid, s1, &[s3])
        .expect_err("multi-hop cycle s1 -> s2 -> s3 -> s1 must be rejected");
    assert!(matches!(cycle_err, BoltError::InvalidArgument(_)));
    // schedule_partition must also reject the cyclic dependency.
    assert!(matches!(
        coord.schedule_partition(qid, s1, 0, &[s3]),
        Err(BoltError::InvalidArgument(_))
    ));
    // Evicting the query clears registered dependencies.
    coord.evict_query(qid);
    coord.register_stage_dependencies(qid, s1, &[s3]).unwrap();

    // All-workers-exhausted fault handling: marks partition 0 Failed before returning HardwareFault
    // (matching retry-exhaustion) so callers can reschedule after uncordon.
    let a0 = coord.schedule_partition(QueryId(30), s1, 0, &[]).unwrap();
    let a1 = coord.schedule_partition(QueryId(30), s1, 1, &[]).unwrap();
    assert_eq!(a0.assigned_device, DeviceId(0));
    assert_eq!(a1.assigned_device, DeviceId(1));
    wd.cordon(DeviceId(1), "concurrent watchdog cordon");
    let err = coord
        .handle_worker_fault(QueryId(30), s1, &[0], DeviceId(0), "Xid 48", &[])
        .expect_err("must fail when no surviving healthy workers exist");
    assert!(matches!(err, BoltError::HardwareFault { .. }));
    assert!(wd.is_cordoned(DeviceId(0)));
    assert_eq!(
        coord.attempts_for(QueryId(30), s1, 0)[0].state,
        StageExecutionState::Failed,
        "all-workers-exhausted fault handling must mark attempt Failed for recovery after uncordon"
    );
}

#[test]
fn raft_driver_min_election_ticks_and_check_quorum() {
    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, DriverAction, RaftDriver, RaftNode,
        RequestVoteRequest, RequestVoteResponse,
    };

    // 1. min_election_ticks blocks disruptive PreVote/RequestVote during leader lease.
    let mut follower =
        RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1).with_min_election_ticks(3);
    let ae = follower.on_append_entries(AppendEntriesRequest {
        term: 1,
        leader_id: 1,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(ae.success);
    assert_eq!(follower.leader_id(), Some(1));

    let disruptive = RequestVoteRequest {
        term: 2,
        candidate_id: 3,
        last_log_index: 0,
        last_log_term: 0,
    };
    assert!(!follower.on_pre_vote(disruptive.clone()).vote_granted);
    let rv_blocked = follower.on_request_vote(disruptive.clone());
    assert!(!rv_blocked.vote_granted);
    assert_eq!(follower.node().current_term(), 1);

    // Advance past min_election_ticks (3) -> now RequestVote is accepted normally.
    assert!(follower.tick().is_empty()); // 1
    assert!(follower.tick().is_empty()); // 2
    assert!(follower.tick().is_empty()); // 3
    assert!(follower.on_pre_vote(disruptive.clone()).vote_granted);
    let rv_ok = follower.on_request_vote(disruptive);
    assert!(rv_ok.vote_granted);
    assert_eq!(follower.node().current_term(), 2);

    // 2. check_quorum steps a partitioned leader down after election_timeout_ticks without quorum acks.
    let mut leader = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1).with_check_quorum(true);
    leader.tick();
    leader.tick();
    leader.tick();
    let _ = leader.step_pre_vote_responses(&[(
        2,
        RequestVoteResponse {
            term: 1,
            vote_granted: true,
        },
    )]);
    let _ = leader.step_vote_responses(&[(
        2,
        RequestVoteResponse {
            term: 1,
            vote_granted: true,
        },
    )]);
    assert_eq!(leader.node().role(), NodeRole::Leader);

    // Window 1: receive 1 peer ack (self + peer 2 = 2/3 quorum) -> stays Leader.
    leader.on_heartbeat_response(
        2,
        &AppendEntriesResponse {
            term: 1,
            success: true,
        },
    );
    assert!(matches!(
        leader.tick().as_slice(),
        [DriverAction::SendHeartbeat { .. }]
    ));
    assert!(matches!(
        leader.tick().as_slice(),
        [DriverAction::SendHeartbeat { .. }]
    ));
    assert!(matches!(
        leader.tick().as_slice(),
        [DriverAction::SendHeartbeat { .. }]
    ));
    assert_eq!(leader.node().role(), NodeRole::Leader);

    // Window 2: no peer acks -> steps down on the 3rd tick.
    assert!(matches!(
        leader.tick().as_slice(),
        [DriverAction::SendHeartbeat { .. }]
    ));
    assert!(matches!(
        leader.tick().as_slice(),
        [DriverAction::SendHeartbeat { .. }]
    ));
    assert!(leader.tick().is_empty());
    assert_eq!(leader.node().role(), NodeRole::Follower);
    assert_eq!(leader.leader_id(), None);
}

#[test]
fn watchdog_thermal_exit_hysteresis_holds_streak_in_deadband() {
    let wd = GpuHealthWatchdog::with_thresholds(82, 92)
        .with_thermal_warning_samples(3)
        .with_thermal_clear_celsius(78);
    let dev = DeviceId(0);
    let sample = |temp_celsius| GpuHealthSample {
        device: dev,
        ecc_uncorrectable_errors: 0,
        temp_celsius,
        nvlink_down_lanes: 0,
        xid_code: None,
    };

    // Build streak to 2 (still Healthy).
    assert_eq!(wd.evaluate(&sample(84)), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&sample(84)), HealthVerdict::Healthy);

    // Deadband (78 < 80 < 82) holds the streak without clearing or warning.
    assert_eq!(wd.evaluate(&sample(80)), HealthVerdict::Healthy);

    // Returning above warn threshold hits streak 3 -> emits Warning!
    assert!(matches!(
        wd.evaluate(&sample(84)),
        HealthVerdict::Warning(_)
    ));

    // Cooling to <= clear_c (78) clears the streak.
    assert_eq!(wd.evaluate(&sample(78)), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&sample(84)), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&sample(84)), HealthVerdict::Healthy);
    assert!(matches!(
        wd.evaluate(&sample(84)),
        HealthVerdict::Warning(_)
    ));

    // Deadband on an already-cordoned device still returns original cordon immediately.
    let fatal = GpuHealthSample {
        ecc_uncorrectable_errors: 1,
        ..sample(60)
    };
    let cordoned = wd.evaluate(&fatal);
    assert!(matches!(cordoned, HealthVerdict::Cordoned { .. }));
    assert_eq!(wd.evaluate(&sample(84)), cordoned);
}

#[test]
fn raft_driver_drive_tick_sends_initial_heartbeats_and_checks_quorum() {
    use std::future::Future;
    use std::sync::Mutex;
    use std::task::{Context, Poll, Waker};

    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, RaftDriver, RaftNode, RaftTransport,
        RequestVoteRequest, RequestVoteResponse,
    };

    struct MockTransport {
        heartbeats: Mutex<Vec<u64>>,
        fail_heartbeats: Mutex<bool>,
    }

    #[async_trait::async_trait]
    impl RaftTransport for MockTransport {
        async fn send_pre_vote(
            &self,
            _target: u64,
            req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            Ok(RequestVoteResponse {
                term: req.term,
                vote_granted: true,
            })
        }

        async fn send_request_vote(
            &self,
            _target: u64,
            req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            Ok(RequestVoteResponse {
                term: req.term,
                vote_granted: true,
            })
        }

        async fn send_append_entries(
            &self,
            target: u64,
            req: AppendEntriesRequest,
        ) -> bolt_core_spi::BoltResult<AppendEntriesResponse> {
            if *self.fail_heartbeats.lock().unwrap() {
                return Err(bolt_core_spi::BoltError::Internal("partitioned".into()));
            }
            self.heartbeats.lock().unwrap().push(target);
            Ok(AppendEntriesResponse {
                term: req.term,
                success: true,
            })
        }
    }

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("mock transport future unexpectedly pending"),
        }
    }

    let transport = MockTransport {
        heartbeats: Mutex::new(Vec::new()),
        fail_heartbeats: Mutex::new(false),
    };
    let mut driver = RaftDriver::new(RaftNode::new(1), vec![2, 3], 2, 1).with_check_quorum(true);
    block_on_ready(driver.drive_tick(&transport)).unwrap();
    block_on_ready(driver.drive_tick(&transport)).unwrap();
    assert_eq!(driver.node().role(), NodeRole::Leader);
    assert_eq!(*transport.heartbeats.lock().unwrap(), vec![2, 3]);

    // Simulate partition: after 2 ticks without heartbeat acks, check_quorum steps down.
    *transport.fail_heartbeats.lock().unwrap() = true;
    block_on_ready(driver.drive_tick(&transport)).unwrap(); // window tick 1 (acks from initial hb!)
    block_on_ready(driver.drive_tick(&transport)).unwrap(); // window tick 2 (still had acks, clears)
    assert_eq!(driver.node().role(), NodeRole::Leader);
    block_on_ready(driver.drive_tick(&transport)).unwrap(); // window tick 1 (no acks)
    block_on_ready(driver.drive_tick(&transport)).unwrap(); // window tick 2 (steps down!)
    assert_eq!(driver.node().role(), NodeRole::Follower);
    assert_eq!(driver.leader_id(), None);
}

#[test]
fn raft_wal_binary_roundtrip_all_variants_and_snapshot_voters_configured() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("all_variants.wal");

    let all_cmds = vec![
        RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "10.0.0.1:50051".into(),
        },
        RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "10.0.0.2:50051".into(),
        },
        RaftCommand::RemoveNode {
            node_id: "w2".into(),
        },
        RaftCommand::SetResourcePool {
            pool: "analytics".into(),
            weight: 4,
            max_vram_bytes: 80 * 1024 * 1024 * 1024,
        },
        RaftCommand::UpdateCatalogEntry {
            key: "db.orders".into(),
            value: "v2".into(),
        },
        RaftCommand::UpdateCacheTopology {
            key: "part-0".into(),
            nodes: vec!["w1".into(), "w3".into()],
        },
        RaftCommand::SetVoters { voters: [1].into() },
        RaftCommand::AddVoter { node_id: 2 },
        RaftCommand::RemoveVoter { node_id: 2 },
    ];

    let expected_state = {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        for cmd in all_cmds {
            let index = node.append_leader_entry(cmd).expect("append").index;
            node.advance_commit(index);
        }
        let last_idx = node.commit_index();
        // Compact up to last_idx - 1 so both Snapshot (with voters_configured=true) and suffix Append are persisted.
        node.compact_snapshot(last_idx - 1)
            .expect("compact snapshot");
        node.snapshot_state().clone()
    };

    let recovered = RaftNode::open_wal(1, &wal_path).expect("reopen binary WAL");
    assert_eq!(recovered.current_term(), 1);
    assert_eq!(recovered.voted_for(), Some(1));
    assert_eq!(recovered.snapshot_index(), 8);
    assert_eq!(recovered.snapshot_state(), &expected_state);
    assert!(recovered.snapshot_state().voters_configured);
    assert!(recovered.snapshot_state().voters.contains(&1));
    assert!(recovered.snapshot_state().voters.contains(&2));
    assert_eq!(recovered.log().len(), 1);
    assert_eq!(
        recovered.log()[0].command,
        RaftCommand::RemoveVoter { node_id: 2 }
    );
}

#[test]
fn raft_wal_legacy_json_crc_replay_and_mixed_binary_append() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("legacy_mixed.wal");

    let meta_json = r#"{"Meta":{"current_term":2,"voted_for":1}}"#;
    let append1_json = r#"{"Append":{"index":1,"term":2,"command":{"AddNode":{"node_id":"w1","endpoint":"ep1"}}}}"#;
    let append2_json = r#"{"Append":{"index":2,"term":2,"command":{"UpdateCatalogEntry":{"key":"k1","value":"v1"}}}}"#;

    let legacy_content = format!(
        "CRC32:{:08x} {meta_json}\n{:08x} {append1_json}\n{append2_json}\n",
        crc32fast::hash(meta_json.as_bytes()),
        crc32fast::hash(append1_json.as_bytes()),
    );
    std::fs::write(&wal_path, legacy_content).expect("write legacy WAL");

    // Open legacy WAL, verify replayed records, and append new binary records onto the same file.
    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open legacy WAL");
        assert_eq!(node.current_term(), 2);
        assert_eq!(node.voted_for(), Some(1));
        assert_eq!(node.log().len(), 2);

        node.start_election(); // term 3 (written as binary frame)
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::RemoveNode {
            node_id: "w9".into(),
        })
        .expect("append binary entry onto legacy WAL");
    }

    // Reopen the mixed legacy-JSON + binary WAL and verify all records replay cleanly.
    let reopened = RaftNode::open_wal(1, &wal_path).expect("reopen mixed WAL");
    assert_eq!(reopened.current_term(), 3);
    assert_eq!(reopened.voted_for(), Some(1));
    assert_eq!(reopened.log().len(), 3);
    assert_eq!(
        reopened.log()[0].command,
        RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        }
    );
    assert_eq!(
        reopened.log()[1].command,
        RaftCommand::UpdateCatalogEntry {
            key: "k1".into(),
            value: "v1".into(),
        }
    );
    assert_eq!(
        reopened.log()[2].command,
        RaftCommand::RemoveNode {
            node_id: "w9".into()
        }
    );
}

#[test]
fn raft_wal_binary_torn_tail_header_payload_crc_and_oversized_rejection() {
    use bolt_ha::{RaftNode, RaftWal};

    let dir = tempfile::tempdir().expect("tempdir");
    let base_path = dir.path().join("base.wal");
    {
        let mut node = RaftNode::open_wal(1, &base_path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();
    }
    let valid_bytes = std::fs::read(&base_path).expect("read base WAL");

    // Build a valid second binary frame, then truncate it at 3 distinct points:
    // (1) partial header (2 bytes), (2) partial payload, (3) partial CRC trailer.
    let full_path = dir.path().join("full.wal");
    std::fs::write(&full_path, &valid_bytes).expect("seed full WAL");
    {
        let mut node = RaftNode::open_wal(1, &full_path).expect("reopen");
        // Re-elect in term 2 and append one more entry so we have a real trailing binary frame.
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w2".into(),
            endpoint: "ep2".into(),
        })
        .unwrap();
    }
    let full_bytes = std::fs::read(&full_path).expect("read full WAL");
    // Locate the start of the last frame (the Append for w2).
    let mut last_frame_start = 0usize;
    let mut pos = 0usize;
    while pos < full_bytes.len() {
        last_frame_start = pos;
        assert_eq!(&full_bytes[pos..pos + 4], b"BRW2");
        let plen = u32::from_le_bytes(full_bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8 + plen + 4;
    }
    assert_eq!(pos, full_bytes.len());
    let last_frame_len = full_bytes.len() - last_frame_start;
    assert!(last_frame_len > 16);

    let cut_points = [
        ("partial_magic", last_frame_start + 2),
        ("partial_header", last_frame_start + 6),
        ("partial_payload", last_frame_start + 8 + 3),
        ("partial_crc", full_bytes.len() - 2),
    ];
    for (label, cut) in cut_points {
        let p = dir.path().join(format!("{label}.wal"));
        std::fs::write(&p, &full_bytes[..cut]).expect("write truncated WAL");
        assert!(
            RaftNode::open_wal(1, &p).is_err(),
            "{label} must fail strict open_wal"
        );
        let recovered = RaftNode::open_wal_recovering_torn_tail(1, &p)
            .unwrap_or_else(|e| panic!("{label} torn-tail recovery failed: {e}"));
        assert_eq!(recovered.log().len(), 1, "{label} should preserve entry 1");
        assert_eq!(
            recovered.current_term(),
            2,
            "{label} should preserve term 2"
        );
        assert_eq!(
            std::fs::read(&p).unwrap().len(),
            last_frame_start,
            "{label} should truncate cleanly to last_frame_start"
        );
    }

    // Oversized binary payload_len > MAX_WAL_RECORD_BYTES (16 MiB) must be rejected BEFORE allocation.
    let huge_hdr_path = dir.path().join("huge_binary_hdr.wal");
    let mut huge_hdr = Vec::new();
    huge_hdr.push(0x01);
    huge_hdr.extend_from_slice(&u32::MAX.to_le_bytes());
    std::fs::write(&huge_hdr_path, &huge_hdr).expect("write oversized binary header");
    let err = RaftNode::open_wal(1, &huge_hdr_path).expect_err("oversized binary frame must fail");
    assert!(
        err.to_string().contains("exceeds max size"),
        "unexpected error: {err}"
    );
    assert!(RaftWal::open_recovering_torn_tail(&huge_hdr_path).is_err());

    // Corrupt CRC32 trailer on a complete binary frame must be rejected even with torn-tail recovery.
    let bad_crc_path = dir.path().join("bad_crc.wal");
    let mut bad_crc = full_bytes.clone();
    let last = bad_crc.len() - 1;
    bad_crc[last] ^= 0xff;
    std::fs::write(&bad_crc_path, &bad_crc).expect("write bad CRC WAL");
    let err = RaftNode::open_wal(1, &bad_crc_path).expect_err("corrupt CRC must fail");
    assert!(
        err.to_string().to_lowercase().contains("crc"),
        "unexpected error: {err}"
    );
    assert!(RaftWal::open_recovering_torn_tail(&bad_crc_path).is_err());
}

#[test]
fn raft_wal_snapshot_replay_drops_conflicting_suffix_and_rejects_term_mismatch() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Conflicting Snapshot at index 2 (term 5 vs log term 1) must clear suffix entry 3.
    let conflict_path = dir.path().join("snap_conflict.wal");
    let lines = [
        r#"{"Append":{"index":1,"term":1,"command":{"AddNode":{"node_id":"w1","endpoint":"ep1"}}}}"#,
        r#"{"Append":{"index":2,"term":1,"command":{"AddNode":{"node_id":"stale2","endpoint":"ep2"}}}}"#,
        r#"{"Append":{"index":3,"term":1,"command":{"AddNode":{"node_id":"stale3","endpoint":"ep3"}}}}"#,
        r#"{"Snapshot":{"snapshot_index":2,"snapshot_term":5,"state":{"nodes":{"w1":"ep1","new2":"ep2"},"resource_pools":{},"catalog_entries":{},"cache_topology":{},"voters":[]}}}"#,
    ];
    std::fs::write(&conflict_path, lines.join("\n") + "\n").expect("write WAL");
    let node = RaftNode::open_wal(1, &conflict_path).expect("open WAL");
    assert_eq!(node.snapshot_index(), 2);
    assert_eq!(node.snapshot_term(), 5);
    assert!(
        node.log().is_empty(),
        "stale suffix entry 3 from term 1 must be cleared on conflicting snapshot term"
    );

    // 2. Append with term conflicting with snapshot_term at snapshot_index must fail replay.
    let bad_append_path = dir.path().join("snap_append_conflict.wal");
    let bad_lines = [
        r#"{"Snapshot":{"snapshot_index":2,"snapshot_term":5,"state":{"nodes":{},"resource_pools":{},"catalog_entries":{},"cache_topology":{},"voters":[]}}}"#,
        r#"{"Append":{"index":2,"term":1,"command":{"RemoveNode":{"node_id":"x"}}}}"#,
    ];
    std::fs::write(&bad_append_path, bad_lines.join("\n") + "\n").expect("write WAL");
    let err = RaftNode::open_wal(1, &bad_append_path)
        .expect_err("append conflicting with snapshot_term must fail");
    assert!(
        err.to_string().contains("conflicts with snapshot_term"),
        "unexpected error: {err}"
    );
}

#[test]
fn raft_leader_not_demoted_by_malformed_append_entries_and_driver_lease_scoped_to_follower() {
    use bolt_ha::{LogEntry, RaftDriver, RaftNode, RequestVoteRequest, RequestVoteResponse};

    // 1. Malformed same-term AppendEntries must not demote an active Leader.
    let mut leader = RaftNode::new(1);
    leader.start_election(); // term 1
    assert!(leader.become_leader());
    assert!(!leader.append_entries(1, 0, 99, &[], 0));
    assert_eq!(leader.role(), NodeRole::Leader);
    let non_contig = [LogEntry {
        index: 5,
        term: 1,
        command: RaftCommand::RemoveNode {
            node_id: "x".into(),
        },
    }];
    assert!(!leader.append_entries(1, 0, 0, &non_contig, 0));
    assert_eq!(leader.role(), NodeRole::Leader);
    assert!(!leader.request_vote(0, 2, 0, 0));

    // 2. Partitioned Leader with min_election_ticks must still step down on higher-term RequestVote.
    let mut drv = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1).with_min_election_ticks(3);
    drv.tick();
    drv.tick();
    drv.tick();
    assert!(drv
        .step_pre_vote_responses(&[(
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )])
        .is_some());
    // Candidate must have cleared leader_id so lease never suppresses higher-term RequestVote.
    assert_eq!(drv.leader_id(), None);
    assert!(drv
        .step_vote_responses(&[(
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        )])
        .is_some());
    assert_eq!(drv.node().role(), NodeRole::Leader);
    drv.tick(); // emits heartbeat and resets ticks_since_event = 0
    let rv = drv.on_request_vote(RequestVoteRequest {
        term: 2,
        candidate_id: 2,
        last_log_index: 0,
        last_log_term: 0,
    });
    assert!(
        rv.vote_granted,
        "Leader sending heartbeats must not self-block higher-term RequestVote via follower lease"
    );
    assert_eq!(drv.node().role(), NodeRole::Follower);
    assert_eq!(drv.node().current_term(), 2);
}

#[test]
fn recovery_failed_schedule_and_execute_do_not_persist_rejected_dependencies() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], Arc::clone(&wd))
        .with_max_partitions_per_stage(1);
    let qid = QueryId(88);
    let (s1, s2) = (StageId(1), StageId(2));

    // Exceeding max_partitions_per_stage must not leave stage_dependencies mutated.
    assert!(matches!(
        coord.execute_stage_with_recovery(qid, s2, 2, &[s1], |_| Ok(())),
        Err(BoltError::InvalidArgument(_))
    ));
    // If s2 -> s1 had been recorded, s1 -> s2 would now be rejected as a cycle.
    coord.register_stage_dependencies(qid, s1, &[s2]).unwrap();

    // schedule_partition failing due to no healthy workers must not persist dependencies either.
    wd.cordon(DeviceId(0), "down");
    let s3 = StageId(3);
    assert!(coord.schedule_partition(qid, s3, 0, &[s1]).is_err());
    coord.register_stage_dependencies(qid, s1, &[s3]).unwrap();
}

#[test]
fn raft_wal_corrupted_trailing_magic_or_v1_version_rejected_not_truncated() {
    use bolt_ha::{RaftNode, RaftWal};

    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("v2.wal");
    {
        let mut node = RaftNode::open_wal(1, &path).expect("open WAL");
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::AddNode {
            node_id: "w1".into(),
            endpoint: "ep1".into(),
        })
        .unwrap();
    }
    let raw = std::fs::read(&path).expect("read v2 WAL");
    let mut last_frame_start = 0usize;
    let mut pos = 0usize;
    while pos < raw.len() {
        last_frame_start = pos;
        assert_eq!(&raw[pos..pos + 4], b"BRW2");
        let plen = u32::from_le_bytes(raw[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8 + plen + 4;
    }

    // Flipping any byte of the trailing v2 magic prefix must fail instead of truncating.
    for magic_off in 0..4 {
        let mut flipped = raw.clone();
        flipped[last_frame_start + magic_off] ^= 0x01;
        let p = dir.path().join(format!("flipped_magic_{magic_off}.wal"));
        std::fs::write(&p, &flipped).expect("write flipped magic WAL");
        assert!(
            RaftNode::open_wal(1, &p).is_err(),
            "magic byte {magic_off} flip must fail strict open_wal"
        );
        assert!(
            RaftNode::open_wal_recovering_torn_tail(1, &p).is_err(),
            "magic byte {magic_off} flip must be rejected rather than truncated"
        );
        assert!(RaftWal::open_recovering_torn_tail(&p).is_err());
    }

    // Legacy v1 (0x01) binary frame still replays cleanly.
    let v1_path = dir.path().join("legacy_v1.wal");
    let mut v1_payload = Vec::new();
    v1_payload.push(0x01); // WAL_TAG_META
    v1_payload.extend_from_slice(&3u64.to_le_bytes()); // current_term = 3
    v1_payload.push(1); // Some
    v1_payload.extend_from_slice(&1u64.to_le_bytes()); // voted_for = 1
    let mut v1_frame = Vec::new();
    v1_frame.push(0x01);
    v1_frame.extend_from_slice(&(v1_payload.len() as u32).to_le_bytes());
    v1_frame.extend_from_slice(&v1_payload);
    let crc = crc32fast::hash(&v1_frame);
    v1_frame.extend_from_slice(&crc.to_le_bytes());
    std::fs::write(&v1_path, &v1_frame).expect("write v1 WAL");
    let replayed = RaftNode::open_wal(1, &v1_path).expect("replay legacy v1 WAL");
    assert_eq!(replayed.current_term(), 3);
    assert_eq!(replayed.voted_for(), Some(1));

    // Flipping v1 version byte (0x01 -> 0x02) on trailing frame must fail instead of truncating.
    let mut flipped_v1 = v1_frame.clone();
    let mut corrupt_tail = v1_frame;
    corrupt_tail[0] = 0x02;
    flipped_v1.extend_from_slice(&corrupt_tail);
    let bad_v1_path = dir.path().join("flipped_v1.wal");
    std::fs::write(&bad_v1_path, &flipped_v1).expect("write flipped v1 WAL");
    assert!(RaftNode::open_wal_recovering_torn_tail(1, &bad_v1_path).is_err());
}

#[test]
fn raft_driver_auto_compact_threshold_and_watchdog_prune_healthy_verdicts() {
    use bolt_ha::{AppendEntriesRequest, LogEntry, RaftDriver, RaftNode};

    // 1. Default auto_compact_threshold is None (no automatic compaction).
    let mut driver_manual = RaftDriver::new(RaftNode::new(1), vec![2, 3], 5, 1);
    let entries: Vec<LogEntry> = (1..=3)
        .map(|idx| LogEntry {
            index: idx,
            term: 1,
            command: RaftCommand::UpdateCatalogEntry {
                key: format!("k{idx}"),
                value: "v".into(),
            },
        })
        .collect();
    let resp = driver_manual.on_append_entries(AppendEntriesRequest {
        term: 1,
        leader_id: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: entries.clone(),
        leader_commit: 3,
    });
    assert!(resp.success);
    assert_eq!(driver_manual.node().snapshot_index(), 0);

    // 2. With auto_compact_threshold = 3, follower compacts once 3 committed entries apply.
    let mut driver_auto =
        RaftDriver::new(RaftNode::new(1), vec![2, 3], 5, 1).with_auto_compact_threshold(3);
    let resp = driver_auto.on_append_entries(AppendEntriesRequest {
        term: 1,
        leader_id: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries,
        leader_commit: 3,
    });
    assert!(resp.success);
    assert_eq!(driver_auto.node().snapshot_index(), 3);
    assert!(driver_auto.node().log().is_empty());

    // 3. set_auto_compact_threshold enables compaction triggered via tick().
    driver_manual.set_auto_compact_threshold(Some(2));
    let _ = driver_manual.tick();
    assert_eq!(driver_manual.node().snapshot_index(), 3);

    // 4. GpuHealthWatchdog::prune_healthy_verdicts removes healthy entries without streaks.
    let wd = GpuHealthWatchdog::with_thresholds(80, 90).with_thermal_warning_samples(3);
    let healthy = |dev| GpuHealthSample {
        device: DeviceId(dev),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 60,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    let warm = |dev| GpuHealthSample {
        device: DeviceId(dev),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 85,
        nvlink_down_lanes: 0,
        xid_code: None,
    };
    assert_eq!(wd.evaluate(&healthy(1)), HealthVerdict::Healthy);
    assert_eq!(wd.evaluate(&healthy(2)), HealthVerdict::Healthy);
    // Device 3 has an active thermal warning streak (1 < 3), so verdict is Healthy but streak must stay.
    assert_eq!(wd.evaluate(&warm(3)), HealthVerdict::Healthy);
    wd.cordon(DeviceId(4), "ecc");

    let pruned = wd.prune_healthy_verdicts();
    assert_eq!(pruned, 2);
    assert_eq!(wd.last_verdict(DeviceId(1)), None);
    assert_eq!(wd.last_verdict(DeviceId(2)), None);
    assert_eq!(wd.last_verdict(DeviceId(3)), Some(HealthVerdict::Healthy));
    assert!(wd.is_cordoned(DeviceId(4)));
}

#[test]
fn raft_install_snapshot_rejects_nonzero_index_with_zero_term() {
    use bolt_ha::{RaftClusterState, RaftNode};

    let mut node = RaftNode::new(1);
    node.start_election();
    assert!(node.become_leader());

    let accepted = node.install_snapshot(2, 5, 0, RaftClusterState::default());
    assert!(
        !accepted,
        "snapshot_index > 0 with snapshot_term == 0 must be rejected"
    );
    assert_eq!(node.current_term(), 1);
    assert_eq!(node.role(), NodeRole::Leader);
    assert_eq!(node.snapshot_index(), 0);
}

#[test]
fn raft_driver_pre_vote_steps_down_on_higher_term_rejection() {
    use bolt_ha::{RaftDriver, RaftNode, RequestVoteResponse};

    let mut driver = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1);
    assert_eq!(driver.node().current_term(), 0);
    // Peer 2 rejects with term == current_term + 1; peer 3 grants.
    let action = driver.step_pre_vote_responses(&[
        (
            2,
            RequestVoteResponse {
                term: 1,
                vote_granted: false,
            },
        ),
        (
            3,
            RequestVoteResponse {
                term: 1,
                vote_granted: true,
            },
        ),
    ]);
    assert!(action.is_none());
    assert_eq!(driver.node().current_term(), 1);
    assert_eq!(driver.node().role(), NodeRole::Follower);
    assert_eq!(driver.leader_id(), None);
}

#[test]
fn raft_wal_rejects_snapshot_nonzero_index_with_zero_term() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("bad_snap_term.wal");
    let line = r#"{"Snapshot":{"snapshot_index":5,"snapshot_term":0,"state":{"nodes":{},"resource_pools":{},"catalog_entries":{},"cache_topology":{},"voters":[]}}}"#;
    std::fs::write(&wal_path, format!("{line}\n")).expect("write WAL");
    let err =
        RaftNode::open_wal(1, &wal_path).expect_err("snapshot_index > 0 with term 0 must fail");
    assert!(
        err.to_string().contains("invalid snapshot_term 0"),
        "unexpected error: {err}"
    );
}

#[test]
fn raft_append_entries_rejects_term_zero_and_handles_lagging_follower_log_mismatch() {
    use bolt_ha::{AppendEntriesRequest, DriverAction, LogEntry, RaftDriver, RaftNode};

    // 1. Term 0 AppendEntries must be rejected even on a fresh term-0 node.
    let mut fresh = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1);
    let resp0 = fresh.on_append_entries(AppendEntriesRequest {
        term: 0,
        leader_id: 99,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(!resp0.success);
    assert_eq!(fresh.leader_id(), None);

    // 2. Non-empty AppendEntries with prev_log_index > follower last_log_index must
    //    advance term, step down Candidate/Leader, and reset election timer (LogMismatch).
    let mut lagging = RaftDriver::new(RaftNode::new(2), vec![1, 3], 3, 1);
    lagging.node_mut().start_election(); // term 1, Candidate
    assert!(lagging.tick().is_empty()); // ticks = 1
    assert!(lagging.tick().is_empty()); // ticks = 2

    let resp = lagging.on_append_entries(AppendEntriesRequest {
        term: 2,
        leader_id: 1,
        prev_log_index: 5,
        prev_log_term: 2,
        entries: vec![LogEntry {
            index: 6,
            term: 2,
            command: RaftCommand::AddNode {
                node_id: "w6".into(),
                endpoint: "ep6".into(),
            },
        }],
        leader_commit: 6,
    });
    assert!(!resp.success);
    assert_eq!(resp.term, 2);
    assert_eq!(lagging.node().current_term(), 2);
    assert_eq!(lagging.node().role(), NodeRole::Follower);
    assert_eq!(lagging.leader_id(), Some(1));
    // Timer was reset, so the next two ticks must not fire PreVote.
    assert!(lagging.tick().is_empty());
    assert!(lagging.tick().is_empty());
    assert!(matches!(
        lagging.tick().as_slice(),
        [DriverAction::SendPreVote { .. }]
    ));

    // 3. Bogus prev_log_term batch attempting to conflict with a committed entry stays Rejected.
    let mut leader = RaftNode::new(3);
    leader.start_election(); // term 1
    assert!(leader.become_leader());
    leader
        .append_leader_entry(RaftCommand::AddNode {
            node_id: "committed".into(),
            endpoint: "ep".into(),
        })
        .unwrap();
    leader
        .append_leader_entry(RaftCommand::AddNode {
            node_id: "committed2".into(),
            endpoint: "ep2".into(),
        })
        .unwrap();
    leader.advance_commit(2);
    let bad_conflict = [LogEntry {
        index: 2,
        term: 2,
        command: RaftCommand::RemoveNode {
            node_id: "committed2".into(),
        },
    }];
    assert!(!leader.append_entries(2, 1, 99, &bad_conflict, 2));
    assert_eq!(leader.role(), NodeRole::Leader);
    assert_eq!(leader.current_term(), 1);
}

#[test]
fn raft_driver_clears_leader_lease_on_vote_and_timeout_and_ignores_stale_hb_ack() {
    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, DriverAction, RaftDriver, RaftNode,
        RequestVoteRequest, RequestVoteResponse,
    };

    // 1. Granting a vote clears old leader_id so a ghost lease cannot block a subsequent candidate.
    let mut f = RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1).with_min_election_ticks(3);
    assert!(
        f.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        })
        .success
    );
    assert_eq!(f.leader_id(), Some(1));
    assert!(f.tick().is_empty());
    assert!(f.tick().is_empty());
    assert!(f.tick().is_empty()); // lease expired
    assert!(
        f.on_request_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 3,
            last_log_index: 0,
            last_log_term: 0,
        })
        .vote_granted
    );
    assert_eq!(f.leader_id(), None);
    // Immediately following higher-term RequestVote must NOT be blocked by term-1 leader 1's lease.
    assert!(
        f.on_request_vote(RequestVoteRequest {
            term: 3,
            candidate_id: 1,
            last_log_index: 0,
            last_log_term: 0,
        })
        .vote_granted
    );
    assert_eq!(f.node().current_term(), 3);

    // 2. Election timeout resets ticks_since_event and MUST clear dead leader_id.
    let mut f2 = RaftDriver::new(RaftNode::new(2), vec![1, 3], 4, 1).with_min_election_ticks(3);
    assert!(
        f2.on_append_entries(AppendEntriesRequest {
            term: 1,
            leader_id: 1,
            prev_log_index: 0,
            prev_log_term: 0,
            entries: Vec::new(),
            leader_commit: 0,
        })
        .success
    );
    assert!(f2.tick().is_empty());
    assert!(f2.tick().is_empty());
    assert!(f2.tick().is_empty());
    assert!(matches!(
        f2.tick().as_slice(),
        [DriverAction::SendPreVote { .. }]
    ));
    assert_eq!(f2.leader_id(), None);
    assert!(
        f2.on_request_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 3,
            last_log_index: 0,
            last_log_term: 0,
        })
        .vote_granted
    );

    // 3. Stale-term heartbeat response (term < current_term) must not satisfy CheckQuorum.
    let mut leader = RaftDriver::new(RaftNode::new(1), vec![2, 3], 2, 1).with_check_quorum(true);
    leader.tick();
    leader.tick();
    leader.step_pre_vote_responses(&[(
        2,
        RequestVoteResponse {
            term: 1,
            vote_granted: true,
        },
    )]);
    leader.step_vote_responses(&[(
        2,
        RequestVoteResponse {
            term: 1,
            vote_granted: true,
        },
    )]);
    assert_eq!(leader.node().role(), NodeRole::Leader);
    leader.on_heartbeat_response(
        2,
        &AppendEntriesResponse {
            term: 0,
            success: true,
        },
    );
    leader.tick();
    leader.tick();
    assert_eq!(leader.node().role(), NodeRole::Follower);
}

#[test]
fn recovery_execute_stage_conflict_preserves_running_attempt_and_dependencies() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
    let qid = QueryId(123);
    let (s0, s1) = (StageId(1), StageId(2));

    coord.register_stage(qid, s1, 1);
    coord.schedule_partition(qid, s1, 0, &[]).unwrap();

    // Executing the same stage with a conflicting pre-existing Running partition must fail
    // without marking partition 0 Failed, overwriting partition count, or persisting s1 -> s0.
    let err = coord
        .execute_stage_with_recovery(qid, s1, 2, &[s0], |_| Ok(()))
        .expect_err("must reject conflicting Running partition");
    assert!(matches!(err, BoltError::Conflict(_)));
    assert_eq!(
        coord.attempts_for(qid, s1, 0)[0].state,
        StageExecutionState::Running
    );
    // Partition count must still be 1 (completing partition 0 completes the stage).
    coord.complete_partition(qid, s1, 0).unwrap();
    assert!(coord.is_stage_completed(qid, s1));
    // Dependency s1 -> s0 must not have been persisted, so s0 -> s1 must succeed.
    coord.register_stage_dependencies(qid, s0, &[s1]).unwrap();
}

#[test]
fn watchdog_concurrent_evaluate_cordon_uncordon_nth_healthy() {
    use std::sync::Barrier;
    use std::thread;

    let wd = Arc::new(GpuHealthWatchdog::new());
    let pinned = DeviceId(0);
    let root_cause = "initial Xid 79 root cause";
    wd.cordon(pinned, root_cause);

    let devices: Arc<[DeviceId]> = (0..6).map(DeviceId).collect::<Vec<_>>().into();
    let threads = 8;
    let iters = 200;
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::with_capacity(threads);
    for tid in 0..threads {
        let wd = Arc::clone(&wd);
        let devices = Arc::clone(&devices);
        let barrier = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            barrier.wait();
            for i in 0..iters {
                // Hammer pinned device: root cause must never be overwritten.
                let v = wd.evaluate(&GpuHealthSample {
                    device: pinned,
                    ecc_uncorrectable_errors: if i % 2 == 0 { 3 } else { 0 },
                    temp_celsius: 95,
                    nvlink_down_lanes: 2,
                    xid_code: Some(48),
                });
                assert_eq!(
                    v,
                    HealthVerdict::Cordoned {
                        reason: root_cause.to_string(),
                    }
                );
                wd.cordon(pinned, format!("secondary fault t{tid}-i{i}"));

                // Exercise churn devices concurrently across evaluate, cordon, uncordon.
                let dev = devices[1 + ((tid + i) % (devices.len() - 1))];
                match (tid + i) % 4 {
                    0 => {
                        let _ = wd.evaluate(&GpuHealthSample {
                            device: dev,
                            ecc_uncorrectable_errors: 0,
                            temp_celsius: 60,
                            nvlink_down_lanes: 0,
                            xid_code: None,
                        });
                    }
                    1 => {
                        let _ = wd.evaluate(&GpuHealthSample {
                            device: dev,
                            ecc_uncorrectable_errors: 0,
                            temp_celsius: 92,
                            nvlink_down_lanes: 0,
                            xid_code: None,
                        });
                    }
                    2 => wd.cordon(dev, format!("manual cordon t{tid}-i{i}")),
                    _ => {
                        let _ = wd.uncordon(dev);
                    }
                }

                // nth_healthy must never return the pinned cordoned device.
                if let Some(chosen) = wd.nth_healthy(&devices, tid + i) {
                    assert_ne!(chosen, pinned);
                    assert!(devices.contains(&chosen));
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("watchdog worker thread must not panic");
    }

    assert!(wd.is_cordoned(pinned));
    assert_eq!(wd.cordon_reason(pinned).as_deref(), Some(root_cause));
    for &dev in &devices[1..] {
        let _ = wd.uncordon(dev);
    }
    assert_ne!(wd.nth_healthy(&devices, 0), Some(pinned));
    assert!(wd.nth_healthy(&devices, 0).is_some());
}

#[test]
fn raft_driver_uses_dynamic_voters_for_quorum_and_excludes_removed_leader() {
    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, DriverAction, LogEntry, RaftDriver, RaftNode,
        RequestVoteResponse,
    };

    let commit_voters = |node: &mut RaftNode, term: u64, cmds: Vec<RaftCommand>| {
        let prev_idx = node.last_log_index();
        let prev_term = node.last_log_term();
        let entries: Vec<LogEntry> = cmds
            .into_iter()
            .enumerate()
            .map(|(i, command)| LogEntry {
                index: prev_idx + i as u64 + 1,
                term,
                command,
            })
            .collect();
        let last_idx = entries.last().expect("non-empty").index;
        assert!(node.append_entries(term, prev_idx, prev_term, &entries, last_idx));
    };

    // 1. 5-node driver with committed voters {1, 2, 3}: quorum drops from 3 to 2.
    let mut n1 = RaftNode::new(1);
    commit_voters(
        &mut n1,
        1,
        vec![
            RaftCommand::AddVoter { node_id: 1 },
            RaftCommand::AddVoter { node_id: 2 },
            RaftCommand::AddVoter { node_id: 3 },
        ],
    );
    let mut d = RaftDriver::new(n1, vec![2, 3, 4, 5], 2, 1).with_check_quorum(true);

    // Election timeout emits Pre-Vote targeting only voting peers [2, 3].
    let _ = d.tick();
    let actions = d.tick();
    assert!(matches!(
        actions.as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3]
    ));

    // Non-voters {4, 5} cannot grant pre-vote quorum.
    let non_voter_votes = [
        (
            4,
            RequestVoteResponse {
                term: 2,
                vote_granted: true,
            },
        ),
        (
            5,
            RequestVoteResponse {
                term: 2,
                vote_granted: true,
            },
        ),
    ];
    assert!(d.step_pre_vote_responses(&non_voter_votes).is_none());
    assert_eq!(d.node().role(), NodeRole::Follower);

    // Single voter {2} reaches quorum (1 self + 1 voter = 2/3) and wins election.
    let voter_vote = [(
        2,
        RequestVoteResponse {
            term: 2,
            vote_granted: true,
        },
    )];
    let req_vote = d
        .step_pre_vote_responses(&voter_vote)
        .expect("1 voter reaches dynamic quorum 2");
    assert!(matches!(
        req_vote,
        DriverAction::SendRequestVote { targets, .. } if targets == vec![2, 3]
    ));
    assert!(d.step_vote_responses(&voter_vote).is_some());
    assert_eq!(d.node().role(), NodeRole::Leader);
    assert_eq!(d.leader_id(), Some(1));

    // CheckQuorum ignores non-voter heartbeat acks from {4, 5} and steps down.
    let leader_term = d.node().current_term();
    let hb_ok = AppendEntriesResponse {
        term: leader_term,
        success: true,
    };
    d.on_heartbeat_response(4, &hb_ok);
    d.on_heartbeat_response(5, &hb_ok);
    let _ = d.tick();
    let _ = d.tick();
    assert_eq!(d.node().role(), NodeRole::Follower);
    assert_eq!(d.leader_id(), None);

    // Re-elect node 1 (now term 3) and verify removing node 1 from committed voters forces step-down.
    assert!(d.step_pre_vote_responses(&voter_vote).is_some());
    let voter_vote_t3 = [(
        2,
        RequestVoteResponse {
            term: d.node().current_term(),
            vote_granted: true,
        },
    )];
    assert!(d.step_vote_responses(&voter_vote_t3).is_some());
    assert_eq!(d.node().role(), NodeRole::Leader);

    let term = d.node().current_term();
    // Voter changes need a commit in the leader's own term first.
    let idx = d.node().last_log_index() + 2;
    let remove = RaftCommand::RemoveVoter { node_id: 1 };
    assert!(d.node_mut().append_leader_entry(remove.clone()).is_err());
    d.node_mut()
        .append_leader_entry(catalog_entry(0, 0).command)
        .unwrap();
    d.node_mut().advance_commit(idx - 1);
    d.node_mut().append_leader_entry(remove).unwrap();
    d.node_mut().advance_commit(idx);
    assert!(!d.node().state().voters.contains(&1));
    assert!(
        d.tick().is_empty(),
        "removed leader must emit no heartbeats"
    );
    assert_eq!(d.node().role(), NodeRole::Follower);
    assert_eq!(d.leader_id(), None);

    // Removed node no longer starts elections or accepts quorum self-promotion.
    let _ = d.tick();
    assert!(d.tick().is_empty());
    assert!(d.step_pre_vote_responses(&voter_vote).is_none());
    assert_eq!(d.node().role(), NodeRole::Follower);
    assert_eq!(d.node().current_term(), term);

    // Follower with committed voters ignores lease arming from a removed leader.
    let mut follower =
        RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1).with_min_election_ticks(3);
    commit_voters(
        follower.node_mut(),
        1,
        vec![
            RaftCommand::AddVoter { node_id: 2 },
            RaftCommand::AddVoter { node_id: 3 },
        ],
    );
    let _ = follower.on_append_entries(AppendEntriesRequest {
        term: 1,
        leader_id: 1,
        prev_log_index: 2,
        prev_log_term: 1,
        entries: Vec::new(),
        leader_commit: 2,
    });
    assert_eq!(follower.leader_id(), None);

    // 2. Added voter 4 outside initial peers [2, 3]: quorum becomes 3 for {1, 2, 3, 4}.
    let mut n_ext = RaftNode::new(1);
    commit_voters(
        &mut n_ext,
        1,
        vec![
            RaftCommand::AddVoter { node_id: 1 },
            RaftCommand::AddVoter { node_id: 2 },
            RaftCommand::AddVoter { node_id: 3 },
            RaftCommand::AddVoter { node_id: 4 },
        ],
    );
    let mut d_ext = RaftDriver::new(n_ext, vec![2, 3], 1, 1);
    let actions = d_ext.tick();
    assert!(matches!(
        actions.as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3, 4]
    ));
    let two_voter_replies = [
        (
            2,
            RequestVoteResponse {
                term: 2,
                vote_granted: true,
            },
        ),
        (
            4,
            RequestVoteResponse {
                term: 2,
                vote_granted: true,
            },
        ),
    ];
    // 1 voter (2) is not enough for quorum 3.
    assert!(d_ext
        .step_pre_vote_responses(&two_voter_replies[..1])
        .is_none());
    // 2 voters (2, 4) reach quorum 3.
    assert!(d_ext.step_pre_vote_responses(&two_voter_replies).is_some());
    assert!(d_ext.step_vote_responses(&two_voter_replies).is_some());
    assert_eq!(d_ext.node().role(), NodeRole::Leader);
}

#[test]
fn raft_driver_rejects_self_echoed_append_entries() {
    use bolt_ha::{AppendEntriesRequest, RaftDriver, RaftNode, RequestVoteRequest};

    let mut follower =
        RaftDriver::new(RaftNode::new(2), vec![1, 3], 5, 1).with_min_election_ticks(3);
    let echo = follower.on_append_entries(AppendEntriesRequest {
        term: 5,
        leader_id: 2,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(!echo.success);
    assert_eq!(echo.term, 0);
    assert_eq!(follower.node().current_term(), 0);
    assert_eq!(follower.leader_id(), None);

    // No leader lease was armed by the self-echo, so a valid RequestVote succeeds.
    let vote = follower.on_request_vote(RequestVoteRequest {
        term: 1,
        candidate_id: 1,
        last_log_index: 0,
        last_log_term: 0,
    });
    assert!(vote.vote_granted);

    // An active leader also ignores a self-echoed higher-term AppendEntries.
    let mut node = RaftNode::new(1);
    node.start_election();
    assert!(node.become_leader());
    let mut leader = RaftDriver::new(node, vec![2, 3], 5, 1);
    let resp = leader.on_append_entries(AppendEntriesRequest {
        term: 9,
        leader_id: 1,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    });
    assert!(!resp.success);
    assert_eq!(leader.node().role(), NodeRole::Leader);
    assert_eq!(leader.node().current_term(), 1);
}

#[test]
fn recovery_handle_worker_fault_records_upstream_dependencies_only_on_success() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
    let qid = QueryId(77);
    let (s1, s2, s3) = (StageId(1), StageId(2), StageId(3));

    // Pre-validation failure (missing partition 99) must NOT record s2 -> s1.
    assert!(matches!(
        coord.handle_worker_fault(qid, s2, &[99], DeviceId(0), "boom", &[s1]),
        Err(BoltError::NotFound(_))
    ));
    coord.register_stage_dependencies(qid, s1, &[s2]).unwrap();

    // Reset with a fresh query and verify successful handle_worker_fault records s2 -> s1.
    let qid2 = QueryId(78);
    coord.schedule_partition(qid2, s2, 0, &[]).unwrap();
    let retries = coord
        .handle_worker_fault(qid2, s2, &[0], DeviceId(0), "ECC", &[s1])
        .expect("fault retry succeeds");
    assert_eq!(retries.len(), 1);
    assert!(matches!(
        coord.register_stage_dependencies(qid2, s1, &[s2]),
        Err(BoltError::InvalidArgument(_))
    ));

    // Successful handle_worker_fault with only completed partitions (to_retry empty) also records s3 -> s1.
    coord.schedule_partition(qid2, s3, 0, &[]).unwrap();
    coord.complete_partition(qid2, s3, 0).unwrap();
    let empty = coord
        .handle_worker_fault(qid2, s3, &[0], DeviceId(1), "late fault", &[s1])
        .expect("completed partition fault is a no-op");
    assert!(empty.is_empty());
    assert!(matches!(
        coord.register_stage_dependencies(qid2, s1, &[s3]),
        Err(BoltError::InvalidArgument(_))
    ));
}

#[test]
fn recovery_execute_stage_rejects_zero_partitions_for_existing_or_registered_stage() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
    let qid = QueryId(91);
    let (dep, s_zero, s_reg, s_att) = (StageId(1), StageId(2), StageId(3), StageId(4));

    // Fresh zero-partition stage succeeds and can be re-run with 0.
    assert!(coord
        .execute_stage_with_recovery(qid, s_zero, 0, &[], |_| panic!("must not run"))
        .unwrap()
        .is_empty());
    assert!(coord
        .execute_stage_with_recovery(qid, s_zero, 0, &[], |_| panic!("must not run"))
        .unwrap()
        .is_empty());

    // Stage with non-zero registered partition count rejects partition_count == 0 without mutating deps.
    coord.register_stage(qid, s_reg, 2);
    assert!(matches!(
        coord.execute_stage_with_recovery(qid, s_reg, 0, &[dep], |_| Ok(())),
        Err(BoltError::Conflict(_))
    ));
    coord
        .register_stage_dependencies(qid, dep, &[s_reg])
        .unwrap();

    // Stage with recorded attempts (even without register_stage) rejects partition_count == 0 without mutating deps.
    coord.schedule_partition(qid, s_att, 0, &[]).unwrap();
    assert!(matches!(
        coord.execute_stage_with_recovery(qid, s_att, 0, &[dep], |_| Ok(())),
        Err(BoltError::Conflict(_))
    ));
    assert_eq!(
        coord.attempts_for(qid, s_att, 0)[0].state,
        StageExecutionState::Running
    );
    coord
        .register_stage_dependencies(qid, dep, &[s_att])
        .unwrap();
}

#[test]
fn raft_wal_legacy_text_without_trailing_newline_appends_binary_cleanly() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().expect("tempdir");
    let wal_path = dir.path().join("legacy_no_nl.wal");

    let legacy_no_newline = concat!(
        r#"{"Meta":{"current_term":2,"voted_for":1}}"#,
        "\n",
        r#"{"Append":{"index":1,"term":2,"command":{"AddNode":{"node_id":"w1","endpoint":"ep1"}}}}"#,
    );
    std::fs::write(&wal_path, legacy_no_newline)
        .expect("write legacy WAL without trailing newline");

    {
        let mut node = RaftNode::open_wal(1, &wal_path).expect("open legacy WAL");
        assert_eq!(node.current_term(), 2);
        assert_eq!(node.log().len(), 1);
        node.start_election(); // term 3 binary frame
        assert!(node.become_leader());
        node.append_leader_entry(RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v".into(),
        })
        .expect("append binary v2 entry after legacy text without trailing newline");
    }

    let reopened = RaftNode::open_wal(1, &wal_path).expect("reopen mixed WAL cleanly");
    assert_eq!(reopened.current_term(), 3);
    assert_eq!(reopened.log().len(), 2);
    assert_eq!(
        reopened.log()[1].command,
        RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v".into(),
        }
    );
}

#[test]
fn watchdog_treats_xid_zero_as_no_event() {
    let wd = GpuHealthWatchdog::new();
    let sample_xid_0 = GpuHealthSample {
        device: DeviceId(0),
        ecc_uncorrectable_errors: 0,
        temp_celsius: 65,
        nvlink_down_lanes: 0,
        xid_code: Some(0),
    };
    assert_eq!(wd.evaluate(&sample_xid_0), HealthVerdict::Healthy);
    // Second evaluation hits the Healthy fast path.
    assert_eq!(wd.evaluate(&sample_xid_0), HealthVerdict::Healthy);

    let warm_xid_0 = GpuHealthSample {
        temp_celsius: 85,
        ..sample_xid_0
    };
    match wd.evaluate(&warm_xid_0) {
        HealthVerdict::Warning(msg) => {
            assert!(msg.contains("thermal"), "expected thermal warning: {msg}");
            assert!(!msg.contains("Xid 0"), "unexpected Xid 0 warning: {msg}");
        }
        other => panic!("expected Warning without Xid 0, got {other:?}"),
    }
}

fn catalog_entry(index: u64, term: u64) -> bolt_ha::LogEntry {
    bolt_ha::LogEntry {
        index,
        term,
        command: RaftCommand::UpdateCatalogEntry {
            key: format!("k{index}"),
            value: "v".into(),
        },
    }
}

fn heartbeat(term: u64, leader_id: u64) -> bolt_ha::AppendEntriesRequest {
    bolt_ha::AppendEntriesRequest {
        term,
        leader_id,
        prev_log_index: 0,
        prev_log_term: 0,
        entries: Vec::new(),
        leader_commit: 0,
    }
}

fn granted(peer: u64, term: u64) -> (u64, bolt_ha::RequestVoteResponse) {
    (
        peer,
        bolt_ha::RequestVoteResponse {
            term,
            vote_granted: true,
        },
    )
}

#[test]
fn raft_first_voter_change_seeds_all_members_and_keeps_cluster_electable() {
    let mut cluster = RaftCluster::new(3).unwrap();
    cluster.elect_leader(1).unwrap();
    cluster
        .propose(RaftCommand::AddVoter { node_id: 4 })
        .unwrap();
    for id in 1..=3 {
        assert_eq!(
            cluster.node(id).unwrap().state().voters,
            [1, 2, 3, 4].into()
        );
    }
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 4 })
        .unwrap();
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 3 })
        .unwrap();
    assert_eq!(cluster.quorum_size(), 2);
    cluster.elect_leader(2).expect("cluster stays electable");
}

#[test]
fn raft_allows_one_voter_change_at_a_time_and_never_removes_the_last_voter() {
    let mut cluster = RaftCluster::new(3).unwrap();
    cluster.elect_leader(1).unwrap();
    let two = vec![
        RaftCommand::RemoveVoter { node_id: 2 },
        RaftCommand::RemoveVoter { node_id: 3 },
    ];
    assert!(cluster.propose_batch(two).is_err());
    assert_eq!(cluster.node(1).unwrap().last_log_index(), 0);

    // A change that misses its quorum stays pending and blocks the next one.
    cluster.fail_node(2).unwrap();
    cluster.fail_node(3).unwrap();
    assert!(cluster
        .propose(RaftCommand::AddVoter { node_id: 4 })
        .is_err());
    cluster.recover_node(2).unwrap();
    cluster.recover_node(3).unwrap();
    assert!(cluster
        .propose(RaftCommand::AddVoter { node_id: 5 })
        .is_err());
    assert_eq!(cluster.node(1).unwrap().last_log_index(), 1);

    // Any later commit also commits the pending change.
    cluster.propose(catalog_entry(0, 0).command).unwrap();
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 4 })
        .unwrap();

    // A new leader must first commit in its own term: an older leader may hold a change it
    // has never seen.
    cluster.elect_leader(2).unwrap();
    assert!(cluster
        .propose(RaftCommand::RemoveVoter { node_id: 1 })
        .is_err());
    cluster.propose(catalog_entry(0, 0).command).unwrap();
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 1 })
        .unwrap();
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 3 })
        .unwrap();
    assert!(cluster
        .propose(RaftCommand::RemoveVoter { node_id: 2 })
        .is_err());
    assert_eq!(cluster.leader_id(), Some(2));
    assert_eq!(cluster.state().unwrap().voters, [2].into());
}

#[test]
fn raft_restarted_nodes_use_the_voter_config_in_their_log() {
    use bolt_ha::{DriverAction, LogEntry, RaftDriver, RaftNode};

    let dir = tempfile::tempdir().unwrap();
    let path = |id: u64| dir.path().join(format!("n{id}.wal"));
    let config: Vec<LogEntry> = (1..=3)
        .map(|id| LogEntry {
            index: id,
            term: 1,
            command: RaftCommand::AddVoter { node_id: id },
        })
        .collect();
    let peers = |id: u64| (1..=5).filter(|&p| p != id).collect::<Vec<u64>>();
    for id in 1..=5 {
        let mut node = RaftNode::open_wal(id, path(id)).unwrap();
        assert!(node.append_entries(1, 0, 0, &config, 3));
    }

    // Commit index is not persisted, so after a restart the voter set is known only from the log.
    let reopen =
        |id: u64| RaftDriver::new(RaftNode::open_wal(id, path(id)).unwrap(), peers(id), 1, 1);
    let mut n1 = reopen(1);
    assert!(matches!(
        n1.tick().as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3]
    ));
    assert!(
        n1.step_pre_vote_responses(&[granted(4, 2), granted(5, 2)])
            .is_none(),
        "votes of non-voters 4 and 5 must not elect node 1 next to a leader elected by 2 and 3"
    );
    let mut n2 = reopen(2);
    assert!(n2.step_pre_vote_responses(&[granted(3, 2)]).is_some());
    assert!(n2.step_vote_responses(&[granted(3, 2)]).is_some());
}

#[test]
fn raft_truncated_voter_change_rolls_back_to_the_previous_config() {
    use bolt_ha::{AppendEntriesRequest, DriverAction, LogEntry, RaftDriver, RaftNode};

    let mut d = RaftDriver::new(RaftNode::new(1), vec![2, 3], 1, 1);
    let config: Vec<LogEntry> = (1..=4)
        .map(|id| LogEntry {
            index: id,
            term: 1,
            command: RaftCommand::AddVoter { node_id: id },
        })
        .collect();
    // Voter 4 (index 4) is received but not committed: it already counts.
    d.on_append_entries(AppendEntriesRequest {
        entries: config,
        leader_commit: 3,
        ..heartbeat(1, 2)
    });
    assert!(matches!(
        d.tick().as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3, 4]
    ));
    // A term-2 leader overwrites index 4.
    let resp = d.on_append_entries(AppendEntriesRequest {
        prev_log_index: 3,
        prev_log_term: 1,
        entries: vec![catalog_entry(4, 2)],
        leader_commit: 3,
        ..heartbeat(2, 3)
    });
    assert!(resp.success);
    assert!(matches!(
        d.tick().as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3]
    ));
}

#[test]
fn raft_driver_pauses_auto_compaction_while_a_follower_lags() {
    use bolt_ha::{AppendEntriesResponse, RaftDriver, RaftNode};

    let mut node = RaftNode::new(1);
    node.start_election();
    assert!(node.become_leader());
    let mut leader = RaftDriver::new(node, vec![2, 3], 5, 1).with_auto_compact_threshold(1);
    leader
        .node_mut()
        .append_leader_entry(catalog_entry(0, 0).command)
        .unwrap();
    leader.node_mut().advance_commit(1);
    let reply = |success| AppendEntriesResponse { term: 1, success };

    leader.on_heartbeat_response(2, &reply(false));
    leader.tick();
    assert_eq!(
        leader.node().snapshot_index(),
        0,
        "entries follower 2 still needs must stay in the log"
    );
    leader.on_heartbeat_response(2, &reply(true));
    leader.tick();
    assert_eq!(leader.node().snapshot_index(), 1);
}

#[test]
fn raft_wal_snapshot_above_16_mib_compacts_and_reopens() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("big.wal");
    let mut node = RaftNode::open_wal(1, &path).unwrap();
    node.start_election();
    assert!(node.become_leader());
    for key in ["a", "b"] {
        let e = node
            .append_leader_entry(RaftCommand::UpdateCatalogEntry {
                key: key.into(),
                value: "x".repeat(9 * 1024 * 1024),
            })
            .unwrap();
        node.advance_commit(e.index);
    }
    node.compact_snapshot(2).expect("18 MiB snapshot");
    drop(node);
    let node = RaftNode::open_wal(1, &path).unwrap();
    assert_eq!(node.snapshot_index(), 2);
    assert_eq!(node.state().catalog_entries["b"].len(), 9 * 1024 * 1024);
}

#[test]
fn raft_driver_hung_peer_does_not_block_drive_tick() {
    use std::future::Future;
    use std::sync::mpsc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::time::Duration;

    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, RaftDriver, RaftNode, RaftTransport,
        RequestVoteRequest, RequestVoteResponse,
    };

    struct HungPeer2(mpsc::Sender<u64>);

    #[async_trait::async_trait]
    impl RaftTransport for HungPeer2 {
        async fn send_request_vote(
            &self,
            target: u64,
            req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            if target == 2 {
                std::future::pending::<()>().await;
            }
            Ok(granted(target, req.term).1)
        }

        async fn send_pre_vote(
            &self,
            target: u64,
            req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            self.send_request_vote(target, req).await
        }

        async fn send_append_entries(
            &self,
            target: u64,
            req: AppendEntriesRequest,
        ) -> bolt_core_spi::BoltResult<AppendEntriesResponse> {
            if target == 2 {
                std::future::pending::<()>().await;
            }
            self.0.send(target).unwrap();
            Ok(AppendEntriesResponse {
                term: req.term,
                success: true,
            })
        }
    }

    struct Unpark(std::thread::Thread);
    impl Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
    }
    fn block_on<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
        loop {
            match fut.as_mut().poll(&mut Context::from_waker(&waker)) {
                Poll::Ready(out) => return out,
                Poll::Pending => std::thread::park(),
            }
        }
    }

    let (hb_tx, hb_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    // On its own thread, so a driver that waits for the hung peer fails the test, not hangs it.
    std::thread::spawn(move || {
        let transport = HungPeer2(hb_tx);
        let mut driver =
            RaftDriver::new(RaftNode::new(1), vec![2, 3], 2, 1).with_check_quorum(true);
        for _ in 0..6 {
            block_on(driver.drive_tick(&transport)).unwrap();
        }
        done_tx.send(driver.node().role()).unwrap();
    });
    let role = done_rx
        .recv_timeout(Duration::from_secs(20))
        .expect("hung peer 2 must not block drive_tick");
    assert_eq!(role, NodeRole::Leader);
    assert_eq!(hb_rx.iter().count(), 5, "peer 3 gets every heartbeat");
}

#[test]
fn raft_driver_lockstep_candidates_do_not_split_votes_forever() {
    use bolt_ha::{DriverAction, RaftDriver, RaftNode};

    // Node 3 is down, so nodes 1 and 2 need each other's vote.
    let mut nodes =
        [(1, 2), (2, 1)].map(|(id, peer)| RaftDriver::new(RaftNode::new(id), vec![peer, 3], 4, 1));
    for _ in 0..2_000 {
        let mut candidates = Vec::new();
        for i in 0..2 {
            for action in nodes[i].tick() {
                if let DriverAction::SendPreVote { req, .. } = action {
                    candidates.push((i, nodes[1 - i].on_pre_vote(req)));
                }
            }
        }
        let vote_requests: Vec<_> = candidates
            .into_iter()
            .filter_map(|(i, resp)| {
                let peer = nodes[1 - i].node().id();
                nodes[i]
                    .step_pre_vote_responses(&[(peer, resp)])
                    .map(|a| (i, a))
            })
            .collect();
        for (i, action) in vote_requests {
            if let DriverAction::SendRequestVote { req, .. } = action {
                let peer = nodes[1 - i].node().id();
                let resp = nodes[1 - i].on_request_vote(req);
                if nodes[i].step_vote_responses(&[(peer, resp)]).is_some() {
                    return;
                }
            }
        }
    }
    panic!("two equal nodes never elected a leader");
}

#[test]
fn raft_driver_resets_timer_for_leader_missing_from_its_voter_config() {
    use bolt_ha::{AppendEntriesRequest, LogEntry, RaftDriver, RaftNode};

    let mut d = RaftDriver::new(RaftNode::new(1), vec![2, 3], 2, 1);
    let config: Vec<LogEntry> = (1..=3)
        .map(|id| LogEntry {
            index: id,
            term: 1,
            command: RaftCommand::AddVoter { node_id: id },
        })
        .collect();
    d.on_append_entries(AppendEntriesRequest {
        entries: config,
        leader_commit: 3,
        ..heartbeat(1, 2)
    });
    // Voter 4 was added and won term 2, but this node has not received that change yet.
    for _ in 0..5 {
        d.on_append_entries(AppendEntriesRequest {
            prev_log_index: 4,
            prev_log_term: 1,
            ..heartbeat(2, 4)
        });
        assert!(d.tick().is_empty(), "a live leader must suppress elections");
    }
}

#[test]
fn raft_wal_recovery_truncates_only_an_all_zero_tail() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("zeros.wal");
    {
        let mut node = RaftNode::open_wal(1, &path).unwrap();
        node.start_election();
        assert!(node.become_leader());
        node.append_leader_entry(catalog_entry(0, 0).command)
            .unwrap();
    }
    let good = std::fs::read(&path).unwrap();
    for zeros in [1usize, 3, 4096, 100_000] {
        let mut raw = good.clone();
        raw.resize(good.len() + zeros, 0);
        std::fs::write(&path, &raw).unwrap();
        assert!(RaftNode::open_wal(1, &path).is_err());
        let node = RaftNode::open_wal_recovering_torn_tail(1, &path)
            .unwrap_or_else(|e| panic!("{zeros} zero bytes: {e}"));
        assert_eq!((node.current_term(), node.log().len()), (1, 1));
        assert_eq!(std::fs::read(&path).unwrap(), good);
    }
    // Zeros followed by a valid record are corruption, not a tail.
    let mut raw = good.clone();
    raw.resize(good.len() + 4096, 0);
    raw.extend_from_slice(&good);
    std::fs::write(&path, &raw).unwrap();
    assert!(RaftNode::open_wal_recovering_torn_tail(1, &path).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), raw);
}

#[test]
fn raft_wal_open_deletes_stale_compaction_temps_only() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("n.wal");
    let stale = dir.path().join("n.wal.tmp.4242.7");
    let keep = ["n.wal.tmp.bak", "n.wal.tmp.1.x", "other.wal.tmp.4242.7"];
    std::fs::write(&stale, b"half a snapshot").unwrap();
    for name in keep {
        std::fs::write(dir.path().join(name), b"x").unwrap();
    }
    RaftNode::open_wal(1, &path).unwrap();
    assert!(!stale.exists());
    for name in keep {
        assert!(dir.path().join(name).exists(), "{name}");
    }
}

#[test]
fn raft_wal_is_locked_while_open_even_after_compaction() {
    use bolt_ha::RaftNode;

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("locked.wal");
    let mut node = RaftNode::open_wal(1, &path).unwrap();
    assert!(RaftNode::open_wal(1, &path).is_err());

    node.start_election();
    assert!(node.become_leader());
    node.append_leader_entry(catalog_entry(0, 0).command)
        .unwrap();
    node.advance_commit(1);
    node.compact_snapshot(1).unwrap();
    assert!(RaftNode::open_wal_recovering_torn_tail(1, &path).is_err());

    drop(node);
    assert_eq!(RaftNode::open_wal(1, &path).unwrap().snapshot_index(), 1);
}

#[test]
fn raft_driver_check_quorum_survives_heartbeat_interval_above_election_timeout() {
    use bolt_ha::{AppendEntriesResponse, DriverAction, RaftDriver, RaftNode};

    let mut leader = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 10).with_check_quorum(true);
    assert!(leader.step_pre_vote_responses(&[granted(2, 1)]).is_some());
    assert!(leader.step_vote_responses(&[granted(2, 1)]).is_some());
    for _ in 0..20 {
        for action in leader.tick() {
            if matches!(action, DriverAction::SendHeartbeat { .. }) {
                leader.on_heartbeat_response(
                    2,
                    &AppendEntriesResponse {
                        term: 1,
                        success: true,
                    },
                );
            }
        }
    }
    assert_eq!(leader.node().role(), NodeRole::Leader);
}

#[test]
fn raft_driver_check_quorum_leader_rejects_pre_vote() {
    use bolt_ha::{RaftDriver, RaftNode, RequestVoteRequest};

    let mut leader = RaftDriver::new(RaftNode::new(1), vec![2, 3], 3, 1)
        .with_min_election_ticks(3)
        .with_check_quorum(true);
    assert!(leader.step_pre_vote_responses(&[granted(2, 1)]).is_some());
    assert!(leader.step_vote_responses(&[granted(2, 1)]).is_some());
    let req = RequestVoteRequest {
        term: 2,
        candidate_id: 3,
        last_log_index: 0,
        last_log_term: 0,
    };
    // Node 3 misses heartbeats while node 2 still hears the leader: the leader's own grant
    // must not complete node 3's 2/3 pre-vote quorum.
    assert!(!leader.on_pre_vote(req.clone()).vote_granted);

    // Once CheckQuorum steps the leader down, pre-votes are granted again.
    for _ in 0..3 {
        leader.tick();
    }
    assert_eq!(leader.node().role(), NodeRole::Follower);
    assert!(leader.on_pre_vote(req).vote_granted);
}

#[test]
fn recovery_rerun_of_failed_stage_runs_only_unfinished_partitions() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], Arc::clone(&wd));
    let (qid, stage) = (QueryId(5), StageId(1));
    coord
        .execute_stage_with_recovery(qid, stage, 2, &[], |a| match a.partition_id {
            0 => Ok(()),
            _ => Err((a.assigned_device, "gpu lost".into())),
        })
        .expect_err("partition 1 lost all GPUs");

    wd.uncordon(DeviceId(0));
    let mut ran = Vec::new();
    let done = coord
        .execute_stage_with_recovery(qid, stage, 2, &[], |a| {
            ran.push(a.partition_id);
            Ok(())
        })
        .expect("re-run finishes the stage");
    assert_eq!(ran, vec![1]);
    let mut pids: Vec<u32> = done.iter().map(|a| a.partition_id).collect();
    pids.sort_unstable();
    assert_eq!(pids, vec![0, 1]);
    assert!(coord.is_stage_completed(qid, stage));
}

#[test]
fn recovery_rerun_with_other_partition_count_starts_the_stage_over() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], Arc::clone(&wd));
    let (qid, stage) = (QueryId(6), StageId(1));
    coord
        .execute_stage_with_recovery(qid, stage, 4, &[], |a| match a.partition_id {
            0 => Ok(()),
            _ => Err((a.assigned_device, "gpu lost".into())),
        })
        .expect_err("stage fails");

    wd.uncordon(DeviceId(0));
    let mut ran = Vec::new();
    coord
        .execute_stage_with_recovery(qid, stage, 2, &[], |a| {
            ran.push(a.partition_id);
            Ok(())
        })
        .expect("re-run with fewer partitions");
    // Partition 0 of 2 holds other rows than partition 0 of 4, so it runs again.
    assert_eq!(ran, vec![0, 1]);
    assert!(coord.is_stage_completed(qid, stage));
    assert!(coord.is_query_completed(qid));
    // A completed stage is never repartitioned: its outputs may already be consumed.
    assert!(coord
        .execute_stage_with_recovery(qid, stage, 3, &[], |_| Ok(()))
        .is_err());
}

#[test]
fn recovery_evict_query_leaves_neighbouring_queries_alone() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], wd);
    let max = StageId(u64::MAX);
    for q in [1, 2, 3] {
        coord
            .execute_stage_with_recovery(QueryId(q), max, 1, &[StageId(1)], |_| Ok(()))
            .unwrap();
        coord.record_shuffle_outputs(QueryId(q), max, vec!["s".into()]);
    }
    coord.evict_query(QueryId(2));
    for (q, kept) in [(1, true), (2, false), (3, true)] {
        assert_eq!(coord.is_query_completed(QueryId(q)), kept);
        assert_eq!(coord.shuffle_outputs(QueryId(q), max).len(), kept as usize);
    }
}

/// Node 1 of voters 1, 2 and 3, whose log ends with its own removal at index 2.
fn removed_node(commit_index: u64) -> bolt_ha::RaftNode {
    let entries: Vec<_> = [
        RaftCommand::SetVoters {
            voters: [1, 2, 3].into(),
        },
        RaftCommand::RemoveVoter { node_id: 1 },
    ]
    .into_iter()
    .zip(1..)
    .map(|(command, index)| bolt_ha::LogEntry {
        index,
        term: 1,
        command,
    })
    .collect();
    let mut node = bolt_ha::RaftNode::new(1);
    assert!(node.append_entries(1, 0, 0, &entries, commit_index));
    node
}

#[test]
fn raft_removed_node_campaigns_without_its_own_vote_until_the_removal_commits() {
    use bolt_ha::{DriverAction, RaftDriver};

    // Node 1 may be the only one left holding the uncommitted removal, so it must be able to win.
    let mut pending = RaftDriver::new(removed_node(1), vec![2, 3], 1, 1);
    assert!(matches!(
        pending.tick().as_slice(),
        [DriverAction::SendPreVote { targets, .. }] if targets == &vec![2, 3]
    ));
    assert!(pending.step_pre_vote_responses(&[granted(2, 2)]).is_none());
    let both = [granted(2, 2), granted(3, 2)];
    assert!(pending.step_pre_vote_responses(&both).is_some());
    assert!(pending.step_vote_responses(&both).is_some());

    let mut removed = RaftDriver::new(removed_node(2), vec![2, 3], 1, 1);
    assert!(removed.tick().is_empty());
    assert!(removed.step_pre_vote_responses(&both).is_none());
    removed.node_mut().start_election();
    assert!(removed.step_vote_responses(&both).is_none());
}

#[test]
fn raft_empty_voter_set_in_a_snapshot_survives_a_restart() {
    use bolt_ha::{LogEntry, RaftDriver, RaftNode};

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("n1.wal");
    let entries = [
        RaftCommand::AddVoter { node_id: 1 },
        RaftCommand::RemoveVoter { node_id: 1 },
    ]
    .into_iter()
    .zip(1..)
    .map(|(command, index)| LogEntry {
        index,
        term: 1,
        command,
    })
    .collect::<Vec<_>>();
    let mut node = RaftNode::open_wal(1, &path).unwrap();
    assert!(node.append_entries(1, 0, 0, &entries, 2));
    node.compact_snapshot(2).unwrap();
    drop(node);

    let mut driver = RaftDriver::new(RaftNode::open_wal(1, &path).unwrap(), vec![2, 3], 1, 1);
    assert!(driver.tick().is_empty());
}

#[test]
fn raft_bare_node_refuses_a_voter_change_before_it_knows_the_members() {
    let mut node = bolt_ha::RaftNode::new(1);
    node.start_election();
    assert!(node.become_leader());
    assert!(node
        .append_leader_entry(RaftCommand::AddVoter { node_id: 4 })
        .is_err());
    node.append_leader_entry(RaftCommand::SetVoters {
        voters: [1, 2, 3].into(),
    })
    .unwrap();
}

#[test]
fn raft_set_voters_cannot_swap_a_voter_in_one_step() {
    let mut cluster = RaftCluster::new(3).unwrap();
    cluster.elect_leader(1).unwrap();
    // {1, 3} and {2, 4} are disjoint majorities of the old and the new set.
    assert!(cluster
        .propose(RaftCommand::SetVoters {
            voters: [1, 2, 4].into(),
        })
        .is_err());
    cluster
        .propose(RaftCommand::SetVoters {
            voters: [1, 2, 3, 4].into(),
        })
        .unwrap();
}

#[test]
fn raft_votes_of_removed_nodes_do_not_elect_a_leader() {
    let mut cluster = RaftCluster::new(5).unwrap();
    cluster.elect_leader(1).unwrap();
    for node_id in [5, 4] {
        cluster
            .propose(RaftCommand::RemoveVoter { node_id })
            .unwrap();
    }
    cluster.fail_node(2).unwrap();
    cluster.fail_node(3).unwrap();
    assert!(cluster.elect_leader(1).is_err());
}

#[test]
fn raft_auto_compaction_waits_for_its_threshold() {
    use bolt_ha::{RaftDriver, RaftNode};

    let mut node = RaftNode::new(1);
    node.start_election();
    assert!(node.become_leader());
    let mut leader = RaftDriver::new(node, vec![2, 3], 5, 1).with_auto_compact_threshold(2);
    for (index, compacted_to) in [(1, 0), (2, 2)] {
        let command = catalog_entry(0, 0).command;
        leader.node_mut().append_leader_entry(command).unwrap();
        leader.node_mut().advance_commit(index);
        leader.tick();
        assert_eq!(leader.node().snapshot_index(), compacted_to);
    }
}

#[test]
fn raft_leader_refuses_pre_votes_only_with_min_election_ticks_and_check_quorum() {
    use bolt_ha::{RaftDriver, RaftNode, RequestVoteRequest};

    for (min_ticks, check_quorum, granted) in [(0, true, true), (3, false, true), (3, true, false)]
    {
        let mut node = RaftNode::new(1);
        node.start_election();
        assert!(node.become_leader());
        let leader = RaftDriver::new(node, vec![2, 3], 5, 1)
            .with_min_election_ticks(min_ticks)
            .with_check_quorum(check_quorum);
        let resp = leader.on_pre_vote(RequestVoteRequest {
            term: 2,
            candidate_id: 2,
            last_log_index: 0,
            last_log_term: 0,
        });
        assert_eq!(resp.vote_granted, granted, "{min_ticks} {check_quorum}");
    }
}

#[test]
fn raft_append_entries_duplicate_shorter_batch_commits_without_truncating_suffix() {
    use bolt_ha::{LogEntry, RaftNode};

    let mut follower = RaftNode::new(2);
    let entries: Vec<LogEntry> = (1..=3)
        .map(|index| LogEntry {
            index,
            term: 2,
            command: RaftCommand::AddNode {
                node_id: format!("w{index}"),
                endpoint: format!("10.0.0.{index}:50051"),
            },
        })
        .collect();

    assert!(follower.append_entries(2, 0, 0, &entries, 0));
    assert_eq!(follower.last_log_index(), 3);
    assert_eq!(follower.commit_index(), 0);

    // Out-of-order / duplicate shorter AppendEntries in the same term must commit index 1
    // without truncating entries 2..=3.
    assert!(follower.append_entries(2, 0, 0, &entries[..1], 1));
    assert_eq!(follower.commit_index(), 1);
    assert_eq!(follower.last_applied(), 1);
    assert_eq!(follower.last_log_index(), 3);
    assert_eq!(
        follower.log().iter().map(Arc::as_ref).collect::<Vec<_>>(),
        entries.iter().collect::<Vec<_>>()
    );
    assert!(follower.state().nodes.contains_key("w1"));
    assert!(!follower.state().nodes.contains_key("w2"));
}

#[test]
fn raft_driver_single_voter_self_elects_with_zero_peer_rpcs() {
    use std::future::Future;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    use bolt_ha::{
        AppendEntriesRequest, AppendEntriesResponse, RaftDriver, RaftNode, RaftTransport,
        RequestVoteRequest, RequestVoteResponse,
    };

    struct CountingTransport {
        rpcs: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl RaftTransport for CountingTransport {
        async fn send_pre_vote(
            &self,
            _target: u64,
            _req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            self.rpcs.fetch_add(1, Ordering::SeqCst);
            panic!("single-voter driver must not send PreVote RPCs");
        }

        async fn send_request_vote(
            &self,
            _target: u64,
            _req: RequestVoteRequest,
        ) -> bolt_core_spi::BoltResult<RequestVoteResponse> {
            self.rpcs.fetch_add(1, Ordering::SeqCst);
            panic!("single-voter driver must not send RequestVote RPCs");
        }

        async fn send_append_entries(
            &self,
            _target: u64,
            _req: AppendEntriesRequest,
        ) -> bolt_core_spi::BoltResult<AppendEntriesResponse> {
            self.rpcs.fetch_add(1, Ordering::SeqCst);
            panic!("single-voter driver must not send AppendEntries RPCs");
        }
    }

    fn block_on_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("single-voter drive_tick unexpectedly pending"),
        }
    }

    let transport = CountingTransport {
        rpcs: AtomicUsize::new(0),
    };
    let mut driver = RaftDriver::new(RaftNode::new(1), Vec::new(), 2, 1).with_check_quorum(true);

    block_on_ready(driver.drive_tick(&transport)).unwrap();
    assert_eq!(driver.node().role(), NodeRole::Follower);

    block_on_ready(driver.drive_tick(&transport)).unwrap();
    assert_eq!(driver.node().role(), NodeRole::Leader);
    assert_eq!(driver.leader_id(), Some(1));
    assert_eq!(driver.node().current_term(), 1);
    assert_eq!(transport.rpcs.load(Ordering::SeqCst), 0);

    // Subsequent leader ticks stay leader with zero peer RPCs even under check_quorum.
    for _ in 0..3 {
        block_on_ready(driver.drive_tick(&transport)).unwrap();
    }
    assert_eq!(driver.node().role(), NodeRole::Leader);
    assert_eq!(transport.rpcs.load(Ordering::SeqCst), 0);
}

#[test]
fn raft_4_voter_quorum_boundary_tolerates_one_failure_blocks_on_two() {
    let mut cluster = RaftCluster::new(5).expect("5-node cluster");
    cluster.elect_leader(1).expect("node 1 elected");
    cluster
        .propose(RaftCommand::RemoveVoter { node_id: 5 })
        .expect("shrink to 4 voters");
    assert_eq!(cluster.quorum_size(), 3);

    // 1 failure leaves 3/4 voters alive: election, writes, and linearizable reads succeed.
    cluster.fail_node(1).unwrap();
    let term2 = cluster
        .elect_leader(2)
        .expect("node 2 wins with 3/4 voters");
    assert!(term2 > 1);
    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v1".into(),
        })
        .expect("commit with 3/4 voters");
    assert_eq!(
        cluster.state().unwrap().catalog_entries.get("k"),
        Some(&"v1".to_string())
    );

    // 2nd failure leaves only 2/4 voters alive: writes, linearizable reads, and elections block.
    cluster.fail_node(4).unwrap();
    assert!(cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v2".into(),
        })
        .is_err());
    assert!(cluster.state().is_err());
    assert!(cluster.elect_leader(3).is_err());

    // Recovering 1 voter restores 3/4 quorum.
    cluster.recover_node(4).unwrap();
    cluster
        .elect_leader(3)
        .expect("node 3 wins once 3/4 voters are alive");
    cluster
        .propose(RaftCommand::UpdateCatalogEntry {
            key: "k".into(),
            value: "v3".into(),
        })
        .expect("commit succeeds again with 3/4 voters");
    assert_eq!(
        cluster.state().unwrap().catalog_entries.get("k"),
        Some(&"v3".to_string())
    );
}
