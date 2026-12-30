// SPDX-License-Identifier: BUSL-1.1

use bolt_core_spi::{QueryId, StreamPriority, TenantId};
use bolt_distributed::{ResourcePool, WfqScheduler};

#[test]
fn wfq_scheduler_enforces_priority_isolation_and_prevents_starvation() {
    let sched = WfqScheduler::new(1_000);
    sched
        .register_pool(ResourcePool {
            name: "realtime_dashboards".into(),
            vram_fraction: 0.6,
            priority: StreamPriority::High,
            max_concurrency: 32,
            preemptible: false,
        })
        .unwrap();
    sched
        .register_pool(ResourcePool {
            name: "batch_etl".into(),
            vram_fraction: 0.4,
            priority: StreamPriority::Low,
            max_concurrency: 8,
            preemptible: true,
        })
        .unwrap();

    // Duplicate & over-allocation rejected.
    assert!(sched
        .register_pool(ResourcePool {
            name: "batch_etl".into(),
            vram_fraction: 0.1,
            priority: StreamPriority::Low,
            max_concurrency: 1,
            preemptible: true,
        })
        .is_err());
    assert!(sched
        .register_pool(ResourcePool {
            name: "overflow".into(),
            vram_fraction: 0.1,
            priority: StreamPriority::Normal,
            max_concurrency: 1,
            preemptible: false,
        })
        .is_err());

    // Batch query exceeding its 40% VRAM share (400) is rejected on enqueue.
    assert!(sched
        .enqueue(QueryId(99), TenantId(1), "batch_etl", 500)
        .is_err());

    // Enqueue 6 dashboard queries and 6 batch queries.
    for i in 0..6 {
        sched
            .enqueue(QueryId(100 + i), TenantId(1), "realtime_dashboards", 50)
            .unwrap();
        sched
            .enqueue(QueryId(200 + i), TenantId(2), "batch_etl", 50)
            .unwrap();
    }

    let mut admitted = Vec::new();
    while let Some(a) = sched.try_admit() {
        admitted.push(a);
    }
    assert_eq!(admitted.len(), 12);
    assert_eq!(sched.queued_len(), 0);
    assert_eq!(sched.active_len(), 12);

    // High-priority dashboard admitted first with hardware StreamPriority::High.
    assert_eq!(admitted[0].query.pool_name, "realtime_dashboards");
    assert_eq!(admitted[0].stream_priority, StreamPriority::High);
    assert!(!admitted[0].preemptible);

    // First 8 admissions must heavily favor dashboards while still admitting batch (no starvation).
    let high_in_first_8 = admitted
        .iter()
        .take(8)
        .filter(|a| a.query.pool_name == "realtime_dashboards")
        .count();
    let low_in_first_8 = 8 - high_in_first_8;
    assert!(
        high_in_first_8 >= 5,
        "expected dashboards favored, got {high_in_first_8}"
    );
    assert!(
        low_in_first_8 >= 1,
        "batch queries must not starve, got {low_in_first_8}"
    );

    // Only batch queries are reported as preemptible victims.
    let victims = sched.preemptible_active();
    assert_eq!(victims.len(), 6);
    assert!(victims.iter().all(|id| id.0 >= 200));

    // Releasing frees pool VRAM accounting.
    assert_eq!(sched.pool_active_vram("batch_etl"), Some(300));
    assert!(sched.release(QueryId(200)));
    assert!(!sched.release(QueryId(200)));
    assert_eq!(sched.pool_active_vram("batch_etl"), Some(250));
    assert_eq!(
        sched.pool_priority("realtime_dashboards"),
        Some(StreamPriority::High)
    );
}

#[test]
fn wfq_scheduler_prevents_large_query_starvation_and_rebases_virtual_time() {
    let sched = WfqScheduler::new(100);
    sched
        .register_pool(ResourcePool {
            name: "p".into(),
            vram_fraction: 1.0,
            priority: StreamPriority::Normal,
            max_concurrency: 8,
            preemptible: false,
        })
        .unwrap();

    // Admit a 60B query leaving 40B free, then queue a 60B head query + 6 small 10B queries.
    sched.enqueue(QueryId(1), TenantId(1), "p", 60).unwrap();
    assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));

    sched.enqueue(QueryId(2), TenantId(1), "p", 60).unwrap(); // large head query
    for i in 0..6 {
        sched
            .enqueue(QueryId(10 + i), TenantId(1), "p", 10)
            .unwrap();
    }

    // At most MAX_BYPASS_COUNT (4) small queries may bypass the large head query.
    let mut bypassed = Vec::new();
    for _ in 0..4 {
        let a = sched.try_admit().expect("bypass allowed before cap");
        bypassed.push(a.query.query_id);
        assert!(sched.release(a.query.query_id));
    }
    assert_eq!(bypassed.len(), 4);
    // 5th bypass is blocked to prevent starving QueryId(2).
    assert!(sched.try_admit().is_none());

    // Once QueryId(1) releases, QueryId(2) is admitted immediately.
    assert!(sched.release(QueryId(1)));
    assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(2));
    assert!(sched.global_virtual_time() > 0.0);

    // Drain remaining queries and verify virtual time rebases to 0.0 when idle.
    assert!(sched.release(QueryId(2)));
    while let Some(a) = sched.try_admit() {
        assert!(sched.release(a.query.query_id));
    }
    assert_eq!(sched.active_len(), 0);
    assert_eq!(sched.queued_len(), 0);
    assert_eq!(sched.global_virtual_time(), 0.0);
}

#[test]
fn wfq_scheduler_allows_other_pool_small_query_when_large_head_blocked_on_global_vram() {
    let sched = WfqScheduler::new(100);
    sched
        .register_pool(ResourcePool {
            name: "big".into(),
            vram_fraction: 0.8,
            priority: StreamPriority::Normal,
            max_concurrency: 8,
            preemptible: false,
        })
        .unwrap();
    sched
        .register_pool(ResourcePool {
            name: "small".into(),
            vram_fraction: 0.2,
            priority: StreamPriority::Normal,
            max_concurrency: 8,
            preemptible: false,
        })
        .unwrap();

    // Occupy 40B in "big" (40B left in pool, 60B left globally).
    sched.enqueue(QueryId(1), TenantId(1), "big", 40).unwrap();
    assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));

    // Large head query in "big" needs 50B (exceeds remaining 40B in pool / waits to drain).
    sched.enqueue(QueryId(2), TenantId(1), "big", 50).unwrap();
    for i in 0..4 {
        sched
            .enqueue(QueryId(10 + i), TenantId(1), "big", 10)
            .unwrap();
    }
    // Reach MAX_BYPASS_COUNT (4) on "big".
    for _ in 0..4 {
        let a = sched.try_admit().expect("bypass allowed before cap");
        assert!(sched.release(a.query.query_id));
    }

    // An unrelated small query in "small" fitting within remaining global VRAM must still be admitted.
    sched
        .enqueue(QueryId(99), TenantId(2), "small", 10)
        .unwrap();
    let admitted = sched
        .try_admit()
        .expect("unrelated small query should not stall when large head is blocked");
    assert_eq!(admitted.query.query_id, QueryId(99));
}

#[test]
fn wfq_vram_budget_clamps_invalid_fractions() {
    let base = ResourcePool {
        name: "p".into(),
        vram_fraction: 0.5,
        priority: StreamPriority::Normal,
        max_concurrency: 4,
        preemptible: false,
    };
    assert_eq!(
        ResourcePool {
            vram_fraction: f64::NAN,
            ..base.clone()
        }
        .vram_budget(1000),
        0
    );
    assert_eq!(
        ResourcePool {
            vram_fraction: -0.5,
            ..base.clone()
        }
        .vram_budget(1000),
        0
    );
    assert_eq!(
        ResourcePool {
            vram_fraction: 2.0,
            ..base.clone()
        }
        .vram_budget(1000),
        1000
    );
    assert_eq!(
        ResourcePool {
            vram_fraction: f64::INFINITY,
            ..base
        }
        .vram_budget(1000),
        0
    );
}

#[test]
fn wfq_scheduler_enforces_max_queue_depth() {
    let sched = WfqScheduler::new(1_000).with_max_queue_depth(2);
    sched
        .register_pool(ResourcePool {
            name: "p".into(),
            vram_fraction: 1.0,
            priority: StreamPriority::Normal,
            max_concurrency: 4,
            preemptible: false,
        })
        .unwrap();

    sched.enqueue(QueryId(1), TenantId(1), "p", 100).unwrap();
    sched.enqueue(QueryId(2), TenantId(1), "p", 100).unwrap();
    let err = sched
        .enqueue(QueryId(3), TenantId(1), "p", 100)
        .expect_err("queue exceeding max_queue_depth must return Conflict");
    assert!(matches!(err, bolt_core_spi::BoltError::Conflict(_)));
    assert_eq!(sched.queued_len(), 2);

    // Admitting or cancelling frees queue capacity for a new query.
    let admitted = sched.try_admit().unwrap();
    assert_eq!(admitted.query.query_id, QueryId(1));
    sched.enqueue(QueryId(3), TenantId(1), "p", 100).unwrap();
    assert_eq!(sched.queued_len(), 2);
}

#[test]
fn resource_pool_weight_guards_non_finite_and_non_positive_vram_fraction() {
    for bad in [0.0, -0.25, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let pool = ResourcePool {
            name: "p".into(),
            vram_fraction: bad,
            priority: StreamPriority::High,
            max_concurrency: 1,
            preemptible: false,
        };
        assert_eq!(pool.weight(), 0.0, "expected 0.0 weight for {bad}");
    }
    let valid = ResourcePool {
        name: "ok".into(),
        vram_fraction: 0.25,
        priority: StreamPriority::High,
        max_concurrency: 1,
        preemptible: false,
    };
    assert!((valid.weight() - 1.0).abs() < 1e-12);
}

#[test]
fn resource_pool_validate_rejects_untrimmed_and_control_char_names() {
    for bad_name in [
        "",
        "   ",
        " lead",
        "trail ",
        "bad\0name",
        "bad\nname",
        "a\tb",
    ] {
        let pool = ResourcePool {
            name: bad_name.into(),
            vram_fraction: 0.5,
            priority: StreamPriority::Normal,
            max_concurrency: 1,
            preemptible: false,
        };
        assert!(
            matches!(
                pool.validate(),
                Err(bolt_core_spi::BoltError::InvalidArgument(_))
            ),
            "expected InvalidArgument for pool name {bad_name:?}"
        );
    }
}

fn pool(name: &str, vram_fraction: f64) -> ResourcePool {
    ResourcePool {
        name: name.into(),
        vram_fraction,
        priority: StreamPriority::Normal,
        max_concurrency: 4,
        preemptible: false,
    }
}

#[test]
fn one_pool_cannot_fill_the_shared_queue() {
    let sched = WfqScheduler::new(1_000).with_max_queue_depth(10);
    sched.register_pool(pool("noisy", 0.5)).unwrap();
    sched.register_pool(pool("quiet", 0.5)).unwrap();

    for i in 0..5 {
        sched.enqueue(QueryId(i), TenantId(1), "noisy", 1).unwrap();
    }
    assert!(matches!(
        sched.enqueue(QueryId(5), TenantId(1), "noisy", 1),
        Err(bolt_core_spi::BoltError::Conflict(_))
    ));
    sched
        .enqueue(QueryId(100), TenantId(2), "quiet", 1)
        .expect("a full neighbour pool must not block this one");
    // Admission frees a slot in the noisy pool's own share.
    while sched.try_admit().is_some() {}
    sched.enqueue(QueryId(5), TenantId(1), "noisy", 1).unwrap();
}

#[test]
fn pool_budgets_never_add_up_to_more_than_total_vram() {
    // Fractions may exceed 1.0 by rounding (1e-9); the byte budgets must not.
    let sched = WfqScheduler::new(10_000_000_000);
    sched.register_pool(pool("a", 0.5 + 5e-10)).unwrap();
    sched.register_pool(pool("b", 0.5)).unwrap();
    sched
        .enqueue(QueryId(1), TenantId(1), "a", 5_000_000_005)
        .unwrap();
    assert!(matches!(
        sched.enqueue(QueryId(2), TenantId(2), "b", 4_999_999_996),
        Err(bolt_core_spi::BoltError::OutOfMemory { .. })
    ));
    sched
        .enqueue(QueryId(2), TenantId(2), "b", 4_999_999_995)
        .unwrap();
    // Both pools at their full budget fit together, so no pool ever waits for another one.
    assert!(sched.try_admit().is_some());
    assert!(sched.try_admit().is_some());
}

#[test]
fn try_admit_id_only_admits_winning_wfq_candidate() {
    let sched = WfqScheduler::new(1_000);
    sched.register_pool(pool("a", 0.5)).unwrap();
    sched.register_pool(pool("b", 0.5)).unwrap();

    sched.enqueue(QueryId(1), TenantId(1), "a", 100).unwrap();
    sched.enqueue(QueryId(2), TenantId(2), "b", 100).unwrap();

    // Query 2 is queued behind Query 1 (equal finish time, earlier enqueue_seq wins).
    assert!(sched.try_admit_id(QueryId(2)).is_none());
    assert!(sched.try_admit_id(QueryId(999)).is_none());
    assert_eq!(sched.queued_len(), 2);
    assert_eq!(sched.active_len(), 0);

    // Winning candidate is admitted cleanly.
    let admitted = sched.try_admit_id(QueryId(1)).unwrap();
    assert_eq!(admitted.query.query_id, QueryId(1));
    assert_eq!(sched.queued_len(), 1);
    assert_eq!(sched.active_len(), 1);

    // Now Query 2 is the winning candidate.
    assert!(sched.try_admit_id(QueryId(1)).is_none());
    let admitted2 = sched.try_admit_id(QueryId(2)).unwrap();
    assert_eq!(admitted2.query.query_id, QueryId(2));
    assert_eq!(sched.queued_len(), 0);
    assert_eq!(sched.active_len(), 2);

    // Empty queue returns None.
    assert!(sched.try_admit_id(QueryId(2)).is_none());
}
