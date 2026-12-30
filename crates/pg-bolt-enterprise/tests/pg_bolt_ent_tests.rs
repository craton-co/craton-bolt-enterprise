// SPDX-License-Identifier: BUSL-1.1

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use bolt_core_spi::{
    BoltError, DeviceAllocatorSpi, DeviceId, ExecutionTier, QueryId, QueryMemoryContext,
    StreamPriority,
};
use pg_bolt_enterprise::{
    decode_tenant_id, encode_tenant_id, load_warm_manifest, save_warm_manifest, Ctid,
    DeletionBitmap, DistributedCacheSpec, Lsn, ReplicaWalTailer, RoleQuota, RoleQuotaCatalog,
    ShardStrategy, ShardedTablePlan, SidecarHandoffState, WalDeltaOp, WarmManifest, WarmupState,
    WARM_MANIFEST_FILENAME,
};
use tempfile::TempDir;

#[test]
fn sharding_hash_and_declarative_hash_across_gpus() {
    let gpus = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    let spec = DistributedCacheSpec::new(
        "public.lineitem",
        ShardStrategy::Hash {
            key_col: "l_orderkey".to_string(),
        },
        gpus.clone(),
    );
    let plan = ShardedTablePlan::new(spec).expect("valid hash plan");
    assert_eq!(plan.table_name(), "public.lineitem");
    assert_eq!(plan.shard_count(), 4);
    assert_eq!(plan.execution_tier(), ExecutionTier::GpuDistributed);

    let rows: Vec<(u64, i64)> = (0..400).map(|i| (i as u64, i * 17 - 100)).collect();
    let shards = plan.partition_rows(&rows);
    assert_eq!(shards.len(), 4);
    let total: usize = shards.values().map(Vec::len).sum();
    assert_eq!(total, rows.len());
    for gpu in &gpus {
        assert!(!shards[gpu].is_empty(), "expected rows on GPU {}", gpu.0);
    }

    // Routing is deterministic for identical keys.
    let key = 42_i64;
    let decl_plan = ShardedTablePlan::new(DistributedCacheSpec::new(
        "public.orders",
        ShardStrategy::DeclarativeHash,
        gpus,
    ))
    .expect("valid declarative hash plan");
    assert_eq!(plan.route_key(key), decl_plan.route_key(key));
}

#[test]
fn sharding_declarative_range_explicit_and_quantile() {
    let gpus = vec![DeviceId(0), DeviceId(1), DeviceId(2)];

    let explicit = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.events",
            ShardStrategy::DeclarativeRange,
            gpus.clone(),
        )
        .with_range_bounds(vec![100, 200]),
    )
    .expect("valid range plan");
    assert_eq!(explicit.route_key(0), DeviceId(0));
    assert_eq!(explicit.route_key(99), DeviceId(0));
    assert_eq!(explicit.route_key(100), DeviceId(1));
    assert_eq!(explicit.route_key(199), DeviceId(1));
    assert_eq!(explicit.route_key(200), DeviceId(2));
    assert_eq!(explicit.route_key(999), DeviceId(2));

    let rows = vec![(1, 50), (2, 150), (3, 250), (4, 10), (5, 110), (6, 300)];
    let mut implicit = ShardedTablePlan::new(
        DistributedCacheSpec::new("public.events", ShardStrategy::DeclarativeRange, gpus)
            .with_range_bounds(vec![0]),
    )
    .expect("valid quantile range plan");
    // Before fitting bounds, partition_rows and route_key agree.
    let unfitted = implicit.partition_rows(&rows);
    for &(rid, k) in &rows {
        assert!(unfitted[&implicit.route_key(k)].contains(&rid));
    }
    // After fitting quantile bounds, rows distribute evenly and agree with route_key.
    implicit.fit_quantile_bounds(&[50, 150, 250, 10, 110, 300]);
    let shards = implicit.partition_rows(&rows);
    assert_eq!(shards[&DeviceId(0)], vec![1, 4]);
    assert_eq!(shards[&DeviceId(1)], vec![2, 5]);
    assert_eq!(shards[&DeviceId(2)], vec![3, 6]);
    for &(rid, k) in &rows {
        assert!(shards[&implicit.route_key(k)].contains(&rid));
    }
}

#[test]
fn sharding_rejects_invalid_specs_and_single_gpu_tier() {
    let err = ShardedTablePlan::new(DistributedCacheSpec::new(
        "public.t",
        ShardStrategy::DeclarativeHash,
        vec![],
    ))
    .expect_err("empty gpu list must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let err = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.t",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1)],
        )
        .with_range_bounds(vec![10, 20]),
    )
    .expect_err("range_bounds.len() >= gpus.len() must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let err = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.t",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1), DeviceId(2)],
        )
        .with_range_bounds(vec![50, 50]),
    )
    .expect_err("non-ascending range bounds must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let single = ShardedTablePlan::new(DistributedCacheSpec::new(
        "public.small",
        ShardStrategy::Hash {
            key_col: "id".to_string(),
        },
        vec![DeviceId(0)],
    ))
    .expect("single gpu plan");
    assert_eq!(single.execution_tier(), ExecutionTier::Gpu);
}

#[test]
fn deletion_bitmap_tracks_multi_word_u64_bits() {
    let mut bitmap = DeletionBitmap::new();
    let c0 = Ctid::new(0, 1);
    let c65 = Ctid::new(2, 5);
    let c130 = Ctid::new(4, 9);

    bitmap.register_row(c0, 0).expect("register 0");
    bitmap.register_row(c65, 65).expect("register 65");
    bitmap.register_row(c130, 130).expect("register 130");
    assert_eq!(bitmap.words().len(), 3);
    assert_eq!(bitmap.row_id_for(c65), Some(65));

    assert!(bitmap.mark_deleted_by_ctid(c0).unwrap());
    assert!(bitmap.mark_deleted_by_ctid(c65).unwrap());
    assert!(!bitmap.mark_deleted_by_ctid(c65).unwrap());
    assert!(bitmap.is_deleted(0));
    assert!(bitmap.is_deleted(65));
    assert!(!bitmap.is_deleted(130));
    assert_eq!(bitmap.deleted_count(), 2);
    assert_eq!(bitmap.active_mappings(), 1);
}

#[test]
fn wal_delta_apply_and_compaction_without_full_reloads() {
    let tailer = ReplicaWalTailer::new(
        Lsn(100),
        vec![
            (Ctid::new(0, 1), 0, vec![1, 10]),
            (Ctid::new(0, 2), 1, vec![2, 20]),
            (Ctid::new(0, 3), 2, vec![3, 30]),
        ],
    )
    .expect("valid tailer");

    // Reject LSN regression.
    let err = tailer
        .apply_deltas(Lsn(99), &[])
        .expect_err("LSN regression must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)));

    let ops = vec![
        WalDeltaOp::Insert {
            ctid: Ctid::new(1, 1),
            row_id: 3,
            values: vec![4, 40],
        },
        WalDeltaOp::Update {
            old_ctid: Ctid::new(0, 2),
            new_ctid: Ctid::new(1, 2),
            new_row_id: 4,
            values: vec![2, 200],
        },
        WalDeltaOp::Delete {
            ctid: Ctid::new(0, 1),
        },
    ];
    tailer.apply_deltas(Lsn(120), &ops).expect("apply deltas");

    assert_eq!(tailer.replayed_lsn(), Lsn(120));
    assert_eq!(tailer.applied_ops(), 3);
    assert_eq!(tailer.full_reloads(), 0);
    assert_eq!(tailer.delta_len(), 2);
    assert!(tailer.is_row_deleted(0));
    assert!(tailer.is_row_deleted(1));
    assert!(!tailer.is_row_deleted(2));
    assert!(!tailer.is_row_deleted(3));
    assert!(!tailer.is_row_deleted(4));

    let live_values: Vec<Vec<i64>> = tailer.live_rows().into_iter().map(|r| r.values).collect();
    assert_eq!(live_values, vec![vec![3, 30], vec![4, 40], vec![2, 200]]);

    let surviving = tailer.compact().unwrap();
    assert_eq!(surviving, 3);
    assert_eq!(tailer.base_len(), 3);
    assert_eq!(tailer.delta_len(), 0);
    assert_eq!(tailer.compactions(), 1);
    assert_eq!(tailer.full_reloads(), 0);
    assert_eq!(tailer.row_id_for_ctid(Ctid::new(1, 2)), Some(2));
    assert_eq!(tailer.deletion_bitmap_words(), vec![0]);

    // Subsequent delete still works via updated ctid -> row_id mapping.
    tailer
        .apply_deltas(
            Lsn(130),
            &[WalDeltaOp::Delete {
                ctid: Ctid::new(1, 2),
            }],
        )
        .expect("post-compaction delete");
    let after: Vec<Vec<i64>> = tailer.live_rows().into_iter().map(|r| r.values).collect();
    assert_eq!(after, vec![vec![3, 30], vec![4, 40]]);
    assert_eq!(tailer.full_reloads(), 0);
}

#[test]
fn read_your_lsn_waits_and_falls_back_to_host_on_timeout() {
    let tailer = Arc::new(ReplicaWalTailer::new(Lsn(10), vec![]).expect("valid tailer"));

    // Already caught up -> immediate GPU tier.
    let tier = tailer
        .wait_for_lsn(Lsn(10), Duration::from_millis(5))
        .expect("wait_for_lsn");
    assert_eq!(tier, ExecutionTier::Gpu);

    // Timeout before target LSN arrives -> Host fallback.
    let tier = tailer
        .wait_for_lsn(Lsn(50), Duration::from_millis(25))
        .expect("wait_for_lsn timeout");
    assert_eq!(tier, ExecutionTier::Host);

    // Background replay wakes waiter before deadline -> GPU tier.
    let writer = Arc::clone(&tailer);
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        writer
            .apply_deltas(
                Lsn(50),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 1),
                    row_id: 0,
                    values: vec![7],
                }],
            )
            .expect("background apply");
    });

    let tier = tailer
        .wait_for_lsn(Lsn(50), Duration::from_millis(500))
        .expect("wait_for_lsn wakeup");
    handle.join().expect("writer thread");
    assert_eq!(tier, ExecutionTier::Gpu);
    assert_eq!(tailer.replayed_lsn(), Lsn(50));
}

#[test]
fn wait_for_lsn_wakes_on_load_snapshot_and_empty_apply_deltas() {
    let tailer = Arc::new(ReplicaWalTailer::new(Lsn(10), vec![]).expect("valid tailer"));

    // Wakeup via load_snapshot.
    let writer = Arc::clone(&tailer);
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        writer
            .load_snapshot(Lsn(20), vec![(Ctid::new(0, 1), 0, vec![99])])
            .expect("background load_snapshot");
    });
    let tier = tailer
        .wait_for_lsn(Lsn(20), Duration::from_secs(2))
        .expect("wait_for_lsn load_snapshot wakeup");
    handle.join().expect("snapshot writer");
    assert_eq!(tier, ExecutionTier::Gpu);
    assert_eq!(tailer.replayed_lsn(), Lsn(20));
    assert_eq!(tailer.live_rows()[0].values, vec![99]);

    // Wakeup via empty apply_deltas(Lsn(n), &[]).
    let writer = Arc::clone(&tailer);
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        writer
            .apply_deltas(Lsn(30), &[])
            .expect("background empty apply_deltas");
    });
    let tier = tailer
        .wait_for_lsn(Lsn(30), Duration::from_secs(2))
        .expect("wait_for_lsn empty apply_deltas wakeup");
    handle.join().expect("empty delta writer");
    assert_eq!(tier, ExecutionTier::Gpu);
    assert_eq!(tailer.replayed_lsn(), Lsn(30));
    assert_eq!(tailer.applied_ops(), 0);
}

#[test]
fn role_quotas_isolate_tenants_and_spill_on_scratch_overflow() {
    let catalog = RoleQuotaCatalog::new();
    let role_a = (10_u32, 100_u32);
    let role_b = (20_u32, 100_u32);
    let tenant_a = encode_tenant_id(role_a.0, role_a.1);
    let tenant_b = encode_tenant_id(role_b.0, role_b.1);
    assert_eq!(decode_tenant_id(tenant_a), role_a);

    catalog.upsert_quota(RoleQuota {
        role_oid: role_a.0,
        database_oid: role_a.1,
        max_cache_vram_bytes: 1_000,
        max_query_scratch_vram_bytes: 500,
        priority: StreamPriority::High,
    });
    catalog.upsert_quota(RoleQuota {
        role_oid: role_b.0,
        database_oid: role_b.1,
        max_cache_vram_bytes: 2_000,
        max_query_scratch_vram_bytes: 400,
        priority: StreamPriority::Low,
    });

    // Pin cache for tenant A (768 is already aligned to 256).
    let alloc_a = catalog
        .allocate(DeviceId(0), 768, 256, tenant_a)
        .expect("tenant A cache allocation");
    assert_eq!(alloc_a.bytes, 768);
    assert_eq!(catalog.cache_used_bytes(role_a.0, role_a.1), 768);

    // Tenant A cannot exceed its cache quota (256 rounds to 256 > remaining 232).
    let err = catalog
        .allocate(DeviceId(0), 256, 256, tenant_a)
        .expect_err("tenant A cache overflow");
    assert!(matches!(
        err,
        BoltError::OutOfMemory {
            device: 0,
            requested: 256,
            available: 232
        }
    ));

    // Tenant B overflows scratch and spills without touching tenant A's pinned cache.
    let spill_ctx = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: tenant_b,
        operator_name: "hash_join".to_string(),
        spillable: true,
    };
    let permit = catalog
        .reserve_or_spill(DeviceId(0), 750, &spill_ctx)
        .expect("spillable reservation");
    assert_eq!(permit.tier, ExecutionTier::GpuOutOfCore);
    assert_eq!(permit.reserved_bytes, 400);
    assert_eq!(permit.spilled_bytes, 350);
    assert_eq!(catalog.cache_used_bytes(role_a.0, role_a.1), 768);
    assert_eq!(catalog.scratch_used_bytes(role_b.0, role_b.1), 400);

    // Non-spillable overflow fails with OutOfMemory.
    let strict_ctx = QueryMemoryContext {
        spillable: false,
        ..spill_ctx
    };
    let err = catalog
        .reserve_or_spill(DeviceId(0), 100, &strict_ctx)
        .expect_err("non-spillable overflow must fail");
    assert!(matches!(err, BoltError::OutOfMemory { available: 0, .. }));

    // Release restores tenant capacity.
    catalog.release_reservation(permit);
    catalog.release_allocation(alloc_a);
    assert_eq!(catalog.scratch_used_bytes(role_b.0, role_b.1), 0);
    assert_eq!(catalog.cache_used_bytes(role_a.0, role_a.1), 0);

    // Unregistered role returns NotFound.
    let unknown = encode_tenant_id(99, 99);
    let err = catalog
        .allocate(DeviceId(0), 64, 64, unknown)
        .expect_err("unregistered role");
    assert!(matches!(err, BoltError::NotFound(_)));
}

#[test]
fn warm_manifest_persistence_and_is_warm_state() {
    let dir = TempDir::new().expect("temp dir");
    let path = dir.path().join(WARM_MANIFEST_FILENAME);
    let manifest = WarmManifest {
        schema_version: 1,
        table_names: vec!["public.lineitem".to_string(), "public.orders".to_string()],
        cubin_keys: vec!["sm_90_abc123".to_string()],
        generated_at_ms: 1_766_500_000_000,
        checksum_sha256: None,
    };

    save_warm_manifest(&path, &manifest).expect("save manifest");
    let loaded = load_warm_manifest(&path).expect("load manifest");
    assert_eq!(loaded.schema_version, 1);
    assert_eq!(loaded.table_names, manifest.table_names);
    assert_eq!(loaded.cubin_keys, manifest.cubin_keys);
    assert_eq!(loaded.generated_at_ms, manifest.generated_at_ms);
    assert!(loaded.checksum_sha256.is_some());

    let mut state = WarmupState::from_manifest(&loaded);
    assert!(!state.is_warm());

    state.mark_table_loaded("public.lineitem");
    assert!(!state.is_warm());
    state.mark_table_loaded("public.orders");
    assert!(!state.is_warm());
    state.mark_cubin_loaded("sm_90_abc123");
    assert!(state.is_warm());
    assert_eq!(state.loaded_table_count(), 2);
    assert_eq!(state.loaded_cubin_count(), 1);

    let mut empty_state = WarmupState::new();
    assert!(!empty_state.is_warm());
    empty_state.mark_warm();
    assert!(empty_state.is_warm());

    // Missing file returns Io error.
    let err = load_warm_manifest(&dir.path().join("missing.json")).expect_err("missing file");
    assert!(matches!(err, BoltError::Io(_)));

    // Corrupt JSON returns Serialization error.
    let bad_path = dir.path().join("bad.json");
    std::fs::write(&bad_path, b"{not json").expect("write bad json");
    let err = load_warm_manifest(&bad_path).expect_err("corrupt json");
    assert!(matches!(err, BoltError::Serialization(_)));
}

#[test]
fn sidecar_handoff_state_machine_transitions() {
    let mut state = SidecarHandoffState::Idle;
    state = state.advance().expect("PreparingIpcHandles");
    assert_eq!(state, SidecarHandoffState::PreparingIpcHandles);
    state = state.advance().expect("SwappingSocket");
    assert_eq!(state, SidecarHandoffState::SwappingSocket);
    state = state.advance().expect("DrainingOldDaemon");
    assert_eq!(state, SidecarHandoffState::DrainingOldDaemon);
    state = state.advance().expect("Completed");
    assert_eq!(state, SidecarHandoffState::Completed);

    // Advancing past Completed fails until explicitly reset to Idle.
    assert!(matches!(state.advance(), Err(BoltError::Conflict(_))));
    state = state
        .transition_to(SidecarHandoffState::Idle)
        .expect("reset to Idle");
    assert_eq!(state, SidecarHandoffState::Idle);

    // Rollback allowed while preparing handles or swapping socket.
    let preparing = SidecarHandoffState::Idle
        .transition_to(SidecarHandoffState::PreparingIpcHandles)
        .expect("enter preparing");
    assert_eq!(
        preparing
            .transition_to(SidecarHandoffState::Idle)
            .expect("rollback from preparing"),
        SidecarHandoffState::Idle
    );
    let swapping = preparing
        .transition_to(SidecarHandoffState::SwappingSocket)
        .expect("enter swapping");
    assert_eq!(
        swapping
            .transition_to(SidecarHandoffState::Idle)
            .expect("rollback from swapping"),
        SidecarHandoffState::Idle
    );

    // Illegal jumps rejected.
    assert!(matches!(
        SidecarHandoffState::Idle.transition_to(SidecarHandoffState::SwappingSocket),
        Err(BoltError::Conflict(_))
    ));
    assert!(matches!(
        SidecarHandoffState::Idle.transition_to(SidecarHandoffState::Completed),
        Err(BoltError::Conflict(_))
    ));
    assert!(matches!(
        SidecarHandoffState::SwappingSocket.transition_to(SidecarHandoffState::Completed),
        Err(BoltError::Conflict(_))
    ));
}

#[test]
fn wal_sparse_row_id_ctid_reuse_idempotent_lsn_and_sharding_co_location() {
    let tailer = ReplicaWalTailer::new(Lsn(10), vec![(Ctid::new(0, 1), 0, vec![100])])
        .expect("valid tailer");

    // 1. Huge sparse row_id rejected instead of OOMing.
    assert!(tailer
        .apply_deltas(
            Lsn(11),
            &[WalDeltaOp::Insert {
                ctid: Ctid::new(1, 1),
                row_id: 1_000_000_000_000,
                values: vec![1],
            }],
        )
        .is_err());

    // 2. CTID reuse marks previous row_id deleted (no zombie rows).
    let batch = vec![WalDeltaOp::Insert {
        ctid: Ctid::new(0, 1),
        row_id: 1,
        values: vec![200],
    }];
    tailer.apply_deltas(Lsn(12), &batch).unwrap();
    assert_eq!(tailer.live_rows().len(), 1);
    assert_eq!(tailer.live_rows()[0].values, vec![200]);

    // 3. Replaying exact same LSN is idempotent.
    tailer.apply_deltas(Lsn(12), &batch).unwrap();
    assert_eq!(tailer.live_rows().len(), 1);

    // 4. Duplicate GPUs rejected, equal keys stay co-located, and fit_quantile_bounds agrees with route_key.
    assert!(ShardedTablePlan::new(DistributedCacheSpec::new(
        "t",
        ShardStrategy::DeclarativeRange,
        vec![DeviceId(0), DeviceId(0)],
    ))
    .is_err());

    let mut plan = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "t",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1), DeviceId(2)],
        )
        .with_range_bounds(vec![0]),
    )
    .unwrap();
    plan.fit_quantile_bounds(&[100]);
    let dup_shards = plan.partition_rows(&[(1, 100), (2, 100), (3, 100)]);
    let non_empty = dup_shards.values().filter(|v| !v.is_empty()).count();
    assert_eq!(non_empty, 1, "identical keys must not split across GPUs");

    plan.fit_quantile_bounds(&[10, 50, 110, 150, 250, 300]);
    let fitted = plan.partition_rows(&[(1, 50), (2, 150), (3, 250)]);
    for (rid, k) in [(1, 50), (2, 150), (3, 250)] {
        assert!(fitted[&plan.route_key(k)].contains(&rid));
    }

    // 5. Reusing a deleted row_id at a new ctid must never resurrect the old deleted row.
    let zombie_tailer = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 0, vec![100])])
        .expect("valid zombie tailer");
    zombie_tailer
        .apply_deltas(
            Lsn(2),
            &[
                WalDeltaOp::Delete {
                    ctid: Ctid::new(0, 1),
                },
                WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 2),
                    row_id: 0,
                    values: vec![200],
                },
            ],
        )
        .unwrap();
    let live = zombie_tailer.live_rows();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].values, vec![200]);

    // 6. RoleQuotaCatalog::release_allocation reclaims physical device_used and reserve_or_spill enforces device cap.
    let catalog = RoleQuotaCatalog::new();
    catalog.set_device_capacity(DeviceId(0), 1000);
    catalog.upsert_quota(RoleQuota {
        role_oid: 10,
        database_oid: 1,
        max_cache_vram_bytes: 1000,
        max_query_scratch_vram_bytes: 1000,
        priority: StreamPriority::Normal,
    });
    let tenant = encode_tenant_id(10, 1);
    let a0 = catalog.allocate(DeviceId(0), 768, 64, tenant).unwrap();
    catalog.release_allocation(a0);
    let _ = catalog.allocate(DeviceId(0), 768, 64, tenant).unwrap();
    let qctx = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: tenant,
        operator_name: "join".into(),
        spillable: true,
    };
    let perm = catalog.reserve_or_spill(DeviceId(0), 500, &qctx).unwrap();
    assert_eq!(perm.vram_bytes, 232);
    assert_eq!(perm.spilled_bytes, 268);
    assert_eq!(perm.tier, ExecutionTier::GpuOutOfCore);
}

#[test]
fn quota_spi_release_allocation_and_reservation_never_leak_device_used() {
    let catalog = RoleQuotaCatalog::new();
    let tenant = encode_tenant_id(42, 7);
    catalog.upsert_quota(RoleQuota {
        role_oid: 42,
        database_oid: 7,
        max_cache_vram_bytes: 2000,
        max_query_scratch_vram_bytes: 2000,
        priority: StreamPriority::High,
    });

    // Reserve scratch BEFORE set_device_capacity is called; device_used must still track it.
    let ctx = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: tenant,
        operator_name: "sort".into(),
        spillable: true,
    };
    let permit = catalog.reserve_or_spill(DeviceId(1), 600, &ctx).unwrap();
    assert!(permit.permit_id > 0);
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 600);

    // Now set capacity to 1000: 384 (aligned to 64) fits in the remaining 400.
    catalog.set_device_capacity(DeviceId(1), 1000);
    let alloc = catalog.allocate(DeviceId(1), 384, 64, tenant).unwrap();
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 984);

    // 0-byte allocation succeeds without leaking handles or changing device_used.
    let zero_alloc = catalog.allocate(DeviceId(1), 0, 64, tenant).unwrap();
    catalog.release_allocation(zero_alloc);
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 984);

    // Release via SPI trait methods restores both role and device_used.
    catalog.release_reservation(permit);
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 384);
    assert_eq!(catalog.scratch_used_bytes(42, 7), 0);

    catalog.release_allocation(alloc);
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 0);
    assert_eq!(catalog.cache_used_bytes(42, 7), 0);

    // Releasing a second reservation restores device_used cleanly.
    let p2 = catalog.reserve_or_spill(DeviceId(1), 300, &ctx).unwrap();
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 300);
    catalog.release_reservation(p2);
    assert_eq!(catalog.device_used_bytes(DeviceId(1)), 0);
}

#[test]
fn sharding_validation_wal_lsn0_aliasing_and_empty_warm_manifest() {
    // Sharding rejects empty table_name and empty Hash key_col.
    assert!(ShardedTablePlan::new(DistributedCacheSpec::new(
        "  ",
        ShardStrategy::DeclarativeHash,
        vec![DeviceId(0)],
    ))
    .is_err());
    assert!(ShardedTablePlan::new(DistributedCacheSpec::new(
        "public.t",
        ShardStrategy::Hash { key_col: "".into() },
        vec![DeviceId(0)],
    ))
    .is_err());

    // DeletionBitmap rejects sparse row_id directly and in ReplicaWalTailer::new.
    let mut bm = DeletionBitmap::new();
    assert!(bm.register_row(Ctid::new(0, 1), 100_000_000).is_err());
    assert!(bm.mark_deleted_by_row_id(100_000_000).is_err());
    assert!(ReplicaWalTailer::new(Lsn(0), vec![(Ctid::new(0, 1), 100_000_000, vec![1])]).is_err());

    // Initial batch at Lsn(0) is NOT silently dropped; duplicate Lsn(0) afterward IS idempotent.
    let tailer = ReplicaWalTailer::new(Lsn(0), vec![]).unwrap();
    let op0 = vec![WalDeltaOp::Insert {
        ctid: Ctid::new(0, 1),
        row_id: 0,
        values: vec![42],
    }];
    tailer.apply_deltas(Lsn(0), &op0).unwrap();
    assert_eq!(tailer.live_rows().len(), 1);
    assert_eq!(tailer.live_rows()[0].values, vec![42]);
    tailer.apply_deltas(Lsn(0), &op0).unwrap();
    assert_eq!(tailer.live_rows().len(), 1);

    // Rejects aliasing a live row_id under a different ctid, while deduplicating identical (ctid, row_id).
    let err = tailer
        .apply_deltas(
            Lsn(1),
            &[WalDeltaOp::Insert {
                ctid: Ctid::new(0, 2),
                row_id: 0,
                values: vec![99],
            }],
        )
        .expect_err("aliasing live row_id must fail");
    assert!(matches!(err, BoltError::Conflict(_)));
    tailer.apply_deltas(Lsn(1), &op0).unwrap();
    assert_eq!(tailer.live_rows().len(), 1);

    // Valid empty WarmManifest is immediately warm.
    let empty_manifest = WarmManifest {
        schema_version: 1,
        table_names: vec![],
        cubin_keys: vec![],
        generated_at_ms: 1,
        checksum_sha256: None,
    };
    assert!(WarmupState::from_manifest(&empty_manifest).is_warm());
}

#[test]
fn release_reservation_multi_gpu_isolation() {
    let catalog = RoleQuotaCatalog::new();
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    let tenant_a = encode_tenant_id(1, 100);
    let tenant_b = encode_tenant_id(2, 100);

    for (role_oid, db_oid) in [(1, 100), (2, 100)] {
        catalog.upsert_quota(RoleQuota {
            role_oid,
            database_oid: db_oid,
            max_cache_vram_bytes: 10_000,
            max_query_scratch_vram_bytes: 10_000,
            priority: StreamPriority::Normal,
        });
    }

    let ctx_a = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: tenant_a,
        operator_name: "hash".into(),
        spillable: true,
    };
    let ctx_b = QueryMemoryContext {
        query_id: QueryId(2),
        tenant_id: tenant_b,
        operator_name: "sort".into(),
        spillable: true,
    };

    let pa = catalog.reserve_or_spill(dev0, 500, &ctx_a).unwrap();
    let pb = catalog.reserve_or_spill(dev1, 700, &ctx_b).unwrap();
    assert_eq!(catalog.device_used_bytes(dev0), 500);
    assert_eq!(catalog.device_used_bytes(dev1), 700);

    catalog.release_reservation(pa);
    assert_eq!(catalog.scratch_used_bytes(1, 100), 0);
    assert_eq!(catalog.device_used_bytes(dev0), 0);
    assert_eq!(catalog.device_used_bytes(dev1), 700);
    assert_eq!(catalog.scratch_used_bytes(2, 100), 700);

    catalog.release_reservation(pb);
    assert_eq!(catalog.scratch_used_bytes(2, 100), 0);
    assert_eq!(catalog.device_used_bytes(dev1), 0);
}

#[test]
fn wal_same_ctid_row_id_reuse_and_in_place_update_never_resurrect() {
    let ctid = Ctid::new(0, 1);
    let tailer = ReplicaWalTailer::new(Lsn(10), vec![(ctid, 0, vec![100])]).expect("valid tailer");

    // Delete + Insert reusing exact same (ctid, row_id).
    tailer
        .apply_deltas(
            Lsn(11),
            &[
                WalDeltaOp::Delete { ctid },
                WalDeltaOp::Insert {
                    ctid,
                    row_id: 0,
                    values: vec![200],
                },
            ],
        )
        .expect("delete + reinsert same (ctid, row_id)");
    let live = tailer.live_rows();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].values, vec![200]);

    // In-place Update reusing exact same (ctid, row_id).
    tailer
        .apply_deltas(
            Lsn(12),
            &[WalDeltaOp::Update {
                old_ctid: ctid,
                new_ctid: ctid,
                new_row_id: 0,
                values: vec![300],
            }],
        )
        .expect("in-place update same (ctid, row_id)");
    let live = tailer.live_rows();
    assert_eq!(live.len(), 1);
    assert_eq!(live[0].values, vec![300]);

    // Compaction must keep only the latest generation and never resurrect older entries.
    assert_eq!(tailer.compact().unwrap(), 1);
    let compacted_live = tailer.live_rows();
    assert_eq!(compacted_live.len(), 1);
    assert_eq!(compacted_live[0].values, vec![300]);

    // Another in-place update after compaction also supersedes the compacted base row.
    tailer
        .apply_deltas(
            Lsn(13),
            &[WalDeltaOp::Update {
                old_ctid: ctid,
                new_ctid: ctid,
                new_row_id: 0,
                values: vec![400],
            }],
        )
        .expect("post-compaction in-place update");
    let post = tailer.live_rows();
    assert_eq!(post.len(), 1);
    assert_eq!(post[0].values, vec![400]);
    assert_eq!(tailer.compact().unwrap(), 1);
    assert_eq!(tailer.live_rows()[0].values, vec![400]);
}

#[test]
fn wal_empty_batch_at_initial_lsn_does_not_drop_subsequent_batch() {
    let tailer = ReplicaWalTailer::new(Lsn(50), vec![]).expect("valid tailer");

    // Empty batch at initial_lsn must not mark initial_lsn as already replayed.
    tailer
        .apply_deltas(Lsn(50), &[])
        .expect("empty batch at initial_lsn");
    assert_eq!(tailer.replayed_lsn(), Lsn(50));
    assert_eq!(tailer.applied_ops(), 0);

    let insert = WalDeltaOp::Insert {
        ctid: Ctid::new(0, 1),
        row_id: 0,
        values: vec![42],
    };
    tailer
        .apply_deltas(Lsn(50), std::slice::from_ref(&insert))
        .expect("non-empty batch at initial_lsn");
    assert_eq!(tailer.live_rows().len(), 1);
    assert_eq!(tailer.live_rows()[0].values, vec![42]);
    assert_eq!(tailer.applied_ops(), 1);

    // Duplicate live (ctid, row_id) at a higher LSN does not double-count applied_ops.
    tailer
        .apply_deltas(Lsn(51), &[insert])
        .expect("idempotent duplicate insert");
    assert_eq!(tailer.live_rows().len(), 1);
    assert_eq!(tailer.applied_ops(), 1);
}

#[test]
fn quota_multi_gpu_and_invalid_align_rejected() {
    let catalog = RoleQuotaCatalog::new();
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    let tenant = encode_tenant_id(7, 200);
    catalog.upsert_quota(RoleQuota {
        role_oid: 7,
        database_oid: 200,
        max_cache_vram_bytes: 5_000,
        max_query_scratch_vram_bytes: 5_000,
        priority: StreamPriority::Normal,
    });

    // Invalid alignments (0 and non-power-of-two 3) must fail with InvalidArgument.
    assert!(matches!(
        catalog.allocate(dev0, 64, 0, tenant),
        Err(BoltError::InvalidArgument(_))
    ));
    assert!(matches!(
        catalog.allocate(dev0, 64, 3, tenant),
        Err(BoltError::InvalidArgument(_))
    ));

    // Allocate aligned cache on both GPUs.
    let a0 = catalog.allocate(dev0, 384, 64, tenant).expect("alloc dev0");
    let a1 = catalog.allocate(dev1, 576, 64, tenant).expect("alloc dev1");
    assert_eq!(catalog.cache_used_bytes(7, 200), 960);
    assert_eq!(catalog.device_used_bytes(dev0), 384);
    assert_eq!(catalog.device_used_bytes(dev1), 576);

    catalog.release_allocation(a0);
    assert_eq!(catalog.cache_used_bytes(7, 200), 576);
    assert_eq!(catalog.device_used_bytes(dev0), 0);
    assert_eq!(catalog.device_used_bytes(dev1), 576);

    catalog.release_allocation(a1);
    assert_eq!(catalog.cache_used_bytes(7, 200), 0);
    assert_eq!(catalog.device_used_bytes(dev1), 0);
}

#[test]
fn sharding_hash_rejects_range_bounds_and_fit_quantile_all_equal_keys() {
    let gpus = vec![DeviceId(0), DeviceId(1), DeviceId(2)];

    let hash_err = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.orders",
            ShardStrategy::Hash {
                key_col: "o_orderkey".to_string(),
            },
            gpus.clone(),
        )
        .with_range_bounds(vec![100]),
    )
    .expect_err("Hash strategy must reject non-empty range_bounds");
    assert!(matches!(hash_err, BoltError::InvalidArgument(_)));

    let decl_hash_err = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.orders",
            ShardStrategy::DeclarativeHash,
            gpus.clone(),
        )
        .with_range_bounds(vec![100]),
    )
    .expect_err("DeclarativeHash strategy must reject non-empty range_bounds");
    assert!(matches!(decl_hash_err, BoltError::InvalidArgument(_)));

    // fit_quantile_bounds on all-equal keys emits a single boundary above the key,
    // co-locating all sampled rows on GPU 0 and preserving ShardedTablePlan::new round-trip.
    let mut range_plan = ShardedTablePlan::new(
        DistributedCacheSpec::new("public.events", ShardStrategy::DeclarativeRange, gpus)
            .with_range_bounds(vec![0]),
    )
    .expect("valid range plan");
    range_plan.fit_quantile_bounds(&[42, 42, 42, 42, 42, 42]);
    assert_eq!(range_plan.spec().range_bounds, vec![43]);
    assert_eq!(
        ShardedTablePlan::new(range_plan.spec().clone())
            .expect("fitted plan spec must round-trip through ShardedTablePlan::new"),
        range_plan
    );
    assert_eq!(range_plan.route_key(42), DeviceId(0));
    let shards = range_plan.partition_rows(&[(1, 42), (2, 42), (3, 42)]);
    assert_eq!(shards[&DeviceId(0)], vec![1, 2, 3]);
    assert!(shards[&DeviceId(1)].is_empty());
    assert!(shards[&DeviceId(2)].is_empty());
}

#[test]
fn quota_release_rejects_mismatched_tenant_or_device_and_manifest_rejects_oversized_file() {
    let catalog = RoleQuotaCatalog::new();
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    let tenant_a = encode_tenant_id(1, 10);
    let tenant_b = encode_tenant_id(2, 10);

    for (r, d) in [(1, 10), (2, 10)] {
        catalog.upsert_quota(RoleQuota {
            role_oid: r,
            database_oid: d,
            max_cache_vram_bytes: 1_000,
            max_query_scratch_vram_bytes: 1_000,
            priority: StreamPriority::Normal,
        });
    }

    let alloc = catalog.allocate(dev0, 384, 64, tenant_a).unwrap();
    // Wrong tenant cannot release tenant_a's allocation.
    let wrong_tenant = bolt_core_spi::RawDeviceAllocation {
        device: alloc.device,
        bytes: alloc.bytes,
        align: alloc.align,
        tenant: tenant_b,
        handle_id: alloc.handle_id,
    };
    catalog.release_allocation(wrong_tenant);
    assert_eq!(catalog.cache_used_bytes(1, 10), 384);
    assert_eq!(catalog.device_used_bytes(dev0), 384);

    // Wrong device cannot release tenant_a's allocation.
    let wrong_dev = bolt_core_spi::RawDeviceAllocation {
        device: dev1,
        bytes: alloc.bytes,
        align: alloc.align,
        tenant: alloc.tenant,
        handle_id: alloc.handle_id,
    };
    catalog.release_allocation(wrong_dev);
    assert_eq!(catalog.cache_used_bytes(1, 10), 384);
    assert_eq!(catalog.device_used_bytes(dev0), 384);

    // Matching allocation releases cleanly.
    catalog.release_allocation(alloc);
    assert_eq!(catalog.cache_used_bytes(1, 10), 0);
    assert_eq!(catalog.device_used_bytes(dev0), 0);

    let ctx = QueryMemoryContext {
        query_id: QueryId(1),
        tenant_id: tenant_a,
        operator_name: "scan".into(),
        spillable: true,
    };
    let permit = catalog.reserve_or_spill(dev0, 300, &ctx).unwrap();
    assert_eq!(permit.tenant, tenant_a);
    // Wrong tenant cannot release tenant_a's reservation.
    let wrong_tenant_permit = bolt_core_spi::ReservationPermit {
        permit_id: permit.permit_id,
        device: permit.device,
        tenant: tenant_b,
        reserved_bytes: permit.reserved_bytes,
        vram_bytes: permit.vram_bytes,
        spilled_bytes: permit.spilled_bytes,
        tier: permit.tier,
    };
    catalog.release_reservation(wrong_tenant_permit);
    assert_eq!(catalog.scratch_used_bytes(1, 10), 300);
    assert_eq!(catalog.device_used_bytes(dev0), 300);

    // Wrong device cannot release tenant_a's reservation.
    let wrong_permit = bolt_core_spi::ReservationPermit {
        permit_id: permit.permit_id,
        device: dev1,
        tenant: permit.tenant,
        reserved_bytes: permit.reserved_bytes,
        vram_bytes: permit.vram_bytes,
        spilled_bytes: permit.spilled_bytes,
        tier: permit.tier,
    };
    catalog.release_reservation(wrong_permit);
    assert_eq!(catalog.scratch_used_bytes(1, 10), 300);
    assert_eq!(catalog.device_used_bytes(dev0), 300);

    catalog.release_reservation(permit);
    assert_eq!(catalog.scratch_used_bytes(1, 10), 0);
    assert_eq!(catalog.device_used_bytes(dev0), 0);

    // Oversized warm manifest (> 16 MiB) is rejected before parsing.
    let dir = TempDir::new().expect("temp dir");
    let big_path = dir.path().join("huge_manifest.json");
    let f = std::fs::File::create(&big_path).expect("create huge file");
    f.set_len(16 * 1024 * 1024 + 1).expect("set_len");
    let err = load_warm_manifest(&big_path).expect_err("oversized manifest must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)));
}

#[test]
fn scoped_quota_guards_release_on_early_return_and_panic() {
    let catalog = RoleQuotaCatalog::new();
    let dev = DeviceId(0);
    let tenant = encode_tenant_id(5, 50);
    catalog.set_device_capacity(dev, 1_000);
    catalog.upsert_quota(RoleQuota {
        role_oid: 5,
        database_oid: 50,
        max_cache_vram_bytes: 800,
        max_query_scratch_vram_bytes: 600,
        priority: StreamPriority::High,
    });
    let ctx = QueryMemoryContext {
        query_id: QueryId(7),
        tenant_id: tenant,
        operator_name: "hash_agg".into(),
        spillable: true,
    };

    // Early return releases both scoped cache allocation and scoped scratch permit.
    let early_return = || -> bool {
        let cache = catalog.allocate_scoped(dev, 384, 64, tenant).unwrap();
        let scratch = catalog.reserve_or_spill_scoped(dev, 500, &ctx).unwrap();
        assert_eq!(cache.allocation().bytes, 384);
        assert_eq!(scratch.permit().vram_bytes, 500);
        assert_eq!(catalog.cache_used_bytes(5, 50), 384);
        assert_eq!(catalog.scratch_used_bytes(5, 50), 500);
        assert_eq!(catalog.device_used_bytes(dev), 884);
        true
    };
    assert!(early_return());
    assert_eq!(catalog.cache_used_bytes(5, 50), 0);
    assert_eq!(catalog.scratch_used_bytes(5, 50), 0);
    assert_eq!(catalog.device_used_bytes(dev), 0);

    // Panic unwind releases both scoped guards cleanly.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _cache = catalog.allocate_scoped(dev, 320, 64, tenant).unwrap();
        let _scratch = catalog.reserve_or_spill_scoped(dev, 400, &ctx).unwrap();
        assert_eq!(catalog.device_used_bytes(dev), 720);
        panic!("simulated operator failure");
    }));
    assert!(panicked.is_err());
    assert_eq!(catalog.cache_used_bytes(5, 50), 0);
    assert_eq!(catalog.scratch_used_bytes(5, 50), 0);
    assert_eq!(catalog.device_used_bytes(dev), 0);

    // Errors propagate without charging capacity.
    assert!(matches!(
        catalog.allocate_scoped(dev, 900, 64, tenant),
        Err(BoltError::OutOfMemory { .. })
    ));
    let strict_ctx = QueryMemoryContext {
        spillable: false,
        ..ctx
    };
    assert!(matches!(
        catalog.reserve_or_spill_scoped(dev, 900, &strict_ctx),
        Err(BoltError::OutOfMemory { .. })
    ));
    assert_eq!(catalog.device_used_bytes(dev), 0);
}

#[test]
fn deletion_bitmap_cached_deleted_count_matches_words_and_compaction_shrinks_capacity() {
    let mut bm = DeletionBitmap::new();
    let assert_consistent = |b: &DeletionBitmap| {
        let scanned: u64 = b.words().iter().map(|w| u64::from(w.count_ones())).sum();
        assert_eq!(b.deleted_count(), scanned);
    };

    for i in 0..200u64 {
        assert!(bm.register_row(Ctid::new(0, i as u16), i).unwrap());
    }
    assert_consistent(&bm);
    assert_eq!(bm.deleted_count(), 0);

    // Delete twice (idempotent) and re-register over a deleted bit.
    assert!(bm.mark_deleted_by_ctid(Ctid::new(0, 0)).unwrap());
    assert!(!bm.mark_deleted_by_ctid(Ctid::new(0, 0)).unwrap());
    bm.mark_deleted_by_row_id(64).unwrap();
    bm.mark_deleted_by_row_id(64).unwrap();
    bm.mark_deleted_by_row_id(199).unwrap();
    assert_eq!(bm.deleted_count(), 3);
    assert_consistent(&bm);

    // Re-registering clears bit and decrements deleted_count.
    assert!(bm.register_row(Ctid::new(1, 0), 64).unwrap());
    assert_eq!(bm.deleted_count(), 2);
    assert_consistent(&bm);

    // CTID reuse marks previous row_id deleted and increments deleted_count.
    assert!(bm.register_row(Ctid::new(1, 0), 199).unwrap());
    assert_eq!(bm.deleted_count(), 2);
    assert_consistent(&bm);

    bm.clear();
    assert_eq!(bm.deleted_count(), 0);
    assert_consistent(&bm);

    // Peak-to-tiny compaction releases excess bitmap/map capacity.
    let tailer = ReplicaWalTailer::new(Lsn(0), vec![]).unwrap();
    let inserts: Vec<WalDeltaOp> = (0..5_000)
        .map(|i| WalDeltaOp::Insert {
            ctid: Ctid::new((i / 256) as u32, (i % 256) as u16),
            row_id: i as u64,
            values: vec![i as i64],
        })
        .collect();
    tailer.apply_deltas(Lsn(1), &inserts).unwrap();
    let deletes: Vec<WalDeltaOp> = (1..5_000)
        .map(|i| WalDeltaOp::Delete {
            ctid: Ctid::new((i / 256) as u32, (i % 256) as u16),
        })
        .collect();
    tailer.apply_deltas(Lsn(2), &deletes).unwrap();
    assert_eq!(tailer.compact().unwrap(), 1);
    assert_eq!(tailer.deletion_bitmap_words(), vec![0]);

    // Zero-timeout poll returns Host immediately when behind LSN.
    assert_eq!(
        tailer.wait_for_lsn(Lsn(99), Duration::ZERO).unwrap(),
        ExecutionTier::Host
    );
}

#[test]
fn sharding_fit_quantile_bounds_edge_cases() {
    let gpus = vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)];
    let mut plan = ShardedTablePlan::new(
        DistributedCacheSpec::new("public.edge", ShardStrategy::DeclarativeRange, gpus)
            .with_range_bounds(vec![0]),
    )
    .unwrap();

    // Empty sample leaves bounds unchanged.
    plan.fit_quantile_bounds(&[]);
    assert_eq!(plan.spec().range_bounds, vec![0]);

    // Single-element sample emits a single boundary above the key and round-trips.
    plan.fit_quantile_bounds(&[i64::MIN]);
    assert_eq!(plan.spec().range_bounds, vec![i64::MIN + 1]);
    assert!(ShardedTablePlan::new(plan.spec().clone()).is_ok());
    assert_eq!(plan.route_key(i64::MIN), DeviceId(0));

    // Extreme min/max keys split cleanly without overflow.
    plan.fit_quantile_bounds(&[i64::MIN, i64::MAX]);
    assert_eq!(plan.spec().range_bounds, vec![i64::MAX]);
    assert_eq!(plan.route_key(i64::MIN), DeviceId(0));
    assert_eq!(plan.route_key(i64::MAX), DeviceId(1));

    // Re-fitting with skewed/all-equal keys replaces previous bounds and round-trips.
    plan.fit_quantile_bounds(&[7, 7, 7, 7, 7]);
    assert_eq!(plan.spec().range_bounds, vec![8]);
    assert!(ShardedTablePlan::new(plan.spec().clone()).is_ok());
    let shards = plan.partition_rows(&[(1, 7), (2, i64::MIN), (3, i64::MAX)]);
    assert_eq!(shards[&DeviceId(0)], vec![1, 2]);
    assert_eq!(shards[&DeviceId(1)], vec![3]);
}

#[test]
fn sharding_fit_quantile_bounds_advances_past_skewed_prefix() {
    let mut plan = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.skewed",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1)],
        )
        .with_range_bounds(vec![0]),
    )
    .unwrap();
    plan.fit_quantile_bounds(&[0, 0, 0, 0, 1, 2]);
    assert_eq!(plan.spec().range_bounds, vec![1]);

    let rows = vec![(0, 0), (1, 0), (2, 0), (3, 0), (4, 1), (5, 2)];
    let shards = plan.partition_rows(&rows);
    assert_eq!(shards[&DeviceId(0)], vec![0, 1, 2, 3]);
    assert_eq!(shards[&DeviceId(1)], vec![4, 5]);
    for &(rid, key) in &rows {
        assert!(shards[&plan.route_key(key)].contains(&rid));
    }

    // Multi-GPU skewed prefix advances strictly ascending across distinct keys and stops at max.
    let mut three = ShardedTablePlan::new(
        DistributedCacheSpec::new(
            "public.skewed3",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1), DeviceId(2)],
        )
        .with_range_bounds(vec![0]),
    )
    .unwrap();
    three.fit_quantile_bounds(&[0, 0, 0, 0, 1, 2]);
    assert_eq!(three.spec().range_bounds, vec![1, 2]);

    three.fit_quantile_bounds(&[0, 0, 0, 0, 0, 1]);
    assert_eq!(three.spec().range_bounds, vec![1]);
}

#[test]
fn role_quotas_concurrent_multi_tenant_accounting_never_leaks() {
    let catalog = Arc::new(RoleQuotaCatalog::new());
    let dev0 = DeviceId(0);
    let dev1 = DeviceId(1);
    catalog.set_device_capacity(dev0, 64 * 1024);
    catalog.set_device_capacity(dev1, 64 * 1024);

    let tenants: Vec<(u32, u32)> = (0..8).map(|r| (r + 1, 100)).collect();
    for &(role_oid, database_oid) in &tenants {
        catalog.upsert_quota(RoleQuota {
            role_oid,
            database_oid,
            max_cache_vram_bytes: 16 * 1024,
            max_query_scratch_vram_bytes: 16 * 1024,
            priority: StreamPriority::Normal,
        });
    }

    let handles: Vec<_> = tenants
        .iter()
        .copied()
        .enumerate()
        .map(|(idx, (role_oid, db_oid))| {
            let cat = Arc::clone(&catalog);
            thread::spawn(move || {
                let tenant = encode_tenant_id(role_oid, db_oid);
                let dev = if idx % 2 == 0 { dev0 } else { dev1 };
                let ctx = QueryMemoryContext {
                    query_id: QueryId(idx as u64),
                    tenant_id: tenant,
                    operator_name: "concurrent_op".into(),
                    spillable: true,
                };
                for _iter in 0..100 {
                    let alloc = cat.allocate(dev, 128, 64, tenant).expect("alloc");
                    let mut permit = cat.reserve_or_spill(dev, 256, &ctx).expect("reserve");
                    let _ = cat.shrink_reservation(&mut permit, 128);
                    cat.release_allocation(alloc);
                    cat.release_reservation(permit);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("worker thread");
    }

    assert_eq!(catalog.device_used_bytes(dev0), 0);
    assert_eq!(catalog.device_used_bytes(dev1), 0);
    for (role_oid, db_oid) in tenants {
        assert_eq!(catalog.cache_used_bytes(role_oid, db_oid), 0);
        assert_eq!(catalog.scratch_used_bytes(role_oid, db_oid), 0);
    }
}

#[test]
fn second_different_batch_at_same_lsn_is_a_conflict_not_a_silent_drop() {
    let insert = |offset: u16, row_id: u64| WalDeltaOp::Insert {
        ctid: Ctid::new(0, offset),
        row_id,
        values: vec![i64::from(offset)],
    };
    let tailer = ReplicaWalTailer::new(Lsn(1), vec![]).expect("tailer");
    tailer
        .apply_deltas(Lsn(2), &[insert(1, 0)])
        .expect("first half");

    let err = tailer
        .apply_deltas(Lsn(2), &[insert(2, 1)])
        .expect_err("second half of a split commit must not be dropped silently");
    assert!(
        matches!(err, BoltError::Conflict(ref msg) if msg.contains("one batch per LSN")),
        "{err:?}"
    );
    assert_eq!(tailer.live_rows().len(), 1);

    // An identical repeat stays a no-op, also after compaction, after a rejected batch, and
    // when the caller allocated fresh row ids for the redelivered commit.
    tailer.compact().unwrap();
    tailer
        .apply_deltas(Lsn(2), &[insert(1, 0)])
        .expect("repeat");
    let fresh = u64::from(tailer.allocate_row_id().expect("id"));
    tailer
        .apply_deltas(Lsn(2), &[insert(1, fresh)])
        .expect("redelivery");
    assert_eq!(tailer.live_rows().len(), 1);
    assert_eq!(tailer.applied_ops(), 1);

    // A failed batch leaves the LSN free for its corrected retry.
    let aliased = [insert(3, 1), insert(4, 1)];
    assert!(tailer.apply_deltas(Lsn(3), &aliased).is_err());
    tailer
        .apply_deltas(Lsn(3), &[insert(3, 1), insert(4, 2)])
        .expect("retry");
    // Contents of an older LSN are no longer known, so its repeat is an error.
    assert!(matches!(
        tailer.apply_deltas(Lsn(2), &[insert(1, 0)]),
        Err(BoltError::InvalidArgument(_))
    ));
    // A snapshot resets the LSN: the next batch there is applied, not compared.
    tailer
        .load_snapshot(Lsn(3), vec![(Ctid::new(0, 1), 0, vec![1])])
        .expect("snapshot");
    tailer
        .apply_deltas(Lsn(3), &[insert(9, 5)])
        .expect("batch after snapshot");
    assert_eq!(tailer.live_rows().len(), 2);
}

#[test]
fn allocated_row_id_survives_compaction_and_snapshot() {
    let row = |i: u16| (Ctid::new(0, i + 1), u64::from(i), vec![i64::from(i)]);
    let tailer = ReplicaWalTailer::new(Lsn(1), (0..10).map(row).collect()).expect("tailer");
    let pending = tailer.allocate_row_id().expect("id");
    assert_eq!(pending, 10);
    tailer.compact().unwrap();
    let next = tailer.allocate_row_id().expect("id");
    assert_ne!(next, pending);

    // More live rows than the pending id: compaction must not renumber a row onto it.
    let bulk: Vec<_> = (20..40u16)
        .map(|i| WalDeltaOp::Insert {
            ctid: Ctid::new(1, i),
            row_id: u64::from(i),
            values: vec![i64::from(i)],
        })
        .collect();
    tailer.apply_deltas(Lsn(2), &bulk).expect("bulk");
    assert_eq!(tailer.compact().unwrap(), 30);
    let ids: Vec<_> = tailer.live_rows().iter().map(|r| r.row_id).collect();
    assert!(!ids.contains(&u64::from(pending)) && !ids.contains(&u64::from(next)));

    let insert = |lsn: u64, offset: u16, row_id: u32| {
        tailer.apply_deltas(
            Lsn(lsn),
            &[WalDeltaOp::Insert {
                ctid: Ctid::new(2, offset),
                row_id: u64::from(row_id),
                values: vec![7],
            }],
        )
    };
    insert(3, 1, pending).expect("pending id is still free");
    assert_eq!(tailer.live_rows().len(), 31);

    tailer
        .load_snapshot(Lsn(4), (0..5).map(row).collect())
        .expect("snapshot");
    for _ in 0..20 {
        assert_ne!(tailer.allocate_row_id().expect("id"), next);
    }
    insert(5, 2, next).expect("id allocated before the snapshot is still free");

    // Once used, ids are reclaimed by compaction again.
    tailer
        .apply_deltas(
            Lsn(6),
            &[WalDeltaOp::Delete {
                ctid: Ctid::new(2, 2),
            }],
        )
        .expect("delete");
    assert_eq!(tailer.compact().unwrap(), 5);
}
