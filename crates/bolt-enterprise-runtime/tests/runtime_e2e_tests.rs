// SPDX-License-Identifier: BUSL-1.1

use std::collections::BTreeMap;
use std::sync::Arc;

use bolt_core_spi::plan::{BinaryOp, LiteralValue, ResolvedTableHandle, Schema, TableTransaction};
use bolt_core_spi::{
    BoltError, BoltResult, CatalogProviderSpi, ClusterTopology, DeviceAllocatorSpi, DeviceContext,
    DeviceId, ExecutionTier, Expr, LogicalPlan, NodeInfo, QueryId, SessionContext, SnapshotId,
    StreamPriority, TableIdent, TenantId, MAX_LOGICAL_PLAN_DEPTH,
};
use bolt_dist_cache::{DistributedBlockCache, L1VramCache, L2NvmeCache, RendezvousRouter};
use bolt_distributed::{Coordinator, DistributedPhysicalPlanner, ResourcePool, WfqScheduler};
use bolt_enterprise_runtime::{
    verify_runtime_license, verify_runtime_license_with_crl, EnterpriseEngine,
    EnterpriseEngineBuilder, LicenseMode, RuntimeLicenseConfig,
};
use bolt_gds::{CuFileDriver, GdsDirectStorage};
use bolt_ha::{GpuHealthWatchdog, LineageRecoveryCoordinator};
use bolt_observability::{EnterpriseMetrics, EnterpriseProfiler};
use bolt_out_of_core::{SpillConfig, SpillManager, WatermarkedAllocator};
use bolt_security::{
    AbacPolicy, AuditConfig, ColumnMaskRule, KeyManagementProvider, LocalHsmKmsProvider, MaskKind,
    MerkleAuditLog, RlsRule, UnifiedPolicyEngine,
};
use bolt_shuffle_ucx::{ShuffleBackendKind, UcxEndpoint, UcxTransport, UcxTransportConfig};
use bytes::Bytes;
use craton_operator::{
    derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
    LicenseRevocationList, OfflineLicenseCert,
};
use pg_bolt_enterprise::{encode_tenant_id, RoleQuota, RoleQuotaCatalog};
use zeroize::Zeroizing;

fn test_devices(count: u32) -> Vec<Arc<DeviceContext>> {
    (0..count)
        .map(|i| DeviceContext::new(DeviceId(i), 64 * 1024 * 1024, "sm_90"))
        .collect()
}

fn test_cluster() -> ClusterTopology {
    ClusterTopology {
        nodes: vec![
            NodeInfo {
                node_id: "node-a".to_string(),
                endpoint: "10.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            },
            NodeInfo {
                node_id: "node-b".to_string(),
                endpoint: "10.0.0.2:50051".to_string(),
                gpus: vec![DeviceId(2), DeviceId(3)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            },
        ],
    }
}

fn test_session(query_id: u64, user: &str, role: &str) -> SessionContext {
    SessionContext {
        query_id: QueryId(query_id),
        tenant_id: TenantId(42),
        user: user.to_string(),
        roles: vec![role.to_string()],
        attributes: BTreeMap::new(),
        source_ip: Some("10.0.0.9".to_string()),
    }
}

fn signed_cert(
    entitlement: LicenseEntitlement,
    max_gpus: u32,
    issued_at_ms: u64,
    expires_at_ms: u64,
    key: &[u8],
) -> OfflineLicenseCert {
    sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-ent-001".to_string(),
            entitlement,
            customer_id_hash: "a".repeat(64),
            max_gpus,
            issued_at_ms,
            expires_at_ms,
            signature_hex: String::new(),
        },
        key,
    )
    .expect("sign_offline_license should succeed")
}

#[test]
fn e2e_four_device_governed_distributed_plan_and_observability() {
    let spill_dir = tempfile::tempdir().expect("tempdir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill manager"),
    );

    let devices = test_devices(4);
    let distinct_ids: std::collections::HashSet<_> = devices.iter().map(|d| d.id()).collect();
    assert_eq!(distinct_ids.len(), 4);

    let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, spill_mgr));
    for dev in &devices {
        allocator.register_device(dev.device(), dev.pool().capacity_bytes());
    }

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy engine"));
    policy
        .try_add_abac_policy(
            AbacPolicy::allow("allow-analysts", "prod.sales.orders").with_role("analyst"),
        )
        .expect("valid policy");
    let rls_pred = Expr::Binary {
        left: Box::new(Expr::Column("region".to_string())),
        op: BinaryOp::Eq,
        right: Box::new(Expr::Literal(LiteralValue::Utf8("us-east".to_string()))),
    };
    policy
        .try_add_rls_rule(RlsRule::new("prod.sales.orders", rls_pred.clone()))
        .expect("valid policy");
    policy
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.sales.orders",
            "customer_email",
            MaskKind::Redact,
        ))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_allocator(allocator)
        .with_policy_engine(Arc::clone(&policy))
        .build()
        .expect("engine build");

    let plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("customer_email".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "sales", "orders"),
            projection: Some(vec![
                "customer_email".to_string(),
                "region".to_string(),
                "amount".to_string(),
            ]),
            snapshot: None,
            branch: None,
        }),
    };

    let cluster = test_cluster();
    let analyst = test_session(101, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&analyst, plan.clone(), &cluster)
        .expect("authorized query should plan");

    assert_eq!(planned.execution_tier(), ExecutionTier::GpuDistributed);
    assert!(planned.execution_plan().is_some());
    assert!(planned.stage_count() >= 2);
    assert!(planned.description().contains("StageDag"));

    // End-to-end execution runs all planned stages across healthy devices.
    let executed = engine
        .execute_planned(&analyst, &planned)
        .expect("planned query should execute");
    assert_eq!(executed.stages_executed, planned.stage_count());
    assert_eq!(executed.partitions_executed, planned.stage_count() * 4);

    // Verify RLS filter is injected directly below Aggregate, and email column is masked.
    match planned.rewritten_plan() {
        LogicalPlan::Aggregate {
            group_by, input, ..
        } => {
            assert_eq!(
                group_by,
                &vec![Expr::MaskCall {
                    func: "REDACT".to_string(),
                    arg: Box::new(Expr::Column("customer_email".to_string())),
                }]
            );
            match input.as_ref() {
                LogicalPlan::Filter { predicate, input } => {
                    assert_eq!(predicate, &rls_pred);
                    assert!(matches!(input.as_ref(), LogicalPlan::TableScan { .. }));
                }
                other => panic!("expected RLS Filter directly below Aggregate, got {other:?}"),
            }
        }
        other => panic!("expected Aggregate root plan, got {other:?}"),
    }

    // Unauthorized role must be denied before planning and recorded in the audit chain.
    let outsider = test_session(102, "mallory", "guest");
    let err = engine
        .plan_and_authorize(&outsider, plan, &cluster)
        .expect_err("unauthorized user must be denied");
    assert!(matches!(err, BoltError::PermissionDenied(_)));

    let audit = policy.audit_log();
    assert_eq!(audit.len(), 3);
    audit
        .verify_chain()
        .expect("Merkle audit chain must verify");

    // Profiler records Security Rewrite, Distributed Plan, and Stage Execution phases.
    let profile = engine
        .profiler()
        .query_profile(QueryId(101))
        .expect("profile recorded");
    let phase_names: Vec<&str> = profile.phases.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        phase_names,
        vec!["Security Rewrite", "Distributed Plan", "Stage Execution"]
    );

    let explain = engine
        .profiler()
        .export_explain_json(QueryId(101))
        .expect("explain json");
    assert!(explain.contains("Security Rewrite"));
    assert!(explain.contains("Distributed Plan"));

    let collapsed = engine.profiler().export_collapsed_stacks(QueryId(101));
    assert!(collapsed.contains("query_101;Security Rewrite"));

    // Prometheus exporter contains valid Prometheus 3.0 quoted metric names and system tenant="0".
    let prom = engine.metrics().render_prometheus();
    assert!(prom.contains("\"bolt.vram.pool.allocated_bytes\""));
    assert!(prom.contains("device=\"0\",tenant=\"0\",tier=\"pool\""));
    assert!(prom.contains("\"bolt.ucx.rdma_bytes_total\""));

    // Watchdog cordon updates status snapshot immediately.
    engine.watchdog().cordon(DeviceId(3), "simulated Xid 79");
    let snap = engine.status_snapshot();
    assert_eq!(snap.device_count, 4);
    assert_eq!(snap.healthy_devices, 3);
    assert_eq!(snap.cordoned_devices, 1);
    assert_eq!(snap.queries_planned, 1);
    assert_eq!(snap.audit_entries, 3);
    assert!(!snap.shutting_down);

    // Graceful shutdown rejects subsequent queries.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio runtime");
    rt.block_on(engine.shutdown_graceful());
    assert!(engine.status_snapshot().shutting_down);
    let shut_err = engine
        .plan_and_authorize(
            &analyst,
            LogicalPlan::TableScan {
                table: TableIdent::new("orders"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            &cluster,
        )
        .expect_err("engine must refuse new queries after shutdown");
    assert!(matches!(shut_err, BoltError::Internal(_)));
}

#[test]
fn license_modes_and_rejection_cases() {
    let seed = [0x5Au8; 32];
    let key = derive_license_verifying_key(&seed)
        .expect("derive verifying key")
        .to_vec();
    let now = 1_700_000_000_000u64;

    // Non-production BSL boots without any certificate.
    let bsl_engine = EnterpriseEngine::builder()
        .with_license(RuntimeLicenseConfig::non_production())
        .with_clock_ms(now)
        .build()
        .expect("BSL non-production boot");
    assert_eq!(
        bsl_engine.license_status().mode,
        LicenseMode::NonProductionBsl
    );
    assert_eq!(
        bsl_engine.license_status().entitlement,
        LicenseEntitlement::NonProductionBsl
    );
    assert!(bsl_engine.license_status().valid);

    // Commercial mode refuses boot without certificate.
    let missing = EnterpriseEngine::builder()
        .with_license(RuntimeLicenseConfig {
            mode: LicenseMode::Commercial,
            certificate: None,
            verification_key: Some(Zeroizing::new(key.clone())),
            requested_gpus: 1,
        })
        .with_clock_ms(now)
        .build()
        .expect_err("commercial without cert must fail");
    assert!(matches!(missing, BoltError::LicenseError(_)));

    // Valid CommercialSigned certificate boots cleanly.
    let commercial_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 86_400_000,
        &seed,
    );
    let commercial_engine = EnterpriseEngine::builder()
        .with_devices(test_devices(4))
        .with_license(RuntimeLicenseConfig::commercial(
            commercial_cert.clone(),
            key.clone(),
            4,
        ))
        .with_clock_ms(now)
        .build()
        .expect("valid commercial boot");
    assert_eq!(
        commercial_engine.license_status().mode,
        LicenseMode::Commercial
    );
    assert_eq!(commercial_engine.license_status().max_gpus, Some(4));

    // Valid AirGappedOffline certificate boots cleanly.
    let offline_cert = signed_cert(
        LicenseEntitlement::AirGappedOffline,
        2,
        now - 10_000,
        now + 86_400_000,
        &seed,
    );
    let offline_engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::air_gapped(
            offline_cert,
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build()
        .expect("valid air-gapped boot");
    assert_eq!(
        offline_engine.license_status().mode,
        LicenseMode::AirGappedOffline
    );

    // Exceeding licensed max_gpus is refused even if requested_gpus is left at 0.
    let over_gpu = EnterpriseEngine::builder()
        .with_devices(test_devices(4))
        .with_license(RuntimeLicenseConfig::commercial(
            signed_cert(
                LicenseEntitlement::CommercialSigned,
                2,
                now - 10_000,
                now + 86_400_000,
                &seed,
            ),
            key.clone(),
            0,
        ))
        .with_clock_ms(now)
        .build()
        .expect_err("device count exceeding max_gpus must fail");
    assert!(matches!(over_gpu, BoltError::LicenseError(_)));

    // Expired certificate is rejected.
    let expired = verify_runtime_license(
        &RuntimeLicenseConfig::commercial(commercial_cert.clone(), key.clone(), 1),
        now + 100_000_000,
    )
    .expect_err("expired cert must fail");
    assert!(matches!(expired, BoltError::LicenseError(_)));

    // Not-yet-valid certificate is rejected.
    let future = verify_runtime_license(
        &RuntimeLicenseConfig::commercial(commercial_cert.clone(), key.clone(), 1),
        now - 20_000,
    )
    .expect_err("future cert must fail");
    assert!(matches!(future, BoltError::LicenseError(_)));

    // Tampered certificate is rejected.
    let mut tampered = commercial_cert;
    tampered.max_gpus = 64;
    let tamper_err = verify_runtime_license(
        &RuntimeLicenseConfig::commercial(tampered, key.clone(), 1),
        now,
    )
    .expect_err("tampered cert must fail");
    assert!(matches!(tamper_err, BoltError::LicenseError(_)));

    // Entitlement mismatch (BSL cert under Commercial mode) is rejected.
    let wrong_ent = signed_cert(
        LicenseEntitlement::NonProductionBsl,
        4,
        now - 10_000,
        now + 86_400_000,
        &seed,
    );
    let mismatch_err =
        verify_runtime_license(&RuntimeLicenseConfig::commercial(wrong_ent, key, 1), now)
            .expect_err("wrong entitlement must fail");
    assert!(matches!(mismatch_err, BoltError::LicenseError(_)));
}

#[test]
fn fips_startup_gate_reflects_feature_flag() {
    let engine = EnterpriseEngine::builder().build().expect("engine build");
    let fips = engine.fips_status();

    #[cfg(feature = "fips")]
    {
        assert!(fips.enabled);
        assert!(fips.self_tests_passed);
        assert!(!fips.checks.is_empty());
        assert!(format!("{:?}", engine.allocator().spill_manager()).contains("encrypted: true"));
    }

    #[cfg(not(feature = "fips"))]
    {
        assert!(!fips.enabled);
        assert!(!fips.self_tests_passed);
        assert!(format!("{:?}", engine.allocator().spill_manager()).contains("encrypted: false"));
    }
}

#[test]
fn license_key_redacted_in_debug_and_cordoned_gpus_excluded_from_planning() {
    let cfg = RuntimeLicenseConfig {
        mode: LicenseMode::Commercial,
        certificate: None,
        verification_key: Some(Zeroizing::new(b"TOP_SECRET_LICENSE_KEY_BYTES".to_vec())),
        requested_gpus: 1,
    };
    let dbg = format!("{cfg:?}");
    assert!(!dbg.contains("TOP_SECRET"));
    assert!(dbg.contains("[REDACTED]"));

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().unwrap());
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(4))
        .with_policy_engine(policy)
        .build()
        .unwrap();

    // Cordon all 4 GPUs -> planner sees 0 healthy GPUs and falls back to ExecutionTier::Host.
    for i in 0..4 {
        engine.watchdog().cordon(DeviceId(i), "Xid 79");
    }
    let session = test_session(500, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan.clone(), &test_cluster())
        .unwrap();
    assert_eq!(planned.execution_tier(), ExecutionTier::Host);

    // Commercial GPU cap is enforced against ClusterTopology on the query path.
    let seed = [0x5Au8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let one_gpu_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        1,
        now - 10_000,
        now + 86_400_000,
        &seed,
    );
    let pol2 = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().unwrap());
    pol2.try_add_abac_policy(AbacPolicy::allow("allow", "orders").with_role("analyst"))
        .expect("valid policy");
    let capped_engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_policy_engine(pol2)
        .with_license(RuntimeLicenseConfig::commercial(one_gpu_cert, key, 1))
        .with_clock_ms(now)
        .build()
        .unwrap();
    let err = capped_engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect_err("cluster with 4 GPUs must exceed 1-GPU commercial license");
    assert!(matches!(err, BoltError::LicenseError(_)));
}

#[test]
fn duplicate_devices_rejected_and_local_node_cordon_does_not_collide() {
    // 1. Duplicate DeviceId is rejected at build time.
    let dup = EnterpriseEngine::builder()
        .with_devices(vec![
            DeviceContext::new(DeviceId(0), 1024, "sm_90"),
            DeviceContext::new(DeviceId(0), 1024, "sm_90"),
        ])
        .build();
    assert!(matches!(dup, Err(BoltError::InvalidArgument(_))));

    // 2. Multi-node cluster where both nodes number GPUs [0, 1]: cordoning local DeviceId(0)
    // on node-a must NOT strip DeviceId(0) from node-b, and cordoning both GPUs on node-a
    // drops node-a completely so only node-b remains (Gpu, not GpuDistributed).
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().unwrap());
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_local_node_id("node-a")
        .with_policy_engine(policy)
        .build()
        .unwrap();

    let cluster = ClusterTopology {
        nodes: vec![
            NodeInfo {
                node_id: "node-a".to_string(),
                endpoint: "10.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            },
            NodeInfo {
                node_id: "node-b".to_string(),
                endpoint: "10.0.0.2:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 900.0,
            },
        ],
    };

    // Cordoning only GPU 0 on node-a must leave node-a (GPU 1) and node-b (GPUs 0, 1) -> GpuDistributed.
    engine.watchdog().cordon(DeviceId(0), "Xid 79");
    let session = test_session(600, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let still_dist = engine
        .plan_and_authorize(&session, plan.clone(), &cluster)
        .unwrap();
    assert_eq!(still_dist.execution_tier(), ExecutionTier::GpuDistributed);

    // Cordoning GPU 1 on node-a too drops node-a completely -> only node-b remains (single-node Gpu).
    engine.watchdog().cordon(DeviceId(1), "Xid 79");
    let session2 = test_session(601, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session2, plan, &cluster)
        .unwrap();
    assert_eq!(planned.execution_tier(), ExecutionTier::Gpu);
    assert!(planned.stage_count() >= 1);
    assert!(planned.execution_plan().is_some());
}

#[test]
fn builder_setters_getters_debug_and_metrics_sync() {
    let default_engine = EnterpriseEngineBuilder::default()
        .build()
        .expect("default build");
    assert!(default_engine.block_cache().is_none());

    let dev = DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90");
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let l2_dir = tempfile::tempdir().expect("l2 dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, spill_mgr));
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let planner = Arc::new(DistributedPhysicalPlanner::default());
    let coordinator = Arc::new(Coordinator::new());
    let wfq_scheduler = Arc::new(WfqScheduler::new(64 * 1024 * 1024));
    let shuffle = Arc::new(
        UcxTransport::new(
            Arc::clone(&dev),
            UcxEndpoint::new("node-custom", vec![1, 2, 3, 4]),
            UcxTransportConfig {
                prefer_rdma: true,
                peermem_detected: true,
                ..UcxTransportConfig::default()
            },
        )
        .expect("ucx transport"),
    );
    assert_eq!(shuffle.backend(), ShuffleBackendKind::GpudirectRdma);
    let direct_storage = Arc::new(GdsDirectStorage::new(CuFileDriver::open()));
    let l1 = Arc::new(L1VramCache::new(1024 * 1024));
    let l2 = Arc::new(L2NvmeCache::open(l2_dir.path(), 4 * 1024 * 1024).expect("l2 cache"));
    let router = Arc::new(RendezvousRouter::new(["node-custom"]));
    let block_cache = Arc::new(DistributedBlockCache::new(
        "node-custom",
        l1,
        l2,
        router,
        Arc::new(|_| Ok(Bytes::from_static(b"block"))),
    ));
    let profiler = Arc::new(EnterpriseProfiler::new());
    let metrics = Arc::new(EnterpriseMetrics::new());
    let watchdog = Arc::new(GpuHealthWatchdog::new());
    let recovery = Arc::new(LineageRecoveryCoordinator::new(
        vec![DeviceId(0)],
        Arc::clone(&watchdog),
    ));
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(7, 11);
    quotas.upsert_quota(RoleQuota {
        role_oid: 7,
        database_oid: 11,
        max_cache_vram_bytes: 4 * 1024 * 1024,
        max_query_scratch_vram_bytes: 2 * 1024 * 1024,
        priority: StreamPriority::High,
    });

    let engine = EnterpriseEngineBuilder::default()
        .with_device(dev)
        .with_local_node_id("node-custom")
        .with_allocator(Arc::clone(&allocator))
        .with_policy_engine(Arc::clone(&policy))
        .with_planner(Arc::clone(&planner))
        .with_coordinator(Arc::clone(&coordinator))
        .with_wfq_scheduler(Arc::clone(&wfq_scheduler))
        .with_shuffle_transport(Arc::clone(&shuffle))
        .with_direct_storage(Arc::clone(&direct_storage))
        .with_block_cache(Arc::clone(&block_cache))
        .with_profiler(Arc::clone(&profiler))
        .with_metrics(Arc::clone(&metrics))
        .with_watchdog(Arc::clone(&watchdog))
        .with_recovery_coordinator(Arc::clone(&recovery))
        .with_role_quotas(Arc::clone(&quotas))
        .build()
        .expect("custom engine build");

    assert_eq!(engine.devices().len(), 1);
    assert!(Arc::ptr_eq(engine.allocator(), &allocator));
    assert!(Arc::ptr_eq(engine.policy_engine(), &policy));
    assert!(Arc::ptr_eq(engine.planner(), &planner));
    assert!(Arc::ptr_eq(engine.coordinator(), &coordinator));
    assert!(Arc::ptr_eq(engine.wfq_scheduler(), &wfq_scheduler));
    assert_eq!(engine.topology().num_gpus(), 1);
    assert_eq!(engine.morsel_scheduler().num_workers(), 1);
    assert!(Arc::ptr_eq(engine.shuffle_transport(), &shuffle));
    assert!(Arc::ptr_eq(engine.direct_storage(), &direct_storage));
    assert!(Arc::ptr_eq(
        engine.block_cache().expect("block cache present"),
        &block_cache
    ));
    assert!(Arc::ptr_eq(engine.profiler(), &profiler));
    assert!(Arc::ptr_eq(engine.metrics(), &metrics));
    assert!(Arc::ptr_eq(engine.watchdog(), &watchdog));
    assert!(Arc::ptr_eq(engine.recovery_coordinator(), &recovery));
    assert!(Arc::ptr_eq(engine.role_quotas(), &quotas));
    assert!(format!("{engine:?}").contains("EnterpriseEngine"));

    // Generate non-zero RDMA bytes so `sync_metrics` exercises the RDMA delta branch.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .expect("tokio runtime");
    let mut bufs = vec![vec![1.0_f64; 16], vec![2.0_f64; 16]];
    rt.block_on(engine.shuffle_transport().allreduce_sum_f64(&mut bufs))
        .expect("allreduce");
    assert!(engine.shuffle_transport().rdma_bytes() > 0);

    let mut session = test_session(700, "alice", "analyst");
    session.tenant_id = tenant;
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("quota'd query should plan");
    assert!(format!("{planned:?}").contains("PlannedQuery"));

    let prom = engine.metrics().render_prometheus();
    assert!(prom.contains(&format!("tenant=\"{}\"", tenant.0)));
    assert!(prom.contains("device=\"0\",tenant=\"0\",tier=\"pool\""));
    assert!(prom.contains(&format!(
        "{{\"bolt.ucx.rdma_bytes_total\"}} {}",
        engine.shuffle_transport().rdma_bytes()
    )));

    // Graceful shutdown is idempotent and rejects `execute_planned`.
    rt.block_on(engine.shutdown_graceful());
    rt.block_on(engine.shutdown_graceful());
    let exec_err = engine
        .execute_planned(&session, &planned)
        .expect_err("execute_planned must fail after shutdown");
    assert!(matches!(exec_err, BoltError::Internal(_)));
}

#[test]
fn auth_denied_before_quota_and_quota_oom_and_depth_limit() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let quotas = Arc::new(RoleQuotaCatalog::new());
    let saturated_tenant = encode_tenant_id(9, 13);
    quotas.upsert_quota(RoleQuota {
        role_oid: 9,
        database_oid: 13,
        max_cache_vram_bytes: 1024,
        max_query_scratch_vram_bytes: 0,
        priority: StreamPriority::Normal,
    });

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(Arc::clone(&policy))
        .with_role_quotas(quotas)
        .build()
        .expect("engine build");

    let cluster = test_cluster();
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };

    // Unauthorized user on a saturated tenant must get PermissionDenied and be audited.
    let mut outsider = test_session(801, "mallory", "guest");
    outsider.tenant_id = saturated_tenant;
    let denied = engine
        .plan_and_authorize(&outsider, scan.clone(), &cluster)
        .expect_err("unauthorized user must be denied before quota check");
    assert!(matches!(denied, BoltError::PermissionDenied(_)));
    assert_eq!(policy.audit_log().len(), 1);
    policy
        .audit_log()
        .verify_chain()
        .expect("audit chain must verify");

    // Authorized user on the same saturated tenant gets OutOfMemory from role_quotas.
    let mut analyst = test_session(802, "alice", "analyst");
    analyst.tenant_id = saturated_tenant;
    let oom = engine
        .plan_and_authorize(&analyst, scan.clone(), &cluster)
        .expect_err("saturated tenant must hit role quota OOM");
    assert!(matches!(oom, BoltError::OutOfMemory { .. }));
    assert_eq!(policy.audit_log().len(), 2);

    // Deeply nested plan exceeding MAX_LOGICAL_PLAN_DEPTH is rejected before policy traversal.
    let mut deep_plan = scan.clone();
    for _ in 0..=MAX_LOGICAL_PLAN_DEPTH {
        deep_plan = LogicalPlan::Filter {
            predicate: Expr::Literal(LiteralValue::Bool(true)),
            input: Box::new(deep_plan),
        };
    }
    let depth_err = engine
        .plan_and_authorize(&analyst, deep_plan, &cluster)
        .expect_err("excessively nested plan must be rejected");
    assert!(matches!(depth_err, BoltError::InvalidArgument(_)));

    // Combined plan + expression nesting exceeding MAX_LOGICAL_PLAN_DEPTH is also rejected
    // even when plan depth and expression depth each pass `validate_depth()` independently.
    let mut deep_expr = Expr::Literal(LiteralValue::Bool(true));
    for _ in 1..30 {
        deep_expr = Expr::Not(Box::new(deep_expr));
    }
    let mut combined_deep = LogicalPlan::Filter {
        predicate: deep_expr,
        input: Box::new(scan),
    };
    for _ in 0..100 {
        combined_deep = LogicalPlan::Limit {
            count: 1,
            input: Box::new(combined_deep),
        };
    }
    assert!(combined_deep.validate_depth().is_ok());
    let combined_err = engine
        .plan_and_authorize(&analyst, combined_deep, &cluster)
        .expect_err("combined plan + expr depth > MAX_LOGICAL_PLAN_DEPTH must be rejected");
    assert!(matches!(combined_err, BoltError::InvalidArgument(_)));
}

#[test]
fn post_boot_license_expiry_clock_rollback_and_all_gpus_cordoned_execute() {
    let seed = [0x5Au8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let issued_at_ms = now - 10_000;
    let expires_at_ms = now + 60_000;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        issued_at_ms,
        expires_at_ms,
        &seed,
    );

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .with_license(RuntimeLicenseConfig::commercial(cert, key, 2))
        .with_clock_ms(now)
        .build()
        .expect("commercial build");
    assert_eq!(engine.license_status().issued_at_ms, Some(issued_at_ms));

    let cluster = test_cluster();
    let session = test_session(901, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan.clone(), &cluster)
        .expect("initial plan");
    assert!(planned.stage_count() >= 1);

    // 1. Post-boot expiry (now >= expires_at_ms) rejects both planning and execution
    //    and flips `status_snapshot().license.valid` to `false`.
    engine.set_clock_ms_for_test(expires_at_ms);
    assert!(!engine.status_snapshot().license.valid);
    let exp_plan = engine
        .plan_and_authorize(&session, plan.clone(), &cluster)
        .expect_err("expired license must reject planning");
    assert!(matches!(exp_plan, BoltError::LicenseError(_)));
    let exp_exec = engine
        .execute_planned(&session, &planned)
        .expect_err("expired license must reject execution");
    assert!(matches!(exp_exec, BoltError::LicenseError(_)));

    // 2. Post-boot clock rollback (now < issued_at_ms) rejects both planning and execution
    //    and flips `status_snapshot().license.valid` to `false`.
    engine.set_clock_ms_for_test(issued_at_ms - 1);
    assert!(!engine.status_snapshot().license.valid);
    let rb_plan = engine
        .plan_and_authorize(&session, plan.clone(), &cluster)
        .expect_err("clock rollback must reject planning");
    assert!(matches!(rb_plan, BoltError::LicenseError(_)));
    let rb_exec = engine
        .execute_planned(&session, &planned)
        .expect_err("clock rollback must reject execution");
    assert!(matches!(rb_exec, BoltError::LicenseError(_)));

    // 3. Restore valid clock; cordoning all local GPUs after planning causes execute_planned
    //    to return Internal error instead of silently returning 0 executed stages.
    engine.set_clock_ms_for_test(now);
    assert!(engine.status_snapshot().license.valid);
    engine.watchdog().cordon(DeviceId(0), "Xid 79");
    engine.watchdog().cordon(DeviceId(1), "Xid 79");
    let cordoned_err = engine
        .execute_planned(&session, &planned)
        .expect_err("all GPUs cordoned must fail GPU stage execution");
    assert!(matches!(cordoned_err, BoltError::Internal(_)));

    // 4. A Host-fallback plan (stage_count == 0) still executes cleanly with 0 GPU stages,
    //    and cordoning non-local DeviceId(2)/DeviceId(3) never makes cordoned_devices exceed device_count.
    engine.watchdog().cordon(DeviceId(2), "Xid 79");
    engine.watchdog().cordon(DeviceId(3), "Xid 79");
    let snap = engine.status_snapshot();
    assert_eq!(snap.device_count, 2);
    assert_eq!(snap.healthy_devices, 0);
    assert_eq!(snap.cordoned_devices, 2);
    let host_planned = engine
        .plan_and_authorize(&session, plan, &cluster)
        .expect("host fallback plan");
    assert_eq!(host_planned.execution_tier(), ExecutionTier::Host);
    assert_eq!(host_planned.stage_count(), 0);
    let host_exec = engine
        .execute_planned(&session, &host_planned)
        .expect("host fallback executes");
    assert_eq!(host_exec.stages_executed, 0);
    assert_eq!(host_exec.partitions_executed, 0);
}

#[test]
fn runtime_license_config_serde_skips_verification_key() {
    let seed = [0x5Au8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 86_400_000,
        &seed,
    );
    let cfg = RuntimeLicenseConfig::commercial(cert, key, 2);
    let json = serde_json::to_string(&cfg).expect("serialize RuntimeLicenseConfig");
    assert!(!json.contains("verification_key"));

    let roundtrip: RuntimeLicenseConfig =
        serde_json::from_str(&json).expect("deserialize RuntimeLicenseConfig");
    assert_eq!(roundtrip.mode, LicenseMode::Commercial);
    assert_eq!(roundtrip.requested_gpus, 2);
    assert!(roundtrip.verification_key.is_none());

    // Deserialized config without verification_key must be rejected by verify_runtime_license.
    let err = verify_runtime_license(&roundtrip, now)
        .expect_err("missing verification_key must fail verification");
    assert!(matches!(err, BoltError::LicenseError(_)));
}

#[test]
fn recovery_coordinator_watchdog_alignment_and_real_clock_expiry() {
    // 1. Passing only `with_recovery_coordinator` inherits its watchdog (no split-brain).
    let shared_wd = Arc::new(GpuHealthWatchdog::new());
    let recovery = Arc::new(LineageRecoveryCoordinator::new(
        vec![DeviceId(0), DeviceId(1)],
        Arc::clone(&shared_wd),
    ));
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_recovery_coordinator(recovery)
        .build()
        .expect("inherits recovery coordinator watchdog");
    assert!(Arc::ptr_eq(engine.watchdog(), &shared_wd));
    engine.watchdog().cordon(DeviceId(0), "Xid 79");
    let snap = engine.status_snapshot();
    assert_eq!(snap.healthy_devices, 1);
    assert_eq!(snap.cordoned_devices, 1);

    // 2. Passing mismatched watchdog and recovery_coordinator is rejected cleanly.
    let other_wd = Arc::new(GpuHealthWatchdog::new());
    let rc_with_shared = Arc::new(LineageRecoveryCoordinator::new(
        vec![DeviceId(0)],
        Arc::clone(&shared_wd),
    ));
    let mismatch = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_watchdog(other_wd)
        .with_recovery_coordinator(rc_with_shared)
        .build();
    assert!(matches!(mismatch, Err(BoltError::InvalidArgument(_))));

    // 3. Real-clock commercial license expires once monotonic/wall time passes `expires_at_ms`.
    let seed = [0x3Cu8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock")
        .as_millis() as u64;
    let short_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        2,
        now_ms.saturating_sub(5_000),
        now_ms.saturating_add(2_000),
        &seed,
    );
    let real_clock_engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_license(RuntimeLicenseConfig::commercial(short_cert, key, 1))
        .build()
        .expect("short-lived commercial cert boots");
    assert!(real_clock_engine.status_snapshot().license.valid);
    std::thread::sleep(std::time::Duration::from_millis(2_100));
    assert!(!real_clock_engine.status_snapshot().license.valid);
}

#[test]
fn execute_planned_exercises_wfq_allocator_and_role_quota_with_clean_release() {
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let dev_cap = 64 * 1024;
    let devices = vec![DeviceContext::new(DeviceId(0), dev_cap, "sm_90")];
    let allocator = Arc::new(WatermarkedAllocator::new(dev_cap, spill_mgr));

    let wfq = Arc::new(WfqScheduler::new(dev_cap as u64));
    wfq.register_pool(ResourcePool {
        name: "analyst".to_string(),
        vram_fraction: 1.0,
        priority: StreamPriority::High,
        max_concurrency: 1,
        preemptible: false,
    })
    .expect("register analyst pool");

    let quotas = Arc::new(RoleQuotaCatalog::new());
    let quota_tenant = encode_tenant_id(55, 77);
    quotas.upsert_quota(RoleQuota {
        role_oid: 55,
        database_oid: 77,
        max_cache_vram_bytes: 32 * 1024,
        max_query_scratch_vram_bytes: 32 * 1024,
        priority: StreamPriority::High,
    });

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_allocator(Arc::clone(&allocator))
        .with_wfq_scheduler(Arc::clone(&wfq))
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let cluster = test_cluster();
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };

    // 1. Tenant without a registered role quota reserves through WatermarkedAllocator.
    //    Fill allocator to 90% (Red watermark) first so `reserve_or_spill` records a spill
    //    (proving the allocator was exercised) while releasing its reservation cleanly on exit.
    let pre_alloc = allocator
        .allocate(DeviceId(0), (dev_cap * 90) / 100, 64, TenantId(1))
        .expect("pre-allocate to Red watermark");
    let pre_used = allocator.device_stats(DeviceId(0)).allocated_bytes;

    let session_no_quota = test_session(1001, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session_no_quota, scan.clone(), &cluster)
        .expect("plan");
    assert!(planned.estimated_vram_bytes() > 0);
    let executed = engine
        .execute_planned(&session_no_quota, &planned)
        .expect("execute via WatermarkedAllocator + WFQ");
    assert_eq!(executed.stages_executed, planned.stage_count());
    let post_stats = allocator.device_stats(DeviceId(0));
    assert!(
        post_stats.spill_reservations >= 1,
        "WatermarkedAllocator::reserve_or_spill should have been exercised"
    );
    assert_eq!(
        post_stats.allocated_bytes, pre_used,
        "scratch reservation must be released cleanly after execute_planned"
    );
    assert_eq!(wfq.active_len(), 0);
    assert_eq!(wfq.queued_len(), 0);
    assert_eq!(wfq.pool_active_vram("analyst"), Some(0));
    allocator.release_allocation(pre_alloc);

    // 2. Tenant with a registered RoleQuotaCatalog entry reserves and cleanly releases through quotas.
    let mut session_quota = test_session(1002, "bob", "analyst");
    session_quota.tenant_id = quota_tenant;
    let planned_q = engine
        .plan_and_authorize(&session_quota, scan.clone(), &cluster)
        .expect("plan with quota");
    engine
        .execute_planned(&session_quota, &planned_q)
        .expect("execute via RoleQuotaCatalog + WFQ");
    assert_eq!(quotas.scratch_used_bytes(55, 77), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(0)), 0);
    assert_eq!(wfq.active_len(), 0);
    assert_eq!(wfq.queued_len(), 0);

    // 3. Saturating WFQ pool concurrency causes `execute_planned` to fail cleanly and cancel its queue entry.
    wfq.enqueue(QueryId(9999), TenantId(1), "analyst", 1024)
        .expect("enqueue blocker");
    let admitted = wfq.try_admit().expect("admit blocker");
    assert_eq!(admitted.query.query_id, QueryId(9999));

    let blocked_session = test_session(1003, "alice", "analyst");
    let blocked_err = engine
        .execute_planned(&blocked_session, &planned)
        .expect_err("saturated WFQ pool must reject admission");
    assert!(matches!(blocked_err, BoltError::Conflict(_)));
    assert_eq!(
        wfq.queued_len(),
        0,
        "failed admission must cancel queued entry via RAII drop"
    );
    assert_eq!(wfq.active_len(), 1);
    assert!(wfq.release(QueryId(9999)));
    assert_eq!(wfq.active_len(), 0);
    assert_eq!(engine.in_flight_queries(), 0);
}

#[test]
fn hot_license_reload_extends_expiry_and_rejects_invalid_certs() {
    let seed = [0x42u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let initial_expiry = now + 60_000;
    let extended_expiry = now + 3_600_000;

    let initial_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        initial_expiry,
        &seed,
    );
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .with_license(RuntimeLicenseConfig::commercial(
            initial_cert.clone(),
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build()
        .expect("initial commercial boot");
    assert_eq!(engine.license_status().expires_at_ms, Some(initial_expiry));

    // Reject a tampered certificate without disturbing the active license.
    let mut tampered = initial_cert.clone();
    tampered.expires_at_ms = extended_expiry;
    let tamper_err = engine
        .reload_license(RuntimeLicenseConfig::commercial(tampered, key.clone(), 2))
        .expect_err("tampered cert must be rejected");
    assert!(matches!(tamper_err, BoltError::LicenseError(_)));
    assert_eq!(engine.license_status().expires_at_ms, Some(initial_expiry));

    // Reject an already-expired certificate without disturbing the active license.
    let expired_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 20_000,
        now - 1_000,
        &seed,
    );
    let exp_err = engine
        .reload_license(RuntimeLicenseConfig::commercial(
            expired_cert,
            key.clone(),
            2,
        ))
        .expect_err("expired cert must be rejected");
    assert!(matches!(exp_err, BoltError::LicenseError(_)));
    assert_eq!(engine.license_status().expires_at_ms, Some(initial_expiry));

    // Reject a cert with fewer GPUs than attached local devices.
    let too_small_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        1,
        now - 10_000,
        extended_expiry,
        &seed,
    );
    let gpu_err = engine
        .reload_license(RuntimeLicenseConfig::commercial(
            too_small_cert,
            key.clone(),
            0,
        ))
        .expect_err("cert below local device count must be rejected");
    assert!(matches!(gpu_err, BoltError::LicenseError(_)));
    assert_eq!(engine.license_status().expires_at_ms, Some(initial_expiry));

    // Hot-reload a renewed commercial certificate and verify expiry extends past the old deadline.
    let renewed_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 5_000,
        extended_expiry,
        &seed,
    );
    let reloaded = engine
        .reload_license(RuntimeLicenseConfig::commercial(renewed_cert, key, 2))
        .expect("renewed cert should hot-reload cleanly");
    assert_eq!(reloaded.expires_at_ms, Some(extended_expiry));
    assert_eq!(engine.license_status().expires_at_ms, Some(extended_expiry));

    // Advance clock past initial_expiry: queries still succeed because the renewed license is active.
    engine.set_clock_ms_for_test(initial_expiry + 1_000);
    assert!(engine.status_snapshot().license.valid);
    let session = test_session(1101, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("query should succeed under renewed license");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_graceful_rejects_new_queries_and_awaits_in_flight_drain() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(test_devices(1))
            .with_policy_engine(policy)
            .build()
            .expect("engine build"),
    );

    let cluster = test_cluster();
    let session = test_session(1201, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan.clone(), &cluster)
        .expect("pre-shutdown plan");
    assert_eq!(engine.in_flight_queries(), 0);

    // Hold an in-flight query guard while initiating graceful shutdown.
    let in_flight = engine
        .enter_in_flight_for_test()
        .expect("acquire in-flight guard");
    assert_eq!(engine.in_flight_queries(), 1);

    let engine_bg = Arc::clone(&engine);
    let shutdown_handle = tokio::spawn(async move {
        engine_bg.shutdown_graceful().await;
    });

    // Wait until shutdown flag is observed.
    while !engine.status_snapshot().shutting_down {
        tokio::task::yield_now().await;
    }

    // Shutdown must still be waiting on the active in-flight query.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(
        !shutdown_handle.is_finished(),
        "shutdown_graceful must wait until in-flight queries drain to 0"
    );

    // New queries must be rejected immediately while draining.
    let plan_err = engine
        .plan_and_authorize(&session, plan, &cluster)
        .expect_err("new plan_and_authorize must be rejected while shutting down");
    assert!(matches!(plan_err, BoltError::Internal(_)));
    let exec_err = engine
        .execute_planned(&session, &planned)
        .expect_err("new execute_planned must be rejected while shutting down");
    assert!(matches!(exec_err, BoltError::Internal(_)));

    // Completing the in-flight query allows graceful shutdown to finish promptly.
    drop(in_flight);
    tokio::time::timeout(std::time::Duration::from_secs(2), shutdown_handle)
        .await
        .expect("shutdown should complete promptly after drain")
        .expect("shutdown task panicked");
    assert_eq!(engine.in_flight_queries(), 0);
}

struct StubCatalogProvider;

#[async_trait::async_trait]
impl CatalogProviderSpi for StubCatalogProvider {
    async fn resolve_table(
        &self,
        ident: &TableIdent,
        _session: &SessionContext,
    ) -> BoltResult<ResolvedTableHandle> {
        Ok(ResolvedTableHandle {
            ident: ident.clone(),
            snapshot_id: SnapshotId(42),
            schema: Schema {
                columns: Vec::new(),
            },
            data_files: vec!["s3://lake/orders/part-0.parquet".to_string()],
            row_filter_sql: None,
            column_masks: BTreeMap::new(),
            vended_credential_id: None,
        })
    }

    async fn commit_transaction(&self, tx: TableTransaction) -> BoltResult<SnapshotId> {
        Ok(SnapshotId(tx.base_snapshot.0 + 1))
    }
}

#[tokio::test]
async fn custom_catalog_provider_slot_attaches_and_resolves_tables() {
    let default_engine = EnterpriseEngine::builder().build().expect("default build");
    assert!(default_engine.catalog_provider().is_none());

    let catalog: Arc<dyn CatalogProviderSpi> = Arc::new(StubCatalogProvider);
    let engine = EnterpriseEngine::builder()
        .with_catalog_provider(Arc::clone(&catalog))
        .build()
        .expect("engine with catalog");

    let attached = engine
        .catalog_provider()
        .expect("catalog provider should be attached");
    let session = test_session(1301, "alice", "analyst");
    let ident = TableIdent::qualified("prod", "sales", "orders");
    let handle = attached
        .resolve_table(&ident, &session)
        .await
        .expect("resolve_table");
    assert_eq!(handle.ident, ident);
    assert_eq!(handle.snapshot_id, SnapshotId(42));
    assert_eq!(handle.data_files, vec!["s3://lake/orders/part-0.parquet"]);

    let next_snap = attached
        .commit_transaction(TableTransaction {
            ident,
            base_snapshot: handle.snapshot_id,
            added_files: vec!["s3://lake/orders/part-1.parquet".to_string()],
            removed_files: Vec::new(),
        })
        .await
        .expect("commit_transaction");
    assert_eq!(next_snap, SnapshotId(43));
}

#[test]
fn role_quota_device_capacity_wired_and_concurrent_wfq_admission_succeeds() {
    // 1. Builder wires physical device capacity into RoleQuotaCatalog so aggregate role
    //    reservations cannot exceed the GPU pool capacity.
    let cap = 8 * 1024;
    let dev = DeviceContext::new(DeviceId(0), cap, "sm_90");
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let t1 = encode_tenant_id(10, 1);
    let t2 = encode_tenant_id(20, 1);
    for role in [10, 20] {
        quotas.upsert_quota(RoleQuota {
            role_oid: role,
            database_oid: 1,
            max_cache_vram_bytes: cap,
            max_query_scratch_vram_bytes: cap,
            priority: StreamPriority::Normal,
        });
    }

    let wfq = Arc::new(WfqScheduler::new(cap as u64 * 4));
    wfq.register_pool(ResourcePool {
        name: "analyst".to_string(),
        vram_fraction: 1.0,
        priority: StreamPriority::High,
        max_concurrency: 8,
        preemptible: false,
    })
    .expect("register pool");

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_device(dev)
            .with_role_quotas(Arc::clone(&quotas))
            .with_wfq_scheduler(Arc::clone(&wfq))
            .with_policy_engine(policy)
            .build()
            .expect("engine build"),
    );

    let first_alloc = quotas
        .allocate(DeviceId(0), cap, 64, t1)
        .expect("tenant 1 fills device");
    let overcommit = quotas.allocate(DeviceId(0), 1024, 64, t2);
    assert!(
        matches!(overcommit, Err(BoltError::OutOfMemory { .. })),
        "RoleQuotaCatalog must enforce physical device capacity, got {overcommit:?}"
    );
    quotas.release_allocation(first_alloc);

    // 2. Concurrent execute_planned calls on the same WFQ pool must not steal/release each other.
    let cluster = test_cluster();
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let barrier = Arc::new(std::sync::Barrier::new(4));
    let handles: Vec<_> = (0..4u64)
        .map(|idx| {
            let eng = Arc::clone(&engine);
            let bar = Arc::clone(&barrier);
            let cl = cluster.clone();
            let pl = scan.clone();
            std::thread::spawn(move || {
                let session = test_session(2000 + idx, "alice", "analyst");
                let planned = eng
                    .plan_and_authorize(&session, pl, &cl)
                    .expect("plan should succeed");
                bar.wait();
                for iter in 0..20u64 {
                    let mut s = session.clone();
                    s.query_id = QueryId(2000 + idx * 100 + iter);
                    eng.execute_planned(&s, &planned)
                        .expect("concurrent WFQ execute_planned must not collide");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("worker thread panicked");
    }
    assert_eq!(wfq.active_len(), 0);
    assert_eq!(wfq.queued_len(), 0);
    assert_eq!(engine.in_flight_queries(), 0);
}

#[test]
fn status_snapshot_device_counts_remain_consistent_under_concurrent_cordon_churn() {
    let device_count = 16u32;
    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(test_devices(device_count))
            .build()
            .expect("engine build"),
    );
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut churn_handles = Vec::new();
    for _ in 0..2 {
        let eng = Arc::clone(&engine);
        let st = Arc::clone(&stop);
        churn_handles.push(std::thread::spawn(move || {
            let mut round = 0u64;
            while !st.load(std::sync::atomic::Ordering::Relaxed) {
                for i in 0..device_count {
                    if round % 2 == 0 {
                        eng.watchdog().cordon(DeviceId(i), "transient fault");
                    } else {
                        eng.watchdog().uncordon(DeviceId(i));
                    }
                }
                round += 1;
            }
        }));
    }

    let mut mismatches = 0usize;
    for _ in 0..20_000 {
        let snap = engine.status_snapshot();
        if snap.healthy_devices + snap.cordoned_devices != snap.device_count {
            mismatches += 1;
        }
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for h in churn_handles {
        h.join().expect("churn thread panicked");
    }

    assert_eq!(
        mismatches, 0,
        "healthy_devices + cordoned_devices must always equal device_count, observed {mismatches} inconsistent snapshots"
    );
}

#[test]
fn unified_vram_metrics_include_both_allocator_and_role_quota_tenants() {
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let devices = test_devices(2);
    let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, spill_mgr));
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let quota_tenant = encode_tenant_id(12, 34);
    quotas.upsert_quota(RoleQuota {
        role_oid: 12,
        database_oid: 34,
        max_cache_vram_bytes: 1024 * 1024,
        max_query_scratch_vram_bytes: 1024 * 1024,
        priority: StreamPriority::Normal,
    });

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_allocator(Arc::clone(&allocator))
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    // Default (non-quota'd) tenant allocates 4096 bytes on DeviceId(0).
    let default_alloc = allocator
        .allocate(DeviceId(0), 4096, 64, TenantId(1))
        .expect("default alloc");
    // Quota'd tenant allocates 8192 bytes on DeviceId(0) and reserves 2048 bytes on DeviceId(1).
    let quota_alloc = quotas
        .allocate(DeviceId(0), 8192, 64, quota_tenant)
        .expect("quota cache alloc");
    let mem_ctx = bolt_core_spi::QueryMemoryContext {
        query_id: QueryId(3100),
        tenant_id: quota_tenant,
        operator_name: "hash_agg".to_string(),
        spillable: false,
    };
    let quota_permit = quotas
        .reserve_or_spill(DeviceId(1), 2048, &mem_ctx)
        .expect("quota scratch reserve");

    let mut session = test_session(3100, "alice", "analyst");
    session.tenant_id = quota_tenant;
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan succeeds");

    let prom = engine.metrics().render_prometheus();
    assert!(
        prom.contains("{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} 12288"),
        "device 0 unified gauge must include both WatermarkedAllocator (4096) and RoleQuotaCatalog (8192), got:\n{prom}"
    );
    assert!(
        prom.contains(
            "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} 2048"
        ),
        "device 1 unified gauge must include RoleQuotaCatalog scratch (2048), got:\n{prom}"
    );
    assert!(
        prom.contains(&format!(
            "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 10240",
            quota_tenant.0
        )),
        "per-tenant gauge must report combined cache + scratch (10240), got:\n{prom}"
    );

    // Releasing all allocations/reservations and syncing drops unified gauges back to 0.
    allocator.release_allocation(default_alloc);
    quotas.release_allocation(quota_alloc);
    quotas.release_reservation(quota_permit);
    engine.sync_vram_metrics();

    let prom_after = engine.metrics().render_prometheus();
    assert!(
        prom_after.contains(
            "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} 0"
        ),
        "device 0 unified gauge must drop to 0 after release, got:\n{prom_after}"
    );
    assert!(
        prom_after.contains(
            "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} 0"
        ),
        "device 1 unified gauge must drop to 0 after release, got:\n{prom_after}"
    );
}

#[test]
fn query_profile_scope_evicts_profile_on_drop_and_early_error_return() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");
    let cluster = test_cluster();
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };

    // 1. Normal scope exit evicts the query profile.
    {
        let scope = engine.profile_query_scope(QueryId(3001));
        assert_eq!(scope.query_id(), QueryId(3001));
        let session = test_session(3001, "alice", "analyst");
        engine
            .plan_and_authorize(&session, plan.clone(), &cluster)
            .expect("plan succeeds");
        assert!(engine.profiler().query_profile(QueryId(3001)).is_some());
    }
    assert!(
        engine.profiler().query_profile(QueryId(3001)).is_none(),
        "QueryProfileScope drop must evict profile"
    );

    // 2. Early error return still evicts the query profile via RAII drop.
    let run_failing = || -> BoltResult<()> {
        let _scope = engine.profile_query_scope(QueryId(3002));
        engine
            .profiler()
            .record_phase(QueryId(3002), "Security Rewrite", 42);
        assert!(engine.profiler().query_profile(QueryId(3002)).is_some());
        Err(BoltError::Internal("simulated failure".to_string()))
    };
    assert!(run_failing().is_err());
    assert!(
        engine.profiler().query_profile(QueryId(3002)).is_none(),
        "early error return must evict profile via QueryProfileScope"
    );

    // 3. Explicit eviction helper returns true once and false thereafter.
    engine
        .profiler()
        .record_phase(QueryId(3003), "Distributed Plan", 10);
    assert!(engine.evict_query_profile(QueryId(3003)));
    assert!(!engine.evict_query_profile(QueryId(3003)));
    assert!(engine.profiler().query_profile(QueryId(3003)).is_none());
}

#[test]
fn custom_allocator_cap_preserved_and_unknown_wfq_pool_fails_closed() {
    // 1. Caller-configured smaller WatermarkedAllocator cap must survive builder.build().
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let custom_cap = 16 * 1024;
    let allocator = Arc::new(WatermarkedAllocator::new(custom_cap, spill_mgr));
    allocator.register_device(DeviceId(0), custom_cap);

    let wfq = Arc::new(WfqScheduler::new(1024 * 1024));
    wfq.register_pool(ResourcePool {
        name: "default".to_string(),
        vram_fraction: 1.0,
        priority: StreamPriority::Normal,
        max_concurrency: 4,
        preemptible: false,
    })
    .expect("register default pool");

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(vec![DeviceContext::new(
            DeviceId(0),
            64 * 1024 * 1024,
            "sm_90",
        )])
        .with_allocator(Arc::clone(&allocator))
        .with_wfq_scheduler(wfq)
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    assert_eq!(
        allocator.device_stats(DeviceId(0)).capacity_bytes,
        custom_cap,
        "builder must preserve caller-configured smaller WatermarkedAllocator capacity"
    );

    // 2. Explicit unknown resource_pool / pool attribute must fail closed with NotFound
    //    instead of silently falling back to session.roles or "default".
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let mut bad_pool_session = test_session(4001, "alice", "analyst");
    bad_pool_session
        .attributes
        .insert("resource_pool".to_string(), "nonexistent".to_string());
    let planned = engine
        .plan_and_authorize(&bad_pool_session, plan, &test_cluster())
        .expect("plan succeeds");
    let err = engine
        .execute_planned(&bad_pool_session, &planned)
        .expect_err("explicit unknown resource_pool must fail closed");
    assert!(
        matches!(err, BoltError::NotFound(_)),
        "expected NotFound for unknown resource_pool, got {err:?}"
    );
}

#[test]
fn license_downgrade_rejected_escape_hatch_and_seconds_remaining() {
    let seed = [0x61u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let expires_at_ms = now + 60_000;

    // 1. NonProductionBsl reports `license_seconds_remaining == None`.
    let bsl_engine = EnterpriseEngine::builder()
        .with_license(RuntimeLicenseConfig::non_production())
        .with_clock_ms(now)
        .build()
        .expect("bsl boot");
    assert_eq!(bsl_engine.license_status().license_seconds_remaining, None);
    assert_eq!(
        bsl_engine
            .status_snapshot()
            .license
            .license_seconds_remaining,
        None
    );

    // 2. Commercial reports live `license_seconds_remaining` as clock advances.
    let commercial_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        expires_at_ms,
        &seed,
    );
    let commercial = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(
            commercial_cert,
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build()
        .expect("commercial boot");
    assert_eq!(
        commercial.license_status().license_seconds_remaining,
        Some(60)
    );
    commercial.set_clock_ms_for_test(now + 25_000);
    assert_eq!(
        commercial
            .status_snapshot()
            .license
            .license_seconds_remaining,
        Some(35)
    );
    commercial.set_clock_ms_for_test(expires_at_ms + 5_000);
    let expired_snap = commercial.status_snapshot().license;
    assert!(!expired_snap.valid);
    assert_eq!(expired_snap.license_seconds_remaining, Some(0));

    // 3. Downgrade from Commercial -> NonProductionBsl is rejected with SecurityViolation.
    let downgrade_err = commercial
        .reload_license(RuntimeLicenseConfig::non_production())
        .expect_err("commercial -> NonProductionBsl downgrade must be refused");
    assert!(
        matches!(downgrade_err, BoltError::SecurityViolation(_)),
        "expected SecurityViolation, got {downgrade_err:?}"
    );
    assert_eq!(commercial.license_status().mode, LicenseMode::Commercial);

    // 4. Explicit escape hatch permits downgrade cleanly.
    let downgraded = commercial
        .reload_license_allow_downgrade(RuntimeLicenseConfig::non_production())
        .expect("explicit downgrade escape hatch should succeed");
    assert_eq!(downgraded.mode, LicenseMode::NonProductionBsl);
    assert_eq!(downgraded.license_seconds_remaining, None);
    assert_eq!(
        commercial.license_status().mode,
        LicenseMode::NonProductionBsl
    );

    // 5. Downgrade from AirGappedOffline -> NonProductionBsl is also rejected.
    let offline_cert = signed_cert(
        LicenseEntitlement::AirGappedOffline,
        2,
        now - 10_000,
        expires_at_ms,
        &seed,
    );
    let offline = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::air_gapped(offline_cert, key, 2))
        .with_clock_ms(now)
        .build()
        .expect("offline boot");
    let offline_err = offline
        .reload_license(RuntimeLicenseConfig::non_production())
        .expect_err("air-gapped -> NonProductionBsl downgrade must be refused");
    assert!(matches!(offline_err, BoltError::SecurityViolation(_)));
    assert_eq!(offline.license_status().mode, LicenseMode::AirGappedOffline);
}

#[test]
fn execute_planned_splits_scratch_records_lineage_and_syncs_vram_on_error() {
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let devices = test_devices(4);
    let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, spill_mgr));
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(devices)
            .with_allocator(Arc::clone(&allocator))
            .with_policy_engine(policy)
            .build()
            .expect("engine build"),
    );

    let cluster = test_cluster();
    let plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let session = test_session(5001, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, plan, &cluster)
        .expect("plan");
    assert!(planned.stage_count() >= 2);
    let expected_share = planned.estimated_vram_bytes() / 4;
    assert!(expected_share > 0);

    // 1. Observe per-device scratch split & non-zero gauges during stage execution.
    let observed_devs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let obs = Arc::clone(&observed_devs);
    let eng_for_hook = Arc::clone(&engine);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, dev| {
        obs.lock().unwrap().push(dev);
        assert_eq!(
            eng_for_hook.allocator().device_stats(dev).allocated_bytes,
            expected_share,
            "scratch VRAM must be split evenly across healthy workers on {dev:?}"
        );
        let prom = eng_for_hook.metrics().render_prometheus();
        assert!(
            prom.contains(&format!(
                "{{\"bolt.vram.pool.allocated_bytes\",device=\"{}\",tenant=\"0\",tier=\"pool\"}} {expected_share}",
                dev.0
            )),
            "expected non-zero VRAM gauge for {dev:?} during stage execution, got:\n{prom}"
        );
        Ok(())
    })));
    let executed = engine
        .execute_planned(&session, &planned)
        .expect("execute_planned succeeds");
    assert_eq!(executed.stages_executed, planned.stage_count());
    assert_eq!(executed.partitions_executed, planned.stage_count() * 4);
    assert_eq!(
        observed_devs.lock().unwrap().len(),
        planned.stage_count() * 4
    );

    // Verify real stage attempts were recorded in runtime lineage.
    assert!(engine.is_query_lineage_completed(session.query_id));
    let attempts = engine.lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0);
    assert_eq!(attempts.len(), 1);
    engine.evict_query_lineage(session.query_id);
    assert!(!engine.is_query_lineage_completed(session.query_id));

    // 2. Inject a failure mid-stage and verify SyncVramOnDrop resets gauges back to 0 on error.
    let saw_nonzero_before_fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw = Arc::clone(&saw_nonzero_before_fail);
    let eng_for_fail = Arc::clone(&engine);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, dev| {
        if eng_for_fail.allocator().device_stats(dev).allocated_bytes > 0 {
            saw.store(true, std::sync::atomic::Ordering::Release);
        }
        Err(BoltError::Internal("injected stage failure".to_string()))
    })));
    let fail_session = test_session(5002, "alice", "analyst");
    let err = engine
        .execute_planned(&fail_session, &planned)
        .expect_err("injected stage failure must propagate");
    assert!(matches!(err, BoltError::Internal(_)));
    assert!(saw_nonzero_before_fail.load(std::sync::atomic::Ordering::Acquire));

    let prom_after = engine.metrics().render_prometheus();
    for dev_id in 0..4u32 {
        assert_eq!(allocator.device_stats(DeviceId(dev_id)).allocated_bytes, 0);
        assert!(
            prom_after.contains(&format!(
                "{{\"bolt.vram.pool.allocated_bytes\",device=\"{dev_id}\",tenant=\"0\",tier=\"pool\"}} 0"
            )),
            "SyncVramOnDrop must refresh device {dev_id} VRAM gauge to 0 on error, got:\n{prom_after}"
        );
    }
    assert_eq!(engine.in_flight_queries(), 0);
}

#[test]
fn sync_vram_metrics_batches_all_devices_and_role_quota_tenants() {
    let spill_dir = tempfile::tempdir().expect("spill dir");
    let spill_mgr = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("spill mgr"),
    );
    let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, spill_mgr));
    // Register an extra device on the shared allocator that is NOT part of this engine.
    allocator.register_device(DeviceId(99), 64 * 1024 * 1024);

    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant_a = encode_tenant_id(101, 1);
    let tenant_b = encode_tenant_id(202, 2);
    for (role_oid, database_oid) in [(101, 1), (202, 2)] {
        quotas.upsert_quota(RoleQuota {
            role_oid,
            database_oid,
            max_cache_vram_bytes: 1024 * 1024,
            max_query_scratch_vram_bytes: 1024 * 1024,
            priority: StreamPriority::Normal,
        });
    }

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_allocator(Arc::clone(&allocator))
        .with_role_quotas(Arc::clone(&quotas))
        .build()
        .expect("engine build");

    let extra_dev_alloc = allocator
        .allocate(DeviceId(99), 16_384, 64, TenantId(1))
        .expect("extra device alloc");
    let dev0_alloc = allocator
        .allocate(DeviceId(0), 1024, 64, TenantId(1))
        .expect("dev0 alloc");
    let ta_cache = quotas
        .allocate(DeviceId(0), 4096, 64, tenant_a)
        .expect("tenant_a cache");
    let tb_cache = quotas
        .allocate(DeviceId(1), 2048, 64, tenant_b)
        .expect("tenant_b cache");

    engine.sync_vram_metrics();
    let prom = engine.metrics().render_prometheus();
    assert!(
        prom.contains(
            "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} 5120"
        ),
        "device 0 unified gauge must sum allocator (1024) + tenant_a (4096), got:\n{prom}"
    );
    assert!(
        prom.contains(
            "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} 2048"
        ),
        "device 1 unified gauge must report tenant_b (2048), got:\n{prom}"
    );
    assert!(
        !prom.contains("device=\"99\""),
        "unregistered engine device 99 must be filtered out, got:\n{prom}"
    );
    assert!(
        prom.contains(&format!(
            "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 4096",
            tenant_a.0
        )),
        "tenant_a gauge must be attributed to primary device 0, got:\n{prom}"
    );
    assert!(
        prom.contains(&format!(
            "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 2048",
            tenant_b.0
        )),
        "tenant_b gauge must be attributed to primary device 0, got:\n{prom}"
    );

    allocator.release_allocation(extra_dev_alloc);
    allocator.release_allocation(dev0_alloc);
    quotas.release_allocation(ta_cache);
    quotas.release_allocation(tb_cache);
    engine.sync_vram_metrics();

    let prom_after = engine.metrics().render_prometheus();
    assert!(prom_after.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} 0"
    ));
    assert!(prom_after.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} 0"
    ));
    assert!(prom_after.contains(&format!(
        "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 0",
        tenant_a.0
    )));
    assert!(prom_after.contains(&format!(
        "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 0",
        tenant_b.0
    )));
}

#[test]
fn subset_recovery_coordinator_keeps_snapshot_accurate_and_scopes_lineage() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let recovery = Arc::new(LineageRecoveryCoordinator::new(
        vec![DeviceId(0)],
        Arc::clone(&wd),
    ));
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_recovery_coordinator(recovery)
        .with_policy_engine(policy)
        .build()
        .expect("engine build with subset recovery_coordinator");

    // Neither local GPU is cordoned, so status_snapshot must report 2 healthy / 0 cordoned
    // even though recovery_coordinator only manages DeviceId(0).
    let snap = engine.status_snapshot();
    assert_eq!(snap.device_count, 2);
    assert_eq!(snap.healthy_devices, 2);
    assert_eq!(snap.cordoned_devices, 0);

    // Cordoning DeviceId(0) leaves 1 healthy / 1 cordoned in status_snapshot, and GPU stage
    // execution fails instead of falling through to excluded DeviceId(1).
    let session = test_session(6001, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan");
    let executed = engine
        .execute_planned(&session, &planned)
        .expect("execute on DeviceId(0)");
    assert_eq!(executed.partitions_executed, planned.stage_count());
    let attempts = engine.lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0);
    assert_eq!(attempts.len(), 1);
    assert_eq!(attempts[0].assigned_device, DeviceId(0));

    engine.watchdog().cordon(DeviceId(0), "Xid 79");
    let after_cordon = engine.status_snapshot();
    assert_eq!(after_cordon.healthy_devices, 1);
    assert_eq!(after_cordon.cordoned_devices, 1);
    let err = engine
        .execute_planned(&test_session(6002, "alice", "analyst"), &planned)
        .expect_err("excluded DeviceId(1) must not be used when DeviceId(0) is cordoned");
    assert!(matches!(err, BoltError::Internal(_)));
}

#[test]
fn mid_query_cordon_skips_dead_gpu_on_subsequent_stages_and_rolls_back_partial_reservations() {
    // 1. Mid-query cordon during stage 0 must prevent stage 1 from dispatching to DeviceId(0).
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_policy_engine(Arc::clone(&policy))
            .build()
            .expect("engine build"),
    );

    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let session = test_session(7001, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, agg_plan.clone(), &test_cluster())
        .expect("plan");
    assert!(planned.stage_count() >= 2);

    let stage1_devices = Arc::new(std::sync::Mutex::new(Vec::new()));
    let s1 = Arc::clone(&stage1_devices);
    let eng_hook = Arc::clone(&engine);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage, dev| {
        if stage == bolt_core_spi::StageId(0) && dev == DeviceId(0) {
            eng_hook.watchdog().cordon(DeviceId(0), "simulated Xid 79");
        } else if stage == bolt_core_spi::StageId(1) {
            s1.lock().unwrap().push(dev);
        }
        Ok(())
    })));
    let executed = engine
        .execute_planned(&session, &planned)
        .expect("stage 0 fault recovers and stage 1 continues on DeviceId(1)");
    assert_eq!(executed.stages_executed, planned.stage_count());
    let s1_devs = stage1_devices.lock().unwrap().clone();
    assert_eq!(
        s1_devs,
        vec![DeviceId(1)],
        "stage 1 must refresh healthy workers and skip cordoned DeviceId(0)"
    );
    engine.set_stage_hook_for_test(None);

    // 2. RoleQuotaCatalog capped spill reservation + mid-stage failure releases both device permits,
    //    resets VRAM gauges to 0, and frees the WFQ slot cleanly.
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(88, 99);
    quotas.upsert_quota(RoleQuota {
        role_oid: 88,
        database_oid: 99,
        max_cache_vram_bytes: 64 * 1024,
        max_query_scratch_vram_bytes: 64 * 1024,
        priority: StreamPriority::High,
    });
    let wfq = Arc::new(WfqScheduler::new(128 * 1024));
    wfq.register_pool(ResourcePool {
        name: "analyst".to_string(),
        vram_fraction: 1.0,
        priority: StreamPriority::High,
        max_concurrency: 2,
        preemptible: false,
    })
    .expect("register pool");

    let eng2 = EnterpriseEngine::builder()
        .with_devices(vec![
            DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 64 * 1024, "sm_90"),
        ])
        .with_role_quotas(Arc::clone(&quotas))
        .with_wfq_scheduler(Arc::clone(&wfq))
        .with_policy_engine(policy)
        .build()
        .expect("engine2 build");
    // Cap device 1 below its share so device 0 takes its full share and device 1 spills the excess.
    quotas.set_device_capacity(DeviceId(1), 1024);

    let mut q_session = test_session(7002, "bob", "analyst");
    q_session.tenant_id = tenant;
    let planned2 = eng2
        .plan_and_authorize(&q_session, agg_plan, &test_cluster())
        .expect("plan2");
    let expected_dev0 = planned2.estimated_vram_bytes() / 2;
    let quotas_hook = Arc::clone(&quotas);
    eng2.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
        assert_eq!(quotas_hook.device_used_bytes(DeviceId(0)), expected_dev0);
        assert_eq!(quotas_hook.device_used_bytes(DeviceId(1)), 1024);
        Err(BoltError::Internal(
            "injected quota stage failure".to_string(),
        ))
    })));
    let err = eng2
        .execute_planned(&q_session, &planned2)
        .expect_err("injected stage failure must propagate");
    assert!(matches!(err, BoltError::Internal(_)));
    assert_eq!(quotas.scratch_used_bytes(88, 99), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(0)), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(1)), 0);
    assert_eq!(wfq.active_len(), 0);
    assert_eq!(wfq.queued_len(), 0);
    assert_eq!(eng2.in_flight_queries(), 0);
    let prom = eng2.metrics().render_prometheus();
    assert!(prom.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} 0"
    ));
    assert!(prom.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} 0"
    ));
}

#[test]
fn license_issued_at_boundary_and_reload_rejects_future_cert() {
    let seed = [0x77u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;

    // Exact issued_at_ms boundary (now == issued_at_ms) is valid.
    let boundary_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        2,
        now,
        now + 60_000,
        &seed,
    );
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(
            boundary_cert.clone(),
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build()
        .expect("now == issued_at_ms must succeed");
    assert!(engine.status_snapshot().license.valid);

    // Hot-reload rejects a future-issued cert and leaves the active license intact.
    let future_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        2,
        now + 10_000,
        now + 120_000,
        &seed,
    );
    let err = engine
        .reload_license(RuntimeLicenseConfig::commercial(future_cert, key, 2))
        .expect_err("future cert reload must fail");
    assert!(matches!(err, BoltError::LicenseError(_)));
    assert_eq!(
        engine.license_status().expires_at_ms,
        Some(boundary_cert.expires_at_ms)
    );
}

#[test]
fn concurrent_duplicate_query_id_rejected_with_conflict() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_policy_engine(policy)
            .build()
            .expect("engine build"),
    );

    let session = test_session(9001, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan");

    let (entered_tx, entered_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
    let entered_once = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let entered_once_hook = Arc::clone(&entered_once);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
        if !entered_once_hook.swap(true, std::sync::atomic::Ordering::AcqRel) {
            let _ = entered_tx.send(());
            let _ = release_rx.lock().unwrap().recv();
        }
        Ok(())
    })));

    let eng_bg = Arc::clone(&engine);
    let sess_bg = session.clone();
    let plan_bg = planned.clone();
    let handle = std::thread::spawn(move || eng_bg.execute_planned(&sess_bg, &plan_bg));

    entered_rx.recv().expect("first query entered stage");
    let dup_err = engine
        .execute_planned(&session, &planned)
        .expect_err("concurrent duplicate QueryId must return Conflict");
    assert!(
        matches!(dup_err, BoltError::Conflict(_)),
        "expected Conflict, got {dup_err:?}"
    );

    release_tx.send(()).expect("release first query");
    handle
        .join()
        .expect("thread join")
        .expect("first query completes cleanly");
    engine.set_stage_hook_for_test(None);
    assert!(engine.is_query_lineage_completed(session.query_id));
}

#[test]
fn stage_one_failure_leaves_no_leaked_lineage_and_allows_retry() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let session = test_session(9003, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, agg_plan, &test_cluster())
        .expect("plan");
    assert!(planned.stage_count() >= 2);

    let stage0_ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let s0 = Arc::clone(&stage0_ran);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage, _dev| {
        if stage == bolt_core_spi::StageId(0) {
            s0.store(true, std::sync::atomic::Ordering::Release);
            Ok(())
        } else {
            Err(BoltError::Internal("injected stage 1 failure".to_string()))
        }
    })));

    let err = engine
        .execute_planned(&session, &planned)
        .expect_err("stage 1 failure must propagate");
    assert!(matches!(err, BoltError::Internal(_)));
    assert!(stage0_ran.load(std::sync::atomic::Ordering::Acquire));
    assert!(!engine.is_query_lineage_completed(session.query_id));
    assert!(engine
        .lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0)
        .is_empty());

    // Immediate retry with the same QueryId must succeed cleanly.
    engine.set_stage_hook_for_test(None);
    let executed = engine
        .execute_planned(&session, &planned)
        .expect("retry with same QueryId must succeed");
    assert_eq!(executed.stages_executed, planned.stage_count());
    assert!(engine.is_query_lineage_completed(session.query_id));
    assert_eq!(
        engine
            .lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0)
            .len(),
        1
    );
}

#[test]
fn license_crl_rejects_revoked_cert_at_boot_and_on_hot_reload() {
    let seed = [0x88u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let unrevoked_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now - 5_000,
            revoked_license_ids: vec!["lic-other-999".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign unrevoked crl");
    let revoked_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign revoked crl");
    let cfg = RuntimeLicenseConfig::commercial(cert.clone(), key.clone(), 2);

    // Standalone helper checks.
    assert!(verify_runtime_license_with_crl(&cfg, Some(&unrevoked_crl), now).is_ok());
    let standalone_err = verify_runtime_license_with_crl(&cfg, Some(&revoked_crl), now)
        .expect_err("revoked cert must fail verify_runtime_license_with_crl");
    assert!(matches!(standalone_err, BoltError::LicenseError(_)));

    // Boot with revoked CRL fails.
    let boot_err = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(cfg.clone())
        .with_license_crl(revoked_crl.clone())
        .with_clock_ms(now)
        .build()
        .expect_err("boot with revoked cert must fail");
    assert!(matches!(boot_err, BoltError::LicenseError(_)));

    // Boot with unrevoked CRL succeeds and serves queries.
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .with_license(cfg.clone())
        .with_license_crl(unrevoked_crl.clone())
        .with_clock_ms(now)
        .build()
        .expect("boot with unrevoked CRL succeeds");

    let session = test_session(9100, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan.clone(), &test_cluster())
        .expect("plan passes with unrevoked CRL");
    engine
        .execute_planned(&session, &planned)
        .expect("execute passes with unrevoked CRL");

    // Forged CRL signature must be rejected without disabling the active engine.
    let mut forged_crl = revoked_crl.clone();
    forged_crl.revoked_license_ids.push("tampered".to_string());
    assert!(matches!(
        engine.reload_license_crl(forged_crl),
        Err(BoltError::LicenseError(_))
    ));
    assert!(engine.license_status().valid);

    // Hot-reloading a newer CRL that revokes the active cert fails and disables the engine.
    let reload_err = engine
        .reload_license_crl(revoked_crl)
        .expect_err("hot-reload revoking active cert must fail");
    assert!(matches!(reload_err, BoltError::LicenseError(_)));
    assert!(!engine.license_status().valid);
    assert!(matches!(
        engine.plan_and_authorize(&session, plan.clone(), &test_cluster()),
        Err(BoltError::LicenseError(_))
    ));
    assert!(matches!(
        engine.execute_planned(&session, &planned),
        Err(BoltError::LicenseError(_))
    ));

    // Rolling back to the older unrevoked CRL must be rejected.
    let rollback_err = engine
        .reload_license_crl(unrevoked_crl)
        .expect_err("CRL rollback must fail");
    assert!(matches!(rollback_err, BoltError::LicenseError(_)));

    // Reloading the revoked cert must also be rejected against the active CRL.
    let reload_revoked = engine
        .reload_license(cfg)
        .expect_err("reloading revoked cert must fail");
    assert!(matches!(reload_revoked, BoltError::LicenseError(_)));

    // Installing a fresh unrevoked cert restores service cleanly.
    let fresh_cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-ent-002".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "a".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 1_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign fresh cert");
    let fresh_status = engine
        .reload_license(RuntimeLicenseConfig::commercial(fresh_cert, key, 2))
        .expect("fresh unrevoked cert succeeds");
    assert!(fresh_status.valid);
    assert!(engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .is_ok());
}

#[test]
fn non_production_bsl_rejects_unverified_crl_and_prevents_upgrade_poisoning() {
    let seed = [0x99u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let forged_crl = LicenseRevocationList {
        issuer: "attacker".to_string(),
        issued_at_unix_ms: u64::MAX,
        revoked_license_ids: vec!["lic-ent-001".to_string()],
        signature_hex: "00".repeat(64),
    };

    // 1. Forged CRL supplied at boot in NonProductionBsl mode is ignored and cannot poison upgrade.
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::non_production())
        .with_license_crl(forged_crl.clone())
        .with_clock_ms(now)
        .build()
        .expect("NonProductionBsl boot succeeds");

    // 2. Calling reload_license_crl while in NonProductionBsl mode is rejected (no verifying key).
    let crl_err = engine
        .reload_license_crl(forged_crl)
        .expect_err("reload_license_crl must refuse unverified CRL in NonProductionBsl mode");
    assert!(matches!(crl_err, BoltError::LicenseError(_)));

    // 3. Upgrading to a valid Commercial certificate still succeeds cleanly.
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let upgraded = engine
        .reload_license(RuntimeLicenseConfig::commercial(cert.clone(), key, 2))
        .expect("upgrade to Commercial must not be poisoned by unverified CRL");
    assert!(upgraded.valid);
    assert_eq!(upgraded.mode, LicenseMode::Commercial);

    // 4. After downgrade back to NonProductionBsl, an already-verified Commercial CRL is preserved.
    let revoked_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign revoked crl");
    let _ = engine.reload_license_crl(revoked_crl);
    engine
        .reload_license_allow_downgrade(RuntimeLicenseConfig::non_production())
        .expect("explicit downgrade");
    let unsigned_crl = LicenseRevocationList {
        issuer: "attacker".to_string(),
        issued_at_unix_ms: u64::MAX,
        revoked_license_ids: vec![],
        signature_hex: "ff".repeat(64),
    };
    assert!(matches!(
        engine.reload_license_crl(unsigned_crl),
        Err(BoltError::LicenseError(_))
    ));
    let key2 = derive_license_verifying_key(&seed).unwrap().to_vec();
    let reupgrade = engine
        .reload_license(RuntimeLicenseConfig::commercial(cert, key2, 2))
        .expect_err("preserved verified CRL must still block revoked cert after re-upgrade");
    assert!(matches!(reupgrade, BoltError::LicenseError(_)));
}

#[test]
fn host_fallback_clears_stale_lineage_for_reused_query_id() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let session = test_session(9201, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let gpu_planned = engine
        .plan_and_authorize(&session, plan.clone(), &test_cluster())
        .expect("gpu plan");
    engine
        .execute_planned(&session, &gpu_planned)
        .expect("gpu execute");
    assert!(engine.is_query_lineage_completed(session.query_id));
    assert_eq!(
        engine
            .lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0)
            .len(),
        1
    );

    // Cordon all cluster GPUs so a reused QueryId plans as Host fallback (stage_count == 0).
    for id in 0..4 {
        engine.watchdog().cordon(DeviceId(id), "Xid 79");
    }
    let host_planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("host fallback plan");
    assert_eq!(host_planned.execution_tier(), ExecutionTier::Host);
    assert_eq!(host_planned.stage_count(), 0);
    engine
        .execute_planned(&session, &host_planned)
        .expect("host fallback execute");
    assert!(!engine.is_query_lineage_completed(session.query_id));
    assert!(engine
        .lineage_attempts_for(session.query_id, bolt_core_spi::StageId(0), 0)
        .is_empty());
}

#[test]
fn runtime_spill_downgrades_executed_query_tier_to_gpu_out_of_core() {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(77, 88);
    quotas.upsert_quota(RoleQuota {
        role_oid: 77,
        database_oid: 88,
        max_cache_vram_bytes: 64 * 1024,
        max_query_scratch_vram_bytes: 64 * 1024,
        priority: StreamPriority::Normal,
    });
    let engine = EnterpriseEngine::builder()
        .with_devices(vec![
            DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 64 * 1024, "sm_90"),
        ])
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let mut session = test_session(9301, "alice", "analyst");
    session.tenant_id = tenant;
    let planned = engine
        .plan_and_authorize(&session, agg_plan, &test_cluster())
        .expect("plan");
    assert_ne!(planned.execution_tier(), ExecutionTier::GpuOutOfCore);

    // Without spill, executed tier matches planned tier.
    let no_spill = engine
        .execute_planned(&session, &planned)
        .expect("execute without spill");
    assert_eq!(no_spill.execution_tier, planned.execution_tier());

    // Cap device 1 below its scratch share so reserve_or_spill returns GpuOutOfCore.
    quotas.set_device_capacity(DeviceId(1), 1024);
    let spilled = engine
        .execute_planned(&session, &planned)
        .expect("execute with spill");
    assert_eq!(spilled.execution_tier, ExecutionTier::GpuOutOfCore);
}

#[test]
fn reload_license_crl_rejects_same_timestamp_conflict_but_allows_idempotent_reload() {
    let seed = [0x66u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let crl_v1 = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-other-1".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign crl v1");
    let crl_same_ts_diff_ids = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-other-2".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign conflicting crl (ids)");
    let crl_same_ts_diff_issuer = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca-alt".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-other-1".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign conflicting crl (issuer)");
    let crl_same_ts_revoking = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign conflicting crl (revoking)");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(cert, key, 2))
        .with_license_crl(crl_v1.clone())
        .with_clock_ms(now)
        .build()
        .expect("engine build");

    // Idempotent reload of the exact same CRL succeeds.
    assert!(
        engine
            .reload_license_crl(crl_v1)
            .expect("idempotent reload")
            .valid
    );

    // Different CRLs sharing the same issued_at_unix_ms must be rejected without mutating state.
    for conflicting in [
        crl_same_ts_diff_ids,
        crl_same_ts_diff_issuer,
        crl_same_ts_revoking,
    ] {
        let err = engine
            .reload_license_crl(conflicting)
            .expect_err("same-timestamp conflicting CRL must be rejected");
        assert!(matches!(err, BoltError::LicenseError(_)));
        assert!(engine.license_status().valid);
    }
}

#[test]
fn oversized_stage_partitions_fails_fast_before_morsel_dispatch() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    let recovery = Arc::new(
        LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
            .with_max_partitions_per_stage(1),
    );
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_recovery_coordinator(recovery)
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let dispatched = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let disp_hook = Arc::clone(&dispatched);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
        disp_hook.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(())
    })));

    let session = test_session(9401, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan");
    let err = engine
        .execute_planned(&session, &planned)
        .expect_err("2 healthy workers must exceed max_partitions_per_stage(1)");
    assert!(matches!(err, BoltError::InvalidArgument(_)));
    assert_eq!(
        dispatched.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "oversized stage must fail before dispatching any morsels"
    );
}

#[test]
fn reload_license_with_crl_rotates_ca_key_atomically_and_preserves_state_on_mismatch() {
    let seed_a = [0xA1u8; 32];
    let key_a = derive_license_verifying_key(&seed_a).unwrap().to_vec();
    let seed_b = [0xB2u8; 32];
    let key_b = derive_license_verifying_key(&seed_b).unwrap().to_vec();
    let now = 1_700_000_000_000u64;

    let cert_a = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-key-a".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "a".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 10_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed_a,
    )
    .expect("sign cert_a");
    let crl_a = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca-a".to_string(),
            issued_at_unix_ms: now - 5_000,
            revoked_license_ids: vec!["lic-revoked-a".to_string()],
            signature_hex: String::new(),
        },
        &seed_a,
    )
    .expect("sign crl_a");
    let cert_b = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-key-b".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "b".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 5_000,
            expires_at_ms: now + 120_000,
            signature_hex: String::new(),
        },
        &seed_b,
    )
    .expect("sign cert_b");
    let crl_b = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca-b".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-revoked-b".to_string()],
            signature_hex: String::new(),
        },
        &seed_b,
    )
    .expect("sign crl_b");

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_policy_engine(policy)
        .with_license(RuntimeLicenseConfig::commercial(cert_a.clone(), key_a, 2))
        .with_license_crl(crl_a.clone())
        .with_clock_ms(now)
        .build()
        .expect("boot with key A");

    let cfg_b = RuntimeLicenseConfig::commercial(cert_b.clone(), key_b, 2);

    // Key rotation via reload_license alone fails due to active-CRL key pinning.
    let pinned_err = engine
        .reload_license(cfg_b.clone())
        .expect_err("reload_license must fail when active CRL is signed by old key");
    assert!(matches!(pinned_err, BoltError::LicenseError(_)));
    assert_eq!(
        engine.license_status().license_id.as_deref(),
        Some("lic-key-a")
    );

    // Mismatched key B + CRL A fails atomically, leaving key A / cert A / CRL A intact.
    let mismatch_err = engine
        .reload_license_with_crl(cfg_b.clone(), crl_a.clone())
        .expect_err("mismatched key/CRL must be rejected");
    assert!(matches!(mismatch_err, BoltError::LicenseError(_)));
    assert_eq!(
        engine.license_status().license_id.as_deref(),
        Some("lic-key-a")
    );
    assert!(engine.license_status().valid);

    // Valid key B + fresh CRL B rotates atomically and serves queries.
    let rotated = engine
        .reload_license_with_crl(cfg_b, crl_b.clone())
        .expect("atomic CA key + CRL rotation must succeed");
    assert!(rotated.valid);
    assert_eq!(rotated.license_id.as_deref(), Some("lic-key-b"));
    let session = test_session(9501, "alice", "analyst");
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    assert!(engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .is_ok());

    // Old CRL A is now rejected (both timestamp rollback and wrong key).
    assert!(matches!(
        engine.reload_license_crl(crl_a),
        Err(BoltError::LicenseError(_))
    ));
    // NonProductionBsl is rejected by reload_license_with_crl without touching key B state.
    assert!(matches!(
        engine.reload_license_with_crl(RuntimeLicenseConfig::non_production(), crl_b),
        Err(BoltError::LicenseError(_))
    ));
    assert_eq!(
        engine.license_status().license_id.as_deref(),
        Some("lic-key-b")
    );
    assert!(engine.license_status().valid);
}

#[test]
fn execute_planned_skips_cordoned_device_context_shares_vram_ceiling_and_rejects_future_crl() {
    #[derive(Debug, Default)]
    struct RecordingBackend {
        synced_devices: std::sync::Mutex<Vec<DeviceId>>,
    }

    impl bolt_core_spi::DeviceBackend for RecordingBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            self.synced_devices.lock().unwrap().push(device);
            if device == DeviceId(0) {
                return Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "cordoned device 0 must not be synchronized".to_string(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(RecordingBackend::default());
    let cap = 64 * 1024;
    let devices = vec![
        DeviceContext::with_backend(DeviceId(0), cap, "sm_90", backend.clone()),
        DeviceContext::with_backend(DeviceId(1), cap, "sm_90", backend.clone()),
    ];
    let watchdog = Arc::new(GpuHealthWatchdog::new());
    watchdog.cordon(DeviceId(0), "fault");

    let quotas = Arc::new(RoleQuotaCatalog::new());
    let q_tenant = encode_tenant_id(42, 7);
    quotas.upsert_quota(RoleQuota {
        role_oid: 42,
        database_oid: 7,
        max_cache_vram_bytes: cap,
        max_query_scratch_vram_bytes: cap,
        priority: bolt_core_spi::StreamPriority::High,
    });

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-t", "t").with_role("analyst"))
        .expect("valid policy");

    let seed = [0x51u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );

    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_watchdog(watchdog)
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(policy)
        .with_license(RuntimeLicenseConfig::commercial(cert, key, 2))
        .with_clock_ms(now)
        .build()
        .expect("engine build");

    // 1. Pre-fill WatermarkedAllocator on GPU 1 to 90% so a quota'd tenant's execute_planned
    //    must spill through the shared allocator instead of overcommitting GPU 1 past 100%.
    let _hold = engine
        .allocator()
        .allocate(DeviceId(1), (cap * 90) / 100, 64, TenantId(999))
        .expect("pre-allocate GPU 1");

    let mut session = test_session(77, "alice", "analyst");
    session.tenant_id = q_tenant;
    let plan = LogicalPlan::TableScan {
        table: TableIdent::new("t"),
        projection: Some(vec!["id".to_string()]),
        snapshot: None,
        branch: None,
    };
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan");
    let executed = engine.execute_planned(&session, &planned).expect("execute");
    assert_eq!(executed.execution_tier, ExecutionTier::GpuOutOfCore);
    assert!(
        !backend
            .synced_devices
            .lock()
            .unwrap()
            .contains(&DeviceId(0)),
        "cordoned GPU 0 must never be synchronized"
    );
    assert!(backend
        .synced_devices
        .lock()
        .unwrap()
        .contains(&DeviceId(1)));
    assert_eq!(quotas.scratch_used_bytes(42, 7), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(1)), 0);

    // 2. Future-dated CRL must be rejected without freezing monotonicity.
    let future_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-test".to_string(),
            issued_at_unix_ms: now + 60_000,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign future crl");
    let err = engine
        .reload_license_crl(future_crl)
        .expect_err("future CRL must be rejected");
    assert!(matches!(err, BoltError::LicenseError(_)));
    assert!(engine.license_status().valid);
}

#[test]
fn execute_planned_forwards_failure_even_when_lineage_cursor_shifts() {
    #[derive(Debug, Default)]
    struct FailDev1OnceBackend {
        fail_next_dev1_sync: std::sync::atomic::AtomicBool,
    }

    impl bolt_core_spi::DeviceBackend for FailDev1OnceBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if device == DeviceId(1)
                && self
                    .fail_next_dev1_sync
                    .swap(false, std::sync::atomic::Ordering::AcqRel)
            {
                return Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "injected stage1 stream fault".to_string(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(FailDev1OnceBackend::default());
    let cap = 64 * 1024;
    let devices = vec![
        DeviceContext::with_backend(DeviceId(0), cap, "sm_90", backend.clone()),
        DeviceContext::with_backend(DeviceId(1), cap, "sm_90", backend.clone()),
        DeviceContext::with_backend(DeviceId(2), cap, "sm_90", backend.clone()),
        DeviceContext::with_backend(DeviceId(3), cap, "sm_90", backend.clone()),
    ];
    let wd = Arc::new(GpuHealthWatchdog::new());
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-t", "t").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_watchdog(Arc::clone(&wd))
        .with_policy_engine(policy)
        .build()
        .expect("engine");

    let plan = LogicalPlan::Aggregate {
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: Some(vec!["k".to_string()]),
            snapshot: None,
            branch: None,
        }),
        group_by: vec![],
        aggr_exprs: vec![],
    };
    let cluster = ClusterTopology {
        nodes: vec![NodeInfo {
            node_id: "n0".to_string(),
            endpoint: "127.0.0.1:50051".to_string(),
            gpus: vec![DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(3)],
            vram_bytes_per_gpu: cap as u64,
            rdma_capable: false,
            nvlink_bandwidth_gbps: 0.0,
        }],
    };
    let session = test_session(88, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, plan, &cluster)
        .expect("plan");
    assert!(planned.stage_count() >= 2);

    // Cordon GPU 0 in stage 0 (shifting lineage's round-robin cursor), then inject a one-shot
    // stream sync fault on GPU 1 in stage 1 (leaving GPU 1 healthy so lineage assigns it and
    // records the DeviceId-keyed failure and retry).
    let wd_hook = Arc::clone(&wd);
    let backend_hook = Arc::clone(&backend);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage_id, dev| {
        if stage_id == bolt_core_spi::StageId(0) && dev == DeviceId(0) {
            wd_hook.cordon(DeviceId(0), "stage0-fault");
        } else if stage_id == bolt_core_spi::StageId(1) && dev == DeviceId(1) {
            backend_hook
                .fail_next_dev1_sync
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    })));
    let executed = engine.execute_planned(&session, &planned).expect("execute");
    assert_eq!(executed.stages_executed, planned.stage_count());
    let found_gpu1_failure = (0..4u32).any(|part| {
        engine
            .lineage_attempts_for(QueryId(88), bolt_core_spi::StageId(1), part)
            .iter()
            .any(|a| {
                a.assigned_device == DeviceId(1)
                    && a.error
                        .as_deref()
                        .is_some_and(|e| e.contains("injected stage1 stream fault"))
            })
    });
    assert!(
        found_gpu1_failure,
        "stage 1 failure on DeviceId(1) must be recorded in lineage even after cursor shift"
    );
}

#[test]
fn persisted_crl_state_blocks_rollback_conflict_and_missing_crl_across_restarts() {
    let seed = [0xC3u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let dir = tempfile::tempdir().expect("tempdir");
    let crl_state = dir.path().join("crl_high_water.json");

    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let fresh_cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-ent-fresh".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "b".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 5_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign fresh cert");
    let old_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now - 5_000,
            revoked_license_ids: vec!["lic-other".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign old crl");
    let revoked_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign revoked crl");
    let conflicting_same_ts_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-other".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign conflicting same-ts crl");

    let cfg = RuntimeLicenseConfig::commercial(cert.clone(), key.clone(), 2);

    // 1. First boot with no CRL and no persisted state file succeeds.
    {
        let engine = EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_license(cfg.clone())
            .with_crl_state_path(&crl_state)
            .with_clock_ms(now)
            .build()
            .expect("first boot without CRL or persisted state succeeds");
        assert!(engine.license_status().valid);

        // Hot-reload a CRL revoking the active cert: returns error AND persists high-water mark.
        let err = engine
            .reload_license_crl(revoked_crl.clone())
            .expect_err("revoking active cert must return LicenseError");
        assert!(matches!(err, BoltError::LicenseError(_)));
        assert!(!engine.license_status().valid);
    }

    assert!(crl_state.exists(), "CRL high-water state must be persisted");

    // 2. Rebuild with older unrevoked CRL fails closed (rollback rejected).
    let rollback_err = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(cfg.clone())
        .with_license_crl(old_crl.clone())
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now)
        .build()
        .expect_err("reboot with older unrevoked CRL must fail closed");
    assert!(
        matches!(rollback_err, BoltError::LicenseError(ref msg) if msg.contains("rollback")),
        "expected CRL rollback error, got {rollback_err:?}"
    );

    // 3. Rebuild with conflicting same-timestamp CRL fails closed.
    let conflict_err = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(cfg.clone())
        .with_license_crl(conflicting_same_ts_crl)
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now)
        .build()
        .expect_err("reboot with conflicting same-ts CRL must fail closed");
    assert!(
        matches!(conflict_err, BoltError::LicenseError(ref msg) if msg.contains("conflict")),
        "expected CRL same-ts conflict error, got {conflict_err:?}"
    );

    // 4. Rebuild with NO CRL fails closed because persisted high-water state exists.
    let missing_crl_err = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(cfg.clone())
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now)
        .build()
        .expect_err("reboot without CRL after CRL was installed must fail closed");
    assert!(
        matches!(missing_crl_err, BoltError::LicenseError(ref msg) if msg.contains("CRL is required")),
        "expected missing CRL error, got {missing_crl_err:?}"
    );

    // 5. Rebuild in NonProductionBsl then upgrading via reload_license without a CRL fails closed.
    let bsl_engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::non_production())
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now)
        .build()
        .expect("NonProductionBsl boot succeeds");
    let upgrade_err = bsl_engine
        .reload_license(cfg)
        .expect_err("upgrade without CRL must fail closed when persisted high-water exists");
    assert!(matches!(upgrade_err, BoltError::LicenseError(_)));

    // 6. Rebuild with the current CRL and a fresh unrevoked cert succeeds.
    let recovered = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(fresh_cert, key.clone(), 2))
        .with_license_crl(revoked_crl)
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now)
        .build()
        .expect("reboot with current CRL and fresh cert succeeds");
    assert!(recovered.license_status().valid);

    // 7. reload_license_with_crl persists the new key's CRL high-water mark across restart.
    let seed_b = [0xD4u8; 32];
    let key_b = derive_license_verifying_key(&seed_b).unwrap().to_vec();
    let cert_b = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-key-b".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "c".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 1_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed_b,
    )
    .expect("sign cert_b");
    let crl_b = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca-b".to_string(),
            issued_at_unix_ms: now + 5_000,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed_b,
    )
    .expect("sign crl_b");
    recovered.set_clock_ms_for_test(now + 5_000);
    recovered
        .reload_license_with_crl(
            RuntimeLicenseConfig::commercial(cert_b.clone(), key_b.clone(), 2),
            crl_b,
        )
        .expect("reload_license_with_crl persists newer high-water");
    drop(recovered);

    let after_rotate_rollback = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(cert_b, key_b, 2))
        .with_license_crl(old_crl)
        .with_crl_state_path(&crl_state)
        .with_clock_ms(now + 5_000)
        .build()
        .expect_err("older CRL after key rotation must remain rejected across restart");
    assert!(matches!(after_rotate_rollback, BoltError::LicenseError(_)));
}

#[test]
fn fips_production_mode_requires_encrypted_custom_allocator_spill() {
    let seed = [0xE5u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let commercial_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let air_gapped_cert = signed_cert(
        LicenseEntitlement::AirGappedOffline,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );

    let spill_dir = tempfile::tempdir().expect("tempdir");
    let unencrypted_spill = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("unencrypted spill mgr"),
    );
    assert!(!unencrypted_spill.is_encrypted());
    let unencrypted_alloc = Arc::new(WatermarkedAllocator::new(
        64 * 1024 * 1024,
        unencrypted_spill,
    ));

    let commercial_res = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_allocator(Arc::clone(&unencrypted_alloc))
        .with_license(RuntimeLicenseConfig::commercial(
            commercial_cert.clone(),
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build();

    let air_gapped_res = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_allocator(Arc::clone(&unencrypted_alloc))
        .with_license(RuntimeLicenseConfig::air_gapped(
            air_gapped_cert,
            key.clone(),
            2,
        ))
        .with_clock_ms(now)
        .build();

    #[cfg(feature = "fips")]
    {
        assert!(
            matches!(
                commercial_res,
                Err(BoltError::SecurityViolation(ref msg)) if msg.contains("encrypted spill storage")
            ),
            "FIPS Commercial must reject unencrypted spill, got {commercial_res:?}"
        );
        assert!(
            matches!(
                air_gapped_res,
                Err(BoltError::SecurityViolation(ref msg)) if msg.contains("encrypted spill storage")
            ),
            "FIPS AirGappedOffline must reject unencrypted spill, got {air_gapped_res:?}"
        );

        let enc_dir = tempfile::tempdir().expect("enc tempdir");
        let cipher = Arc::new(
            bolt_out_of_core::Aes256GcmSpillCipher::generate().expect("generate spill cipher"),
        );
        let enc_spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    nvme_dir: enc_dir.path().to_path_buf(),
                    ..SpillConfig::default()
                },
                Some(cipher),
            )
            .expect("encrypted spill mgr"),
        );
        assert!(enc_spill.is_encrypted());
        let enc_alloc = Arc::new(WatermarkedAllocator::new(64 * 1024 * 1024, enc_spill));
        let ok_engine = EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_allocator(enc_alloc)
            .with_license(RuntimeLicenseConfig::commercial(commercial_cert, key, 2))
            .with_clock_ms(now)
            .build()
            .expect("FIPS Commercial with encrypted custom allocator must succeed");
        assert!(ok_engine.fips_status().enabled);

        // Non-production BSL with unencrypted custom allocator remains permitted.
        EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_allocator(unencrypted_alloc)
            .with_license(RuntimeLicenseConfig::non_production())
            .with_clock_ms(now)
            .build()
            .expect("FIPS NonProductionBsl permits unencrypted custom allocator");
    }

    #[cfg(not(feature = "fips"))]
    {
        assert!(commercial_res.is_ok());
        assert!(air_gapped_res.is_ok());
    }
}

#[test]
fn concurrent_reload_license_and_crl_preserves_revocation_safety() {
    let seed = [0xF6u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert1 = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-conc-1".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "a".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 10_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign cert1");
    let cert2 = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-conc-2".to_string(),
            entitlement: LicenseEntitlement::CommercialSigned,
            customer_id_hash: "a".repeat(64),
            max_gpus: 4,
            issued_at_ms: now - 10_000,
            expires_at_ms: now + 60_000,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign cert2");
    let revoking_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert2.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign revoking crl");

    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(test_devices(2))
            .with_license(RuntimeLicenseConfig::commercial(cert1, key.clone(), 2))
            .with_clock_ms(now)
            .build()
            .expect("engine build"),
    );

    let barrier = Arc::new(std::sync::Barrier::new(2));
    let eng_a = Arc::clone(&engine);
    let bar_a = Arc::clone(&barrier);
    let key_a = key.clone();
    let reload_cert_handle = std::thread::spawn(move || {
        bar_a.wait();
        eng_a.reload_license(RuntimeLicenseConfig::commercial(cert2, key_a, 2))
    });
    let eng_b = Arc::clone(&engine);
    let bar_b = Arc::clone(&barrier);
    let reload_crl_handle = std::thread::spawn(move || {
        bar_b.wait();
        eng_b.reload_license_crl(revoking_crl)
    });

    let cert_res = reload_cert_handle.join().expect("cert thread panicked");
    let crl_res = reload_crl_handle.join().expect("crl thread panicked");

    // Regardless of interleaving, cert2 must never end up active AND valid once revoking_crl landed.
    assert!(crl_res.is_ok() || matches!(crl_res, Err(BoltError::LicenseError(_))));
    let snap = engine.license_status();
    if snap.license_id.as_deref() == Some("lic-conc-2") {
        assert!(
            !snap.valid,
            "revoked cert2 must never remain valid after revoking CRL is applied (cert_res={cert_res:?}, crl_res={crl_res:?})"
        );
    } else {
        assert_eq!(snap.license_id.as_deref(), Some("lic-conc-1"));
        assert!(snap.valid);
    }
}

#[test]
fn fips_hot_reload_upgrade_rejects_unencrypted_custom_allocator_spill() {
    let seed = [0x12u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let commercial_cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let air_gapped_cert = signed_cert(
        LicenseEntitlement::AirGappedOffline,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign crl");

    let spill_dir = tempfile::tempdir().expect("tempdir");
    let unencrypted_spill = Arc::new(
        SpillManager::new(
            SpillConfig {
                nvme_dir: spill_dir.path().to_path_buf(),
                ..SpillConfig::default()
            },
            None,
        )
        .expect("unencrypted spill mgr"),
    );
    let unencrypted_alloc = Arc::new(WatermarkedAllocator::new(
        64 * 1024 * 1024,
        unencrypted_spill,
    ));

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_allocator(unencrypted_alloc)
        .with_license(RuntimeLicenseConfig::non_production())
        .with_clock_ms(now)
        .build()
        .expect("NonProductionBsl boot succeeds even under fips");

    let reload_res = engine.reload_license(RuntimeLicenseConfig::commercial(
        commercial_cert,
        key.clone(),
        2,
    ));
    let reload_crl_res = engine.reload_license_with_crl(
        RuntimeLicenseConfig::air_gapped(air_gapped_cert, key, 2),
        crl,
    );

    #[cfg(feature = "fips")]
    {
        assert!(
            matches!(
                reload_res,
                Err(BoltError::SecurityViolation(ref msg)) if msg.contains("encrypted spill storage")
            ),
            "FIPS reload_license upgrade must reject unencrypted spill, got {reload_res:?}"
        );
        assert!(
            matches!(
                reload_crl_res,
                Err(BoltError::SecurityViolation(ref msg)) if msg.contains("encrypted spill storage")
            ),
            "FIPS reload_license_with_crl upgrade must reject unencrypted spill, got {reload_crl_res:?}"
        );
        assert_eq!(engine.license_status().mode, LicenseMode::NonProductionBsl);
    }

    #[cfg(not(feature = "fips"))]
    {
        assert!(reload_res.is_ok());
        assert!(reload_crl_res.is_ok());
    }
}

#[test]
fn reload_license_with_crl_rejects_same_key_conflict_after_downgrade() {
    let seed = [0x34u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let crl_v1 = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec!["lic-other".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign crl_v1");
    let crl_conflict = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign conflicting crl");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(
            cert.clone(),
            key.clone(),
            2,
        ))
        .with_license_crl(crl_v1)
        .with_clock_ms(now)
        .build()
        .expect("commercial boot");

    engine
        .reload_license_allow_downgrade(RuntimeLicenseConfig::non_production())
        .expect("downgrade clears active verification_key");

    let err = engine
        .reload_license_with_crl(RuntimeLicenseConfig::commercial(cert, key, 2), crl_conflict)
        .expect_err("same-key same-timestamp conflicting CRL must fail after downgrade");
    assert!(
        matches!(err, BoltError::LicenseError(ref msg) if msg.contains("conflict")),
        "expected CRL conflict error, got {err:?}"
    );
    assert_eq!(engine.license_status().mode, LicenseMode::NonProductionBsl);
}

#[test]
fn reload_license_crl_transient_clock_rollback_recovers_when_clock_restored() {
    let seed = [0x45u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let issued_at_ms = now - 10_000;
    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        issued_at_ms,
        now + 60_000,
        &seed,
    );
    let non_revoking_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: issued_at_ms - 5_000,
            revoked_license_ids: vec!["lic-unrelated".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign non-revoking crl");

    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(cert, key, 2))
        .with_clock_ms(now)
        .build()
        .expect("commercial boot");

    // Simulate transient clock rollback before cert issuance while ingesting a valid non-revoking CRL.
    engine.set_clock_ms_for_test(issued_at_ms - 1_000);
    let err = engine
        .reload_license_crl(non_revoking_crl)
        .expect_err("clock rollback must still fail reload_license_crl");
    assert!(matches!(err, BoltError::LicenseError(_)));
    assert!(!engine.license_status().valid);

    // Once the clock recovers, the unrevoked license must be valid again without restart.
    engine.set_clock_ms_for_test(now);
    assert!(
        engine.license_status().valid,
        "transient clock rollback during non-revoking CRL reload must not permanently invalidate license"
    );
}

#[test]
fn execute_planned_cordons_failed_gpu_even_when_concurrent_uncordon_shifts_lineage() {
    #[derive(Debug, Default)]
    struct FailDev0Stage1Backend {
        fail_dev0_next: std::sync::atomic::AtomicBool,
    }

    impl bolt_core_spi::DeviceBackend for FailDev0Stage1Backend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if device == DeviceId(0)
                && self
                    .fail_dev0_next
                    .swap(false, std::sync::atomic::Ordering::AcqRel)
            {
                return Err(BoltError::HardwareFault {
                    device: device.0,
                    message: "stage1 gpu0 hardware fault".to_string(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(FailDev0Stage1Backend::default());
    let cap = 64 * 1024;
    let devices = vec![
        DeviceContext::with_backend(DeviceId(0), cap, "sm_90", backend.clone()),
        DeviceContext::with_backend(DeviceId(1), cap, "sm_90", backend.clone()),
    ];
    let wd = Arc::new(GpuHealthWatchdog::new());
    wd.cordon(DeviceId(1), "maintenance");

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_watchdog(Arc::clone(&wd))
        .with_policy_engine(policy)
        .build()
        .expect("engine");

    let plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let session = test_session(9901, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, plan, &test_cluster())
        .expect("plan");
    assert!(planned.stage_count() >= 2);

    // Stage 0 completes on reserved GPU 0.
    // Stage 1 uncordons GPU 1 and fails GPU 0 stream sync; because GPU 1 was not reserved,
    // lineage recovery must cordon GPU 0 and fail instead of dispatching onto unreserved GPU 1.
    let wd_hook = Arc::clone(&wd);
    let backend_hook = Arc::clone(&backend);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage_id, dev| {
        if stage_id == bolt_core_spi::StageId(1) && dev == DeviceId(0) {
            wd_hook.uncordon(DeviceId(1));
            backend_hook
                .fail_dev0_next
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    })));

    let err = engine
        .execute_planned(&session, &planned)
        .expect_err("must not fail over onto unreserved GPU 1");
    assert!(
        matches!(err, BoltError::HardwareFault { device: 0, .. }),
        "expected HardwareFault on reserved GPU 0, got {err:?}"
    );
    assert!(
        wd.is_cordoned(DeviceId(0)),
        "faulted GPU 0 must still be cordoned even when GPU 1 is uncordoned mid-query"
    );
}

#[test]
fn execute_planned_ignores_mid_query_uncordon_and_rejects_oversized_before_wfq() {
    let wd = Arc::new(GpuHealthWatchdog::new());
    wd.cordon(DeviceId(1), "maintenance");

    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_watchdog(Arc::clone(&wd))
        .with_policy_engine(policy)
        .build()
        .expect("engine");

    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("region".to_string())],
        aggr_exprs: vec![Expr::AggCall {
            func: "SUM".to_string(),
            arg: Box::new(Expr::Column("amount".to_string())),
        }],
        input: Box::new(LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["region".into(), "amount".into()]),
            snapshot: None,
            branch: None,
        }),
    };
    let session = test_session(7201, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, agg_plan.clone(), &test_cluster())
        .expect("plan");
    assert!(planned.stage_count() >= 2);

    // 1. Mid-query uncordon of GPU 1 must NOT dispatch stage 1 onto unreserved GPU 1.
    let dispatched = Arc::new(std::sync::Mutex::new(Vec::new()));
    let disp_hook = Arc::clone(&dispatched);
    let wd_hook = Arc::clone(&wd);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage_id, dev| {
        disp_hook.lock().unwrap().push((stage_id, dev));
        if stage_id == bolt_core_spi::StageId(0) && dev == DeviceId(0) {
            wd_hook.uncordon(DeviceId(1));
        }
        Ok(())
    })));
    let executed = engine.execute_planned(&session, &planned).expect("execute");
    assert_eq!(executed.stages_executed, planned.stage_count());
    let seen = dispatched.lock().unwrap().clone();
    assert!(
        seen.iter().all(|(_, dev)| *dev == DeviceId(0)),
        "mid-query uncordon must not dispatch onto unreserved GPU 1, got {seen:?}"
    );
    engine.set_stage_hook_for_test(None);

    // 2. Oversized healthy.len() must fail with InvalidArgument BEFORE acquiring WFQ/VRAM.
    let wd2 = Arc::new(GpuHealthWatchdog::new());
    let recovery2 = Arc::new(
        LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd2))
            .with_max_partitions_per_stage(1),
    );
    let wfq2 = Arc::new(WfqScheduler::new(1024));
    wfq2.register_pool(ResourcePool {
        name: "analyst".to_string(),
        vram_fraction: 1.0,
        priority: StreamPriority::High,
        max_concurrency: 1,
        preemptible: false,
    })
    .expect("register pool");
    wfq2.enqueue(QueryId(7202), TenantId(1), "analyst", 1024)
        .expect("enqueue filler2");
    assert!(wfq2.try_admit().is_some());
    let policy2 = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy2"));
    policy2
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine2 = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_recovery_coordinator(recovery2)
        .with_wfq_scheduler(Arc::clone(&wfq2))
        .with_policy_engine(policy2)
        .build()
        .expect("engine2");
    let session2 = test_session(7203, "alice", "analyst");
    let planned2 = engine2
        .plan_and_authorize(&session2, agg_plan, &test_cluster())
        .expect("plan2");
    let err = engine2
        .execute_planned(&session2, &planned2)
        .expect_err("oversized healthy.len() must fail before WFQ");
    assert!(
        matches!(err, BoltError::InvalidArgument(_)),
        "expected InvalidArgument before WFQ admission, got {err:?}"
    );
    assert_eq!(wfq2.queued_len(), 0);
}

#[test]
fn persisted_crl_at_epoch_zero_enforces_boot_time_crl_gate() {
    let seed = [0x95u8; 32];
    let key = derive_license_verifying_key(&seed).unwrap().to_vec();
    let now = 1_700_000_000_000u64;
    let state_dir = tempfile::tempdir().expect("tempdir");
    let state_path = state_dir.path().join("crl-epoch-zero.json");

    let cert = signed_cert(
        LicenseEntitlement::CommercialSigned,
        4,
        now - 10_000,
        now + 60_000,
        &seed,
    );
    let epoch_zero_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 0,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign epoch-0 crl");

    // First boot persists the valid CRL with issued_at_unix_ms == 0.
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(
            cert.clone(),
            key.clone(),
            2,
        ))
        .with_license_crl(epoch_zero_crl)
        .with_crl_state_path(&state_path)
        .with_max_crl_age_ms(u64::MAX)
        .with_clock_ms(now)
        .build()
        .expect("initial boot with epoch-0 CRL");
    drop(engine);

    // Rebooting without a CRL must be rejected even though issued_at_unix_ms == 0.
    let err = EnterpriseEngine::builder()
        .with_devices(test_devices(2))
        .with_license(RuntimeLicenseConfig::commercial(cert, key, 2))
        .with_crl_state_path(&state_path)
        .with_clock_ms(now)
        .build()
        .expect_err("reboot without CRL must fail when epoch-0 CRL is persisted");
    assert!(matches!(err, BoltError::LicenseError(_)));
}

#[test]
fn shrinks_role_quota_reservation_when_allocator_spills_partial_and_full() {
    let cap = 8192usize;
    let spill_mgr = Arc::new(SpillManager::new(SpillConfig::default(), None).expect("spill mgr"));
    let allocator = Arc::new(WatermarkedAllocator::new(cap, spill_mgr));
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(97, 1);
    quotas.upsert_quota(RoleQuota {
        role_oid: 97,
        database_oid: 1,
        max_cache_vram_bytes: 64 * 1024,
        max_query_scratch_vram_bytes: 64 * 1024,
        priority: StreamPriority::Normal,
    });
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = Arc::new(
        EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), cap, "sm_90")])
            .with_allocator(Arc::clone(&allocator))
            .with_role_quotas(Arc::clone(&quotas))
            .with_policy_engine(policy)
            .build()
            .expect("engine build"),
    );
    let cluster = ClusterTopology {
        nodes: vec![NodeInfo {
            node_id: "node-0".to_string(),
            endpoint: "127.0.0.1:50051".to_string(),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: cap as u64,
            rdma_capable: false,
            nvlink_bandwidth_gbps: 0.0,
        }],
    };
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".to_string()]),
        snapshot: None,
        branch: None,
    };
    let mut session = test_session(9701, "alice", "analyst");
    session.tenant_id = tenant;
    let planned = engine
        .plan_and_authorize(&session, scan, &cluster)
        .expect("plan");
    let vram_share = planned.estimated_vram_bytes();
    assert_eq!(vram_share, 4096);

    let parse_unified = |prom: &str| -> u64 {
        let prefix =
            "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} ";
        prom.lines()
            .find_map(|line| line.strip_prefix(prefix)?.trim().parse::<u64>().ok())
            .expect("unified pool metric missing")
    };

    // 1. Partial spill: pre-allocate 5000 of 8192 bytes (green ceiling = 6144), so requesting
    //    4096 bytes spills part and keeps a non-zero subset in VRAM.
    let pre_partial = allocator
        .allocate(DeviceId(0), 5000, 64, TenantId(999))
        .expect("pre-allocate partial");
    let observed_partial = Arc::new(std::sync::Mutex::new(None));
    let obs_p = Arc::clone(&observed_partial);
    let eng_p = Arc::clone(&engine);
    let quotas_p = Arc::clone(&quotas);
    let alloc_p = Arc::clone(&allocator);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
        eng_p.sync_vram_metrics();
        let alloc_total = alloc_p
            .all_device_stats()
            .into_iter()
            .find(|(d, _)| *d == DeviceId(0))
            .expect("device 0 stats")
            .1
            .allocated_bytes;
        let quota_scratch = quotas_p.scratch_used_bytes(97, 1);
        let quota_dev = quotas_p.device_used_bytes(DeviceId(0));
        let unified = parse_unified(&eng_p.metrics().render_prometheus());
        *obs_p.lock().unwrap() = Some((alloc_total, quota_scratch, quota_dev, unified));
        Ok(())
    })));
    let exec_partial = engine
        .execute_planned(&session, &planned)
        .expect("partial spill execute");
    assert_eq!(exec_partial.execution_tier, ExecutionTier::GpuOutOfCore);
    let (alloc_total, quota_scratch, quota_dev, unified) =
        observed_partial.lock().unwrap().expect("hook ran");
    let partial_vram = alloc_total - 5000;
    assert!(
        partial_vram > 0 && partial_vram < vram_share,
        "expected partial spill 0 < {partial_vram} < {vram_share}"
    );
    assert_eq!(
        quota_scratch, partial_vram,
        "role quota scratch_used_bytes must shrink to match allocator VRAM"
    );
    assert_eq!(
        quota_dev, partial_vram,
        "role quota device_used_bytes must shrink to match allocator VRAM"
    );
    assert_eq!(
        unified, alloc_total as u64,
        "bolt.vram.pool.allocated_bytes must reflect actual VRAM, not spilled bytes"
    );
    assert_eq!(quotas.scratch_used_bytes(97, 1), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(0)), 0);
    allocator.release_allocation(pre_partial);

    // 2. Full spill (new_vram_bytes == 0): pre-allocate entire 8192-byte device capacity.
    let pre_full = allocator
        .allocate(DeviceId(0), cap, 64, TenantId(999))
        .expect("pre-allocate full");
    let observed_full = Arc::new(std::sync::Mutex::new(None));
    let obs_f = Arc::clone(&observed_full);
    let eng_f = Arc::clone(&engine);
    let quotas_f = Arc::clone(&quotas);
    let alloc_f = Arc::clone(&allocator);
    engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
        eng_f.sync_vram_metrics();
        let alloc_total = alloc_f
            .all_device_stats()
            .into_iter()
            .find(|(d, _)| *d == DeviceId(0))
            .expect("device 0 stats")
            .1
            .allocated_bytes;
        let quota_scratch = quotas_f.scratch_used_bytes(97, 1);
        let quota_dev = quotas_f.device_used_bytes(DeviceId(0));
        let unified = parse_unified(&eng_f.metrics().render_prometheus());
        *obs_f.lock().unwrap() = Some((alloc_total, quota_scratch, quota_dev, unified));
        Ok(())
    })));
    session.query_id = QueryId(9702);
    let exec_full = engine
        .execute_planned(&session, &planned)
        .expect("full spill execute");
    assert_eq!(exec_full.execution_tier, ExecutionTier::GpuOutOfCore);
    let (alloc_total, quota_scratch, quota_dev, unified) =
        observed_full.lock().unwrap().expect("hook ran");
    assert_eq!(alloc_total, cap);
    assert_eq!(
        quota_scratch, 0,
        "full spill must shrink quota scratch to 0"
    );
    assert_eq!(
        quota_dev, 0,
        "full spill must shrink quota device_used to 0"
    );
    assert_eq!(
        unified, cap as u64,
        "bolt.vram.pool.allocated_bytes must equal cap on full spill"
    );
    assert_eq!(quotas.scratch_used_bytes(97, 1), 0);
    assert_eq!(quotas.device_used_bytes(DeviceId(0)), 0);
    allocator.release_allocation(pre_full);
}

#[test]
fn plan_and_authorize_rejects_only_a_zero_scratch_quota() {
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(98, 2);
    let set_scratch_quota = |max_query_scratch_vram_bytes: usize| {
        quotas.upsert_quota(RoleQuota {
            role_oid: 98,
            database_oid: 2,
            max_cache_vram_bytes: 64 * 1024,
            max_query_scratch_vram_bytes,
            priority: StreamPriority::Normal,
        });
    };
    set_scratch_quota(4096);
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let mut session = test_session(9801, "alice", "analyst");
    session.tenant_id = tenant;
    let cluster = test_cluster();
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".to_string()]),
        snapshot: None,
        branch: None,
    };

    // With 0 scratch used, planning succeeds.
    engine
        .plan_and_authorize(&session, scan.clone(), &cluster)
        .expect("planning succeeds under scratch budget");

    // A role without any scratch quota can never run a GPU query.
    set_scratch_quota(0);
    let err = engine
        .plan_and_authorize(&session, scan.clone(), &cluster)
        .expect_err("zero scratch quota must fail");
    assert!(
        matches!(
            err,
            BoltError::OutOfMemory {
                available: 0,
                requested: 1,
                ..
            }
        ),
        "expected OutOfMemory with available=0, got {err:?}"
    );
    // Raising the quota lets planning succeed again.
    set_scratch_quota(4096);
    engine
        .plan_and_authorize(&session, scan, &cluster)
        .expect("planning recovers after the quota is raised");
}

#[test]
fn execute_planned_runs_failover_retries_on_replacement_gpus_and_preserves_healthy_cordon_state() {
    use bolt_core_spi::{DeviceBackend, StageId};
    use std::sync::atomic::{AtomicBool, Ordering};

    #[derive(Debug)]
    struct FailFirstTwoBackend {
        fail_gpu0: AtomicBool,
        fail_gpu1: AtomicBool,
    }

    impl DeviceBackend for FailFirstTwoBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }
        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }
        fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            if device == DeviceId(0) && self.fail_gpu0.swap(false, Ordering::AcqRel) {
                return Err(BoltError::HardwareFault {
                    device: 0,
                    message: "simulated primary Xid 79".to_string(),
                });
            }
            if device == DeviceId(1) && self.fail_gpu1.swap(false, Ordering::AcqRel) {
                return Err(BoltError::HardwareFault {
                    device: 1,
                    message: "simulated first-replacement Xid 79".to_string(),
                });
            }
            Ok(())
        }
    }

    let backend = Arc::new(FailFirstTwoBackend {
        fail_gpu0: AtomicBool::new(true),
        fail_gpu1: AtomicBool::new(true),
    });
    let devices = (0..3u32)
        .map(|i| DeviceContext::with_backend(DeviceId(i), 64 * 1024, "sm_90", backend.clone()))
        .collect();
    let wd = Arc::new(GpuHealthWatchdog::new());
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine = EnterpriseEngine::builder()
        .with_devices(devices)
        .with_watchdog(Arc::clone(&wd))
        .with_policy_engine(policy)
        .build()
        .expect("engine build");

    let cluster = ClusterTopology {
        nodes: vec![NodeInfo {
            node_id: "n0".to_string(),
            endpoint: "127.0.0.1:50051".to_string(),
            gpus: vec![DeviceId(0), DeviceId(1), DeviceId(2)],
            vram_bytes_per_gpu: 64 * 1024,
            rdma_capable: false,
            nvlink_bandwidth_gbps: 0.0,
        }],
    };
    let scan = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".to_string()]),
        snapshot: None,
        branch: None,
    };
    let session = test_session(9902, "alice", "analyst");
    let planned = engine
        .plan_and_authorize(&session, scan, &cluster)
        .expect("plan");

    let hook_calls = Arc::new(std::sync::Mutex::new(Vec::<(StageId, DeviceId)>::new()));
    let hook_log = Arc::clone(&hook_calls);
    engine.set_stage_hook_for_test(Some(Arc::new(move |stage_id, dev| {
        hook_log.lock().unwrap().push((stage_id, dev));
        Ok(())
    })));

    let executed = engine
        .execute_planned(&session, &planned)
        .expect("double failover onto GPU 2 must succeed");
    assert_eq!(executed.stages_executed, planned.stage_count());

    // Every device (0, 1, 2) ran initial dispatch, AND replacement GPU 2 must have been
    // invoked again during failover retries (not blindly returning Ok(())).
    let calls = hook_calls.lock().unwrap().clone();
    let gpu2_calls = calls.iter().filter(|(_, d)| *d == DeviceId(2)).count();
    assert!(
        gpu2_calls >= 2,
        "expected replacement GPU 2 to execute failover retry, calls={calls:?}"
    );
    assert!(wd.is_cordoned(DeviceId(0)), "GPU 0 must be cordoned");
    assert!(wd.is_cordoned(DeviceId(1)), "GPU 1 must be cordoned");
    assert!(!wd.is_cordoned(DeviceId(2)), "GPU 2 must remain healthy");

    // Verify a fatal BoltError on a retry GPU does NOT spuriously cordon the healthy retry GPU.
    let backend2 = Arc::new(FailFirstTwoBackend {
        fail_gpu0: AtomicBool::new(true),
        fail_gpu1: AtomicBool::new(false),
    });
    let devices2 = (0..2u32)
        .map(|i| DeviceContext::with_backend(DeviceId(i), 64 * 1024, "sm_90", backend2.clone()))
        .collect();
    let wd2 = Arc::new(GpuHealthWatchdog::new());
    let policy2 = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy2"));
    policy2
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let engine2 = EnterpriseEngine::builder()
        .with_devices(devices2)
        .with_watchdog(Arc::clone(&wd2))
        .with_policy_engine(policy2)
        .build()
        .expect("engine2 build");
    let cluster2 = ClusterTopology {
        nodes: vec![NodeInfo {
            node_id: "n0".to_string(),
            endpoint: "127.0.0.1:50051".to_string(),
            gpus: vec![DeviceId(0), DeviceId(1)],
            vram_bytes_per_gpu: 64 * 1024,
            rdma_capable: false,
            nvlink_bandwidth_gbps: 0.0,
        }],
    };
    let scan2 = LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".to_string()]),
        snapshot: None,
        branch: None,
    };
    let session2 = test_session(9903, "alice", "analyst");
    let planned2 = engine2
        .plan_and_authorize(&session2, scan2, &cluster2)
        .expect("plan2");
    let retry_hook_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&retry_hook_calls);
    engine2.set_stage_hook_for_test(Some(Arc::new(move |_stage_id, dev| {
        if dev == DeviceId(1) && counter.fetch_add(1, Ordering::AcqRel) >= 1 {
            return Err(BoltError::InvalidArgument("fatal retry hook".to_string()));
        }
        Ok(())
    })));
    let err = engine2
        .execute_planned(&session2, &planned2)
        .expect_err("fatal error on retry GPU must propagate");
    assert!(matches!(err, BoltError::InvalidArgument(_)));
    assert!(
        wd2.is_cordoned(DeviceId(0)),
        "faulted GPU 0 must be cordoned"
    );
    assert!(
        !wd2.is_cordoned(DeviceId(1)),
        "healthy retry GPU 1 must not be cordoned on fatal BoltError"
    );
}

/// Collects the text of all warnings logged on the current thread while `f` runs.
fn capture_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    use tracing::field::{Field, Visit};

    struct Capture(Arc<std::sync::Mutex<Vec<String>>>);
    struct Line(String);
    impl Visit for Line {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.push_str(&format!("{}={value:?} ", field.name()));
        }
    }
    impl tracing::Subscriber for Capture {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() == tracing::Level::WARN
        }
        fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }
        fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
        fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
        fn event(&self, event: &tracing::Event<'_>) {
            let mut line = Line(String::new());
            event.record(&mut line);
            self.0.lock().unwrap().push(line.0);
        }
        fn enter(&self, _: &tracing::span::Id) {}
        fn exit(&self, _: &tracing::span::Id) {}
    }

    let lines = Arc::new(std::sync::Mutex::new(Vec::new()));
    let out = tracing::subscriber::with_default(Capture(Arc::clone(&lines)), f);
    let lines = lines.lock().unwrap().clone();
    (out, lines)
}

fn orders_policy() -> Arc<UnifiedPolicyEngine> {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    policy
}

fn orders_scan() -> LogicalPlan {
    LogicalPlan::TableScan {
        table: TableIdent::new("orders"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    }
}

#[test]
fn planned_query_runs_only_for_its_session_identity_and_policy() {
    let policy = orders_policy();
    let build = |policy: &Arc<UnifiedPolicyEngine>| {
        EnterpriseEngine::builder()
            .with_devices(test_devices(1))
            .with_policy_engine(Arc::clone(policy))
            .build()
            .expect("engine build")
    };
    let engine = build(&policy);
    let mut alice = test_session(9100, "alice", "analyst");
    alice
        .attributes
        .insert("region".to_string(), "eu".to_string());
    let planned = engine
        .plan_and_authorize(&alice, orders_scan(), &test_cluster())
        .expect("plan");
    engine.execute_planned(&alice, &planned).expect("owner");

    let rejected = |engine: &EnterpriseEngine, session: &SessionContext, case: &str| {
        let err = engine
            .execute_planned(session, &planned)
            .expect_err("plan must be rejected");
        assert!(
            matches!(err, BoltError::PermissionDenied(ref m) if m.contains("re-plan")),
            "{case}: got {err:?}"
        );
    };

    let mut other_user = alice.clone();
    other_user.user = "bob".to_string();
    rejected(&engine, &other_user, "user");
    // The rejected caller used Alice's QueryId and must not clear her lineage.
    assert!(engine.is_query_lineage_completed(alice.query_id));
    let mut other_tenant = alice.clone();
    other_tenant.tenant_id = TenantId(43);
    rejected(&engine, &other_tenant, "tenant");
    let mut other_roles = alice.clone();
    other_roles.roles.push("admin".to_string());
    rejected(&engine, &other_roles, "roles");
    let mut other_attributes = alice.clone();
    other_attributes.attributes.clear();
    rejected(&engine, &other_attributes, "attributes");

    // The same identity may reuse the plan under a new QueryId and from another address.
    let mut next_run = alice.clone();
    next_run.query_id = QueryId(9101);
    next_run.source_ip = None;
    engine.execute_planned(&next_run, &planned).expect("reuse");

    // Another engine with the same policy version but its own rules.
    let other_policy = orders_policy();
    assert_eq!(other_policy.policy_version(), policy.policy_version());
    rejected(&build(&other_policy), &alice, "policy engine");

    policy
        .replace_policies(Vec::new(), Vec::new(), Vec::new())
        .expect("revoke");
    rejected(&engine, &alice, "revoked policy");
}

#[test]
fn scratch_quota_held_by_one_query_makes_others_spill_instead_of_failing_to_plan() {
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let tenant = encode_tenant_id(97, 1);
    quotas.upsert_quota(RoleQuota {
        role_oid: 97,
        database_oid: 1,
        max_cache_vram_bytes: 4096,
        max_query_scratch_vram_bytes: 4096,
        priority: StreamPriority::Normal,
    });
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_role_quotas(Arc::clone(&quotas))
        .with_policy_engine(orders_policy())
        .build()
        .expect("engine build");
    let mut session = test_session(9200, "alice", "analyst");
    session.tenant_id = tenant;

    let held = quotas
        .reserve_or_spill(
            DeviceId(0),
            4096,
            &bolt_core_spi::QueryMemoryContext {
                query_id: QueryId(9199),
                tenant_id: tenant,
                operator_name: "hold".to_string(),
                spillable: false,
            },
        )
        .expect("hold the whole scratch quota");
    let planned = engine
        .plan_and_authorize(&session, orders_scan(), &test_cluster())
        .expect("a quota that is only in use now must not fail planning");
    let executed = engine
        .execute_planned(&session, &planned)
        .expect("query spills");
    assert_eq!(executed.execution_tier, ExecutionTier::GpuOutOfCore);
    quotas.release_reservation(held);
}

#[test]
fn unknown_local_node_id_is_logged_once() {
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_policy_engine(orders_policy())
        .with_local_node_id("node-typo")
        .build()
        .expect("engine build");
    let ((), warnings) = capture_warnings(|| {
        for query_id in 9300..9303 {
            let session = test_session(query_id, "alice", "analyst");
            engine
                .plan_and_authorize(&session, orders_scan(), &test_cluster())
                .expect("plan");
        }
    });
    let hits = warnings.iter().filter(|w| w.contains("node-typo")).count();
    assert_eq!(hits, 1, "got {warnings:?}");
}

#[test]
fn crl_key_rotation_behaves_the_same_with_and_without_state_path() {
    let now = 1_700_000_000_000u64;
    let crl_ts = now - 1_000;
    let (old_seed, new_seed) = ([0x51u8; 32], [0x52u8; 32]);
    let license = |seed: &[u8; 32]| {
        let cert = signed_cert(
            LicenseEntitlement::CommercialSigned,
            4,
            now - 10_000,
            now + 60_000,
            seed,
        );
        let key = derive_license_verifying_key(seed).unwrap().to_vec();
        RuntimeLicenseConfig::commercial(cert, key, 1)
    };
    let crl = |seed: &[u8; 32], issued_at_unix_ms: u64, revoked: &str| {
        sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms,
                revoked_license_ids: vec![revoked.to_string()],
                signature_hex: String::new(),
            },
            seed,
        )
        .expect("sign crl")
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let state_path = dir.path().join("crl_state.json");

    for path in [None, Some(&state_path)] {
        let build = |seed: &[u8; 32], crl: LicenseRevocationList| {
            let mut builder = EnterpriseEngine::builder()
                .with_devices(test_devices(1))
                .with_license(license(seed))
                .with_license_crl(crl)
                .with_clock_ms(now);
            if let Some(path) = path {
                builder = builder.with_crl_state_path(path);
            }
            builder.build()
        };
        let engine = build(&old_seed, crl(&old_seed, crl_ts, "lic-a")).expect("boot");

        // Same key, same timestamp, different content: rejected.
        engine
            .reload_license_with_crl(license(&old_seed), crl(&old_seed, crl_ts, "lic-b"))
            .expect_err("same-key conflict");
        // An older CRL is a rollback under any key.
        engine
            .reload_license_with_crl(license(&new_seed), crl(&new_seed, crl_ts - 1, "lic-b"))
            .expect_err("rollback across rotation");
        // The new key may re-issue the CRL with the same timestamp.
        engine
            .reload_license_with_crl(license(&new_seed), crl(&new_seed, crl_ts, "lic-b"))
            .unwrap_or_else(|e| panic!("rotation with path={path:?}: {e:?}"));
        engine
            .reload_license_crl(crl(&new_seed, crl_ts, "lic-c"))
            .expect_err("conflict under the new key");
        engine
            .reload_license_crl(crl(&new_seed, crl_ts + 1, "lic-c"))
            .expect("newer CRL under the new key");
        drop(engine);
        build(&new_seed, crl(&new_seed, crl_ts + 1, "lic-c")).expect("restart after rotation");
    }
}

#[test]
fn query_refreshes_own_role_gauge_and_scrape_refreshes_all_roles() {
    let quotas = Arc::new(RoleQuotaCatalog::new());
    let own = encode_tenant_id(61, 1);
    let other = encode_tenant_id(62, 1);
    for role_oid in [61, 62] {
        quotas.upsert_quota(RoleQuota {
            role_oid,
            database_oid: 1,
            max_cache_vram_bytes: 1024 * 1024,
            max_query_scratch_vram_bytes: 1024 * 1024,
            priority: StreamPriority::Normal,
        });
    }
    let metrics = Arc::new(EnterpriseMetrics::new());
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_role_quotas(Arc::clone(&quotas))
        .with_metrics(Arc::clone(&metrics))
        .with_policy_engine(orders_policy())
        .build()
        .expect("engine build");
    let gauge = |prom: &str, tenant: u64, bytes: usize| {
        prom.contains(&format!(
            "device=\"0\",tenant=\"{tenant}\",tier=\"pool\"}} {bytes}\n"
        ))
    };
    let mut session = test_session(9400, "alice", "analyst");
    session.tenant_id = own;
    let planned = engine
        .plan_and_authorize(&session, orders_scan(), &test_cluster())
        .expect("plan");

    let own_cache = quotas.allocate(DeviceId(0), 4096, 64, own).expect("own");
    let other_cache = quotas
        .allocate(DeviceId(0), 2048, 64, other)
        .expect("other");
    engine.execute_planned(&session, &planned).expect("execute");
    // A scraper that kept the `Arc` sees the query's own role and the device total, without scratch.
    let kept = metrics.render_prometheus();
    assert!(gauge(&kept, own.0, 4096), "own role gauge, got:\n{kept}");
    assert!(gauge(&kept, 0, 6144), "device gauge, got:\n{kept}");
    // Scraping through the engine is exact for roles that ran no query.
    let prom = engine.metrics().render_prometheus();
    assert!(gauge(&prom, other.0, 2048), "other role, got:\n{prom}");

    quotas.release_allocation(own_cache);
    quotas.release_allocation(other_cache);
    let prom = engine.metrics().render_prometheus();
    for tenant in [0, own.0, other.0] {
        assert!(gauge(&prom, tenant, 0), "tenant {tenant}, got:\n{prom}");
    }
}

const AUDIT_CAPACITY: usize = 8;

/// Engine on a fail-closed WORM log that sealing must keep from filling up.
fn worm_engine(
    worm_path: &std::path::Path,
    kms: &Arc<LocalHsmKmsProvider>,
) -> (EnterpriseEngine, Arc<MerkleAuditLog>) {
    let log = Arc::new(
        MerkleAuditLog::new(
            [7u8; 32],
            AuditConfig {
                max_buffered_entries: AUDIT_CAPACITY,
                fail_closed: true,
                worm_path: Some(worm_path.to_path_buf()),
                sql_dialect: None,
            },
        )
        .expect("audit log"),
    );
    let policy = Arc::new(UnifiedPolicyEngine::new(Arc::clone(&log)));
    policy
        .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
        .expect("valid policy");
    let kms: Arc<dyn KeyManagementProvider> = Arc::clone(kms) as _;
    let engine = EnterpriseEngine::builder()
        .with_devices(test_devices(1))
        .with_policy_engine(policy)
        .with_audit_checkpoints(kms, "audit-kek")
        .build()
        .expect("engine build");
    (engine, log)
}

#[test]
fn worm_audit_log_is_sealed_so_queries_continue_past_its_capacity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let worm_path = dir.path().join("audit.ndjson");
    let kms = Arc::new(LocalHsmKmsProvider::new_craton_hsm(1));
    kms.generate_kek("audit-kek").expect("kek");
    let (engine, log) = worm_engine(&worm_path, &kms);

    let total = AUDIT_CAPACITY * 5;
    for i in 0..total {
        // Denied queries are audited too, so they must trigger sealing as well.
        let role = if i % 4 == 0 { "guest" } else { "analyst" };
        let session = test_session(9500 + i as u64, "alice", role);
        let res = engine.plan_and_authorize(&session, orders_scan(), &test_cluster());
        match res {
            Ok(_) => assert_eq!(role, "analyst"),
            Err(BoltError::PermissionDenied(_)) => assert_eq!(role, "guest"),
            Err(err) => panic!("query {i} failed: {err:?}"),
        }
    }
    assert_eq!(log.verify_worm_file(&worm_path).expect("verify"), total);
}

#[test]
fn failing_audit_seal_is_logged_and_queries_fail_only_when_the_log_is_full() {
    let dir = tempfile::tempdir().expect("tempdir");
    let worm_path = dir.path().join("audit.ndjson");
    let kms = Arc::new(LocalHsmKmsProvider::new_craton_hsm(1));
    let (engine, log) = worm_engine(&worm_path, &kms);
    let plan = |query_id: u64| {
        engine.plan_and_authorize(
            &test_session(query_id, "alice", "analyst"),
            orders_scan(),
            &test_cluster(),
        )
    };

    let ((), warnings) = capture_warnings(|| {
        for i in 0..AUDIT_CAPACITY as u64 {
            plan(9600 + i).expect("a failed seal must not fail the query while there is room");
        }
    });
    assert!(
        warnings
            .iter()
            .any(|w| w.contains("sealing the audit log failed")),
        "got {warnings:?}"
    );
    let err = plan(9700).expect_err("full fail-closed log");
    assert!(
        matches!(err, BoltError::SecurityViolation(_)),
        "got {err:?}"
    );

    // The log recovers as soon as the KMS does.
    kms.generate_kek("audit-kek").expect("kek");
    plan(9701).expect("sealed again");
    assert_eq!(
        log.verify_worm_file(&worm_path).expect("verify"),
        AUDIT_CAPACITY + 1
    );
}

#[test]
fn production_engine_warns_about_fail_closed_audit_log_without_kms() {
    let seed = [0x61u8; 32];
    let now = 1_700_000_000_000u64;
    let build = |fail_closed: bool, kms: bool| {
        let log = MerkleAuditLog::with_random_key(AuditConfig {
            fail_closed,
            ..AuditConfig::default()
        })
        .expect("audit log");
        let cert = signed_cert(
            LicenseEntitlement::CommercialSigned,
            4,
            now - 1,
            now + 60_000,
            &seed,
        );
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let mut builder = EnterpriseEngine::builder()
            .with_devices(test_devices(1))
            .with_license(RuntimeLicenseConfig::commercial(cert, key, 1))
            .with_clock_ms(now)
            .with_policy_engine(Arc::new(UnifiedPolicyEngine::new(Arc::new(log))));
        if kms {
            builder = builder
                .with_audit_checkpoints(Arc::new(LocalHsmKmsProvider::new_craton_hsm(1)), "kek");
        }
        let (engine, warnings) = capture_warnings(|| builder.build());
        engine.expect("engine build");
        warnings
            .iter()
            .any(|w| w.contains("with_audit_checkpoints"))
    };
    assert!(build(true, false));
    assert!(!build(true, true));
    assert!(!build(false, false));
}
