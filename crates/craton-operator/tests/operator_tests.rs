// SPDX-License-Identifier: BUSL-1.1

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;
use std::thread;

use bolt_core_spi::{DeviceId, ExecutionTier};
use craton_operator::{
    anonymize_identifier, derive_license_verifying_key, export_crd_manifests, reconcile_cluster,
    reconcile_warehouse, sign_crl, sign_offline_license, validate_heartbeat_json, verify_crl,
    verify_offline_license, BoltCatalogBinding, BoltCatalogBindingSpec, BoltCluster,
    BoltClusterSpec, BoltClusterStatus, BoltSecurityPolicy, BoltSecurityPolicySpec, BoltWarehouse,
    BoltWarehouseSpec, BoltWarehouseStatus, ByocHeartbeatPayload, CatalogKind, ClusterPhase,
    ColumnMaskRule, GpuInstanceType, GpuWorkerPoolSpec, HealthStatus, LicenseEntitlement,
    LicenseRevocationList, NvmeScratchMount, ObjectMeta, OfflineLicenseCert,
    OfflineLicenseVerifier, ReconcileAction, ResourcePoolMapping, RowFilterRule,
    ScaleToZeroGateway, WarehousePhase, API_VERSION,
};

fn meta(name: &str) -> ObjectMeta {
    ObjectMeta {
        name: name.to_string(),
        namespace: "bolt-system".to_string(),
        labels: BTreeMap::from([(
            "app.kubernetes.io/part-of".to_string(),
            "craton".to_string(),
        )]),
        generation: None,
    }
}

fn catalog_binding(
    name: &str,
    catalog_kind: CatalogKind,
    endpoint_uri: &str,
) -> BoltCatalogBinding {
    BoltCatalogBinding {
        api_version: API_VERSION.to_string(),
        kind: "BoltCatalogBinding".to_string(),
        metadata: meta(name),
        spec: BoltCatalogBindingSpec {
            cluster_ref: "prod".to_string(),
            catalog_kind,
            endpoint_uri: endpoint_uri.to_string(),
            secret_ref: "sec".to_string(),
            default_namespace: None,
            vended_credentials: false,
        },
    }
}

fn sample_cluster() -> BoltCluster {
    BoltCluster {
        api_version: API_VERSION.to_string(),
        kind: "BoltCluster".to_string(),
        metadata: meta("prod-analytics"),
        spec: BoltClusterSpec {
            coordinator_replicas: 3,
            worker_pools: vec![
                GpuWorkerPoolSpec {
                    name: "h100-pool".to_string(),
                    instance_type: GpuInstanceType::H100,
                    gpus_per_node: 8,
                    replicas: 4,
                    device_ids: vec![DeviceId(0), DeviceId(1)],
                    default_tier: ExecutionTier::GpuDistributed,
                },
                GpuWorkerPoolSpec {
                    name: "l40s-burst".to_string(),
                    instance_type: GpuInstanceType::L40S,
                    gpus_per_node: 4,
                    replicas: 2,
                    device_ids: vec![DeviceId(0)],
                    default_tier: ExecutionTier::GpuOutOfCore,
                },
                GpuWorkerPoolSpec {
                    name: "mi300x-lab".to_string(),
                    instance_type: GpuInstanceType::MI300X,
                    gpus_per_node: 8,
                    replicas: 1,
                    device_ids: vec![],
                    default_tier: ExecutionTier::Hybrid,
                },
            ],
            nvme_scratch_mounts: vec![NvmeScratchMount {
                mount_path: "/mnt/nvme-raid0".to_string(),
                size_gib: 4096,
                raid_level: Some("raid0".to_string()),
            }],
            gds_host_driver_enabled: true,
            ucx_rdma_multus_enabled: true,
            multus_network_attachment: Some("bolt-system/rdma-sriov".to_string()),
        },
        status: BoltClusterStatus::default(),
    }
}

fn observed_pools(cluster: &BoltCluster) -> BTreeMap<String, GpuWorkerPoolSpec> {
    cluster
        .spec
        .worker_pools
        .iter()
        .map(|p| (p.name.clone(), p.clone()))
        .collect()
}

fn with_manifest_keys(gw: ScaleToZeroGateway) -> ScaleToZeroGateway {
    let seed = [0x5au8; 32];
    gw.with_manifest_signing_key(seed)
        .with_manifest_verifying_key(derive_license_verifying_key(&seed).expect("vk"))
        .expect("with vk")
}

#[test]
fn cluster_crd_serde_and_reconcile_diff() {
    let mut cluster = sample_cluster();
    let json = serde_json::to_string(&cluster).expect("serialize BoltCluster");
    let decoded: BoltCluster = serde_json::from_str(&json).expect("deserialize BoltCluster");
    assert_eq!(decoded, cluster);

    // Also confirm H200 and B200 variants serialize cleanly with exact names.
    assert_eq!(
        serde_json::to_string(&GpuInstanceType::H200).unwrap(),
        "\"H200\""
    );
    assert_eq!(
        serde_json::to_string(&GpuInstanceType::B200).unwrap(),
        "\"B200\""
    );

    // Initial reconciliation should emit diffs for coordinators, pools, NVMe, GDS, and UCX.
    let actions = reconcile_cluster(&cluster).expect("reconcile initial");
    assert!(actions.contains(&ReconcileAction::ScaleCoordinators { from: 0, to: 3 }));
    assert!(actions.contains(&ReconcileAction::ScaleWorkerPool {
        pool: "h100-pool".to_string(),
        instance_type: Some(GpuInstanceType::H100),
        from: 0,
        to: 4,
    }));
    assert!(actions.contains(&ReconcileAction::ConfigureGdsHostDriver { enabled: true }));
    assert!(actions.contains(&ReconcileAction::ConfigureUcxRdmaMultus {
        enabled: true,
        network_attachment: Some("bolt-system/rdma-sriov".to_string()),
    }));
    assert!(actions.contains(&ReconcileAction::ConfigureNvmeScratch {
        mounts: cluster.spec.nvme_scratch_mounts.clone(),
    }));

    // Converge status to match spec and confirm idempotent NoOp.
    cluster.status = BoltClusterStatus {
        phase: ClusterPhase::Ready,
        ready_coordinators: 3,
        pool_replicas: BTreeMap::from([
            ("h100-pool".to_string(), 4),
            ("l40s-burst".to_string(), 2),
            ("mi300x-lab".to_string(), 1),
            ("retired-pool".to_string(), 2),
        ]),
        observed_worker_pools: observed_pools(&cluster),
        configured_nvme_mounts: cluster.spec.nvme_scratch_mounts.clone(),
        gds_host_driver_mounted: true,
        ucx_rdma_multus_attached: true,
        multus_network_attachment: Some("bolt-system/rdma-sriov".to_string()),
        observed_generation: None,
    };

    let teardown_actions = reconcile_cluster(&cluster).expect("reconcile retired pool");
    assert_eq!(
        teardown_actions,
        vec![ReconcileAction::ScaleWorkerPool {
            pool: "retired-pool".to_string(),
            instance_type: None,
            from: 2,
            to: 0,
        }]
    );

    cluster.status.pool_replicas.remove("retired-pool");
    assert_eq!(
        reconcile_cluster(&cluster).expect("reconcile converged"),
        vec![ReconcileAction::NoOp {
            resource: "BoltCluster/prod-analytics".to_string(),
        }]
    );
}

#[test]
fn cluster_validation_rejects_invalid_specs() {
    let mut bad = sample_cluster();
    bad.spec.coordinator_replicas = 0;
    assert!(reconcile_cluster(&bad).is_err());

    let mut dup = sample_cluster();
    let cloned = dup.spec.worker_pools[0].clone();
    dup.spec.worker_pools.push(cloned);
    assert!(reconcile_cluster(&dup).is_err());
}

#[test]
fn warehouse_crd_suspend_resume_and_validation() {
    let mut wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("bi-serverless"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod-analytics".to_string(),
            min_replicas: 0,
            max_replicas: 8,
            idle_suspend_seconds: 60,
            resource_pools: vec![
                ResourcePoolMapping {
                    pool_name: "realtime".to_string(),
                    worker_pool: "h100-pool".to_string(),
                    vram_share_percent: 60,
                    max_concurrency: 32,
                    execution_tier: ExecutionTier::Gpu,
                },
                ResourcePoolMapping {
                    pool_name: "batch".to_string(),
                    worker_pool: "l40s-burst".to_string(),
                    vram_share_percent: 40,
                    max_concurrency: 8,
                    execution_tier: ExecutionTier::GpuOutOfCore,
                },
            ],
        },
        status: BoltWarehouseStatus {
            phase: WarehousePhase::Running,
            current_replicas: 2,
            last_query_ms: 1_000,
            active_queries: 0,
            ptx_cache_path: None,
            observed_generation: None,
        },
    };

    // JSON round-trip
    let json = serde_json::to_string(&wh).unwrap();
    let roundtrip: BoltWarehouse = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, wh);

    // Idle >= 60s with desired 0 triggers suspend + flush + scale to 0.
    let suspend = reconcile_warehouse(&wh, 0, 61_000).expect("suspend diff");
    assert_eq!(
        suspend,
        vec![
            ReconcileAction::TransitionWarehousePhase {
                warehouse: "bi-serverless".to_string(),
                from: WarehousePhase::Running,
                to: WarehousePhase::Suspending,
            },
            ReconcileAction::FlushPtxCache {
                warehouse: "bi-serverless".to_string(),
            },
            ReconcileAction::ScaleWarehouse {
                warehouse: "bi-serverless".to_string(),
                from: 2,
                to: 0,
            },
            ReconcileAction::TransitionWarehousePhase {
                warehouse: "bi-serverless".to_string(),
                from: WarehousePhase::Suspending,
                to: WarehousePhase::Suspended,
            },
        ]
    );

    // Resuming from suspended clamps desired replicas to max_replicas.
    wh.status.phase = WarehousePhase::Suspended;
    wh.status.current_replicas = 0;
    let resume = reconcile_warehouse(&wh, 99, 62_000).expect("resume diff");
    assert_eq!(
        resume,
        vec![
            ReconcileAction::TransitionWarehousePhase {
                warehouse: "bi-serverless".to_string(),
                from: WarehousePhase::Suspended,
                to: WarehousePhase::Resuming,
            },
            ReconcileAction::ScaleWarehouse {
                warehouse: "bi-serverless".to_string(),
                from: 0,
                to: 8,
            },
            ReconcileAction::RestorePtxCache {
                warehouse: "bi-serverless".to_string(),
            },
            ReconcileAction::TransitionWarehousePhase {
                warehouse: "bi-serverless".to_string(),
                from: WarehousePhase::Resuming,
                to: WarehousePhase::Running,
            },
        ]
    );

    // Two different worker pools can each use 60% / 50% independently.
    wh.spec.resource_pools[1].vram_share_percent = 50;
    assert!(reconcile_warehouse(&wh, 2, 62_000).is_ok());

    // Invalid VRAM share sum > 100 on the SAME worker_pool is rejected.
    let orig_wp = wh.spec.resource_pools[1].worker_pool.clone();
    wh.spec.resource_pools[1].worker_pool = wh.spec.resource_pools[0].worker_pool.clone();
    assert!(reconcile_warehouse(&wh, 2, 62_000).is_err());
    wh.spec.resource_pools[1].worker_pool = orig_wp;

    // min_replicas > max_replicas rejected.
    wh.spec.resource_pools[1].vram_share_percent = 40;
    wh.spec.min_replicas = 10;
    assert!(reconcile_warehouse(&wh, 2, 62_000).is_err());

    // Reconciling a Suspending warehouse with new demand aborts suspend and restores PTX cache.
    wh.spec.min_replicas = 0;
    wh.status.phase = WarehousePhase::Suspending;
    wh.status.current_replicas = 2;
    let resume_from_suspending = reconcile_warehouse(&wh, 2, 62_000).unwrap();
    assert!(
        resume_from_suspending.contains(&ReconcileAction::RestorePtxCache {
            warehouse: "bi-serverless".to_string(),
        })
    );
    assert!(
        resume_from_suspending.contains(&ReconcileAction::TransitionWarehousePhase {
            warehouse: "bi-serverless".to_string(),
            from: WarehousePhase::Suspending,
            to: WarehousePhase::Running,
        })
    );

    // Reconciling a Suspended warehouse with leaked replicas scales them back to 0.
    wh.status.phase = WarehousePhase::Suspended;
    wh.status.current_replicas = 2;
    let drain_leaked = reconcile_warehouse(&wh, 0, 62_000).unwrap();
    assert_eq!(
        drain_leaked,
        vec![ReconcileAction::ScaleWarehouse {
            warehouse: "bi-serverless".to_string(),
            from: 2,
            to: 0,
        }]
    );
}

#[test]
fn catalog_binding_and_security_policy_crds() {
    let mut binding = catalog_binding(
        "polaris-prod",
        CatalogKind::Polaris,
        "https://polaris.internal/api/catalog",
    );
    binding.spec.cluster_ref = "prod-analytics".to_string();
    binding.spec.secret_ref = "polaris-oauth-secret".to_string();
    binding.spec.default_namespace = Some("analytics".to_string());
    binding.spec.vended_credentials = true;
    binding.validate().expect("valid catalog binding");
    let roundtrip: BoltCatalogBinding =
        serde_json::from_str(&serde_json::to_string(&binding).unwrap()).unwrap();
    assert_eq!(roundtrip, binding);

    let mut bad_binding = binding;
    bad_binding.spec.endpoint_uri.clear();
    assert!(bad_binding.validate().is_err());

    let policy = BoltSecurityPolicy {
        api_version: API_VERSION.to_string(),
        kind: "BoltSecurityPolicy".to_string(),
        metadata: meta("hipaa-policy"),
        spec: BoltSecurityPolicySpec {
            cluster_ref: "prod-analytics".to_string(),
            rbac_enabled: true,
            allowed_principals: vec!["role:analysts".to_string()],
            row_filters: vec![RowFilterRule {
                table_pattern: "lake.patients.*".to_string(),
                predicate: "region = 'US'".to_string(),
            }],
            column_masks: vec![ColumnMaskRule {
                table_pattern: "lake.patients.*".to_string(),
                column: "ssn".to_string(),
                mask_fn: "MASK_LAST_4".to_string(),
            }],
            encryption_at_rest: true,
            audit_fail_closed: true,
            fips_required: true,
        },
    };
    policy.validate().expect("valid security policy");
    let rt_policy: BoltSecurityPolicy =
        serde_json::from_str(&serde_json::to_string(&policy).unwrap()).unwrap();
    assert_eq!(rt_policy, policy);

    let mut bad_policy = policy;
    bad_policy.spec.column_masks[0].mask_fn.clear();
    assert!(bad_policy.validate().is_err());
}

#[test]
fn scale_to_zero_suspend_flush_and_sub_300ms_warm_resume() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-analytics", 60, 0, 4, dir.path(), 1_000)
        .expect("create gateway");
    gw.register_ptx_entry(".entry filter_sum() {}", "sm_90", 4096);
    gw.register_ptx_entry(".entry radix_join() {}", "sm_90", 8192);
    assert_eq!(gw.cached_entry_count(), 2);

    // Not idle long enough (59s < 60s).
    let early = gw.tick_idle(60_000).expect("early tick");
    assert!(!early.suspended);
    assert_eq!(gw.phase(), WarehousePhase::Running);

    // Idle >= 60s triggers flush to disk and scale to 0.
    let suspended = gw.tick_idle(61_000).expect("suspend tick");
    assert!(suspended.suspended);
    assert_eq!(suspended.phase, WarehousePhase::Suspended);
    assert_eq!(suspended.replicas, 0);
    assert_eq!(suspended.flushed_entries, 2);
    assert_eq!(gw.cached_entry_count(), 0);
    assert!(gw.manifest_path().exists());

    // Incoming query wakes warehouse, restores PTX cache from disk in < 300ms.
    let resumed = gw.handle_incoming_query(90_000).expect("resume query");
    assert!(resumed.was_suspended);
    assert_eq!(resumed.phase, WarehousePhase::Running);
    assert_eq!(resumed.replicas, 1);
    assert_eq!(resumed.restored_entries, 2);
    assert_eq!(resumed.execution_tier, ExecutionTier::Gpu);
    assert!(
        resumed.restore_elapsed_ms < 300,
        "expected warm resume < 300ms, got {}ms",
        resumed.restore_elapsed_ms
    );
    assert_eq!(gw.cached_entry_count(), 2);

    // Subsequent query while running does not restore again.
    let warm = gw.handle_incoming_query(91_000).expect("warm query");
    assert!(!warm.was_suspended);
    assert_eq!(warm.restored_entries, 0);
}

#[test]
fn scale_to_zero_rejects_tampered_manifest_and_traversal() {
    let dir = tempfile::tempdir().expect("tempdir");
    assert!(ScaleToZeroGateway::new("../escape", 60, 0, 2, dir.path(), 0).is_err());

    let gw = with_manifest_keys(
        ScaleToZeroGateway::new("wh-tamper", 10, 0, 2, dir.path(), 0).expect("gw"),
    );
    gw.register_ptx_entry(".entry scan() {}", "sm_90", 2048);
    let rep = gw.tick_idle(10_000).expect("suspend");
    assert!(rep.suspended);

    // Tamper with a manifest entry on disk.
    let path = gw.manifest_path();
    let raw = fs::read_to_string(&path).expect("read manifest");
    let tampered = raw.replace("2048", "9999");
    fs::write(&path, tampered).expect("write tampered");

    assert!(gw.handle_incoming_query(20_000).is_err());
    assert_eq!(gw.phase(), WarehousePhase::Suspended);
    assert_eq!(gw.current_replicas(), 0);
}

#[test]
fn scale_to_zero_concurrent_queries_wake_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = Arc::new(ScaleToZeroGateway::new("wh-race", 5, 0, 4, dir.path(), 0).expect("gw"));
    gw.register_ptx_entry(".entry agg() {}", "sm_90", 1024);
    assert!(gw.tick_idle(5_000).expect("suspend").suspended);

    let handles: Vec<_> = (0..4)
        .map(|_| {
            let gw = Arc::clone(&gw);
            thread::spawn(move || gw.handle_incoming_query(10_000).expect("query"))
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();

    assert_eq!(results.iter().filter(|r| r.was_suspended).count(), 1);
    assert!(results.iter().all(|r| r.phase == WarehousePhase::Running));
}

#[test]
fn scale_to_zero_respects_nonzero_min_replicas() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-always-on", 1, 2, 4, dir.path(), 0).expect("gw");
    let rep = gw.tick_idle(60_000).expect("tick");
    assert!(!rep.suspended);
    assert_eq!(gw.current_replicas(), 2);
}

#[test]
fn byoc_heartbeat_rejects_pii_and_extra_fields() {
    let valid = ByocHeartbeatPayload {
        cluster_id_hash: anonymize_identifier("cluster-prod-us-east-1"),
        operator_version: "1.0.0".to_string(),
        health_status: HealthStatus::Healthy,
        active_gpu_workers: 8,
        gpu_hours_used_epoch: 12.5,
        entitlement: LicenseEntitlement::CommercialSigned,
        timestamp_ms: 1_700_000_000_000,
    };
    let json = serde_json::to_string(&valid).expect("serialize heartbeat");
    assert_eq!(
        validate_heartbeat_json(&json).expect("valid heartbeat"),
        valid
    );

    for forbidden in [
        r#","query_sql":"SELECT ssn FROM patients""#,
        r#","customer_email":"alice@example.com""#,
        r#","aws_secret_key":"AKIAEXAMPLE""#,
        r#","audit_payload":{"rows":42}"#,
    ] {
        let mut bad = json.clone();
        bad.pop(); // remove trailing '}'
        bad.push_str(forbidden);
        bad.push('}');
        assert!(
            validate_heartbeat_json(&bad).is_err(),
            "heartbeat must reject forbidden field: {forbidden}"
        );
    }

    // Plaintext cluster identifier instead of SHA-256 hash rejected.
    let mut plaintext = valid.clone();
    plaintext.cluster_id_hash = "customer-acme-prod".to_string();
    assert!(plaintext.validate().is_err());

    // Negative GPU hours rejected.
    let mut neg = valid;
    neg.gpu_hours_used_epoch = -0.1;
    assert!(neg.validate().is_err());
}

#[test]
fn offline_license_verification_valid_expired_and_tampered() {
    let seed = [0x42u8; 32];
    let verify_key = derive_license_verifying_key(&seed).expect("derive ed25519 public key");
    let unsigned = OfflineLicenseCert {
        license_id: "lic-2026-001".to_string(),
        entitlement: LicenseEntitlement::AirGappedOffline,
        customer_id_hash: anonymize_identifier("acme-bank-prod"),
        max_gpus: 64,
        issued_at_ms: 1_000,
        expires_at_ms: 10_000,
        signature_hex: String::new(),
    };
    let cert = sign_offline_license(unsigned, &seed).expect("sign cert");

    // Valid window
    assert_eq!(
        verify_offline_license(&cert, &verify_key, 5_000).expect("verify valid"),
        LicenseEntitlement::AirGappedOffline
    );
    // Boundary timestamps: half-open [issued_at_ms, expires_at_ms)
    assert_eq!(
        verify_offline_license(&cert, &verify_key, 1_000).expect("valid at issued_at"),
        LicenseEntitlement::AirGappedOffline
    );
    assert_eq!(
        verify_offline_license(&cert, &verify_key, 9_999).expect("valid just before expires_at"),
        LicenseEntitlement::AirGappedOffline
    );

    // Expired (>= expires_at_ms) & not-yet-valid (< issued_at_ms)
    assert!(verify_offline_license(&cert, &verify_key, 10_000).is_err());
    assert!(verify_offline_license(&cert, &verify_key, 10_001).is_err());
    assert!(verify_offline_license(&cert, &verify_key, 999).is_err());

    // Wrong key, seed instead of public key, & empty key
    let other_pk = derive_license_verifying_key(&[0x99u8; 32]).unwrap();
    assert!(verify_offline_license(&cert, &other_pk, 5_000).is_err());
    assert!(verify_offline_license(&cert, b"wrong-key", 5_000).is_err());
    assert!(verify_offline_license(&cert, b"", 5_000).is_err());

    // Tampered fields
    let mut tampered_gpus = cert.clone();
    tampered_gpus.max_gpus = 512;
    assert!(verify_offline_license(&tampered_gpus, &verify_key, 5_000).is_err());

    let mut tampered_ent = cert.clone();
    tampered_ent.entitlement = LicenseEntitlement::CommercialSigned;
    assert!(verify_offline_license(&tampered_ent, &verify_key, 5_000).is_err());

    let mut tampered_exp = cert.clone();
    tampered_exp.expires_at_ms = 99_999;
    assert!(verify_offline_license(&tampered_exp, &verify_key, 5_000).is_err());

    let mut tampered_sig = cert;
    tampered_sig.signature_hex = "00".repeat(64);
    assert!(verify_offline_license(&tampered_sig, &verify_key, 5_000).is_err());
}

#[test]
fn warehouse_reconciler_no_premature_zero_and_resuming_converges() {
    let mut wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("bi-active"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".to_string(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![],
        },
        status: BoltWarehouseStatus {
            phase: WarehousePhase::Running,
            current_replicas: 2,
            last_query_ms: 10_000,
            active_queries: 0,
            ptx_cache_path: None,
            observed_generation: None,
        },
    };

    // Idle 4s < 60s with desired 0 must NOT scale to 0 prematurely.
    let actions = reconcile_warehouse(&wh, 0, 14_000).unwrap();
    assert_eq!(
        actions,
        vec![ReconcileAction::NoOp {
            resource: "BoltWarehouse/bi-active".to_string(),
        }]
    );

    // Warehouse in Resuming at target replicas transitions to Running instead of sticking.
    wh.status.phase = WarehousePhase::Resuming;
    let resume_done = reconcile_warehouse(&wh, 2, 14_000).unwrap();
    assert!(
        resume_done.contains(&ReconcileAction::TransitionWarehousePhase {
            warehouse: "bi-active".to_string(),
            from: WarehousePhase::Resuming,
            to: WarehousePhase::Running,
        })
    );

    // max_replicas == 0 is rejected.
    wh.spec.max_replicas = 0;
    assert!(wh.validate().is_err());

    // Plaintext customer_id_hash in offline license is rejected at both signing and verification.
    let seed = [0x42u8; 32];
    let verify_key = derive_license_verifying_key(&seed).unwrap();
    let bad_cert = OfflineLicenseCert {
        license_id: "lic-bad".into(),
        entitlement: LicenseEntitlement::AirGappedOffline,
        customer_id_hash: "plaintext-customer@acme.com".into(),
        max_gpus: 4,
        issued_at_ms: 1_000,
        expires_at_ms: 10_000,
        signature_hex: String::new(),
    };
    assert!(sign_offline_license(bad_cert.clone(), &seed).is_err());
    assert!(verify_offline_license(&bad_cert, &verify_key, 5_000).is_err());
    // Wrong-length (<32 or >32 byte) Ed25519 keys are rejected.
    assert!(derive_license_verifying_key(b"short").is_err());
    assert!(sign_offline_license(bad_cert.clone(), b"short").is_err());
    assert!(verify_offline_license(&bad_cert, b"short", 5_000).is_err());
    assert!(verify_offline_license(&bad_cert, &[b'k'; 31], 5_000).is_err());
}

#[test]
fn crd_validation_reconciler_edge_cases_cold_resume_and_byoc_constraints() {
    // 1. Reconcile cluster: order-insensitive nvme_scratch_mounts and disabled Multus omits attachment.
    let mut cluster = sample_cluster();
    cluster.spec.nvme_scratch_mounts.push(NvmeScratchMount {
        mount_path: "/mnt/nvme-raid1".to_string(),
        size_gib: 1024,
        raid_level: None,
    });
    cluster.spec.ucx_rdma_multus_enabled = false;
    cluster.status = BoltClusterStatus {
        phase: ClusterPhase::Ready,
        ready_coordinators: 3,
        pool_replicas: BTreeMap::from([
            ("h100-pool".to_string(), 4),
            ("l40s-burst".to_string(), 2),
            ("mi300x-lab".to_string(), 1),
        ]),
        observed_worker_pools: observed_pools(&cluster),
        // Reversed order of identical mounts must NOT trigger ConfigureNvmeScratch.
        configured_nvme_mounts: cluster
            .spec
            .nvme_scratch_mounts
            .iter()
            .rev()
            .cloned()
            .collect(),
        gds_host_driver_mounted: true,
        ucx_rdma_multus_attached: true,
        multus_network_attachment: Some("bolt-system/rdma-sriov".to_string()),
        observed_generation: None,
    };
    let actions = reconcile_cluster(&cluster).unwrap();
    assert_eq!(
        actions,
        vec![ReconcileAction::ConfigureUcxRdmaMultus {
            enabled: false,
            network_attachment: None,
        }]
    );

    // 2. CRD validate(): api_version, namespace, duplicate/excess device_ids, vram_share_percent == 0, URI schemes/SSRF.
    let mut bad_ver = sample_cluster();
    bad_ver.api_version = "bolt.craton.io/v0".into();
    assert!(bad_ver.validate().is_err());

    let mut bad_ns = sample_cluster();
    bad_ns.metadata.namespace.clear();
    assert!(bad_ns.validate().is_err());

    let mut dup_dev = sample_cluster();
    dup_dev.spec.worker_pools[0].device_ids = vec![DeviceId(0), DeviceId(0)];
    assert!(dup_dev.validate().is_err());

    let mut excess_dev = sample_cluster();
    excess_dev.spec.worker_pools[1].gpus_per_node = 1;
    excess_dev.spec.worker_pools[1].device_ids = vec![DeviceId(0), DeviceId(1)];
    assert!(excess_dev.validate().is_err());

    let mut bad_wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("wh-test"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".into(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![ResourcePoolMapping {
                pool_name: "zero".into(),
                worker_pool: "h100-pool".into(),
                vram_share_percent: 0,
                max_concurrency: 4,
                execution_tier: ExecutionTier::Gpu,
            }],
        },
        status: BoltWarehouseStatus::default(),
    };
    assert!(bad_wh.validate().is_err());
    bad_wh.spec.resource_pools[0].vram_share_percent = 50;

    // 3. Warehouse Suspending & Resuming with clamped == 0 and idle_ms < threshold never wedge.
    bad_wh.status.phase = WarehousePhase::Suspending;
    bad_wh.status.current_replicas = 1;
    bad_wh.status.last_query_ms = 10_000;
    let fin_susp = reconcile_warehouse(&bad_wh, 0, 12_000).unwrap();
    assert!(
        fin_susp.contains(&ReconcileAction::TransitionWarehousePhase {
            warehouse: "wh-test".into(),
            from: WarehousePhase::Suspending,
            to: WarehousePhase::Suspended,
        })
    );

    bad_wh.status.phase = WarehousePhase::Resuming;
    bad_wh.status.current_replicas = 0;
    let fin_res = reconcile_warehouse(&bad_wh, 0, 12_000).unwrap();
    assert!(
        fin_res.contains(&ReconcileAction::TransitionWarehousePhase {
            warehouse: "wh-test".into(),
            from: WarehousePhase::Resuming,
            to: WarehousePhase::Running,
        })
    );

    // 4. CatalogBinding rejects disallowed schemes and link-local metadata IP, accepts s3:// / gs://.
    let mut binding = catalog_binding("cat", CatalogKind::Polaris, "file:///etc/passwd");
    assert!(binding.validate().is_err());
    binding.spec.endpoint_uri = "http://169.254.169.254/latest/meta-data/".into();
    assert!(binding.validate().is_err());
    binding.spec.endpoint_uri = "s3://lakehouse-bucket/catalog".into();
    assert!(binding.validate().is_ok());

    // 5. ScaleToZeroGateway rejects idle_suspend_seconds == 0 and cold-resumes on missing manifest.
    let dir = tempfile::tempdir().unwrap();
    assert!(ScaleToZeroGateway::new("wh-zero", 0, 0, 2, dir.path(), 0).is_err());
    let gw = ScaleToZeroGateway::new("wh-cold", 5, 0, 2, dir.path(), 0).unwrap();
    gw.register_ptx_entry(".entry k() {}", "sm_90", 512);
    assert!(gw.tick_idle(5_000).unwrap().suspended);
    fs::remove_file(gw.manifest_path()).unwrap();
    let cold = gw.handle_incoming_query(6_000).unwrap();
    assert!(cold.was_suspended);
    assert_eq!(cold.phase, WarehousePhase::Running);
    assert_eq!(cold.restored_entries, 0);

    // 6. BYOC operator_version charset/length validation and sign_offline_license bounds.
    let mut hb = ByocHeartbeatPayload {
        cluster_id_hash: anonymize_identifier("cluster-1"),
        operator_version: "1.0.0 user=alice@acme.com".into(),
        health_status: HealthStatus::Healthy,
        active_gpu_workers: 1,
        gpu_hours_used_epoch: 1.0,
        entitlement: LicenseEntitlement::CommercialSigned,
        timestamp_ms: 1,
    };
    assert!(hb.validate().is_err());
    hb.operator_version = "1".repeat(33);
    assert!(hb.validate().is_err());
    hb.operator_version = "1.2.3-rc.1+build.4".into();
    assert!(hb.validate().is_ok());

    let seed = [0x42u8; 32];
    let zero_gpu = OfflineLicenseCert {
        license_id: "lic-1".into(),
        entitlement: LicenseEntitlement::AirGappedOffline,
        customer_id_hash: anonymize_identifier("cust"),
        max_gpus: 0,
        issued_at_ms: 1_000,
        expires_at_ms: 2_000,
        signature_hex: String::new(),
    };
    assert!(sign_offline_license(zero_gpu, &seed).is_err());
    let bad_window = OfflineLicenseCert {
        license_id: "lic-2".into(),
        entitlement: LicenseEntitlement::AirGappedOffline,
        customer_id_hash: anonymize_identifier("cust"),
        max_gpus: 4,
        issued_at_ms: 2_000,
        expires_at_ms: 2_000,
        signature_hex: String::new(),
    };
    assert!(sign_offline_license(bad_window, &seed).is_err());
}

#[test]
fn warehouse_rejects_zero_idle_suspend_and_catalog_blocks_ssrf_variants() {
    let mut wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("wh-zero-idle"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".into(),
            min_replicas: 0,
            max_replicas: 2,
            idle_suspend_seconds: 0,
            resource_pools: vec![],
        },
        status: BoltWarehouseStatus::default(),
    };
    assert!(wh.validate().is_err());
    wh.spec.idle_suspend_seconds = 1;
    assert!(wh.validate().is_ok());

    let blocked = [
        "http://[::1]/meta",
        "http://[::]/meta",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[::ffff:127.0.0.1]:8080/admin",
        "http://[fe80::1]/meta",
        "http://[fd00::1]/internal",
        "http://[fc00::1]/internal",
        "http://2852039166/latest/meta-data/",
        "http://0xa9fea9fe/latest/meta-data/",
        "http://0251.0376.0251.0376/latest/meta-data/",
        "http://169.254.43518/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://metadata.google.internal./computeMetadata/v1/",
        "http://metadata/computeMetadata/v1/",
    ];
    for uri in blocked {
        let binding = catalog_binding("cat-ssrf", CatalogKind::Polaris, uri);
        assert!(
            binding.validate().is_err(),
            "expected SSRF URI to be rejected: {uri}"
        );
    }

    let ok_binding = catalog_binding(
        "cat-ok",
        CatalogKind::Polaris,
        "https://catalog.example.com/v1",
    );
    assert!(ok_binding.validate().is_ok());
}

#[test]
fn concurrent_ptx_entry_is_preserved_across_tick_idle() {
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };

    let dir = tempfile::tempdir().unwrap();
    let gw = Arc::new(ScaleToZeroGateway::new("wh-conc", 5, 0, 2, dir.path(), 0).unwrap());
    // Seed enough entries so manifest serialization + fsync creates a real window while Suspending.
    for i in 0..2_000 {
        gw.register_ptx_entry(&format!(".entry k{i}() {{}}"), "sm_90", 128);
    }

    let gw_writer = Arc::clone(&gw);
    let inserted = Arc::new(AtomicBool::new(false));
    let inserted_flag = Arc::clone(&inserted);

    let handle = std::thread::spawn(move || {
        while gw_writer.phase() == WarehousePhase::Running {
            std::thread::yield_now();
        }
        gw_writer.register_ptx_entry(".entry concurrent_new() {}", "sm_90", 256);
        inserted_flag.store(true, Ordering::Release);
    });

    let report = gw.tick_idle(5_000).unwrap();
    assert!(report.suspended);
    assert_eq!(report.flushed_entries, 2_000);
    handle.join().unwrap();

    if inserted.load(Ordering::Acquire) {
        // Entry registered after the snapshot must not have been wiped by tick_idle.
        assert_eq!(gw.cached_entry_count(), 1);
    }
}

#[test]
fn wave4b_ssrf_bypasses_and_crd_validation_hardening() {
    // 1. New SSRF bypass variants blocked on BoltCatalogBinding.
    let new_blocked = [
        "http://localhost:8080/api",
        "http://localhost./",
        "http://LOCALHOST/admin",
        "http://sub.localhost/api",
        "http://[::127.0.0.1]/",
        "http://[::169.254.169.254]/latest/meta-data/",
        "http://[fe80::1%25eth0]/",
        "http://169.254.169.254\\latest",
        "http://100.100.100.200/latest/meta-data/",
        "http://100.64.0.1/internal",
        "http://[::ffff:100.100.100.200]/latest",
        "http://[::1/unclosed",
        "http:///missing-host",
        "no-scheme.example.com/api",
    ];
    for uri in new_blocked {
        let binding = catalog_binding("cat-ssrf-w4b", CatalogKind::Unity, uri);
        assert!(
            binding.validate().is_err(),
            "expected URI to be rejected: {uri}"
        );
    }

    // gs:// scheme is allowed.
    let gs_binding = catalog_binding(
        "cat-gs",
        CatalogKind::GlueLakeFormation,
        "gs://my-lakehouse/catalog",
    );
    assert!(gs_binding.validate().is_ok());

    // 2. Mismatched kind and DNS-1123 metadata name/namespace rejections across all 4 CRDs.
    let mut bad_cluster = sample_cluster();
    bad_cluster.kind = "BoltWarehouse".into();
    assert!(bad_cluster.validate().is_err());

    for bad_name in [
        "../escape",
        "UpperCase",
        "-leading-dash",
        "trailing-",
        "a_b",
    ] {
        let mut c = sample_cluster();
        c.metadata.name = bad_name.into();
        assert!(
            c.validate().is_err(),
            "expected bad name rejected: {bad_name}"
        );
        let mut c_ns = sample_cluster();
        c_ns.metadata.namespace = bad_name.into();
        assert!(
            c_ns.validate().is_err(),
            "expected bad ns rejected: {bad_name}"
        );
    }

    let mut bad_wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "WrongKind".to_string(),
        metadata: meta("wh-valid"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".into(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![],
        },
        status: BoltWarehouseStatus::default(),
    };
    assert!(bad_wh.validate().is_err());
    bad_wh.kind = "BoltWarehouse".into();
    bad_wh.spec.cluster_ref.clear();
    assert!(bad_wh.validate().is_err());
    bad_wh.spec.cluster_ref = "prod".into();
    bad_wh.spec.resource_pools = vec![ResourcePoolMapping {
        pool_name: String::new(),
        worker_pool: "h100".into(),
        vram_share_percent: 50,
        max_concurrency: 4,
        execution_tier: ExecutionTier::Gpu,
    }];
    assert!(bad_wh.validate().is_err());
    bad_wh.spec.resource_pools[0].pool_name = "rt".into();
    bad_wh.spec.resource_pools[0].max_concurrency = 0;
    assert!(bad_wh.validate().is_err());
    bad_wh.spec.resource_pools[0].max_concurrency = 4;
    let dup_rp = bad_wh.spec.resource_pools[0].clone();
    bad_wh.spec.resource_pools.push(dup_rp);
    assert!(bad_wh.validate().is_err());

    let mut bad_binding = gs_binding;
    bad_binding.kind = "BoltCluster".into();
    assert!(bad_binding.validate().is_err());

    // 3. BoltCluster::validate edge cases: NVMe traversal, empty/dup mounts, multus, gpus_per_node, even coordinators.
    for bad_mount in ["relative/nvme", "/mnt/../etc/passwd", "/mnt/a\\b"] {
        let mut c = sample_cluster();
        c.spec.nvme_scratch_mounts[0].mount_path = bad_mount.into();
        assert!(
            c.validate().is_err(),
            "expected bad mount rejected: {bad_mount}"
        );
    }
    let mut zero_mount = sample_cluster();
    zero_mount.spec.nvme_scratch_mounts[0].size_gib = 0;
    assert!(zero_mount.validate().is_err());
    let mut dup_mount = sample_cluster();
    let cloned_mount = dup_mount.spec.nvme_scratch_mounts[0].clone();
    dup_mount.spec.nvme_scratch_mounts.push(cloned_mount);
    assert!(dup_mount.validate().is_err());

    let mut missing_multus = sample_cluster();
    missing_multus.spec.ucx_rdma_multus_enabled = true;
    missing_multus.spec.multus_network_attachment = None;
    assert!(missing_multus.validate().is_err());

    let mut zero_gpu = sample_cluster();
    zero_gpu.spec.worker_pools[0].gpus_per_node = 0;
    assert!(zero_gpu.validate().is_err());

    let mut empty_pool = sample_cluster();
    empty_pool.spec.worker_pools[0].name = "   ".into();
    assert!(empty_pool.validate().is_err());

    let mut even_coord = sample_cluster();
    even_coord.spec.coordinator_replicas = 2;
    assert!(even_coord.validate().is_err());

    // 4. BoltSecurityPolicy::validate: wrong kind, empty cluster_ref, empty row_filters, empty column_masks.
    let base_policy = BoltSecurityPolicy {
        api_version: API_VERSION.to_string(),
        kind: "BoltSecurityPolicy".to_string(),
        metadata: meta("sec-pol"),
        spec: BoltSecurityPolicySpec {
            cluster_ref: "prod".into(),
            rbac_enabled: true,
            allowed_principals: vec![],
            row_filters: vec![RowFilterRule {
                table_pattern: "db.*".into(),
                predicate: "tenant = 1".into(),
            }],
            column_masks: vec![ColumnMaskRule {
                table_pattern: "db.*".into(),
                column: "ssn".into(),
                mask_fn: "HASH".into(),
            }],
            encryption_at_rest: true,
            audit_fail_closed: true,
            fips_required: false,
        },
    };
    let mut p = base_policy.clone();
    p.kind = "Wrong".into();
    assert!(p.validate().is_err());
    let mut p = base_policy.clone();
    p.spec.cluster_ref.clear();
    assert!(p.validate().is_err());
    let mut p = base_policy.clone();
    p.spec.row_filters[0].predicate.clear();
    assert!(p.validate().is_err());
    let mut p = base_policy;
    p.spec.column_masks[0].column.clear();
    assert!(p.validate().is_err());

    // 5. reconcile_warehouse branches: Suspending->Running scaling + RestorePtxCache, Resuming scale, Running scale.
    let mut wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("wh-reconcile"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".into(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![],
        },
        status: BoltWarehouseStatus {
            phase: WarehousePhase::Suspending,
            current_replicas: 1,
            last_query_ms: 10_000,
            active_queries: 0,
            ptx_cache_path: None,
            observed_generation: None,
        },
    };
    let susp_abort = reconcile_warehouse(&wh, 3, 12_000).unwrap();
    assert!(susp_abort.contains(&ReconcileAction::ScaleWarehouse {
        warehouse: "wh-reconcile".into(),
        from: 1,
        to: 3,
    }));
    assert!(susp_abort.contains(&ReconcileAction::RestorePtxCache {
        warehouse: "wh-reconcile".into(),
    }));
    wh.status.phase = WarehousePhase::Resuming;
    let res_scale = reconcile_warehouse(&wh, 3, 12_000).unwrap();
    assert!(res_scale.contains(&ReconcileAction::ScaleWarehouse {
        warehouse: "wh-reconcile".into(),
        from: 1,
        to: 3,
    }));
    wh.status.phase = WarehousePhase::Running;
    let run_scale = reconcile_warehouse(&wh, 3, 12_000).unwrap();
    assert_eq!(
        run_scale,
        vec![ReconcileAction::ScaleWarehouse {
            warehouse: "wh-reconcile".into(),
            from: 1,
            to: 3,
        }]
    );
}

#[test]
fn wave4b_scale_to_zero_manifest_tamper_eviction_and_suspending_query() {
    let dir = tempfile::tempdir().unwrap();

    // Constructor validation + getters + multi-replica GpuDistributed tier.
    assert!(ScaleToZeroGateway::new("wh-bad", 10, 0, 0, dir.path(), 0).is_err());
    assert!(ScaleToZeroGateway::new("wh-bad", 10, 5, 2, dir.path(), 0).is_err());
    let always_on = ScaleToZeroGateway::new("wh-dist", 30, 2, 4, dir.path(), 100).unwrap();
    assert_eq!(always_on.warehouse(), "wh-dist");
    assert_eq!(always_on.idle_suspend_seconds(), 30);
    assert_eq!(always_on.max_replicas(), 4);
    assert_eq!(always_on.last_query_ms(), 100);
    let q = always_on.handle_incoming_query(200).unwrap();
    assert_eq!(q.execution_tier, ExecutionTier::GpuDistributed);
    assert_eq!(always_on.last_query_ms(), 200);

    // MAX_HOT_PTX_ENTRIES cap (10_000) evicts oldest entries.
    let gw = ScaleToZeroGateway::new("wh-cap", 10, 0, 2, dir.path(), 0).unwrap();
    for i in 0..10_005 {
        gw.register_ptx_entry(&format!(".entry k{i}() {{}}"), "sm_90", 64);
    }
    assert_eq!(gw.cached_entry_count(), 10_000);

    // saved_at_ms tampering fails integrity verification.
    let gw_ts =
        with_manifest_keys(ScaleToZeroGateway::new("wh-ts", 10, 0, 2, dir.path(), 0).unwrap());
    gw_ts.register_ptx_entry(".entry ts() {}", "sm_90", 128);
    assert!(gw_ts.tick_idle(10_000).unwrap().suspended);
    let ts_path = gw_ts.manifest_path();
    let raw = fs::read_to_string(&ts_path).unwrap();
    let tampered_ts = raw.replace("10000", "99999");
    assert_ne!(raw, tampered_ts);
    fs::write(&ts_path, tampered_ts).unwrap();
    assert!(gw_ts.handle_incoming_query(20_000).is_err());
    assert_eq!(gw_ts.phase(), WarehousePhase::Suspended);

    // Warehouse mismatch in manifest fails verification.
    let gw_other = ScaleToZeroGateway::new("wh-other", 10, 0, 2, dir.path(), 0).unwrap();
    gw_other.register_ptx_entry(".entry o() {}", "sm_90", 128);
    assert!(gw_other.tick_idle(10_000).unwrap().suspended);
    fs::copy(gw_other.manifest_path(), &ts_path).unwrap();
    assert!(gw_ts.handle_incoming_query(25_000).is_err());

    // Corrupt JSON manifest is set aside and the warehouse cold starts.
    fs::write(&ts_path, b"{not valid json").unwrap();
    let cold = gw_ts.handle_incoming_query(26_000).unwrap();
    assert_eq!(cold.restored_entries, 0);

    // tick_idle rolls back phase on disk I/O error (cache_dir is a regular file).
    let file_path = dir.path().join("not-a-dir");
    fs::write(&file_path, b"blocker").unwrap();
    let gw_io = ScaleToZeroGateway::new("wh-io", 5, 0, 2, &file_path, 0).unwrap();
    assert!(gw_io.tick_idle(5_000).is_err());
    assert_eq!(gw_io.phase(), WarehousePhase::Running);

    // handle_incoming_query arriving while Suspending waits on condvar and then resumes cleanly.
    let gw_susp = Arc::new(ScaleToZeroGateway::new("wh-susp-q", 5, 0, 2, dir.path(), 0).unwrap());
    for i in 0..2_000 {
        gw_susp.register_ptx_entry(&format!(".entry s{i}() {{}}"), "sm_90", 128);
    }
    let gw_q = Arc::clone(&gw_susp);
    let q_handle = thread::spawn(move || {
        while gw_q.phase() == WarehousePhase::Running {
            thread::yield_now();
        }
        gw_q.handle_incoming_query(6_000).unwrap()
    });
    assert!(gw_susp.tick_idle(5_000).unwrap().suspended);
    let meta = q_handle.join().unwrap();
    assert!(meta.was_suspended);
    assert_eq!(meta.phase, WarehousePhase::Running);
    assert_eq!(meta.restored_entries, 2_000);
}

#[test]
fn wave4b_byoc_nan_inf_and_malformed_signature() {
    let base = ByocHeartbeatPayload {
        cluster_id_hash: anonymize_identifier("cluster-w4b"),
        operator_version: "1.0.0".into(),
        health_status: HealthStatus::Degraded,
        active_gpu_workers: 2,
        gpu_hours_used_epoch: 1.0,
        entitlement: LicenseEntitlement::NonProductionBsl,
        timestamp_ms: 100,
    };
    for bad_hours in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let mut hb = base.clone();
        hb.gpu_hours_used_epoch = bad_hours;
        assert!(hb.validate().is_err(), "expected rejection for {bad_hours}");
    }

    let seed = [0x42u8; 32];
    let verify_key = derive_license_verifying_key(&seed).unwrap();
    let mut cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-bsl-1".into(),
            entitlement: LicenseEntitlement::NonProductionBsl,
            customer_id_hash: anonymize_identifier("cust-bsl"),
            max_gpus: 8,
            issued_at_ms: 1_000,
            expires_at_ms: 5_000,
            signature_hex: String::new(),
        },
        &seed,
    )
    .unwrap();
    assert_eq!(
        verify_offline_license(&cert, &verify_key, 2_000).unwrap(),
        LicenseEntitlement::NonProductionBsl
    );

    // Malformed hex signature & wrong-length signature rejected.
    cert.signature_hex = "not-valid-hex!".into();
    assert!(verify_offline_license(&cert, &verify_key, 2_000).is_err());
    cert.signature_hex = "00".repeat(32);
    assert!(verify_offline_license(&cert, &verify_key, 2_000).is_err());

    // Additional verify_offline_license edge cases.
    let mut empty_id = cert.clone();
    empty_id.license_id.clear();
    assert!(verify_offline_license(&empty_id, &verify_key, 2_000).is_err());

    let mut zero_gpus = cert.clone();
    zero_gpus.max_gpus = 0;
    assert!(verify_offline_license(&zero_gpus, &verify_key, 2_000).is_err());

    let mut bad_win = cert;
    bad_win.expires_at_ms = bad_win.issued_at_ms;
    assert!(verify_offline_license(&bad_win, &verify_key, 2_000).is_err());

    // Strict SSRF policy rejects RFC 1918 private IPs when allow_private == false.
    for private_uri in [
        "https://10.0.0.1/catalog",
        "https://172.16.0.5/catalog",
        "https://192.168.1.10/catalog",
        "https://[::ffff:10.0.0.1]/catalog",
    ] {
        let binding = catalog_binding("strict-priv", CatalogKind::Polaris, private_uri);
        assert!(
            binding.validate().is_err(),
            "expected default validate() to reject private IP {private_uri}"
        );
        assert!(
            binding.validate_with_policy(true).is_ok(),
            "expected allow_private = true to accept {private_uri}"
        );
    }
}

#[test]
fn ssrf_blocks_zero_net_nat64_multicast_ipv6_trailing_and_root_nvme_mount() {
    let extra_blocked = [
        "http://0.0.0.1/admin",
        "http://0.1.2.3/meta",
        "http://224.0.0.1/mcast",
        "http://255.255.255.255/bcast",
        "http://[64:ff9b::169.254.169.254]/latest/meta-data/",
        "http://[64:ff9b::a9fe:a9fe]/latest/meta-data/",
        "http://[ff02::1]/mcast",
        "http://[2001:db8::1]evil.com/api",
        "http://[2001:db8::1]:notaport/api",
        "http://[2001:db8::1]:0/api",
    ];
    for uri in extra_blocked {
        let binding = catalog_binding("ssrf-extra", CatalogKind::Polaris, uri);
        assert!(
            binding.validate().is_err(),
            "expected SSRF/malformed URI rejected: {uri}"
        );
    }

    // Valid public IPv6 literal with port is still accepted.
    let ok_v6 = catalog_binding(
        "v6-ok",
        CatalogKind::Polaris,
        "https://[2606:4700:4700::1111]:8443/v1",
    );
    assert!(ok_v6.validate().is_ok());

    // Root mount, NUL byte, and trailing-slash duplicate NVMe mounts are rejected.
    for bad_mount in ["/", "///", "/mnt/nvme\0evil"] {
        let mut c = sample_cluster();
        c.spec.nvme_scratch_mounts[0].mount_path = bad_mount.into();
        assert!(
            c.validate().is_err(),
            "expected invalid NVMe mount rejected: {bad_mount:?}"
        );
    }
    let mut dup_slash = sample_cluster();
    dup_slash.spec.nvme_scratch_mounts.push(NvmeScratchMount {
        mount_path: "/mnt/nvme-raid0/".to_string(),
        size_gib: 1024,
        raid_level: None,
    });
    assert!(dup_slash.validate().is_err());
}

#[test]
fn validate_resolved_ips_blocks_ssrf_and_allows_public_ips() {
    use std::net::IpAddr;

    // Empty resolution set is rejected.
    assert!(craton_operator::validate_resolved_ips(&[]).is_err());

    // Public IPv4 and IPv6 addresses are allowed.
    let public_v4: IpAddr = "93.184.216.34".parse().unwrap();
    let public_v6: IpAddr = "2001:4860:4860::8888".parse().unwrap();
    assert!(craton_operator::validate_resolved_ips(&[public_v4, public_v6]).is_ok());

    // Loopback, link-local metadata, and NAT64 IPv6 wrapping blocked IPv4 are rejected,
    // even when mixed with a valid public IP.
    for blocked_str in [
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "64:ff9b::169.254.169.254",
        "64:ff9b::127.0.0.1",
        "::ffff:169.254.169.254",
    ] {
        let blocked: IpAddr = blocked_str.parse().unwrap();
        assert!(
            craton_operator::validate_resolved_ips(&[blocked]).is_err(),
            "expected blocked IP rejected: {blocked_str}"
        );
        assert!(
            craton_operator::validate_resolved_ips(&[public_v4, blocked]).is_err(),
            "expected mixed public + blocked IP rejected: {blocked_str}"
        );
    }
}

#[test]
fn export_crd_manifests_generates_valid_v1_openapi_schemas_for_all_four_crds() {
    let manifests = export_crd_manifests();
    assert_eq!(manifests.len(), 4);

    let expected_kinds = [
        ("BoltCluster", "boltclusters.bolt.craton.io"),
        ("BoltWarehouse", "boltwarehouses.bolt.craton.io"),
        ("BoltCatalogBinding", "boltcatalogbindings.bolt.craton.io"),
        ("BoltSecurityPolicy", "boltsecuritypolicies.bolt.craton.io"),
    ];

    for (manifest, (expected_kind, expected_meta_name)) in manifests.iter().zip(expected_kinds) {
        assert_eq!(manifest["apiVersion"], "apiextensions.k8s.io/v1");
        assert_eq!(manifest["kind"], "CustomResourceDefinition");
        assert_eq!(manifest["metadata"]["name"], expected_meta_name);
        assert_eq!(manifest["spec"]["group"], "bolt.craton.io");
        assert_eq!(manifest["spec"]["scope"], "Namespaced");
        assert_eq!(manifest["spec"]["names"]["kind"], expected_kind);

        let versions = manifest["spec"]["versions"]
            .as_array()
            .expect("versions must be an array");
        assert!(!versions.is_empty());
        assert_eq!(versions[0]["name"], "v1alpha1");
        assert_eq!(versions[0]["served"], true);
        assert_eq!(versions[0]["storage"], true);

        let spec_props = versions[0]["schema"]["openAPIV3Schema"]["properties"]["spec"]
            ["properties"]
            .as_object()
            .expect("openAPIV3Schema.properties.spec.properties must be a non-empty object");
        assert!(
            !spec_props.is_empty(),
            "expected non-empty spec properties for {expected_kind}"
        );
    }
}

#[test]
fn offline_license_crl_verification_and_pre_expiry_warnings() {
    const MS_PER_DAY: u64 = 86_400_000;
    let seed = [0x55u8; 32];
    let verify_key = derive_license_verifying_key(&seed).expect("derive verifying key");
    let verifier = OfflineLicenseVerifier::new(&verify_key).expect("construct verifier");

    let issued_at = 1_700_000_000_000u64;
    let expires_at = issued_at + 60 * MS_PER_DAY;
    let cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-2026-active".to_string(),
            entitlement: LicenseEntitlement::AirGappedOffline,
            customer_id_hash: anonymize_identifier("enterprise-customer-1"),
            max_gpus: 32,
            issued_at_ms: issued_at,
            expires_at_ms: expires_at,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign cert");

    // Valid CRL revoking a different license passes.
    let valid_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-license-ca".to_string(),
            issued_at_unix_ms: issued_at + MS_PER_DAY,
            revoked_license_ids: vec!["lic-2025-old".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign valid CRL");
    verify_crl(&valid_crl, &verify_key).expect("verify valid CRL");
    verifier
        .verify_with_crl(&cert, &valid_crl, issued_at + 10 * MS_PER_DAY)
        .expect("unrevoked license must pass");

    // Revoked license is rejected.
    let revoking_crl = sign_crl(
        LicenseRevocationList {
            issuer: "craton-license-ca".to_string(),
            issued_at_unix_ms: issued_at + 2 * MS_PER_DAY,
            revoked_license_ids: vec!["lic-2025-old".to_string(), "lic-2026-active".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign revoking CRL");
    assert!(
        verifier
            .verify_with_crl(&cert, &revoking_crl, issued_at + 10 * MS_PER_DAY)
            .is_err(),
        "revoked license must be rejected"
    );

    // Tampered CRL is rejected (both revoked list and issuer tampering).
    let mut tampered_list = valid_crl.clone();
    tampered_list
        .revoked_license_ids
        .push("lic-injected".to_string());
    assert!(verify_crl(&tampered_list, &verify_key).is_err());
    assert!(
        verifier
            .verify_with_crl(&cert, &tampered_list, issued_at + 10 * MS_PER_DAY)
            .is_err(),
        "tampered CRL must be rejected"
    );

    let mut tampered_issuer = valid_crl;
    tampered_issuer.issuer = "rogue-ca".to_string();
    assert!(verify_crl(&tampered_issuer, &verify_key).is_err());

    // Pre-expiry warning thresholds.
    // 45 days remaining with 30-day threshold -> None.
    assert_eq!(
        cert.expiry_warning_days(issued_at + 15 * MS_PER_DAY, 30),
        None
    );
    // Exactly 30 days remaining with 30-day threshold -> Some(30).
    assert_eq!(
        cert.expiry_warning_days(issued_at + 30 * MS_PER_DAY, 30),
        Some(30)
    );
    // 5 days remaining with 30-day threshold -> Some(5).
    assert_eq!(
        cert.expiry_warning_days(issued_at + 55 * MS_PER_DAY, 30),
        Some(5)
    );
    // Less than 1 day remaining -> Some(0).
    assert_eq!(cert.expiry_warning_days(expires_at - 1_000, 30), Some(0));
    // At or after expiry -> None.
    assert_eq!(cert.expiry_warning_days(expires_at, 30), None);
    assert_eq!(cert.expiry_warning_days(expires_at + MS_PER_DAY, 30), None);
}

#[test]
fn ssrf_blocks_control_chars_percent_host_translated_6to4_teredo_and_crd_status_schema() {
    use std::net::IpAddr;

    let bypasses = [
        "http://169.254.169.254\t/latest/meta-data/",
        "http://local\thost/admin",
        "http://metadata\r\n/computeMetadata/v1/",
        "http://%31%36%39.254.169.254/latest/meta-data/",
        "http://[::ffff:0:169.254.169.254]/latest/meta-data/",
        "http://[64:ff9b:1::169.254.169.254]/latest/meta-data/",
        "http://[2002:a9fe:a9fe::1]/latest/meta-data/",
        "http://[2001:0000:4136:e378:8000:63bf:5601:5601]/latest/meta-data/",
        "http://198.18.0.1/internal",
        "http://240.0.0.1/reserved",
        "http://catalog.example.com:0/v1",
        "http://catalog.example.com:notaport/v1",
        "http://catalog.example.com:80:443/v1",
        "s3://bucket\tname/path",
    ];
    for uri in bypasses {
        let binding = catalog_binding("ssrf-bypass", CatalogKind::Polaris, uri);
        assert!(
            binding.validate().is_err(),
            "expected SSRF/malformed URI rejected: {uri:?}"
        );
    }

    for ip_str in [
        "::ffff:0:169.254.169.254",
        "64:ff9b:1::169.254.169.254",
        "2002:a9fe:a9fe::1",
        "2001:0000:4136:e378:8000:63bf:5601:5601",
        "198.18.0.1",
        "240.0.0.1",
    ] {
        let ip: IpAddr = ip_str.parse().unwrap();
        assert!(
            craton_operator::validate_resolved_ips(&[ip]).is_err(),
            "expected resolved IP rejected: {ip_str}"
        );
    }

    // Valid host with explicit port remains accepted.
    let ok = catalog_binding(
        "port-ok",
        CatalogKind::Polaris,
        "https://catalog.example.com:8443/v1",
    );
    assert!(ok.validate().is_ok());

    // BoltCluster CRD status schema must include configuredNvmeMounts so Kubernetes preserves it.
    let manifests = export_crd_manifests();
    let cluster_status_props = manifests[0]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        ["properties"]["status"]["properties"]
        .as_object()
        .expect("BoltCluster status properties");
    assert!(cluster_status_props.contains_key("configuredNvmeMounts"));
}

#[test]
fn offline_license_crl_max_age_and_stateful_anti_rollback() {
    use craton_operator::StatefulCrlTracker;

    const MS_PER_DAY: u64 = 86_400_000;
    let seed = [0x77u8; 32];
    let verify_key = derive_license_verifying_key(&seed).expect("derive verifying key");
    let verifier = OfflineLicenseVerifier::new(&verify_key).expect("verifier");

    let issued_at = 1_700_000_000_000u64;
    let cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-active".to_string(),
            entitlement: LicenseEntitlement::AirGappedOffline,
            customer_id_hash: anonymize_identifier("cust-crl"),
            max_gpus: 16,
            issued_at_ms: issued_at,
            expires_at_ms: issued_at + 90 * MS_PER_DAY,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign cert");

    let crl_v1 = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: issued_at + MS_PER_DAY,
            revoked_license_ids: vec!["lic-old".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign crl v1");
    let crl_v2 = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: issued_at + 5 * MS_PER_DAY,
            revoked_license_ids: vec!["lic-old".to_string()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign crl v2");

    // verify_with_crl_max_age enforces freshness and rejects future-dated CRLs.
    verifier
        .verify_with_crl_max_age(&cert, &crl_v1, issued_at + 2 * MS_PER_DAY, 7 * MS_PER_DAY)
        .expect("fresh CRL passes");
    assert!(
        verifier
            .verify_with_crl_max_age(&cert, &crl_v1, issued_at + 10 * MS_PER_DAY, 7 * MS_PER_DAY)
            .is_err(),
        "stale CRL must be rejected"
    );
    assert!(
        verifier
            .verify_with_crl_max_age(&cert, &crl_v2, issued_at + 2 * MS_PER_DAY, 7 * MS_PER_DAY)
            .is_err(),
        "future-dated CRL must be rejected"
    );

    // StatefulCrlTracker prevents rollback both in-memory and across restarts.
    let dir = tempfile::tempdir().expect("tempdir");
    let state_path = dir.path().join("crl_high_water.json");
    {
        let mut tracker =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("tracker");
        assert_eq!(tracker.high_water_issued_at_ms(), 0);
        tracker
            .verify_with_crl(&cert, &crl_v2, issued_at + 6 * MS_PER_DAY, 7 * MS_PER_DAY)
            .expect("v2 accepted");
        assert_eq!(tracker.high_water_issued_at_ms(), crl_v2.issued_at_unix_ms);

        // Older v1 CRL must be rejected as rollback even though still within max_crl_age_ms.
        let err = tracker
            .verify_with_crl(&cert, &crl_v1, issued_at + 6 * MS_PER_DAY, 7 * MS_PER_DAY)
            .expect_err("rollback to v1 must be rejected");
        assert!(err.to_string().to_lowercase().contains("rollback"), "{err}");
    }

    // Reload from disk and verify rollback is still blocked after restart.
    let mut reloaded =
        StatefulCrlTracker::with_persistence(verifier, &state_path).expect("reloaded tracker");
    assert_eq!(reloaded.high_water_issued_at_ms(), crl_v2.issued_at_unix_ms);
    assert!(reloaded
        .verify_with_crl(&cert, &crl_v1, issued_at + 6 * MS_PER_DAY, 7 * MS_PER_DAY)
        .is_err());
    // Re-verifying the current high-water CRL remains allowed.
    reloaded
        .verify_with_crl(&cert, &crl_v2, issued_at + 6 * MS_PER_DAY, 7 * MS_PER_DAY)
        .expect("equal timestamp CRL allowed");
}

#[test]
fn crds_validate_resolved_ips_with_policy_strict_port_and_nvme_normalization() {
    use std::net::IpAddr;

    // 1. validate_resolved_ips_with_policy enforces allow_private flag.
    let priv_v4: IpAddr = "10.0.0.5".parse().unwrap();
    let priv_mapped_v6: IpAddr = "::ffff:192.168.1.10".parse().unwrap();
    let pub_v4: IpAddr = "93.184.216.34".parse().unwrap();
    craton_operator::validate_resolved_ips_with_policy(&[priv_v4, priv_mapped_v6], true)
        .expect("private IPs allowed when allow_private=true");
    assert!(
        craton_operator::validate_resolved_ips_with_policy(&[priv_v4], false).is_err(),
        "private IPv4 must be blocked when allow_private=false"
    );
    assert!(
        craton_operator::validate_resolved_ips_with_policy(&[priv_mapped_v6], false).is_err(),
        "IPv4-mapped private IP must be blocked when allow_private=false"
    );
    craton_operator::validate_resolved_ips_with_policy(&[pub_v4], false)
        .expect("public IP allowed when allow_private=false");

    // 2. Strict port check rejects signed ports like '+80' on both plain host and IPv6 literals.
    for uri in [
        "https://catalog.example.com:+80/v1",
        "https://[2001:db8::1]:+443/v1",
    ] {
        let binding = catalog_binding("bad-port", CatalogKind::Polaris, uri);
        assert!(binding.validate().is_err(), "expected port rejected: {uri}");
    }

    // 3. NVMe mount path normalization catches '.' and '//' duplicates and root '/./'.
    for dup_path in ["/mnt/./nvme-raid0", "/mnt//nvme-raid0", "/mnt/nvme-raid0/."] {
        let mut c = sample_cluster();
        c.spec.nvme_scratch_mounts.push(NvmeScratchMount {
            mount_path: dup_path.to_string(),
            size_gib: 512,
            raid_level: None,
        });
        assert!(
            c.validate().is_err(),
            "expected duplicate normalized NVMe mount rejected: {dup_path}"
        );
    }
    let mut root_dot = sample_cluster();
    root_dot.spec.nvme_scratch_mounts[0].mount_path = "/./".to_string();
    assert!(root_dot.validate().is_err());
}

#[test]
fn scale_to_zero_manifest_restore_preserves_newer_entries_and_exact_count() {
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Re-registering an already-flushed key while suspended must NOT double-count restored_entries.
    let gw_dup = ScaleToZeroGateway::new("wh-dup-restore", 5, 0, 2, dir.path(), 0).unwrap();
    gw_dup.register_ptx_entry(".entry k0() {}", "sm_90", 64);
    gw_dup.register_ptx_entry(".entry k1() {}", "sm_90", 64);
    assert!(gw_dup.tick_idle(5_000).unwrap().suspended);
    gw_dup.register_ptx_entry(".entry k0() {}", "sm_90", 64);
    let resume_dup = gw_dup.handle_incoming_query(6_000).unwrap();
    assert_eq!(resume_dup.restored_entries, 1);
    assert_eq!(gw_dup.cached_entry_count(), 2);

    // 2. Full manifest (10_000 entries) + 5 newer entries registered while suspended:
    //    must keep all 5 newer entries intact and report restored_entries == 9_995.
    let gw = ScaleToZeroGateway::new("wh-preserve-new", 5, 0, 2, dir.path(), 0).unwrap();
    for i in 0..10_000 {
        gw.register_ptx_entry(&format!(".entry old_{i}() {{}}"), "sm_90", 64);
    }
    assert!(gw.tick_idle(5_000).unwrap().suspended);
    let mut newer_keys = Vec::new();
    for i in 0..5 {
        newer_keys.push(gw.register_ptx_entry(&format!(".entry new_{i}() {{}}"), "sm_90", 128));
    }
    let resumed = gw.handle_incoming_query(6_000).unwrap();
    assert_eq!(resumed.restored_entries, 9_995);
    assert_eq!(gw.cached_entry_count(), 10_000);
    drop(resumed);

    // Suspend again and inspect manifest to confirm all 5 newer entries survived without eviction.
    assert!(gw.tick_idle(12_000).unwrap().suspended);
    let raw = fs::read_to_string(gw.manifest_path()).unwrap();
    for key in &newer_keys {
        assert!(
            raw.contains(key),
            "newer entry {key} was evicted during manifest restore"
        );
    }
}

#[test]
fn wave4c_dns1123_blank_principals_and_tier_openapi_enums() {
    let invalid_labels = ["", "UpperPool", "-lead", "trail-", "bad_name", "a/b"];

    for bad in invalid_labels {
        let mut c = sample_cluster();
        c.spec.worker_pools[0].name = bad.to_string();
        assert!(
            c.validate().is_err(),
            "worker pool name should fail DNS-1123 validation: {bad:?}"
        );

        let mut b = catalog_binding("cat-lbl", CatalogKind::Polaris, "https://ok.example.com/v1");
        b.spec.secret_ref = bad.to_string();
        assert!(
            b.validate().is_err(),
            "secret_ref should fail DNS-1123 validation: {bad:?}"
        );

        let mut b_ref =
            catalog_binding("cat-ref", CatalogKind::Polaris, "https://ok.example.com/v1");
        b_ref.spec.cluster_ref = bad.to_string();
        assert!(
            b_ref.validate().is_err(),
            "catalog cluster_ref should fail DNS-1123 validation: {bad:?}"
        );

        let wh = BoltWarehouse {
            api_version: API_VERSION.to_string(),
            kind: "BoltWarehouse".to_string(),
            metadata: meta("wh-ref"),
            spec: BoltWarehouseSpec {
                cluster_ref: bad.to_string(),
                min_replicas: 0,
                max_replicas: 2,
                idle_suspend_seconds: 10,
                resource_pools: vec![],
            },
            status: BoltWarehouseStatus::default(),
        };
        assert!(
            wh.validate().is_err(),
            "warehouse cluster_ref should fail DNS-1123 validation: {bad:?}"
        );

        let pol = BoltSecurityPolicy {
            api_version: API_VERSION.to_string(),
            kind: "BoltSecurityPolicy".to_string(),
            metadata: meta("pol-ref"),
            spec: BoltSecurityPolicySpec {
                cluster_ref: bad.to_string(),
                rbac_enabled: true,
                allowed_principals: vec!["role:admin".to_string()],
                row_filters: vec![],
                column_masks: vec![],
                encryption_at_rest: false,
                audit_fail_closed: false,
                fips_required: false,
            },
        };
        assert!(
            pol.validate().is_err(),
            "policy cluster_ref should fail DNS-1123 validation: {bad:?}"
        );
    }

    // Blank / whitespace-only entries in allowed_principals are rejected.
    for blank in ["", "   ", "\t\n"] {
        let pol = BoltSecurityPolicy {
            api_version: API_VERSION.to_string(),
            kind: "BoltSecurityPolicy".to_string(),
            metadata: meta("pol-blank"),
            spec: BoltSecurityPolicySpec {
                cluster_ref: "prod".to_string(),
                rbac_enabled: true,
                allowed_principals: vec!["role:ok".to_string(), blank.to_string()],
                row_filters: vec![],
                column_masks: vec![],
                encryption_at_rest: false,
                audit_fail_closed: false,
                fips_required: false,
            },
        };
        assert!(
            pol.validate().is_err(),
            "blank allowed_principals entry should be rejected: {blank:?}"
        );
    }

    // OpenAPI schemas constrain defaultTier and executionTier to ExecutionTier variants.
    let expected_tiers =
        serde_json::json!(["Gpu", "GpuDistributed", "GpuOutOfCore", "Hybrid", "Host"]);
    let manifests = export_crd_manifests();
    let default_tier = &manifests[0]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        ["properties"]["spec"]["properties"]["workerPools"]["items"]["properties"]["defaultTier"];
    assert_eq!(default_tier["enum"], expected_tiers);
    let execution_tier = &manifests[1]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        ["properties"]["spec"]["properties"]["resourcePools"]["items"]["properties"]
        ["executionTier"];
    assert_eq!(execution_tier["enum"], expected_tiers);
}

#[test]
fn wave4c_catalog_binding_uri_fuzz_never_panics_and_rejects_bad_inputs() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let schemes = [
        "https://", "http://", "s3://", "gs://", "ftp://", "file://", "",
    ];
    let hosts = [
        "catalog.example.com",
        "127.0.0.1",
        "169.254.169.254",
        "localhost",
        "metadata.google.internal",
        "[::1]",
        "[::ffff:169.254.169.254]",
        "[fe80::1]",
        "0x7f000001",
        "2852039166",
        "100.64.0.1",
        "my-bucket",
        "",
    ];
    let suffixes = [
        "",
        ":80",
        ":0",
        ":abc",
        ":99999",
        "\\evil",
        "\t/meta",
        "\r\n/x",
        "\x01/ctrl",
        "%2f/x",
        "@127.0.0.1",
        "/v1/tables?a=1",
        "evil.com",
    ];

    for i in 0..600usize {
        let s = schemes[(next_u64() as usize) % schemes.len()];
        let h = hosts[(next_u64() as usize) % hosts.len()];
        let suf = suffixes[(next_u64() as usize) % suffixes.len()];
        let mut uri = format!("{s}{h}{suf}");
        if i % 7 == 0 {
            uri.push(char::from((next_u64() % 32) as u8));
            uri.push_str("/tail");
        }

        let binding = catalog_binding("fuzz-cat", CatalogKind::Polaris, &uri);
        let res = binding.validate();

        // Invariant checks for known always-bad authorities.
        let authority = uri
            .split_once("://")
            .map(|(_, rest)| rest.split(['/', '?', '#']).next().unwrap_or(""))
            .unwrap_or("");
        let has_ctrl_or_bs = authority
            .bytes()
            .any(|b| b == b'\\' || b <= 0x20 || b == 0x7f);
        let is_http = uri.starts_with("http://") || uri.starts_with("https://");
        if has_ctrl_or_bs {
            assert!(
                res.is_err(),
                "fuzz URI with control/whitespace/backslash must be rejected: {uri:?}"
            );
        }
        let host_port = authority.rsplit('@').next().unwrap_or("");
        let parsed_host = if let Some(after) = host_port.strip_prefix('[') {
            after
                .split_once(']')
                .and_then(|(inner, tail)| {
                    if tail.is_empty() || tail.starts_with(':') {
                        Some(format!("[{inner}]"))
                    } else {
                        None
                    }
                })
                .unwrap_or_default()
        } else {
            host_port
                .split(':')
                .next()
                .unwrap_or("")
                .trim_end_matches('.')
                .to_ascii_lowercase()
        };
        if is_http
            && matches!(
                parsed_host.as_str(),
                "127.0.0.1" | "169.254.169.254" | "[::1]" | "metadata.google.internal"
            )
        {
            assert!(
                res.is_err(),
                "fuzz HTTP URI targeting loopback/metadata must be rejected: {uri:?}"
            );
        }
    }
}

#[test]
fn wave4c_scale_to_zero_ed25519_manifest_signing_and_tamper_rejection() {
    use sha2::{Digest, Sha256};

    let dir = tempfile::tempdir().expect("tempdir");
    let seed = [0x33u8; 32];
    let vk = derive_license_verifying_key(&seed).expect("derive verifying key");
    let wrong_vk = derive_license_verifying_key(&[0x44u8; 32]).expect("derive wrong key");

    // 1. Signed suspend + verified resume succeeds.
    let gw = ScaleToZeroGateway::new("wh-signed", 5, 0, 2, dir.path(), 0)
        .expect("gw")
        .with_manifest_signing_key(seed)
        .with_manifest_verifying_key(vk)
        .expect("with vk");
    gw.register_ptx_entry(".entry signed_k() {}", "sm_90", 4096);
    assert!(gw.tick_idle(5_000).expect("suspend").suspended);
    let raw = fs::read_to_string(gw.manifest_path()).expect("read signed manifest");
    assert!(raw.contains("signature_hex"));
    let resumed = gw.handle_incoming_query(6_000).expect("verified resume");
    assert!(resumed.was_suspended);
    assert_eq!(resumed.restored_entries, 1);
    drop(resumed);

    // 2. Tampering with payload AND recomputing manifest_sha256 without signing key is rejected.
    assert!(gw.tick_idle(12_000).expect("suspend again").suspended);
    let mut doc: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(gw.manifest_path()).unwrap()).unwrap();
    doc["entries"][0]["size_bytes"] = serde_json::json!(999999);
    let typed_entries: Vec<craton_operator::PtxCacheEntry> =
        serde_json::from_value(doc["entries"].clone()).unwrap();
    let canonical = serde_json::to_vec(&typed_entries).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(b"craton-ptx-manifest-v1\0");
    hasher.update(b"wh-signed");
    hasher.update([0u8]);
    hasher.update(doc["saved_at_ms"].as_u64().unwrap().to_be_bytes());
    hasher.update(&canonical);
    doc["manifest_sha256"] = serde_json::json!(hex::encode(hasher.finalize()));
    fs::write(gw.manifest_path(), serde_json::to_vec(&doc).unwrap()).unwrap();
    let err = gw
        .handle_incoming_query(13_000)
        .expect_err("forged sha256 without valid Ed25519 sig must fail");
    assert!(
        matches!(err, bolt_core_spi::BoltError::SecurityViolation(_)),
        "expected SecurityViolation, got {err:?}"
    );
    assert_eq!(gw.phase(), WarehousePhase::Suspended);
    assert_eq!(gw.current_replicas(), 0);

    // 3. Stripping signature_hex is rejected when verifying key is set.
    doc.as_object_mut().unwrap().remove("signature_hex");
    fs::write(gw.manifest_path(), serde_json::to_vec(&doc).unwrap()).unwrap();
    assert!(matches!(
        gw.handle_incoming_query(14_000),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // 4. Wrong verifying key rejects a legitimately signed manifest.
    let gw_signer = ScaleToZeroGateway::new("wh-wrong-vk", 5, 0, 2, dir.path(), 0)
        .expect("signer")
        .with_manifest_signing_key(seed);
    gw_signer.register_ptx_entry(".entry k() {}", "sm_90", 512);
    assert!(gw_signer.tick_idle(5_000).expect("suspend").suspended);
    let gw_bad_vk = ScaleToZeroGateway::new("wh-wrong-vk", 5, 0, 2, dir.path(), 0)
        .expect("bad vk")
        .with_manifest_verifying_key(wrong_vk)
        .expect("set wrong vk");
    assert!(matches!(
        gw_bad_vk.handle_incoming_query(6_000),
        Err(bolt_core_spi::BoltError::SecurityViolation(_))
    ));

    // 5. Backward compatibility: unsigned manifest accepted when verifying key is absent.
    let gw_unsigned = ScaleToZeroGateway::new("wh-unsigned", 5, 0, 2, dir.path(), 0).unwrap();
    gw_unsigned.register_ptx_entry(".entry legacy() {}", "sm_90", 256);
    assert!(gw_unsigned.tick_idle(5_000).unwrap().suspended);
    let unsigned_raw = fs::read_to_string(gw_unsigned.manifest_path()).unwrap();
    assert!(!unsigned_raw.contains("signature_hex"));
    let legacy = gw_unsigned.handle_incoming_query(6_000).unwrap();
    assert!(legacy.was_suspended);
    assert_eq!(legacy.restored_entries, 1);
}

#[test]
fn ssrf_blocks_unicode_homographs_userinfo_at_and_deprecated_site_local_ipv6() {
    let blocked = [
        "http://\u{ff11}\u{ff16}\u{ff19}.\u{ff12}\u{ff15}\u{ff14}.\u{ff11}\u{ff16}\u{ff19}.\u{ff12}\u{ff15}\u{ff14}/latest/meta-data/",
        "http://127\u{3002}0\u{3002}0\u{3002}1/",
        "http://169.254.169.254\u{00a0}/latest/meta-data/",
        "http://169.254.169.254@catalog.example.com/v1",
        "http://user:pass@catalog.example.com/v1",
        "http://[fec0::1]/internal",
    ];
    for uri in blocked {
        let binding = catalog_binding("ssrf-unicode-at", CatalogKind::Polaris, uri);
        assert!(
            binding.validate().is_err(),
            "expected SSRF URI rejected: {uri:?}"
        );
    }
    let site_local: std::net::IpAddr = "fec0::1".parse().unwrap();
    assert!(craton_operator::validate_resolved_ips(&[site_local]).is_err());

    // Suspended warehouse already matching clamped replicas does not emit no-op ScaleWarehouse.
    let wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("wh-susp-eq"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".into(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![],
        },
        status: BoltWarehouseStatus {
            phase: WarehousePhase::Suspended,
            current_replicas: 2,
            last_query_ms: 0,
            active_queries: 0,
            ptx_cache_path: None,
            observed_generation: None,
        },
    };
    let actions = reconcile_warehouse(&wh, 2, 10_000).unwrap();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, ReconcileAction::ScaleWarehouse { from: 2, to: 2, .. })),
        "unexpected no-op ScaleWarehouse: {actions:?}"
    );
}

#[test]
fn scale_to_zero_rejects_oversized_manifest_write_and_rolls_back_phase() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-oversize", 5, 0, 2, dir.path(), 0).expect("gw");
    let huge_arch = "a".repeat(17 * 1024 * 1024);
    assert!(gw
        .try_register_ptx_entry(".entry huge() {}", &huge_arch, 128)
        .is_err());
    gw.register_ptx_entry(".entry huge() {}", &huge_arch, 128);
    // Force a write failure at manifest_path to verify phase rollback cleanly.
    std::fs::create_dir_all(gw.manifest_path()).expect("block manifest path with dir");
    assert!(gw.tick_idle(5_000).is_err());
    assert_eq!(gw.phase(), WarehousePhase::Running);
}

#[test]
fn stateful_crl_tracker_advances_high_water_on_revoking_crl_and_record_crl() {
    use craton_operator::StatefulCrlTracker;
    const MS_PER_DAY: u64 = 86_400_000;
    let seed = [0x55u8; 32];
    let vk = derive_license_verifying_key(&seed).expect("vk");
    let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
    let issued_at = 1_770_000_000_000u64;
    let cert = sign_offline_license(
        OfflineLicenseCert {
            license_id: "lic-revoked-after-v2".to_string(),
            entitlement: LicenseEntitlement::AirGappedOffline,
            customer_id_hash: anonymize_identifier("cust-crl-30"),
            max_gpus: 4,
            issued_at_ms: issued_at,
            expires_at_ms: issued_at + 90 * MS_PER_DAY,
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign cert");

    let crl_v1_clean = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: issued_at + MS_PER_DAY,
            revoked_license_ids: vec![],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign v1");
    let crl_v2_revoking = sign_crl(
        LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: issued_at + 3 * MS_PER_DAY,
            revoked_license_ids: vec![cert.license_id.clone()],
            signature_hex: String::new(),
        },
        &seed,
    )
    .expect("sign v2");

    let dir = tempfile::tempdir().expect("tempdir");
    let state_path = dir.path().join("crl_revoking_hw.json");
    let now = issued_at + 4 * MS_PER_DAY;
    let max_age = 7 * MS_PER_DAY;

    {
        let mut tracker =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("tracker");
        let err = tracker
            .verify_with_crl(&cert, &crl_v2_revoking, now, max_age)
            .expect_err("revoked cert must fail");
        assert!(err.to_string().contains("revoked"), "{err}");
        // Even though cert verification failed due to revocation, high-water mark advanced.
        assert_eq!(
            tracker.high_water_issued_at_ms(),
            crl_v2_revoking.issued_at_unix_ms
        );

        let replay_err = tracker
            .verify_with_crl(&cert, &crl_v1_clean, now, max_age)
            .expect_err("older unrevoked CRL replay must be rejected");
        assert!(
            replay_err.to_string().to_lowercase().contains("rollback"),
            "{replay_err}"
        );
    }

    // Persisted high-water mark survives restart and record_crl rejects older CRLs.
    let mut reloaded =
        StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("reload");
    assert_eq!(
        reloaded.high_water_issued_at_ms(),
        crl_v2_revoking.issued_at_unix_ms
    );
    assert!(reloaded.record_crl(&crl_v1_clean, now, max_age).is_err());

    // Standalone record_crl advances high-water mark on a fresh tracker.
    let mut fresh = StatefulCrlTracker::new(verifier);
    fresh
        .record_crl(&crl_v2_revoking, now, max_age)
        .expect("record_crl accepts fresh signed CRL");
    assert_eq!(
        fresh.high_water_issued_at_ms(),
        crl_v2_revoking.issued_at_unix_ms
    );
    assert!(fresh
        .verify_with_crl(&cert, &crl_v1_clean, now, max_age)
        .is_err());
}

#[test]
fn cluster_rejects_multus_control_chars_and_normalizes_nvme_mount_diffs() {
    let mut cluster = sample_cluster();
    cluster.spec.ucx_rdma_multus_enabled = true;
    for bad in [
        "ns/net\nInjected: true",
        "ns/net\0bad",
        "ns/net\tbad",
        "ns/net bad",
        "ns/net\x7fbad",
    ] {
        cluster.spec.multus_network_attachment = Some(bad.to_string());
        assert!(
            cluster.validate().is_err(),
            "expected multus_network_attachment {bad:?} to be rejected"
        );
    }

    cluster.spec.multus_network_attachment = Some("bolt-system/roce-net".to_string());
    cluster.spec.nvme_scratch_mounts = vec![NvmeScratchMount {
        mount_path: "/mnt/nvme0".to_string(),
        size_gib: 1000,
        raid_level: Some("raid0".to_string()),
    }];
    cluster.status.ready_coordinators = cluster.spec.coordinator_replicas;
    cluster
        .status
        .pool_replicas
        .insert("h100-pool".to_string(), 2);
    cluster.status.configured_nvme_mounts = vec![NvmeScratchMount {
        mount_path: "/mnt/nvme0/".to_string(),
        size_gib: 1000,
        raid_level: Some("raid0".to_string()),
    }];
    cluster.status.gds_host_driver_mounted = cluster.spec.gds_host_driver_enabled;
    cluster.status.ucx_rdma_multus_attached = true;
    cluster.status.multus_network_attachment = Some("bolt-system/roce-net".to_string());

    let actions = reconcile_cluster(&cluster).expect("reconcile");
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, ReconcileAction::ConfigureNvmeScratch { .. })),
        "trailing slash should not trigger ConfigureNvmeScratch diff: {actions:?}"
    );
}

#[test]
fn audit_ssrf_isatap_crlf_dot_host_crd_nullable_and_windows_reserved_names() {
    use std::net::IpAddr;

    // 1. Additional SSRF bypasses and oversized/control-char URIs.
    let huge_uri = format!("https://catalog.example.com/{}", "a".repeat(4096));
    for uri in [
        "http://./",
        "http://.../",
        "http://[::ffff:0xa9fea9fe]/latest/meta-data/",
        "http://[evil]/v1",
        "http://[2001:db8::1.]/v1",
        "http://+0177.0.0.1/",
        "http://+0x7f.0.0.1/",
        "http://[2001:db8::0:5efe:169.254.169.254]/latest/meta-data/",
        "http://[2001:db8::200:5efe:127.0.0.1]/admin",
        "https://catalog.example.com/v1\r\nX-Injected: 1",
        "https://catalog.example.com/v1\0evil",
        "s3://my-bucket/path\r\nX-Injected: 1",
        huge_uri.as_str(),
    ] {
        let binding = catalog_binding("ssrf-audit", CatalogKind::Polaris, uri);
        assert!(
            binding.validate().is_err(),
            "expected URI to be rejected: {uri:?}"
        );
    }
    for ip_str in [
        "2001:db8::0:5efe:169.254.169.254",
        "2001:db8::200:5efe:127.0.0.1",
    ] {
        let ip: IpAddr = ip_str.parse().unwrap();
        assert!(
            craton_operator::validate_resolved_ips(&[ip]).is_err(),
            "expected ISATAP IP to be rejected: {ip_str}"
        );
    }
    // Public uppercase IPv6 literal remains valid.
    let ok_v6 = catalog_binding(
        "v6-upper",
        CatalogKind::Polaris,
        "https://[2606:4700:4700::1111]:8443/v1",
    );
    assert!(ok_v6.validate().is_ok());

    // 2. NVMe mount_path rejects ASCII control chars.
    for bad_mount in [
        "/mnt/nvme\n/evil",
        "/mnt/nvme\r\n",
        "/mnt/nvme\t0",
        "/mnt/nvme\x7f",
    ] {
        let mut c = sample_cluster();
        c.spec.nvme_scratch_mounts[0].mount_path = bad_mount.to_string();
        assert!(
            c.validate().is_err(),
            "expected control-char mount_path rejected: {bad_mount:?}"
        );
    }

    // 3. Warehouse rejects whitespace-padded pool_name/worker_pool (prevents VRAM oversubscription).
    let padded_wh = BoltWarehouse {
        api_version: API_VERSION.to_string(),
        kind: "BoltWarehouse".to_string(),
        metadata: meta("wh-padded"),
        spec: BoltWarehouseSpec {
            cluster_ref: "prod".to_string(),
            min_replicas: 0,
            max_replicas: 4,
            idle_suspend_seconds: 60,
            resource_pools: vec![
                ResourcePoolMapping {
                    pool_name: "rt".to_string(),
                    worker_pool: "h100-pool".to_string(),
                    vram_share_percent: 60,
                    max_concurrency: 4,
                    execution_tier: ExecutionTier::Gpu,
                },
                ResourcePoolMapping {
                    pool_name: "rt-2".to_string(),
                    worker_pool: "h100-pool ".to_string(),
                    vram_share_percent: 60,
                    max_concurrency: 4,
                    execution_tier: ExecutionTier::Gpu,
                },
            ],
        },
        status: BoltWarehouseStatus::default(),
    };
    assert!(padded_wh.validate().is_err());

    // 4. OpenAPI schemas mark Option<String> fields nullable so serialized None passes K8s validation.
    let manifests = export_crd_manifests();
    let cluster_v = &manifests[0]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"];
    assert_eq!(
        cluster_v["spec"]["properties"]["multusNetworkAttachment"]["nullable"],
        true
    );
    assert_eq!(
        cluster_v["spec"]["properties"]["nvmeScratchMounts"]["items"]["properties"]["raidLevel"]
            ["nullable"],
        true
    );
    assert_eq!(
        cluster_v["status"]["properties"]["multusNetworkAttachment"]["nullable"],
        true
    );
    assert_eq!(
        cluster_v["status"]["properties"]["configuredNvmeMounts"]["items"]["properties"]
            ["raidLevel"]["nullable"],
        true
    );
    let wh_v = &manifests[1]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"];
    assert_eq!(
        wh_v["status"]["properties"]["ptxCachePath"]["nullable"],
        true
    );
    let cat_v = &manifests[2]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]["properties"];
    assert_eq!(
        cat_v["spec"]["properties"]["defaultNamespace"]["nullable"],
        true
    );

    // 5. ScaleToZeroGateway rejects Windows reserved device names, allows normal lookalikes.
    let dir = tempfile::tempdir().expect("tempdir");
    for reserved in [
        "CON", "con", "PRN", "aux", "NUL", "nul", "COM1", "com9", "LPT1", "lpt9",
    ] {
        assert!(
            ScaleToZeroGateway::new(reserved, 10, 0, 2, dir.path(), 0).is_err(),
            "expected reserved Windows device name rejected: {reserved}"
        );
    }
    for ok_name in ["console", "com10", "lpt0"] {
        assert!(
            ScaleToZeroGateway::new(ok_name, 10, 0, 2, dir.path(), 0).is_ok(),
            "expected non-reserved name accepted: {ok_name}"
        );
    }
}

#[test]
fn reconcile_cluster_emits_configure_worker_pool_on_topology_or_tier_drift() {
    let mut cluster = sample_cluster();
    cluster.status = BoltClusterStatus {
        phase: ClusterPhase::Ready,
        ready_coordinators: cluster.spec.coordinator_replicas,
        pool_replicas: cluster
            .spec
            .worker_pools
            .iter()
            .map(|p| (p.name.clone(), p.replicas))
            .collect(),
        observed_worker_pools: observed_pools(&cluster),
        configured_nvme_mounts: cluster.spec.nvme_scratch_mounts.clone(),
        gds_host_driver_mounted: cluster.spec.gds_host_driver_enabled,
        ucx_rdma_multus_attached: cluster.spec.ucx_rdma_multus_enabled,
        multus_network_attachment: cluster.spec.multus_network_attachment.clone(),
        observed_generation: None,
    };

    // Matching observed worker pool spec emits NoOp.
    assert_eq!(
        reconcile_cluster(&cluster).expect("reconcile matching"),
        vec![ReconcileAction::NoOp {
            resource: "BoltCluster/prod-analytics".to_string(),
        }]
    );

    // Drift in each of instance_type, gpus_per_node, device_ids, default_tier emits ConfigureWorkerPool.
    type PoolMutator = fn(&mut GpuWorkerPoolSpec);
    let mutations: [(&str, PoolMutator); 4] = [
        ("instance_type", |p| p.instance_type = GpuInstanceType::H200),
        ("gpus_per_node", |p| p.gpus_per_node = 4),
        ("device_ids", |p| {
            p.device_ids = vec![DeviceId(0), DeviceId(2)]
        }),
        ("default_tier", |p| p.default_tier = ExecutionTier::Hybrid),
    ];
    for (field, mutate) in mutations {
        let mut drifted = cluster.clone();
        mutate(&mut drifted.spec.worker_pools[0]);
        let expected_spec = drifted.spec.worker_pools[0].clone();
        let actions = reconcile_cluster(&drifted).expect("reconcile drifted");
        assert_eq!(
            actions,
            vec![ReconcileAction::ConfigureWorkerPool {
                pool: expected_spec.name.clone(),
                spec: expected_spec,
            }],
            "expected ConfigureWorkerPool on {field} drift"
        );
    }

    // Exported OpenAPI v3 status schema includes observedWorkerPools.
    let manifests = export_crd_manifests();
    let cluster_status_props = manifests[0]["spec"]["versions"][0]["schema"]["openAPIV3Schema"]
        ["properties"]["status"]["properties"]
        .as_object()
        .expect("BoltCluster status properties");
    assert!(cluster_status_props.contains_key("observedWorkerPools"));
}

#[test]
fn running_query_blocks_suspend_and_idle_starts_when_it_ends() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-long", 60, 0, 2, dir.path(), 0).expect("gw");
    let long = gw.handle_incoming_query(1_000).expect("long query");
    let short = gw.handle_incoming_query(2_000).expect("short query");

    assert!(!gw.tick_idle(300_000).expect("both running").suspended);
    drop(short);
    assert!(!gw.tick_idle(600_000).expect("one running").suspended);
    drop(long);
    assert!(!gw.tick_idle(659_999).expect("just ended").suspended);
    assert!(gw.tick_idle(661_000).expect("idle").suspended);
}

#[test]
fn query_end_time_counts_without_a_tick_and_after_a_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = Arc::new(ScaleToZeroGateway::new("wh-panic", 1, 0, 2, dir.path(), 0).expect("gw"));
    let query_gw = Arc::clone(&gw);
    let worker = thread::spawn(move || {
        let _query = query_gw.handle_incoming_query(0).expect("query");
        thread::sleep(std::time::Duration::from_millis(1_200));
        panic!("query failed");
    });
    assert!(worker.join().is_err());
    // The query ran for at least 1.2 s, so at t=2 s the warehouse was idle for under 1 s.
    assert!(!gw.tick_idle(2_000).expect("tick").suspended);
    assert!(gw.tick_idle(60_000).expect("tick").suspended);
}

#[test]
fn backward_clock_step_delays_suspend_by_one_idle_window_only() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-clock", 5, 0, 2, dir.path(), 0).expect("gw");
    drop(gw.handle_incoming_query(1_000_000).expect("query"));
    assert!(!gw.tick_idle(10_000).expect("clock stepped back").suspended);
    assert!(!gw.tick_idle(14_999).expect("still inside window").suspended);
    assert!(gw.tick_idle(15_000).expect("window over").suspended);
}

#[test]
fn reconcile_warehouse_never_suspends_active_queries() {
    let status = |phase: &str, active: u32| {
        serde_json::from_value::<BoltWarehouse>(serde_json::json!({
            "apiVersion": API_VERSION,
            "kind": "BoltWarehouse",
            "metadata": { "name": "wh-busy", "namespace": "bolt-system" },
            "spec": { "clusterRef": "prod", "maxReplicas": 4, "idleSuspendSeconds": 60 },
            "status": {
                "phase": phase,
                "currentReplicas": 2,
                "lastQueryMs": 0,
                "activeQueries": active
            }
        }))
        .expect("warehouse")
    };
    let is_scale = |a: &ReconcileAction| matches!(a, ReconcileAction::ScaleWarehouse { .. });

    assert_eq!(
        reconcile_warehouse(&status("Running", 1), 0, 600_000).expect("busy"),
        vec![ReconcileAction::NoOp {
            resource: "BoltWarehouse/wh-busy".to_string(),
        }]
    );
    let aborted = reconcile_warehouse(&status("Suspending", 1), 0, 600_000).expect("abort");
    assert!(!aborted.iter().any(is_scale), "{aborted:?}");
    assert!(
        aborted.contains(&ReconcileAction::TransitionWarehousePhase {
            warehouse: "wh-busy".to_string(),
            from: WarehousePhase::Suspending,
            to: WarehousePhase::Running,
        })
    );
    let mut waiting = status("Running", 1);
    waiting.status.current_replicas = 0;
    assert_eq!(
        reconcile_warehouse(&waiting, 0, 600_000).expect("query without a replica"),
        vec![ReconcileAction::ScaleWarehouse {
            warehouse: "wh-busy".to_string(),
            from: 0,
            to: 1,
        }]
    );
    let idle = reconcile_warehouse(&status("Running", 0), 0, 600_000).expect("idle");
    assert!(idle.iter().any(is_scale), "{idle:?}");
}

#[test]
fn restarted_gateway_restores_manifest_instead_of_overwriting_it() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = || ScaleToZeroGateway::new("wh-restart", 5, 0, 2, dir.path(), 0).expect("gw");
    let first = make();
    first.register_ptx_entry(".entry v1() {}", "sm_90", 64);
    assert!(first.tick_idle(10_000).expect("suspend").suspended);
    drop(first);

    // Suspended before any query: the old entry must survive next to the new one.
    let second = make();
    second.register_ptx_entry(".entry v2() {}", "sm_90", 64);
    let report = second.tick_idle(20_000).expect("suspend after restart");
    assert_eq!(report.flushed_entries, 2);
    drop(second);

    // First query after a restart restores the cache of the already running warehouse.
    let third = make();
    let query = third.handle_incoming_query(30_000).expect("first query");
    assert!(!query.was_suspended);
    assert_eq!(query.restored_entries, 2);
    assert_eq!(third.cached_entry_count(), 2);
    let again = third.handle_incoming_query(30_001).expect("second query");
    assert_eq!(again.restored_entries, 0);
}

#[test]
fn unsigned_corrupt_manifest_is_quarantined_and_cold_starts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-corrupt", 5, 0, 2, dir.path(), 0).expect("gw");
    let quarantined = dir.path().join("wh-corrupt.ptx_manifest.json.corrupt");
    let mut now = 10_000;
    for corrupt in [
        (|_| "{truncated".to_string()) as fn(String) -> String,
        |raw| raw.replace("64", "65"),
    ] {
        gw.register_ptx_entry(".entry k() {}", "sm_90", 64);
        assert!(gw.tick_idle(now).expect("suspend").suspended);
        let bad = corrupt(fs::read_to_string(gw.manifest_path()).expect("read"));
        fs::write(gw.manifest_path(), &bad).expect("corrupt");

        let resumed = gw.handle_incoming_query(now + 1).expect("cold start");
        assert!(resumed.was_suspended);
        assert_eq!(resumed.restored_entries, 0);
        assert!(!gw.manifest_path().exists());
        assert_eq!(fs::read_to_string(&quarantined).expect("quarantine"), bad);
        now += 10_000;
    }
}

#[test]
fn signed_manifest_keeps_hard_error_on_tamper_and_cold_starts_on_garbage() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = || {
        with_manifest_keys(
            ScaleToZeroGateway::new("wh-sealed", 5, 0, 2, dir.path(), 0).expect("gw"),
        )
    };
    let gw = make();
    gw.register_ptx_entry(".entry k() {}", "sm_90", 4321);
    assert!(gw.tick_idle(10_000).expect("suspend").suspended);
    let raw = fs::read_to_string(gw.manifest_path()).expect("read");
    let tampered = raw.replace("4321", "4322");
    fs::write(gw.manifest_path(), &tampered).expect("tamper");
    assert!(gw.handle_incoming_query(11_000).is_err());
    assert_eq!(gw.phase(), WarehousePhase::Suspended);

    // A restart must neither accept nor overwrite the tampered file.
    let restarted = make();
    assert!(restarted.handle_incoming_query(12_000).is_err());
    assert!(restarted.tick_idle(60_000).is_err());
    assert_eq!(restarted.phase(), WarehousePhase::Running);
    assert_eq!(
        fs::read_to_string(gw.manifest_path()).expect("evidence kept"),
        tampered
    );

    fs::write(gw.manifest_path(), &raw[..raw.len() / 2]).expect("truncate");
    let cold = gw.handle_incoming_query(13_000).expect("cold start");
    assert_eq!(cold.restored_entries, 0);
}

#[test]
fn reconcile_cluster_configures_pools_without_a_recorded_spec() {
    let mut cluster = sample_cluster();
    let pools = cluster.spec.worker_pools.clone();
    let mounts = cluster.spec.nvme_scratch_mounts.clone();
    // A status stored before `observedWorkerPools` existed.
    cluster.status = serde_json::from_value(serde_json::json!({
        "phase": "Ready",
        "readyCoordinators": cluster.spec.coordinator_replicas,
        "poolReplicas": pools.iter().map(|p| (p.name.clone(), p.replicas)).collect::<BTreeMap<_, _>>(),
        "configuredNvmeMounts": mounts,
        "gdsHostDriverMounted": cluster.spec.gds_host_driver_enabled,
        "ucxRdmaMultusAttached": cluster.spec.ucx_rdma_multus_enabled,
        "multusNetworkAttachment": cluster.spec.multus_network_attachment,
    }))
    .expect("old status loads");

    let expected: Vec<_> = pools
        .iter()
        .map(|p| ReconcileAction::ConfigureWorkerPool {
            pool: p.name.clone(),
            spec: p.clone(),
        })
        .collect();
    assert_eq!(reconcile_cluster(&cluster).expect("reconcile"), expected);

    // Scaling a pool up from zero configures it before scaling.
    let mut undeployed = cluster.clone();
    undeployed.status.pool_replicas.clear();
    let init_actions = reconcile_cluster(&undeployed).expect("reconcile");
    for p in &pools {
        let cfg_pos = init_actions
            .iter()
            .position(|a| matches!(a, ReconcileAction::ConfigureWorkerPool { pool, .. } if pool == &p.name))
            .expect("initial creation must emit ConfigureWorkerPool");
        let scale_pos = init_actions
            .iter()
            .position(|a| matches!(a, ReconcileAction::ScaleWorkerPool { pool, from: 0, to, .. } if pool == &p.name && *to == p.replicas))
            .expect("initial creation must emit ScaleWorkerPool");
        assert!(
            cfg_pos < scale_pos,
            "ConfigureWorkerPool must precede ScaleWorkerPool for {}",
            p.name
        );
    }

    cluster.status.observed_worker_pools = pools.into_iter().map(|p| (p.name.clone(), p)).collect();
    assert_eq!(
        reconcile_cluster(&cluster).expect("converged"),
        vec![ReconcileAction::NoOp {
            resource: "BoltCluster/prod-analytics".to_string(),
        }]
    );
}

#[test]
fn crl_from_rotated_key_with_equal_timestamp_is_accepted_with_state_file() {
    use craton_operator::StatefulCrlTracker;

    let signed = |seed: u8, id: &str| {
        sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 5_000,
                revoked_license_ids: vec![id.to_string()],
                signature_hex: String::new(),
            },
            &[seed; 32],
        )
        .expect("sign")
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("crl.json");
    let tracker = |seed: u8| {
        let key = derive_license_verifying_key(&[seed; 32]).expect("key");
        let verifier = OfflineLicenseVerifier::new(&key).expect("verifier");
        StatefulCrlTracker::with_persistence(verifier, &path).expect("tracker")
    };

    let mut old_key = tracker(1);
    old_key
        .record_crl(&signed(1, "a"), 6_000, 10_000)
        .expect("old key");
    let mut new_key = tracker(2);
    new_key
        .record_crl(&signed(2, "b"), 6_000, 10_000)
        .expect("rotated key, same timestamp");
    // Same key, different list: still a conflict, also after a reload.
    assert!(new_key.record_crl(&signed(2, "c"), 6_000, 10_000).is_err());
    assert!(tracker(2)
        .record_crl(&signed(2, "c"), 6_000, 10_000)
        .is_err());
    // A process still on the old key is not wedged by the rotated state on disk.
    old_key
        .record_crl(&signed(1, "a"), 6_000, 10_000)
        .expect("old key again");
}

#[test]
fn lock_file_left_by_a_crashed_process_does_not_block() {
    let dir = tempfile::tempdir().expect("tempdir");
    let lock = dir.path().join(".wh-crash.ptx_manifest.hwm.json.lock");
    fs::write(&lock, "4242\n").expect("leftover lock");
    ScaleToZeroGateway::new("wh-crash", 5, 0, 2, dir.path(), 0).expect("no live holder");
}

#[test]
fn status_loads_without_any_optional_field() {
    let status: BoltClusterStatus = serde_json::from_str("{}").expect("cluster status");
    assert_eq!(status, BoltClusterStatus::default());
    let status: BoltWarehouseStatus = serde_json::from_str("{}").expect("warehouse status");
    assert_eq!(status, BoltWarehouseStatus::default());
}

#[test]
fn crd_schema_bounds_every_integer_to_what_rust_can_hold() {
    fn check(path: &str, node: &serde_json::Value, seen: &mut usize) {
        match node {
            serde_json::Value::Object(map) => {
                if map.get("type").is_some_and(|t| t == "integer") && !map.contains_key("enum") {
                    let expected = match path.rsplit('/').next().unwrap_or("") {
                        "vramSharePercent" => 100,
                        "sizeGib" | "idleSuspendSeconds" | "lastQueryMs" | "observedGeneration" => {
                            i64::MAX as u64
                        }
                        _ => u64::from(u32::MAX),
                    };
                    assert_eq!(map["maximum"].as_u64(), Some(expected), "{path}");
                    *seen += 1;
                }
                for (key, child) in map {
                    check(&format!("{path}/{key}"), child, seen);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    check(path, item, seen);
                }
            }
            _ => {}
        }
    }
    let mut seen = 0;
    for manifest in export_crd_manifests() {
        check("", &manifest, &mut seen);
    }
    assert!(seen >= 15, "schema walk found only {seen} integers");
}

#[test]
fn suspend_never_lowers_the_high_water_mark_of_a_peer_instance() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = || {
        with_manifest_keys(
            ScaleToZeroGateway::new("wh-peers", 5, 0, 2, dir.path(), 0).expect("gateway"),
        )
    };
    let (behind, ahead) = (make(), make());
    // Both have done their first restore, so nothing but the save itself reloads the mark.
    drop(behind.handle_incoming_query(1_000).expect("query"));
    drop(ahead.handle_incoming_query(1_000).expect("query"));
    assert!(ahead.tick_idle(50_000).expect("suspend").suspended);
    // The clock of this instance is behind the mark its peer has just written.
    assert!(behind.tick_idle(20_000).expect("suspend").suspended);
    drop(ahead.handle_incoming_query(60_000).expect("resume"));
}

#[test]
fn manifest_timestamp_counts_when_the_high_water_file_is_lost() {
    let dir = tempfile::tempdir().expect("tempdir");
    let make = || {
        with_manifest_keys(
            ScaleToZeroGateway::new("wh-lost-mark", 5, 0, 2, dir.path(), 0).expect("gateway"),
        )
    };
    let gw = make();
    assert!(gw.tick_idle(50_000).expect("suspend").suspended);
    let old_manifest = fs::read(gw.manifest_path()).expect("read");
    fs::remove_file(dir.path().join("wh-lost-mark.ptx_manifest.hwm.json")).expect("lose mark");

    // Resume from the manifest alone, then save again with a clock that is behind it.
    let gw = make();
    drop(gw.handle_incoming_query(10_000).expect("resume"));
    assert!(gw.tick_idle(20_000).expect("suspend").suspended);
    fs::write(gw.manifest_path(), old_manifest).expect("replay the old manifest");
    assert!(gw.handle_incoming_query(60_000).is_err());
}

#[test]
fn tampered_manifest_is_an_error_with_only_a_signing_key() {
    let dir = tempfile::tempdir().expect("tempdir");
    let gw = ScaleToZeroGateway::new("wh-sign-only", 5, 0, 2, dir.path(), 0)
        .expect("gateway")
        .with_manifest_signing_key([7; 32]);
    gw.register_ptx_entry(".entry k() {}", "sm_90", 4321);
    assert!(gw.tick_idle(10_000).expect("suspend").suspended);
    let raw = fs::read_to_string(gw.manifest_path()).expect("read");
    fs::write(gw.manifest_path(), raw.replace("4321", "4322")).expect("tamper");
    assert!(gw.handle_incoming_query(11_000).is_err());
}

#[test]
fn crl_state_without_digest_or_key_is_upgraded_not_rejected() {
    use craton_operator::StatefulCrlTracker;

    let signed = |seed: u8| {
        sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 5_000,
                revoked_license_ids: vec![format!("lic-{seed}")],
                signature_hex: String::new(),
            },
            &[seed; 32],
        )
        .expect("sign")
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("crl.json");
    let tracker = |seed: u8| {
        let key = derive_license_verifying_key(&[seed; 32]).expect("key");
        let verifier = OfflineLicenseVerifier::new(&key).expect("verifier");
        StatefulCrlTracker::with_persistence(verifier, &path).expect("tracker")
    };
    let edit_state = |edit: fn(&mut serde_json::Map<String, serde_json::Value>)| {
        let raw = fs::read_to_string(&path).expect("read state");
        let mut state: serde_json::Value = serde_json::from_str(&raw).expect("json");
        edit(state.as_object_mut().expect("object"));
        fs::write(&path, state.to_string()).expect("write state");
    };

    // Oldest format: only the timestamp.
    fs::write(&path, r#"{"high_water_issued_at_ms":5000}"#).expect("write state");
    tracker(1)
        .record_crl(&signed(1), 6_000, 10_000)
        .expect("same timestamp, unknown digest");

    // Older format: no key. A peer upgrades the file after this tracker loaded it.
    edit_state(|state| {
        state.remove("high_water_key_sha256_hex").expect("key");
    });
    assert!(
        tracker(2).record_crl(&signed(2), 6_000, 10_000).is_err(),
        "an unnamed key counts as the same key"
    );
    let mut rotated = tracker(2);
    tracker(1)
        .record_crl(&signed(1), 6_000, 10_000)
        .expect("peer names the key");
    rotated
        .record_crl(&signed(2), 6_000, 10_000)
        .expect("the key on disk now proves a rotation");
}

#[test]
fn ssrf_blocks_empty_hex_ipv4_parts_and_short_kubernetes_api_names() {
    // URL parsers read a bare `0x` part as 0, so the first two are 127.0.0.1 and 169.254.0.254.
    for uri in [
        "https://127.0x.0x.1/",
        "https://169.254.0X.254/",
        "https://0x/",
        "https://kubernetes/",
        "https://kubernetes.default/api",
        "https://KUBERNETES.default.:443/",
    ] {
        let binding = catalog_binding("cat-ssrf", CatalogKind::Polaris, uri);
        assert!(
            matches!(
                binding.validate_with_policy(true),
                Err(bolt_core_spi::BoltError::SecurityViolation(_))
            ),
            "{uri} must be blocked"
        );
    }
}
