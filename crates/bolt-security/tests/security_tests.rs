// SPDX-License-Identifier: BUSL-1.1

use std::collections::BTreeMap;
use std::fs;

use bolt_core_spi::plan::{BinaryOp, LiteralValue, TableIdent};
use bolt_core_spi::{
    AuditRecord, BoltError, Expr, LogicalPlan, QueryId, SecurityAndGovernanceHook, SessionContext,
    TenantId,
};
use bolt_security::{
    apply_mask_value, scrub_sql_literals, scrub_sql_literals_with_dialect, verify_entries,
    verify_fips_mode, AbacPolicy, AuditConfig, ColumnMaskRule, EnvelopeCipher, FederationConfig,
    FederationGateway, KeyManagementProvider, KmsProviderKind, LdapGroupCache, LocalHsmKmsProvider,
    MaskKind, MerkleAuditLog, OidcClaims, RlsRule, SamlAssertion, SqlDialect, UnifiedPolicyEngine,
};
use zeroize::Zeroizing;

fn make_session(user: &str, roles: &[&str], attrs: &[(&str, &str)]) -> SessionContext {
    let mut attributes = BTreeMap::new();
    for (k, v) in attrs {
        attributes.insert((*k).to_string(), (*v).to_string());
    }
    SessionContext {
        query_id: QueryId(42),
        tenant_id: TenantId(7),
        user: user.to_string(),
        roles: roles.iter().map(|r| (*r).to_string()).collect(),
        attributes,
        source_ip: Some("10.0.0.5".to_string()),
    }
}

fn scan_table(name: &str, cols: Option<Vec<&str>>) -> LogicalPlan {
    LogicalPlan::TableScan {
        table: TableIdent::qualified("prod", "pii", name),
        projection: cols.map(|v| v.into_iter().map(str::to_string).collect()),
        snapshot: None,
        branch: None,
    }
}

#[test]
fn rbac_abac_allow_default_deny_and_explicit_deny() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("analysts-read-patients", "prod.pii.patients")
                .with_role("analyst")
                .with_attribute("clearance", "L2"),
        )
        .expect("valid rule");
    engine
        .try_add_abac_policy(
            AbacPolicy::deny("contractor-deny", "prod.pii.patients")
                .with_attribute("contractor", "true"),
        )
        .expect("valid rule");

    let plan = scan_table("patients", Some(vec!["id"]));

    // Allowed: role + matching clearance attribute.
    let allowed = make_session("alice", &["analyst"], &[("clearance", "L2")]);
    assert!(engine.authorize_and_rewrite(&allowed, plan.clone()).is_ok());

    // Default-deny: missing clearance attribute.
    let missing_attr = make_session("bob", &["analyst"], &[("clearance", "L1")]);
    let err = engine
        .authorize_and_rewrite(&missing_attr, plan.clone())
        .expect_err("must deny insufficient clearance");
    assert!(matches!(err, BoltError::PermissionDenied(_)));

    // Explicit deny overrides allow even when role + clearance match.
    let contractor = make_session(
        "eve",
        &["analyst"],
        &[("clearance", "L2"), ("contractor", "true")],
    );
    let err = engine
        .authorize_and_rewrite(&contractor, plan)
        .expect_err("explicit deny must override allow");
    assert!(matches!(err, BoltError::PermissionDenied(_)));
    assert_eq!(engine.audit_log().len(), 3);
    engine
        .audit_log()
        .verify_chain()
        .expect("audit chain valid");
}

#[test]
fn rls_filter_is_injected_below_aggregate_and_join() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
        .expect("valid rule");
    let tenant_pred = Expr::Binary {
        left: Box::new(Expr::Column("tenant_id".to_string())),
        op: BinaryOp::Eq,
        right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
    };
    engine
        .try_add_rls_rule(
            RlsRule::new("prod.pii.orders", tenant_pred.clone()).with_exempt_role("admin"),
        )
        .expect("valid rule");
    engine
        .try_add_rls_rule(
            RlsRule::new("prod.pii.customers", tenant_pred.clone()).with_exempt_role("admin"),
        )
        .expect("valid rule");

    // Side-channel safety: SELECT COUNT(*) FROM orders must filter rows BELOW Aggregate.
    let agg_plan = LogicalPlan::Aggregate {
        group_by: vec![],
        aggr_exprs: vec![Expr::AggCall {
            func: "COUNT".to_string(),
            arg: Box::new(Expr::Literal(LiteralValue::Utf8("*".to_string()))),
        }],
        input: Box::new(scan_table("orders", None)),
    };

    let analyst = make_session("alice", &["analyst"], &[]);
    let rewritten = engine
        .authorize_and_rewrite(&analyst, agg_plan)
        .expect("rewrite aggregate");

    match &rewritten {
        LogicalPlan::Aggregate { input, .. } => match input.as_ref() {
            LogicalPlan::Filter { predicate, input } => {
                assert_eq!(*predicate, tenant_pred);
                assert!(matches!(input.as_ref(), LogicalPlan::TableScan { .. }));
            }
            other => panic!("expected RLS Filter directly below Aggregate, got {other:?}"),
        },
        other => panic!("expected Aggregate root, got {other:?}"),
    }

    // Side-channel safety: JOIN must filter BOTH sides BELOW Join.
    let join_plan = LogicalPlan::Join {
        left: Box::new(scan_table("orders", None)),
        right: Box::new(scan_table("customers", None)),
        on_left: "customer_id".to_string(),
        on_right: "id".to_string(),
    };
    let rewritten_join = engine
        .authorize_and_rewrite(&analyst, join_plan)
        .expect("rewrite join");
    match &rewritten_join {
        LogicalPlan::Join { left, right, .. } => {
            assert!(matches!(left.as_ref(), LogicalPlan::Filter { .. }));
            assert!(matches!(right.as_ref(), LogicalPlan::Filter { .. }));
        }
        other => panic!("expected Join root, got {other:?}"),
    }

    // Exempt admin sees unfiltered TableScan.
    engine
        .try_add_abac_policy(AbacPolicy::allow("admin-all", "*").with_role("admin"))
        .expect("valid rule");
    let admin = make_session("root", &["admin"], &[]);
    let admin_plan = engine
        .authorize_and_rewrite(&admin, scan_table("orders", None))
        .expect("admin rewrite");
    assert!(matches!(admin_plan, LogicalPlan::TableScan { .. }));
}

#[test]
fn dynamic_masking_rewrites_plan_and_prevents_double_masking() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-patients", "prod.pii.patients").with_role("analyst"),
        )
        .expect("valid rule");
    engine
        .try_add_mask_rule(
            ColumnMaskRule::new("prod.pii.patients", "ssn", MaskKind::PartialMask)
                .with_exempt_role("compliance"),
        )
        .expect("valid rule");

    let nested_proj = LogicalPlan::Projection {
        exprs: vec![
            Expr::Column("ssn".to_string()),
            Expr::Column("name".to_string()),
        ],
        input: Box::new(LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("ssn".to_string()),
                Expr::Column("name".to_string()),
            ],
            input: Box::new(scan_table("patients", Some(vec!["ssn", "name"]))),
        }),
    };

    let analyst = make_session("alice", &["analyst"], &[]);
    let rewritten = engine
        .authorize_and_rewrite(&analyst, nested_proj)
        .expect("mask rewrite");

    match &rewritten {
        LogicalPlan::Projection { exprs, input } => {
            // Outer projection must NOT double-wrap ssn after inner projection masked it.
            assert_eq!(exprs[0], Expr::Column("ssn".to_string()));
            assert_eq!(exprs[1], Expr::Column("name".to_string()));
            match input.as_ref() {
                LogicalPlan::Projection { exprs: inner, .. } => {
                    assert_eq!(
                        inner[0],
                        Expr::MaskCall {
                            func: "PARTIAL_MASK".to_string(),
                            arg: Box::new(Expr::Column("ssn".to_string())),
                        }
                    );
                    assert_eq!(inner[1], Expr::Column("name".to_string()));
                }
                other => panic!("expected inner Projection, got {other:?}"),
            }
        }
        other => panic!("expected outer Projection, got {other:?}"),
    }

    // Bare TableScan with masked projected column must emit a masking Projection.
    let bare = engine
        .authorize_and_rewrite(&analyst, scan_table("patients", Some(vec!["ssn", "name"])))
        .expect("bare scan rewrite");
    assert!(matches!(bare, LogicalPlan::Projection { .. }));
}

#[test]
fn all_five_mask_transformers_and_edge_cases() {
    let ssn = LiteralValue::Utf8("123-45-6789".to_string());

    assert_eq!(
        apply_mask_value(MaskKind::Redact, &ssn, b""),
        LiteralValue::Utf8("[REDACTED]".to_string())
    );
    assert_eq!(
        apply_mask_value(MaskKind::Redact, &LiteralValue::Null, b""),
        LiteralValue::Null
    );

    assert_eq!(
        apply_mask_value(MaskKind::PartialMask, &ssn, b""),
        LiteralValue::Utf8("*******6789".to_string())
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::PartialMask,
            &LiteralValue::Utf8("1234".to_string()),
            b""
        ),
        LiteralValue::Utf8("****".to_string())
    );

    let h1 = apply_mask_value(MaskKind::Sha256Salted, &ssn, b"salt-a");
    let h2 = apply_mask_value(MaskKind::Sha256Salted, &ssn, b"salt-a");
    let h3 = apply_mask_value(MaskKind::Sha256Salted, &ssn, b"salt-b");
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);
    assert_eq!(
        apply_mask_value(MaskKind::Sha256Salted, &LiteralValue::Null, b"salt-a"),
        LiteralValue::Null
    );

    assert_eq!(
        apply_mask_value(MaskKind::Nullify, &ssn, b""),
        LiteralValue::Null
    );

    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Int64(47),
            b""
        ),
        LiteralValue::Int64(40)
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Int64(-3),
            b""
        ),
        LiteralValue::Int64(-10)
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 0 },
            &LiteralValue::Int64(47),
            b""
        ),
        LiteralValue::Null
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 5 },
            &LiteralValue::Float64(f64::NAN),
            b""
        ),
        LiteralValue::Null
    );
}

#[test]
fn oidc_saml_and_ldap_federation_with_ttl_and_cycle_safety() {
    let gateway = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(b"super-secret-oidc-key-32-bytes!!".to_vec()),
        expected_oidc_issuer: "https://idp.craton.test".to_string(),
        expected_oidc_audience: "bolt-enterprise".to_string(),
        saml_secret: Zeroizing::new(b"super-secret-saml-key-32-bytes!!".to_vec()),
        expected_saml_issuer: "https://saml.craton.test".to_string(),
        expected_saml_audience: "bolt-bi".to_string(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(99),
        group_role_map: None,
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    });

    // OIDC valid token exchange.
    let mut attrs = BTreeMap::new();
    attrs.insert("department".to_string(), "finance".to_string());
    let claims = OidcClaims {
        iss: "https://idp.craton.test".to_string(),
        sub: "alice@craton.test".to_string(),
        aud: "bolt-enterprise".to_string(),
        exp: 2000,
        nbf: Some(1000),
        iat: 1000,
        groups: vec!["analyst".to_string()],
        attributes: attrs.clone(),
        tenant_id: None,
        jti: None,
    };
    let jwt = gateway.sign_oidc_jwt(&claims).expect("sign jwt");
    let session = gateway
        .exchange_oidc_token(&jwt, QueryId(1), 1500)
        .expect("valid jwt");
    assert_eq!(session.user, "alice@craton.test");
    assert_eq!(session.tenant_id, TenantId(99));

    // OIDC expired / before-nbf / tampered / alg:none rejected.
    assert!(gateway.verify_oidc_jwt(&jwt, 999).is_err());
    assert!(gateway.verify_oidc_jwt(&jwt, 2000).is_err());
    let tampered = format!("{jwt}x");
    assert!(gateway.verify_oidc_jwt(&tampered, 1500).is_err());
    let parts: Vec<&str> = jwt.split('.').collect();
    let none_jwt = format!(
        "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0.{}.{}",
        parts[1], parts[2]
    );
    assert!(gateway.verify_oidc_jwt(&none_jwt, 1500).is_err());

    // SAML valid + tampered + expired.
    let mut assertion = SamlAssertion {
        issuer: "https://saml.craton.test".to_string(),
        subject: "bob@craton.test".to_string(),
        audience: "bolt-bi".to_string(),
        not_before: 1000,
        not_on_or_after: 2000,
        attributes: attrs,
        groups: vec!["viewer".to_string()],
        signature_b64: String::new(),
        tenant_id: None,
        assertion_id: None,
    };
    gateway
        .sign_saml_assertion(&mut assertion)
        .expect("sign saml");
    let saml_session = gateway
        .verify_saml_assertion(&assertion, QueryId(2), 1500)
        .expect("valid saml");
    assert_eq!(saml_session.user, "bob@craton.test");
    assert!(gateway
        .verify_saml_assertion(&assertion, QueryId(2), 2000)
        .is_err());

    let mut bad_saml = assertion.clone();
    bad_saml.groups.push("admin".to_string());
    assert!(gateway
        .verify_saml_assertion(&bad_saml, QueryId(2), 1500)
        .is_err());

    // LDAP nested groups with cycle + TTL cache expiry.
    let mut cache = LdapGroupCache::new(60);
    cache.set_user_groups("carol", vec!["grp_a".to_string()]);
    cache.set_nested_groups("grp_a", vec!["grp_b".to_string()]);
    cache.set_nested_groups("grp_b", vec!["grp_a".to_string(), "grp_exec".to_string()]);
    cache.map_group_role("grp_exec", "executive_reader");

    let roles = cache.resolve_roles("carol", 100);
    assert!(roles.contains(&"executive_reader".to_string()));
    assert!(cache.is_cached("carol", 159));
    assert_eq!(cache.resolve_roles("carol", 159), roles);
    assert!(!cache.is_cached("carol", 160));

    // Directory mutation invalidates cache so updated membership takes effect immediately.
    cache.set_nested_groups("grp_b", vec!["grp_a".to_string()]);
    assert!(!cache.is_cached("carol", 100));
    let updated = cache.resolve_groups("carol", 100);
    assert!(!updated.contains(&"grp_exec".to_string()));
    assert!(cache.is_cached("carol", 159));
    assert!(!cache.is_cached("carol", 160));
}

#[test]
fn sql_literal_scrubbing_handles_pii_escapes_and_identifiers() {
    assert_eq!(
        scrub_sql_literals(
            "SELECT col1, t2.ssn FROM tbl_2025 WHERE ssn = '123-45-6789' AND age >= 42"
        ),
        "SELECT col1, t2.ssn FROM tbl_2025 WHERE ssn = $1 AND age >= $2"
    );
    assert_eq!(
        scrub_sql_literals(
            "SELECT \"col1\" FROM users WHERE name = 'O''Brien' AND delta = -12.5e-2 AND id = $1"
        ),
        "SELECT \"col1\" FROM users WHERE name = $1 AND delta = $2 AND id = $1"
    );
    assert_eq!(
        scrub_sql_literals("SELECT * FROM users WHERE pin = 'unterminated-secret"),
        "SELECT * FROM users WHERE pin = $1"
    );
    assert_eq!(
        scrub_sql_literals("SELECT a-1 FROM t"),
        "SELECT a-$1 FROM t"
    );
}

#[test]
fn merkle_audit_chain_tamper_detection_worm_and_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let worm_path = dir.path().join("audit.ndjson");
    let key = [0x42u8; 32];

    let log = MerkleAuditLog::new(
        key,
        AuditConfig {
            max_buffered_entries: 2,
            fail_closed: true,
            worm_path: Some(worm_path.clone()),
            ..AuditConfig::default()
        },
    )
    .expect("audit log init");

    let rec = |qid: u64, sql: &str| AuditRecord {
        timestamp_ms: 1_700_000_000_000 + qid,
        query_id: QueryId(qid),
        tenant_id: TenantId(1),
        user: "alice".to_string(),
        action: "SELECT".to_string(),
        tables: vec!["patients".to_string()],
        columns: vec!["ssn".to_string()],
        policy_decisions: vec!["ALLOW:p1".to_string()],
        sanitized_sql: Some(sql.to_string()),
        succeeded: true,
    };

    let e0 = log
        .append_record(rec(1, "SELECT ssn FROM patients WHERE ssn = '999-99-9999'"))
        .expect("append 1");
    assert!(!e0.payload_json.contains("999-99-9999"));
    assert!(e0.payload_json.contains("$1"));

    log.append_record(rec(2, "SELECT 1")).expect("append 2");
    log.verify_chain().expect("valid chain");
    assert_eq!(log.verify_worm_file(&worm_path).expect("worm verify"), 2);

    // Fail-closed backpressure rejects the 3rd event when buffer is full.
    let err = log
        .append_record(rec(3, "SELECT 2"))
        .expect_err("buffer full must fail closed");
    assert!(matches!(err, BoltError::SecurityViolation(_)));

    // Tamper detection on snapshot entries.
    let mut tampered = log.entries();
    tampered[0].payload_json.push(' ');
    assert!(verify_entries(&key, &tampered).is_err());

    // Tamper detection on WORM file.
    let contents = fs::read_to_string(&worm_path).expect("read worm");
    drop(log); // The open log holds the file's writer lock.
    fs::write(&worm_path, contents.replace("alice", "mallory")).expect("tamper worm");
    let verifier = MerkleAuditLog::new(key, AuditConfig::default()).expect("verifier");
    assert!(verifier.verify_worm_file(&worm_path).is_err());
}

#[test]
fn merkle_audit_group_commit_concurrent_worm_integrity() {
    use std::sync::{Arc, Barrier};

    let dir = tempfile::tempdir().expect("tempdir");
    let worm_path = dir.path().join("concurrent_worm.ndjson");
    let key = [0x99u8; 32];
    let log = Arc::new(
        MerkleAuditLog::new(
            key,
            AuditConfig {
                max_buffered_entries: 1024,
                fail_closed: true,
                worm_path: Some(worm_path.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("audit log init"),
    );

    let threads = 8usize;
    let per_thread = 12usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let log = Arc::clone(&log);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for i in 0..per_thread {
                log.append_payload(
                    (t * 1000 + i) as u64,
                    format!("{{\"thread\":{t},\"seq\":{i}}}"),
                )
                .expect("concurrent append");
            }
        }));
    }
    for h in handles {
        h.join().expect("thread join");
    }

    let expected_total = threads * per_thread;
    assert_eq!(log.len(), expected_total);
    log.verify_chain().expect("in-memory chain valid");
    assert_eq!(
        log.verify_worm_file(&worm_path).expect("worm file valid"),
        expected_total
    );
}

#[test]
fn envelope_encryption_craton_hsm_and_tamper_rejection() {
    let hsm = LocalHsmKmsProvider::new_craton_hsm(0);
    assert_eq!(hsm.provider_kind(), KmsProviderKind::CratonHsmPkcs11);
    hsm.generate_kek("kek-prod-1").expect("generate kek");

    let key_aad = b"tenant=7;file=spill_001.bin";
    let (dek, wrapped) = hsm
        .generate_data_key("kek-prod-1", key_aad)
        .expect("generate dek");
    assert_eq!(format!("{dek:?}"), "PlaintextDek([REDACTED])");

    let unwrapped = hsm.decrypt_data_key(&wrapped, key_aad).expect("unwrap dek");
    assert_eq!(dek.as_bytes(), unwrapped.as_bytes());

    // Wrong AAD must fail authentication.
    assert!(hsm.decrypt_data_key(&wrapped, b"tenant=8").is_err());

    // Wrong provider kind must fail.
    let mut wrong_provider = wrapped.clone();
    wrong_provider.provider = KmsProviderKind::AwsKms;
    assert!(hsm.decrypt_data_key(&wrong_provider, key_aad).is_err());

    // Envelope encrypt/decrypt + ciphertext tamper rejection.
    let plaintext = b"sensitive-nvme-spill-page-data";
    let env = EnvelopeCipher::encrypt(&dek, plaintext, key_aad).expect("encrypt");
    let roundtrip = EnvelopeCipher::decrypt(&unwrapped, &env, key_aad).expect("decrypt");
    assert_eq!(roundtrip, plaintext);

    assert!(EnvelopeCipher::decrypt(&unwrapped, &env, b"wrong-aad").is_err());
    let mut tampered_env = env.clone();
    tampered_env.ciphertext[0] ^= 0x01;
    assert!(EnvelopeCipher::decrypt(&unwrapped, &tampered_env, key_aad).is_err());

    // Audit root signing + verification.
    let root = "abcdef0123456789";
    let sig = hsm.sign_audit_root("kek-prod-1", root).expect("sign root");
    hsm.verify_audit_root_signature("kek-prod-1", root, &sig)
        .expect("verify root sig");
    assert!(hsm
        .verify_audit_root_signature("kek-prod-1", "deadbeef", &sig)
        .is_err());
}

#[test]
fn fips_mode_reports_expected_status() {
    let status = verify_fips_mode().expect("fips check");
    if cfg!(feature = "fips") {
        assert!(status.enabled);
        assert!(status.self_tests_passed);
        assert_eq!(status.checks.len(), 4);
    } else {
        assert!(!status.enabled);
        assert!(!status.self_tests_passed);
        assert!(status.checks.is_empty());
    }
}

#[test]
fn masking_bypasses_rls_projection_worm_restart_and_scrubber_regressions() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
        .expect("valid rule");
    engine
        .try_add_rls_rule(RlsRule::new(
            "prod.pii.patients",
            Expr::Binary {
                left: Box::new(Expr::Column("tenant_id".into())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
            },
        ))
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "ssn",
            MaskKind::Redact,
        ))
        .expect("valid rule");
    let analyst = make_session("alice", &["analyst"], &[]);

    // 1. SELECT * (projection: None) on masked table is denied fail-closed.
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, scan_table("patients", None)),
        Err(BoltError::PermissionDenied(_))
    ));

    // 2. Limit(Filter(TableScan)) still wraps masked column in Projection and injects RLS column.
    let limited = LogicalPlan::Limit {
        count: 10,
        input: Box::new(LogicalPlan::Filter {
            predicate: Expr::Binary {
                left: Box::new(Expr::Column("id".into())),
                op: BinaryOp::Gt,
                right: Box::new(Expr::Literal(LiteralValue::Int64(0))),
            },
            input: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
        }),
    };
    let rewritten = engine.authorize_and_rewrite(&analyst, limited).unwrap();
    assert!(matches!(rewritten, LogicalPlan::Projection { .. }));

    // 3. User-supplied MaskCall("NOOP", Column("ssn")) still wraps inner Column("ssn").
    let spoofed = LogicalPlan::Projection {
        exprs: vec![Expr::MaskCall {
            func: "NOOP".into(),
            arg: Box::new(Expr::Column("ssn".into())),
        }],
        input: Box::new(scan_table("patients", Some(vec!["ssn"]))),
    };
    let rewritten_spoof = engine.authorize_and_rewrite(&analyst, spoofed).unwrap();
    match &rewritten_spoof {
        LogicalPlan::Projection { exprs, .. } => match &exprs[0] {
            Expr::MaskCall { arg, .. } => {
                assert!(matches!(arg.as_ref(), Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected MaskCall, got {other:?}"),
        },
        other => panic!("expected Projection, got {other:?}"),
    }

    // 4. ORDER BY masked column is denied (including case/qualified variants).
    let sorted = LogicalPlan::Sort {
        by: vec!["patients.SSN".into()],
        input: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
    };
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, sorted),
        Err(BoltError::PermissionDenied(_))
    ));

    // 4b. Bare Join without outer Projection on masked table fails closed.
    let bare_join = LogicalPlan::Join {
        left: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
        right: Box::new(scan_table("orders", Some(vec!["id", "amt"]))),
        on_left: "id".into(),
        on_right: "id".into(),
    };
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, bare_join),
        Err(BoltError::PermissionDenied(_))
    ));

    // 4c. Weaker mask rule never downgrades a stricter mask rule on the same column.
    engine
        .try_add_mask_rule(ColumnMaskRule::new("*", "ssn", MaskKind::PartialMask))
        .expect("valid rule");
    let proj_upper = LogicalPlan::Projection {
        exprs: vec![Expr::Column("SSN".into())],
        input: Box::new(scan_table("patients", Some(vec!["ssn"]))),
    };
    let rewritten_upper = engine.authorize_and_rewrite(&analyst, proj_upper).unwrap();
    match &rewritten_upper {
        LogicalPlan::Projection { exprs, .. } => {
            assert!(matches!(&exprs[0], Expr::MaskCall { func, .. } if func == "REDACT"));
        }
        other => panic!("expected Projection, got {other:?}"),
    }

    // 4d. ExchangeScan cannot bypass logical plan authorization.
    assert!(matches!(
        engine.authorize_and_rewrite(
            &analyst,
            LogicalPlan::ExchangeScan {
                stage_id: bolt_core_spi::StageId(0)
            }
        ),
        Err(BoltError::PermissionDenied(_))
    ));

    // 4e. Standard SQL backslash before closing quote does not leak the next literal.
    let scrubbed = scrub_sql_literals(r"SELECT 'c:\temp\' , 'alice_secret_pw', .123456, E'x\'y'");
    assert!(!scrubbed.contains("alice_secret_pw"));
    assert!(!scrubbed.contains("123456"));
    assert!(!scrubbed.contains("temp"));

    // 5. WORM audit log resumes cleanly across restart without index reset, and rejects tampered tail.
    let dir = tempfile::tempdir().unwrap();
    let worm = dir.path().join("restart.ndjson");
    let key = [0x11u8; 32];
    {
        let log1 = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .unwrap();
        log1.append_payload(1, "{\"a\":1}".into()).unwrap();
        log1.append_payload(2, "{\"a\":2}".into()).unwrap();
    }
    let log2 = MerkleAuditLog::new(
        key,
        AuditConfig {
            worm_path: Some(worm.clone()),
            ..AuditConfig::default()
        },
    )
    .unwrap();
    let e2 = log2.append_payload(3, "{\"a\":3}".into()).unwrap();
    assert_eq!(e2.index, 2);
    assert_eq!(log2.verify_worm_file(&worm).unwrap(), 3);

    // 6. SQL scrubber handles hex literals, dollar-quoted strings, and backslash escapes.
    let scrubbed = scrub_sql_literals("SELECT 0xDEADBEEF, $$secret_pw$$, E'O\\'Brien'");
    assert!(!scrubbed.contains("DEADBEEF"));
    assert!(!scrubbed.contains("secret_pw"));
    assert!(!scrubbed.contains("Brien"));

    // 7. Empty HMAC secret rejected; unmapped LDAP groups not promoted to RBAC roles.
    let bad_gw = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(Vec::new()),
        expected_oidc_issuer: "iss".into(),
        expected_oidc_audience: "aud".into(),
        saml_secret: Zeroizing::new(Vec::new()),
        expected_saml_issuer: "iss".into(),
        expected_saml_audience: "aud".into(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(1),
        group_role_map: None,
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    });
    assert!(bad_gw
        .sign_oidc_jwt(&OidcClaims {
            iss: "iss".into(),
            sub: "u".into(),
            aud: "aud".into(),
            exp: 99,
            nbf: None,
            iat: 1,
            groups: vec![],
            attributes: BTreeMap::new(),
            tenant_id: None,
            jti: None,
        })
        .is_err());

    let mut ldap = LdapGroupCache::new(60);
    ldap.set_user_groups("bob", vec!["admin".into(), "grp_ok".into()]);
    ldap.map_group_role("grp_ok", "viewer");
    assert_eq!(ldap.resolve_roles("bob", 10), vec!["viewer".to_string()]);
}

#[test]
fn table_matching_case_insensitive_and_qualification_strict() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    // Unqualified policy only matches unqualified table, never prod.pii.users.
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-unqual", "users").with_role("analyst"))
        .expect("valid rule");
    // Case-insensitive qualified policy matches prod.pii.patients.
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-upper", "PROD.PII.PATIENTS").with_role("analyst"),
        )
        .expect("valid rule");
    // Case-insensitive schema wildcard matches prod.analytics.*.
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-schema", "PROD.ANALYTICS.*").with_role("analyst"),
        )
        .expect("valid rule");

    let analyst = make_session("alice", &["analyst"], &[]);

    // Unqualified "users" matches TableIdent::new("users") (case-insensitive).
    let unqual_scan = LogicalPlan::TableScan {
        table: TableIdent::new("USERS"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    assert!(engine.authorize_and_rewrite(&analyst, unqual_scan).is_ok());

    // Unqualified "users" MUST NOT match qualified prod.pii.users.
    let qual_users = scan_table("users", Some(vec!["id"]));
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, qual_users),
        Err(BoltError::PermissionDenied(_))
    ));

    // Qualified case-insensitive match succeeds.
    assert!(engine
        .authorize_and_rewrite(&analyst, scan_table("patients", Some(vec!["id"])))
        .is_ok());

    // Schema wildcard case-insensitive match succeeds.
    let analytics_scan = LogicalPlan::TableScan {
        table: TableIdent::qualified("prod", "analytics", "events"),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    assert!(engine
        .authorize_and_rewrite(&analyst, analytics_scan)
        .is_ok());
}

#[test]
fn quoted_columns_wildcard_projection_round_bucket_rls_trim_and_denied_audit() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "ssn",
            MaskKind::Redact,
        ))
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "salary",
            MaskKind::RoundBucket { bucket_size: 10 },
        ))
        .expect("valid rule");
    // Larger bucket_size (100) is stricter than smaller bucket_size (10).
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "salary",
            MaskKind::RoundBucket { bucket_size: 100 },
        ))
        .expect("valid rule");
    engine
        .try_add_rls_rule(RlsRule::new(
            "prod.pii.patients",
            Expr::Binary {
                left: Box::new(Expr::Column("tenant_id".into())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
            },
        ))
        .expect("valid rule");

    let analyst = make_session("alice", &["analyst"], &[]);

    // 1. Quoted column names ("ssn", `ssn`, [SSN], patients."ssn") cannot bypass masking/Sort/Join.
    let quoted_proj = LogicalPlan::Projection {
        exprs: vec![
            Expr::Column("\"ssn\"".into()),
            Expr::Column("patients.`ssn`".into()),
            Expr::Column("[SSN]".into()),
            Expr::Column("salary".into()),
        ],
        input: Box::new(scan_table("patients", Some(vec!["ssn", "salary"]))),
    };
    let rewritten = engine
        .authorize_and_rewrite(&analyst, quoted_proj)
        .expect("quoted projection rewrite");
    match &rewritten {
        LogicalPlan::Projection { exprs, .. } => {
            for e in &exprs[0..3] {
                assert!(matches!(e, Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            assert!(matches!(
                &exprs[3],
                Expr::MaskCall { func, .. } if func == "ROUND_BUCKET(100)"
            ));
        }
        other => panic!("expected Projection, got {other:?}"),
    }

    let quoted_sort = LogicalPlan::Sort {
        by: vec!["patients.\"ssn\"".into()],
        input: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
    };
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, quoted_sort),
        Err(BoltError::PermissionDenied(_))
    ));

    let quoted_join = LogicalPlan::Join {
        left: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
        right: Box::new(scan_table("orders", Some(vec!["id", "ssn"]))),
        on_left: "\"ssn\"".into(),
        on_right: "id".into(),
    };
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, quoted_join),
        Err(BoltError::PermissionDenied(_))
    ));

    // 2. Projection([Column("*")]) and Projection([Column("patients.*")]) expand explicit
    //    non-wildcard scan projections with masks applied, and fail closed when neither an
    //    explicit scan projection nor a registered schema is available.
    for star in ["*", "patients.*"] {
        let star_proj_with_cols = LogicalPlan::Projection {
            exprs: vec![Expr::Column(star.into())],
            input: Box::new(scan_table("patients", Some(vec!["id", "ssn"]))),
        };
        let rewritten_star = engine
            .authorize_and_rewrite(&analyst, star_proj_with_cols)
            .expect("explicit scan projection expands wildcard with masks");
        match &rewritten_star {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(exprs.len(), 2);
                assert!(matches!(&exprs[0], Expr::Column(c) if c == "id"));
                assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected Projection, got {other:?}"),
        }

        let star_proj_unknown = LogicalPlan::Projection {
            exprs: vec![Expr::Column(star.into())],
            input: Box::new(scan_table("patients", None)),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&analyst, star_proj_unknown),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    // 3. RLS-injected column is projected out cleanly when no outer Projection exists,
    //    and case-insensitive duplicates are not added to TableScan.projection.
    let bare_scan = scan_table("patients", Some(vec!["id"]));
    let rewritten_bare = engine
        .authorize_and_rewrite(&analyst, bare_scan)
        .expect("bare scan with RLS");
    match &rewritten_bare {
        LogicalPlan::Projection { exprs, input } => {
            assert_eq!(*exprs, vec![Expr::Column("id".into())]);
            match input.as_ref() {
                LogicalPlan::Filter { input, .. } => match input.as_ref() {
                    LogicalPlan::TableScan {
                        projection: Some(cols),
                        ..
                    } => {
                        assert_eq!(*cols, vec!["id".to_string(), "tenant_id".to_string()]);
                    }
                    other => panic!("expected TableScan, got {other:?}"),
                },
                other => panic!("expected RLS Filter, got {other:?}"),
            }
        }
        other => panic!("expected outer Projection trimming RLS column, got {other:?}"),
    }

    // Case-insensitive match avoids duplicate TENANT_ID + tenant_id in TableScan.projection.
    let scan_with_upper = scan_table("patients", Some(vec!["id", "TENANT_ID"]));
    let rewritten_upper = engine
        .authorize_and_rewrite(&analyst, scan_with_upper)
        .expect("upper tenant_id scan");
    match &rewritten_upper {
        LogicalPlan::Filter { input, .. } => match input.as_ref() {
            LogicalPlan::TableScan {
                projection: Some(cols),
                ..
            } => {
                assert_eq!(*cols, vec!["id".to_string(), "TENANT_ID".to_string()]);
            }
            other => panic!("expected TableScan, got {other:?}"),
        },
        other => panic!("expected Filter (no extra RLS col injected), got {other:?}"),
    }

    // 4. Denied query propagates fail-closed audit error instead of silently swallowing it.
    let tiny_audit = std::sync::Arc::new(
        MerkleAuditLog::with_random_key(AuditConfig {
            max_buffered_entries: 1,
            fail_closed: true,
            worm_path: None,
            ..AuditConfig::default()
        })
        .expect("tiny audit"),
    );
    tiny_audit
        .append_payload(0, "{\"fill\":true}".to_string())
        .expect("fill buffer");
    let strict_engine = UnifiedPolicyEngine::new(tiny_audit);
    let err = strict_engine
        .authorize_and_rewrite(&analyst, scan_table("patients", Some(vec!["id"])))
        .expect_err("denied query with full fail-closed audit must error");
    assert!(matches!(err, BoltError::SecurityViolation(_)));
}

#[test]
fn sql_scrubber_comments_and_worm_missing_trailing_newline() {
    // Apostrophes inside -- line comments and /* block comments */ must not invert quote parity,
    // and PII inside SQL comments must be redacted instead of copied verbatim.
    let sql = "-- don't cache alice@corp.com\nSELECT /* user's ssn=123-45-6789 /* nested's */ note */ id FROM users WHERE pw = 'super_secret_pw' AND pin = 9876";
    let scrubbed = scrub_sql_literals(sql);
    assert!(!scrubbed.contains("super_secret_pw"));
    assert!(!scrubbed.contains("9876"));
    assert!(!scrubbed.contains("alice@corp.com"));
    assert!(!scrubbed.contains("123-45-6789"));
    assert!(scrubbed.contains("-- [REDACTED]"));
    assert!(scrubbed.contains("/* [REDACTED] */"));
    assert!(scrubbed.contains("pw = $1"));
    assert!(scrubbed.contains("pin = $2"));

    // Dollar-quoted body with custom tag is scrubbed cleanly.
    let dollar_sql = "SELECT $tag$very_secret_body_value$tag$ FROM t";
    let dollar_scrubbed = scrub_sql_literals(dollar_sql);
    assert_eq!(dollar_scrubbed, "SELECT $1 FROM t");

    // Existing WORM file missing trailing newline resumes cleanly without corrupting NDJSON.
    let dir = tempfile::tempdir().expect("tempdir");
    let worm = dir.path().join("no_trailing_nl.ndjson");
    let key = [0x22u8; 32];
    {
        let log1 = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .unwrap();
        log1.append_payload(1, "{\"first\":1}".into()).unwrap();
    }
    let content = fs::read_to_string(&worm).unwrap();
    fs::write(&worm, content.trim_end_matches('\n')).unwrap();

    let log2 = MerkleAuditLog::new(
        key,
        AuditConfig {
            worm_path: Some(worm.clone()),
            ..AuditConfig::default()
        },
    )
    .unwrap();
    let e1 = log2.append_payload(2, "{\"second\":2}".into()).unwrap();
    assert_eq!(e1.index, 1);
    assert_eq!(log2.verify_worm_file(&worm).unwrap(), 2);
}

#[test]
fn federation_saml_sig_before_claims_no_issuer_leak_32b_key_and_role_map() {
    let mut role_map = BTreeMap::new();
    role_map.insert("idp-analysts".to_string(), "analyst".to_string());

    let gateway = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(b"super-secret-oidc-key-32-bytes!!".to_vec()),
        expected_oidc_issuer: "https://internal-secret-oidc-idp.corp".to_string(),
        expected_oidc_audience: "internal-secret-oidc-aud".to_string(),
        saml_secret: Zeroizing::new(b"super-secret-saml-key-32-bytes!!".to_vec()),
        expected_saml_issuer: "https://internal-secret-saml-idp.corp".to_string(),
        expected_saml_audience: "internal-secret-saml-aud".to_string(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(5),
        group_role_map: Some(role_map),
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    });

    // 1. SAML with wrong issuer AND bad signature fails on SIGNATURE first (no issuer oracle).
    let forged_saml = SamlAssertion {
        issuer: "https://wrong.example".to_string(),
        subject: "mallory".to_string(),
        audience: "wrong-aud".to_string(),
        not_before: 100,
        not_on_or_after: 200,
        attributes: BTreeMap::new(),
        groups: vec!["admin".to_string()],
        signature_b64: "AAAA".to_string(),
        tenant_id: None,
        assertion_id: None,
    };
    let err = gateway
        .verify_saml_assertion(&forged_saml, QueryId(1), 150)
        .expect_err("forged SAML must fail");
    let msg = err.to_string();
    assert!(
        msg.contains("signature"),
        "expected signature error, got: {msg}"
    );
    assert!(!msg.contains("internal-secret-saml-idp.corp"));

    // 2. Signed SAML with wrong issuer does NOT leak expected issuer in error message.
    let mut wrong_iss_saml = forged_saml;
    gateway.sign_saml_assertion(&mut wrong_iss_saml).unwrap();
    let err_iss = gateway
        .verify_saml_assertion(&wrong_iss_saml, QueryId(2), 150)
        .expect_err("wrong issuer must fail");
    assert!(!err_iss
        .to_string()
        .contains("internal-secret-saml-idp.corp"));

    // 3. OIDC role_map filters out unmapped groups and rejects future iat.
    let valid_claims = OidcClaims {
        iss: "https://internal-secret-oidc-idp.corp".to_string(),
        sub: "alice".to_string(),
        aud: "internal-secret-oidc-aud".to_string(),
        exp: 2000,
        nbf: Some(1000),
        iat: 1000,
        groups: vec!["idp-analysts".to_string(), "admin".to_string()],
        attributes: BTreeMap::new(),
        tenant_id: None,
        jti: None,
    };
    let jwt = gateway.sign_oidc_jwt(&valid_claims).unwrap();
    let session = gateway.exchange_oidc_token(&jwt, QueryId(3), 1500).unwrap();
    assert_eq!(session.roles, vec!["analyst".to_string()]);

    let future_iat_claims = OidcClaims {
        iat: 1600,
        ..valid_claims
    };
    let future_jwt = gateway.sign_oidc_jwt(&future_iat_claims).unwrap();
    assert!(gateway.verify_oidc_jwt(&future_jwt, 1500).is_err());

    // 4. Keys shorter than 32 bytes (e.g. 16 bytes) are rejected per RFC 7518.
    let short_key_gw = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(b"only-16-bytes!!!".to_vec()),
        expected_oidc_issuer: "iss".into(),
        expected_oidc_audience: "aud".into(),
        saml_secret: Zeroizing::new(b"only-16-bytes!!!".to_vec()),
        expected_saml_issuer: "iss".into(),
        expected_saml_audience: "aud".into(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(1),
        group_role_map: None,
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    });
    assert!(short_key_gw.sign_oidc_jwt(&future_iat_claims).is_err());
}

#[test]
fn kms_cached_cipher_and_domain_separated_kek_subkeys() {
    let hsm = LocalHsmKmsProvider::new_craton_hsm(1);
    let raw_kek = [0xABu8; 32];
    hsm.provision_kek("kek-domain-test", raw_kek)
        .expect("provision");

    let aad = b"tenant=1;obj=block0";
    let (dek, wrapped) = hsm.generate_data_key("kek-domain-test", aad).unwrap();

    // Cached EnvelopeCipher reuses key schedule and tracks encryption count.
    let cipher = EnvelopeCipher::new(&dek).expect("cipher init");
    let env1 = cipher.encrypt_payload(b"msg-1", aad).unwrap();
    let env2 = cipher.encrypt_payload(b"msg-2", aad).unwrap();
    assert_eq!(cipher.encrypt_count(), 2);
    assert_eq!(cipher.decrypt_payload(&env1, aad).unwrap(), b"msg-1");
    assert_eq!(cipher.decrypt_payload(&env2, aad).unwrap(), b"msg-2");

    // Raw KEK must NOT decrypt the wrapped DEK directly (proves DEK-wrap subkey derivation).
    let raw_kek_dek = bolt_security::PlaintextDek::from_bytes(raw_kek);
    let raw_env = bolt_security::EncryptedEnvelope {
        nonce: wrapped.nonce,
        ciphertext: wrapped.ciphertext.clone(),
    };
    assert!(EnvelopeCipher::decrypt(&raw_kek_dek, &raw_env, aad).is_err());

    // Unwrapping via provider succeeds with the domain-separated wrap subkey.
    let unwrapped = hsm.decrypt_data_key(&wrapped, aad).unwrap();
    assert_eq!(unwrapped.as_bytes(), dek.as_bytes());
}

#[test]
fn ldap_group_cache_fifo_eviction_at_capacity() {
    let mut cache = LdapGroupCache::with_capacity(60, 4);
    for i in 0..6 {
        cache.set_user_groups(format!("u{i}"), vec![format!("grp_{i}")]);
    }

    // Fill to capacity: u0, u1, u2, u3.
    for i in 0..4 {
        assert_eq!(
            cache.resolve_groups(&format!("u{i}"), 100 + i as u64),
            vec![format!("grp_{i}")]
        );
    }
    assert_eq!(cache.cached_len(), 4);
    for i in 0..4 {
        assert!(cache.is_cached(&format!("u{i}"), 110));
    }

    // Inserting u4 evicts the oldest entry (u0) and keeps size bounded at 4.
    assert_eq!(cache.resolve_groups("u4", 110), vec!["grp_4".to_string()]);
    assert_eq!(cache.cached_len(), 4);
    assert!(!cache.is_cached("u0", 110));
    for i in 1..=4 {
        assert!(cache.is_cached(&format!("u{i}"), 110));
    }

    // Invalidate + re-insert u1 so its old queue entry becomes stale and u2 is now oldest live.
    cache.invalidate_user("u1");
    assert_eq!(cache.resolve_groups("u1", 115), vec!["grp_1".to_string()]);
    assert_eq!(cache.cached_len(), 4);

    // Inserting u5 must skip stale u1 in the queue and evict u2, preserving refreshed u1.
    assert_eq!(cache.resolve_groups("u5", 120), vec!["grp_5".to_string()]);
    assert_eq!(cache.cached_len(), 4);
    assert!(!cache.is_cached("u2", 120));
    assert!(cache.is_cached("u1", 120));
    assert!(cache.is_cached("u3", 120));
    assert!(cache.is_cached("u4", 120));
    assert!(cache.is_cached("u5", 120));

    // Refreshing an expired entry in place keeps size bounded without evicting live peers.
    assert!(!cache.is_cached("u3", 165));
    assert_eq!(cache.resolve_groups("u3", 165), vec!["grp_3".to_string()]);
    assert_eq!(cache.cached_len(), 4);
    assert!(cache.is_cached("u3", 165));
    assert!(cache.is_cached("u1", 165));
    assert!(cache.is_cached("u4", 165));
    assert!(cache.is_cached("u5", 165));
}

#[test]
fn wildcard_tablescan_projection_denied_when_mask_active() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-patients", "prod.pii.patients").with_role("analyst"),
        )
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "ssn",
            MaskKind::PartialMask,
        ))
        .expect("valid rule");
    let analyst = make_session("alice", &["analyst"], &[]);

    for cols in [
        vec!["*"],
        vec![" * "],
        vec!["patients.*"],
        vec!["id", "patients.*"],
    ] {
        let err = engine
            .authorize_and_rewrite(&analyst, scan_table("patients", Some(cols)))
            .expect_err("wildcard projection must be denied when mask is active");
        assert!(matches!(err, BoltError::PermissionDenied(_)));
    }
    assert_eq!(engine.audit_log().len(), 4);
    engine
        .audit_log()
        .verify_chain()
        .expect("audit chain valid");
}

#[test]
fn federation_none_role_map_fails_closed_and_rejects_empty_subject() {
    let gateway = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(b"super-secret-oidc-key-32-bytes!!".to_vec()),
        expected_oidc_issuer: "https://idp.craton.test".to_string(),
        expected_oidc_audience: "bolt-enterprise".to_string(),
        saml_secret: Zeroizing::new(b"super-secret-saml-key-32-bytes!!".to_vec()),
        expected_saml_issuer: "https://saml.craton.test".to_string(),
        expected_saml_audience: "bolt-bi".to_string(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(11),
        group_role_map: None,
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    });

    // OIDC with group_role_map: None must grant zero roles.
    let oidc_claims = OidcClaims {
        iss: "https://idp.craton.test".to_string(),
        sub: "alice".to_string(),
        aud: "bolt-enterprise".to_string(),
        exp: 2000,
        nbf: None,
        iat: 1000,
        groups: vec!["admin".to_string(), "analyst".to_string()],
        attributes: BTreeMap::new(),
        tenant_id: None,
        jti: None,
    };
    let jwt = gateway.sign_oidc_jwt(&oidc_claims).unwrap();
    let session = gateway.exchange_oidc_token(&jwt, QueryId(1), 1500).unwrap();
    assert!(session.roles.is_empty());

    // OIDC empty/whitespace sub rejected.
    for bad_sub in ["", "   "] {
        let mut c = oidc_claims.clone();
        c.sub = bad_sub.to_string();
        let bad_jwt = gateway.sign_oidc_jwt(&c).unwrap();
        assert!(matches!(
            gateway.exchange_oidc_token(&bad_jwt, QueryId(2), 1500),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    // SAML with group_role_map: None must grant zero roles.
    let mut saml = SamlAssertion {
        issuer: "https://saml.craton.test".to_string(),
        subject: "bob".to_string(),
        audience: "bolt-bi".to_string(),
        not_before: 1000,
        not_on_or_after: 2000,
        attributes: BTreeMap::new(),
        groups: vec!["admin".to_string()],
        signature_b64: String::new(),
        tenant_id: None,
        assertion_id: None,
    };
    gateway.sign_saml_assertion(&mut saml).unwrap();
    let saml_session = gateway
        .verify_saml_assertion(&saml, QueryId(3), 1500)
        .unwrap();
    assert!(saml_session.roles.is_empty());

    // SAML empty/whitespace subject rejected.
    for bad_subj in ["", "  \t "] {
        let mut bad = saml.clone();
        bad.subject = bad_subj.to_string();
        gateway.sign_saml_assertion(&mut bad).unwrap();
        assert!(matches!(
            gateway.verify_saml_assertion(&bad, QueryId(4), 1500),
            Err(BoltError::SecurityViolation(_))
        ));
    }
}

#[test]
fn quoted_and_whitespace_table_idents_cannot_bypass_deny_rls_or_masking() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-schema", "prod.pii.*").with_role("analyst"))
        .expect("valid rule");
    engine
        .try_add_abac_policy(
            AbacPolicy::deny("deny-secrets", "prod.pii.secrets").with_role("analyst"),
        )
        .expect("valid rule");
    engine
        .try_add_rls_rule(RlsRule::new(
            "prod.pii.patients",
            Expr::Binary {
                left: Box::new(Expr::Column("tenant_id".into())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
            },
        ))
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "ssn",
            MaskKind::Redact,
        ))
        .expect("valid rule");

    let analyst = make_session("alice", &["analyst"], &[]);

    // Explicit deny cannot be bypassed via quoted or whitespace-padded table names.
    for bypass_name in [
        "\"secrets\"",
        "secrets ",
        " `secrets` ",
        "[SECRETS]",
        " \"SECRETS\" ",
    ] {
        let plan = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", bypass_name),
            projection: Some(vec!["id".into()]),
            snapshot: None,
            branch: None,
        };
        assert!(
            matches!(
                engine.authorize_and_rewrite(&analyst, plan),
                Err(BoltError::PermissionDenied(_))
            ),
            "deny rule must block {bypass_name:?}"
        );
    }

    // RLS and DDM still apply when table segments are quoted or padded with whitespace.
    for table in [
        TableIdent::qualified("prod", "pii", "\"patients\""),
        TableIdent::qualified("prod", "pii", "patients "),
        TableIdent::qualified(" \"PROD\" ", "`PII`", "[Patients]"),
    ] {
        let plan = LogicalPlan::TableScan {
            table,
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let rewritten = engine
            .authorize_and_rewrite(&analyst, plan)
            .expect("allowed with RLS + DDM");
        match &rewritten {
            LogicalPlan::Projection { exprs, input } => {
                assert_eq!(exprs[0], Expr::Column("id".into()));
                assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
                assert!(matches!(input.as_ref(), LogicalPlan::Filter { .. }));
            }
            other => panic!("expected Projection(Filter(TableScan)), got {other:?}"),
        }
    }

    // Doubled quotes inside quoted identifiers are unescaped consistently.
    engine
        .try_add_abac_policy(
            AbacPolicy::deny("deny-quoted", "prod.pii.\"pat\"\"ients\"").with_role("analyst"),
        )
        .expect("valid rule");
    let doubled_plan = LogicalPlan::TableScan {
        table: TableIdent::qualified("prod", "pii", "\"pat\"\"ients\""),
        projection: Some(vec!["id".into()]),
        snapshot: None,
        branch: None,
    };
    assert!(matches!(
        engine.authorize_and_rewrite(&analyst, doubled_plan),
        Err(BoltError::PermissionDenied(_))
    ));
}

#[test]
fn sql_scrubber_handles_pg16_literals_unspaced_dollar_quotes_and_trailing_dot_sci() {
    // Unspaced dollar-quoted strings (anonymous and tagged) are scrubbed while $1/$2 stay intact.
    assert_eq!(scrub_sql_literals("SELECT$$secret_pw$$"), "SELECT$1");
    assert_eq!(
        scrub_sql_literals("SELECT$tag$secret_pw$tag$ WHERE id = $1"),
        "SELECT$1 WHERE id = $1"
    );
    assert_eq!(
        scrub_sql_literals("SELECT col$name FROM t WHERE id = $2"),
        "SELECT col$name FROM t WHERE id = $2"
    );

    // PG 16+ numeric underscores, binary (0b/0B), octal (0o/0O), hex underscores, trailing-dot sci.
    let scrubbed = scrub_sql_literals(
        "SELECT 4111_1111_1111_1111, 0b1010_0101, 0B1100_0011, 0o755, 0O7_5_5, 0xDEAD_BEEF, 123.e5, 123.E-5",
    );
    assert_eq!(scrubbed, "SELECT $1, $2, $3, $4, $5, $6, $7, $8");
    for secret in ["4111", "1010", "1100", "755", "DEAD", "123", "e5", "E-5"] {
        assert!(!scrubbed.contains(secret), "leaked {secret} in {scrubbed}");
    }
}

#[test]
fn join_trims_rls_injected_columns_without_dropping_join_keys() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine init");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
        .expect("valid rule");
    engine
        .try_add_rls_rule(RlsRule::new(
            "prod.pii.orders",
            Expr::Binary {
                left: Box::new(Expr::Column("tenant_id".into())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
            },
        ))
        .expect("valid rule");
    let analyst = make_session("alice", &["analyst"], &[]);

    // Case 1: join key (`customer_id`) is in left's original projection -> left wrapped in Projection.
    let join_with_key = LogicalPlan::Join {
        left: Box::new(scan_table("orders", Some(vec!["id", "customer_id"]))),
        right: Box::new(scan_table("customers", Some(vec!["id", "name"]))),
        on_left: "customer_id".into(),
        on_right: "id".into(),
    };
    let rewritten = engine
        .authorize_and_rewrite(&analyst, join_with_key)
        .expect("join rewrite");
    match &rewritten {
        LogicalPlan::Join { left, .. } => match left.as_ref() {
            LogicalPlan::Projection { exprs, input } => {
                assert_eq!(
                    *exprs,
                    vec![
                        Expr::Column("id".into()),
                        Expr::Column("customer_id".into())
                    ]
                );
                assert!(matches!(input.as_ref(), LogicalPlan::Filter { .. }));
            }
            other => panic!("expected left Projection trimming RLS column, got {other:?}"),
        },
        other => panic!("expected Join root, got {other:?}"),
    }

    // Case 2: join key (`tenant_id`) is NOT in left's original projection -> Join kept intact and
    // wrapped in outer Projection that strips `tenant_id` from the final output.
    let join_on_rls_col = LogicalPlan::Join {
        left: Box::new(scan_table("orders", Some(vec!["id"]))),
        right: Box::new(scan_table("customers", Some(vec!["id", "name"]))),
        on_left: "tenant_id".into(),
        on_right: "id".into(),
    };
    let rewritten_outer = engine
        .authorize_and_rewrite(&analyst, join_on_rls_col)
        .expect("join on rls col rewrite");
    match &rewritten_outer {
        LogicalPlan::Projection { exprs, input } => {
            assert_eq!(
                *exprs,
                vec![
                    Expr::Column("id".into()),
                    Expr::Column("id".into()),
                    Expr::Column("name".into()),
                ]
            );
            match input.as_ref() {
                LogicalPlan::Join { left, .. } => {
                    assert!(matches!(left.as_ref(), LogicalPlan::Filter { .. }));
                }
                other => panic!("expected Join below outer Projection, got {other:?}"),
            }
        }
        other => panic!("expected outer Projection trimming RLS join key, got {other:?}"),
    }
}

#[test]
fn federation_replay_tenant_claim_clock_skew_typ_header_and_ldap_edge_cases() {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;
    use hmac::{Hmac, Mac};
    use sha2::Sha256;

    let oidc_secret = b"super-secret-oidc-key-32-bytes!!".to_vec();
    let saml_secret = b"super-secret-saml-key-32-bytes!!".to_vec();
    let mut role_map = BTreeMap::new();
    role_map.insert("grp-ops".to_string(), "operator".to_string());

    let gateway = FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(oidc_secret.clone()),
        expected_oidc_issuer: "https://idp.craton.test".to_string(),
        expected_oidc_audience: "bolt-enterprise".to_string(),
        saml_secret: Zeroizing::new(saml_secret),
        expected_saml_issuer: "https://saml.craton.test".to_string(),
        expected_saml_audience: "bolt-bi".to_string(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(10),
        group_role_map: Some(role_map),
        clock_skew_secs: 30,
        require_explicit_jwt_typ: false,
    });

    // Debug output must redact secrets.
    let dbg = format!("{gateway:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains("super-secret-oidc-key"));

    // OIDC: per-tenant override, clock skew window, and jti replay rejection.
    let claims = OidcClaims {
        iss: "https://idp.craton.test".to_string(),
        sub: "alice".to_string(),
        aud: "bolt-enterprise".to_string(),
        exp: 2000,
        nbf: Some(1000),
        iat: 1000,
        groups: vec!["grp-ops".to_string()],
        attributes: BTreeMap::new(),
        tenant_id: Some(TenantId(42)),
        jti: Some("jti-unique-1".to_string()),
    };
    let jwt = gateway.sign_oidc_jwt(&claims).unwrap();
    // 30s before nbf/iat (970 + 30 == 1000) is accepted within clock skew.
    let session = gateway.exchange_oidc_token(&jwt, QueryId(1), 970).unwrap();
    assert_eq!(session.tenant_id, TenantId(42));
    assert_eq!(session.roles, vec!["operator".to_string()]);
    // Replaying the same jti is rejected.
    assert!(gateway.exchange_oidc_token(&jwt, QueryId(2), 1500).is_err());

    // Beyond clock skew: 969 (31s early) and 2030 (30s past exp) are rejected.
    let no_jti_claims = OidcClaims {
        jti: None,
        ..claims.clone()
    };
    let jwt_no_jti = gateway.sign_oidc_jwt(&no_jti_claims).unwrap();
    assert!(gateway.verify_oidc_jwt(&jwt_no_jti, 969).is_err());
    assert!(gateway.verify_oidc_jwt(&jwt_no_jti, 2029).is_ok());
    assert!(gateway.verify_oidc_jwt(&jwt_no_jti, 2030).is_err());

    // RFC 7519: omitted typ and lowercase "jwt" are accepted; unsupported typ is rejected.
    let sign_custom = |header_json: &str| {
        let h = URL_SAFE_NO_PAD.encode(header_json.as_bytes());
        let p = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&no_jti_claims).unwrap());
        let input = format!("{h}.{p}");
        let mut mac = <Hmac<Sha256> as Mac>::new_from_slice(&oidc_secret).unwrap();
        mac.update(input.as_bytes());
        let sig = URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes());
        format!("{input}.{sig}")
    };
    assert!(gateway
        .verify_oidc_jwt(&sign_custom(r#"{"alg":"HS256"}"#), 1500)
        .is_ok());
    assert!(gateway
        .verify_oidc_jwt(&sign_custom(r#"{"alg":"HS256","typ":"jwt"}"#), 1500)
        .is_ok());
    assert!(gateway
        .verify_oidc_jwt(&sign_custom(r#"{"alg":"HS256","typ":"JWE"}"#), 1500)
        .is_err());

    // Malformed JWTs and claim validation error paths.
    assert!(gateway.verify_oidc_jwt("only.two", 1500).is_err());
    assert!(gateway.verify_oidc_jwt("!!!.abc.def", 1500).is_err());
    assert!(gateway
        .verify_oidc_jwt(
            &format!("{}.abc.def", URL_SAFE_NO_PAD.encode(b"not-json")),
            1500
        )
        .is_err());
    let valid_hdr = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
    assert!(gateway
        .verify_oidc_jwt(&format!("{valid_hdr}.abc.!!!"), 1500)
        .is_err());
    let wrong_iss = OidcClaims {
        iss: "https://wrong.test".into(),
        ..no_jti_claims.clone()
    };
    assert!(gateway
        .verify_oidc_jwt(&gateway.sign_oidc_jwt(&wrong_iss).unwrap(), 1500)
        .is_err());
    let wrong_aud = OidcClaims {
        aud: "wrong-aud".into(),
        ..no_jti_claims.clone()
    };
    assert!(gateway
        .verify_oidc_jwt(&gateway.sign_oidc_jwt(&wrong_aud).unwrap(), 1500)
        .is_err());
    let bad_window = OidcClaims {
        iat: 2000,
        exp: 2000,
        ..no_jti_claims
    };
    assert!(gateway
        .verify_oidc_jwt(&gateway.sign_oidc_jwt(&bad_window).unwrap(), 1500)
        .is_err());

    // SAML: per-tenant override, clock skew, assertion_id replay rejection, and error paths.
    let mut saml = SamlAssertion {
        issuer: "https://saml.craton.test".to_string(),
        subject: "bob".to_string(),
        audience: "bolt-bi".to_string(),
        not_before: 1000,
        not_on_or_after: 2000,
        attributes: BTreeMap::new(),
        groups: vec!["grp-ops".to_string()],
        signature_b64: String::new(),
        tenant_id: Some(TenantId(77)),
        assertion_id: Some("saml-id-1".to_string()),
    };
    gateway.sign_saml_assertion(&mut saml).unwrap();
    let saml_session = gateway
        .verify_saml_assertion(&saml, QueryId(3), 970)
        .unwrap();
    assert_eq!(saml_session.tenant_id, TenantId(77));
    assert_eq!(saml_session.roles, vec!["operator".to_string()]);
    // Replay rejected.
    assert!(gateway
        .verify_saml_assertion(&saml, QueryId(4), 1500)
        .is_err());

    // Tampering tenant_id invalidates signature.
    let mut tampered_tenant = saml.clone();
    tampered_tenant.tenant_id = Some(TenantId(1));
    assert!(gateway
        .verify_saml_assertion(&tampered_tenant, QueryId(5), 1500)
        .is_err());

    // SAML audience mismatch, invalid base64 sig, and window bounds.
    let mut bad_sig_saml = saml.clone();
    bad_sig_saml.signature_b64 = "!!!not-base64!!!".to_string();
    assert!(gateway
        .verify_saml_assertion(&bad_sig_saml, QueryId(6), 1500)
        .is_err());
    let mut bad_aud_saml = saml.clone();
    bad_aud_saml.audience = "wrong-aud".to_string();
    bad_aud_saml.assertion_id = None;
    gateway.sign_saml_assertion(&mut bad_aud_saml).unwrap();
    assert!(gateway
        .verify_saml_assertion(&bad_aud_saml, QueryId(7), 1500)
        .is_err());
    let mut skew_saml = saml;
    skew_saml.assertion_id = None;
    gateway.sign_saml_assertion(&mut skew_saml).unwrap();
    assert!(gateway
        .verify_saml_assertion(&skew_saml, QueryId(8), 969)
        .is_err());
    assert!(gateway
        .verify_saml_assertion(&skew_saml, QueryId(8), 2029)
        .is_ok());
    assert!(gateway
        .verify_saml_assertion(&skew_saml, QueryId(8), 2030)
        .is_err());

    // Gateway LDAP read-lock fast path and write-lock miss path.
    gateway.with_ldap_cache_mut(|c| {
        c.set_user_groups("carol", vec!["grp-ops".to_string()]);
        c.map_group_role("grp-ops", "operator");
    });
    assert_eq!(
        gateway.resolve_ldap_roles("carol", 100),
        vec!["operator".to_string()]
    );
    // Second call hits read-lock fast path.
    assert_eq!(
        gateway.resolve_ldap_roles("carol", 120),
        vec!["operator".to_string()]
    );

    // LdapGroupCache with ttl_secs == 0 and max_entries == 0 resolves without caching.
    let mut zero_ttl = LdapGroupCache::new(0);
    zero_ttl.set_user_groups("u", vec!["g".into()]);
    assert_eq!(zero_ttl.resolve_groups("u", 100), vec!["g".to_string()]);
    assert_eq!(zero_ttl.cached_len(), 0);
    assert_eq!(zero_ttl.get_cached_roles("u", 100), None);

    let mut zero_cap = LdapGroupCache::with_capacity(60, 0);
    zero_cap.set_user_groups("u", vec!["g".into()]);
    assert_eq!(zero_cap.resolve_groups("u", 100), vec!["g".to_string()]);
    assert_eq!(zero_cap.cached_len(), 0);
}

#[test]
fn round_bucket_edge_cases_and_fips_status_roundtrip() {
    // i64::MIN with bucket_size 10 overflows checked_mul -> fails closed to Null.
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Int64(i64::MIN),
            b""
        ),
        LiteralValue::Null
    );
    // Utf8 numeric strings, negative floats, non-numeric strings, and Bool.
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Utf8(" 47 ".into()),
            b""
        ),
        LiteralValue::Int64(40)
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Utf8(" -3.5 ".into()),
            b""
        ),
        LiteralValue::Float64(-10.0)
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Utf8("not-a-number".into()),
            b""
        ),
        LiteralValue::Null
    );
    assert_eq!(
        apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Bool(true),
            b""
        ),
        LiteralValue::Null
    );

    let status = verify_fips_mode().expect("fips status");
    let json = serde_json::to_string(&status).expect("serialize FipsStatus");
    let back: bolt_security::FipsStatus =
        serde_json::from_str(&json).expect("deserialize FipsStatus");
    assert_eq!(back, status);
}

#[test]
fn oidc_rejects_inverted_nbf_exp_window_even_with_clock_skew() {
    let gw = FederationGateway::new(FederationConfig {
        oidc_secret: zeroize::Zeroizing::new(vec![0x42u8; 32]),
        expected_oidc_issuer: "https://idp.craton.example".to_string(),
        expected_oidc_audience: "bolt-enterprise".to_string(),
        saml_secret: zeroize::Zeroizing::new(vec![0x43u8; 32]),
        expected_saml_issuer: "https://saml.craton.example".to_string(),
        expected_saml_audience: "bolt-enterprise".to_string(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(1),
        group_role_map: Some(BTreeMap::from([(
            "analysts".to_string(),
            "analyst".to_string(),
        )])),
        clock_skew_secs: 30,
        require_explicit_jwt_typ: false,
    });

    let inverted = OidcClaims {
        iss: "https://idp.craton.example".to_string(),
        sub: "alice".to_string(),
        aud: "bolt-enterprise".to_string(),
        iat: 900,
        nbf: Some(1010),
        exp: 1000,
        groups: vec!["analysts".to_string()],
        attributes: BTreeMap::new(),
        tenant_id: None,
        jti: Some("jti-inverted".to_string()),
    };
    let jwt = gw.sign_oidc_jwt(&inverted).expect("sign inverted jwt");
    let err = gw
        .verify_oidc_jwt(&jwt, 1000)
        .expect_err("nbf >= exp must be rejected even with clock skew");
    assert!(matches!(err, BoltError::SecurityViolation(_)));
}

#[test]
fn aggregate_rejects_wildcards_under_active_masks_while_allowing_count_star() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-users", "prod.pii.users").with_role("analyst"),
        )
        .expect("valid rule");
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.users",
            "ssn",
            MaskKind::Redact,
        ))
        .expect("valid rule");
    let session = make_session("alice", &["analyst"], &[]);

    // GROUP BY * must fail closed under active column masks.
    let group_star = LogicalPlan::Aggregate {
        group_by: vec![Expr::Column("*".to_string())],
        aggr_exprs: vec![],
        input: Box::new(scan_table("users", None)),
    };
    let err = engine
        .authorize_and_rewrite(&session, group_star)
        .expect_err("GROUP BY * must be denied when mask is active");
    assert!(matches!(err, BoltError::PermissionDenied(_)));
    assert!(err.to_string().contains("GROUP BY"));

    // MIN(*) must also fail closed under active column masks.
    let min_star = LogicalPlan::Aggregate {
        group_by: vec![],
        aggr_exprs: vec![Expr::AggCall {
            func: "MIN".to_string(),
            arg: Box::new(Expr::Column("*".to_string())),
        }],
        input: Box::new(scan_table("users", None)),
    };
    let err = engine
        .authorize_and_rewrite(&session, min_star)
        .expect_err("MIN(*) must be denied when mask is active");
    assert!(matches!(err, BoltError::PermissionDenied(_)));
    assert!(err.to_string().contains("non-COUNT"));

    // COUNT(*) counts rows without exposing masked values and remains allowed.
    let count_star = LogicalPlan::Aggregate {
        group_by: vec![],
        aggr_exprs: vec![Expr::AggCall {
            func: "COUNT".to_string(),
            arg: Box::new(Expr::Column("*".to_string())),
        }],
        input: Box::new(scan_table("users", None)),
    };
    engine
        .authorize_and_rewrite(&session, count_star)
        .expect("COUNT(*) remains allowed");
}

#[test]
fn rls_does_not_duplicate_wildcard_tablescan_projection_and_denied_mask_root_audits_deny() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    engine
        .try_add_abac_policy(
            AbacPolicy::allow("allow-orders", "prod.pii.orders").with_role("analyst"),
        )
        .expect("valid rule");
    engine
        .try_add_rls_rule(RlsRule::new(
            "prod.pii.orders",
            Expr::Binary {
                left: Box::new(Expr::Column("tenant_id".to_string())),
                op: BinaryOp::Eq,
                right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
            },
        ))
        .expect("valid rule");
    let session = make_session("alice", &["analyst"], &[]);

    let plan = scan_table("orders", Some(vec!["*"]));
    let rewritten = engine
        .authorize_and_rewrite(&session, plan)
        .expect("rewrite wildcard scan with RLS");
    // Must be Filter(TableScan(projection: Some(["*"]))) without duplicating tenant_id or adding Projection.
    match &rewritten {
        LogicalPlan::Filter { input, .. } => match input.as_ref() {
            LogicalPlan::TableScan { projection, .. } => {
                assert_eq!(*projection, Some(vec!["*".to_string()]));
            }
            other => panic!("expected TableScan under RLS Filter, got {other:?}"),
        },
        other => panic!("expected RLS Filter at root, got {other:?}"),
    }

    // Adding a mask and running a bare TableScan (projection: None) must audit a DENY decision.
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.orders",
            "card_no",
            MaskKind::Redact,
        ))
        .expect("valid rule");
    let denied = engine
        .authorize_and_rewrite(&session, scan_table("orders", None))
        .expect_err("bare scan with active mask must be denied");
    assert!(matches!(denied, BoltError::PermissionDenied(_)));
    let entries = engine.audit_log().entries();
    let last = entries.last().expect("audit entry");
    assert!(
        last.payload_json
            .contains("DENY:mask-requires-explicit-projection"),
        "expected DENY decision in audit payload, got: {}",
        last.payload_json
    );
}

#[test]
fn scrubber_keeps_escape_rules_across_continued_and_mysql_dash_dash_literals() {
    // PostgreSQL joins literals separated by a newline, and the later parts keep `E` escapes.
    assert_eq!(
        scrub_sql_literals("SELECT * FROM t WHERE n = E'a'\n'it\\'s 123-45' AND x = 1"),
        "SELECT * FROM t WHERE n = $1 AND x = $2"
    );
    assert_eq!(
        scrub_sql_literals("SELECT E'a' -- it's\r\n 'b\\'secret'"),
        "SELECT $1"
    );
    // Without a newline, or after a plain literal, each literal is read on its own.
    assert_eq!(
        scrub_sql_literals("SELECT E'a', 'b\\', 'c'\n'd\\'"),
        "SELECT $1, $2, $3\n$4"
    );

    // MySQL reads `--` without a following blank as two minus signs, not as a comment.
    let mysql = |sql| scrub_sql_literals_with_dialect(sql, SqlDialect::MySql);
    for sql in [
        "SELECT 5--'abc\n secret'",
        "SELECT 5--1, \"abc\n secret\"",
        "SELECT 5--1 /* 'x\n */ + 'secret'",
    ] {
        assert_eq!(mysql(sql), "SELECT $1-- [REDACTED]");
    }
    assert_eq!(
        mysql("SELECT 5 --note\nFROM t -- it's\nWHERE a = 'secret'"),
        "SELECT $1 -- [REDACTED]\nFROM t -- [REDACTED]\nWHERE a = $2"
    );
}

#[test]
fn empty_table_name_segment_cannot_bypass_mask_or_deny_rules() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().unwrap();
    engine
        .try_add_abac_policy(AbacPolicy::allow("all", "*").with_role("analyst"))
        .unwrap();
    engine
        .try_add_mask_rule(ColumnMaskRule::new(
            "prod.pii.patients",
            "ssn",
            MaskKind::Redact,
        ))
        .unwrap();
    let session = make_session("alice", &["analyst"], &[]);
    for (catalog, namespace, name) in [
        ("", "pii", "patients"),
        ("prod", " ", "patients"),
        ("prod", "\"\"", "patients"),
    ] {
        let plan = LogicalPlan::TableScan {
            table: TableIdent::qualified(catalog, namespace, name),
            projection: Some(vec!["ssn".to_string()]),
            snapshot: None,
            branch: None,
        };
        let err = engine
            .authorize_and_rewrite(&session, plan)
            .expect_err("a name with an empty segment must be denied");
        assert!(matches!(err, BoltError::PermissionDenied(_)), "{err}");
    }
}
