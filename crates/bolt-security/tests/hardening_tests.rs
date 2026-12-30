// SPDX-License-Identifier: BUSL-1.1

//! Regression tests for review findings, through the public API only.

use std::collections::BTreeMap;

use bolt_core_spi::plan::LiteralValue;
use bolt_core_spi::{
    AuditRecord, BoltError, BoltResult, Expr, LogicalPlan, QueryId, SecurityAndGovernanceHook,
    SessionContext, TableIdent, TenantId,
};
use bolt_security::{
    apply_mask_value, AbacPolicy, AuditConfig, ColumnMaskRule, FederationConfig, FederationGateway,
    JwkKey, LocalHsmKmsProvider, MaskKind, MerkleAuditLog, OidcClaims, RlsRule,
    UnifiedPolicyEngine,
};
use zeroize::Zeroizing;

fn analyst() -> SessionContext {
    SessionContext {
        query_id: QueryId(1),
        tenant_id: TenantId(7),
        user: "alice".to_string(),
        roles: vec!["analyst".to_string()],
        attributes: BTreeMap::new(),
        source_ip: None,
    }
}

fn scan(table: TableIdent) -> LogicalPlan {
    LogicalPlan::TableScan {
        table,
        projection: Some(vec!["id".into(), "ssn".into()]),
        snapshot: None,
        branch: None,
    }
}

fn two_part(namespace: &str, name: &str) -> TableIdent {
    TableIdent {
        catalog: None,
        namespace: vec![namespace.into()],
        name: name.into(),
    }
}

fn engine_allowing(table: &str) -> UnifiedPolicyEngine {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    engine
        .try_add_abac_policy(AbacPolicy::allow("allow", table).with_role("analyst"))
        .expect("allow");
    engine
}

fn run(engine: &UnifiedPolicyEngine, table: TableIdent) -> BoltResult<LogicalPlan> {
    engine.authorize_and_rewrite(&analyst(), scan(table))
}

fn is_denied(res: &BoltResult<LogicalPlan>) -> bool {
    matches!(res, Err(BoltError::PermissionDenied(_)))
}

fn bool_expr(value: bool) -> Expr {
    Expr::Literal(LiteralValue::Bool(value))
}

fn nested_not(depth: usize) -> Expr {
    (1..depth).fold(bool_expr(true), |e, _| Expr::Not(Box::new(e)))
}

#[test]
fn default_ephemeral_audit_keeps_serving_after_buffer_is_full() {
    let engine = engine_allowing("*");
    let log = engine.audit_log();
    for i in 0..10_000 {
        log.append_payload(i, "{}".into()).expect("fill");
    }
    run(&engine, TableIdent::new("t")).expect("query after 10,000 audit entries");
    assert_eq!(log.len(), 10_000);
    log.verify_chain().expect("chain valid after eviction");
}

#[test]
fn unsupported_wildcard_patterns_are_rejected() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    for table in [
        "*.salaries",
        "prod.*.salaries",
        "prod.*.*",
        "prod.hr.sal_*",
        "prod.hr.\"sal*",
        ".*",
        "prod..salaries",
        "",
    ] {
        let mask = ColumnMaskRule::new(table, "ssn", MaskKind::Redact);
        assert!(engine
            .try_add_abac_policy(AbacPolicy::deny("d", table))
            .is_err());
        assert!(engine
            .try_add_rls_rule(RlsRule::new(table, bool_expr(false)))
            .is_err());
        assert!(engine.try_add_mask_rule(mask.clone()).is_err());
        assert!(engine.replace_policies(vec![], vec![], vec![mask]).is_err());
    }
    for column in ["*", "ssn_*", "patients.*", ""] {
        assert!(engine
            .try_add_mask_rule(ColumnMaskRule::new("prod.hr.*", column, MaskKind::Redact))
            .is_err());
    }
    // Supported wildcards and a quoted literal `*` stay valid.
    for table in ["*", "prod.*", "prod.hr. *", "prod.hr.\"a*b\""] {
        engine
            .try_add_mask_rule(ColumnMaskRule::new(table, "\"s*n\"", MaskKind::Redact))
            .expect("valid pattern");
    }
}

#[test]
fn short_table_name_cannot_bypass_rule_on_full_name() {
    let mask = |table: &str| {
        let engine = engine_allowing("*");
        engine
            .try_add_mask_rule(ColumnMaskRule::new(table, "ssn", MaskKind::Redact))
            .expect("mask");
        engine
    };
    for table in ["prod.pii.patients", "prod.pii.*", "prod.*"] {
        let engine = mask(table);
        for short in [
            TableIdent::new("patients"),
            TableIdent::new("Patients"),
            two_part("pii", "patients"),
            TableIdent::new("prod.pii.patients"),
            TableIdent::new("pii.patients"),
        ] {
            let res = run(&engine, short.clone());
            assert!(is_denied(&res), "rule {table}, scan {short:?}: {res:?}");
            assert!(res.unwrap_err().to_string().contains("qualify"));
        }
        // The full name is masked, and unrelated names are untouched.
        assert!(matches!(
            run(&engine, TableIdent::qualified("prod", "pii", "patients")),
            Ok(LogicalPlan::Projection { .. })
        ));
        assert!(run(&engine, TableIdent::qualified("dev", "pii", "patients")).is_ok());
    }
    assert!(run(&mask("prod.pii.patients"), TableIdent::new("orders")).is_ok());
    assert!(run(&mask("prod.pii.*"), two_part("sales", "orders")).is_ok());

    // Deny and RLS rules are covered too; rules that do not restrict this user are ignored.
    let engine = engine_allowing("*");
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "prod.hr.salaries").with_role("contractor"))
        .unwrap();
    engine
        .try_add_rls_rule(
            RlsRule::new("prod.hr.staff", bool_expr(false)).with_exempt_role("analyst"),
        )
        .unwrap();
    assert!(run(&engine, TableIdent::new("salaries")).is_ok());
    assert!(run(&engine, TableIdent::new("staff")).is_ok());
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "prod.hr.salaries").with_role("analyst"))
        .unwrap();
    engine
        .try_add_rls_rule(RlsRule::new("prod.hr.staff", bool_expr(false)))
        .unwrap();
    assert!(is_denied(&run(&engine, TableIdent::new("salaries"))));
    assert!(is_denied(&run(&engine, TableIdent::new("staff"))));
}

#[test]
fn two_part_names_work_when_an_allow_rule_names_them() {
    // Valid non-conflicting exact 2-part deny does not block unrelated ALLOW sales.*.
    let engine = engine_allowing("sales.*");
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "hr.salaries"))
        .unwrap();
    engine
        .try_add_mask_rule(ColumnMaskRule::new("sales.*", "ssn", MaskKind::Redact))
        .unwrap();
    assert!(matches!(
        run(&engine, two_part("sales", "orders")),
        Ok(LogicalPlan::Projection { .. })
    ));
    assert!(is_denied(&run(&engine, two_part("hr", "salaries"))));

    // Broad catalog-level deny `hr.*` blocks unqualified 2-part scans fail-closed.
    engine
        .try_add_abac_policy(AbacPolicy::deny("d-cat", "hr.*"))
        .unwrap();
    assert!(is_denied(&run(&engine, two_part("sales", "orders"))));
}

#[test]
fn audit_disk_error_denies_queries_only_when_fail_closed() {
    for fail_closed in [false, true] {
        let dir = tempfile::tempdir().expect("tempdir");
        let log = MerkleAuditLog::new(
            [7; 32],
            AuditConfig {
                fail_closed,
                worm_path: Some(dir.path().join("a.ndjson")),
                ..AuditConfig::default()
            },
        )
        .expect("log");
        let engine = UnifiedPolicyEngine::new(std::sync::Arc::new(log));
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow", "t").with_role("analyst"))
            .unwrap();
        // A line over the WORM line limit makes the audit write fail on the success path.
        let mut session = analyst();
        session.user = "u".repeat(bolt_security::MAX_AUDIT_LINE_BYTES);
        let res = engine.authorize_and_rewrite(&session, scan(TableIdent::new("t")));
        assert_eq!(res.is_err(), fail_closed);
    }
}

#[test]
fn rls_rule_must_leave_plan_depth_for_queries() {
    let engine = engine_allowing("t");
    assert!(engine
        .try_add_rls_rule(RlsRule::new("t", nested_not(128)))
        .is_err());
    engine
        .try_add_rls_rule(RlsRule::new("t", nested_not(64)))
        .expect("half the plan depth");
    let query = (0..50).fold(scan(TableIdent::new("t")), |input, _| LogicalPlan::Limit {
        count: 1,
        input: Box::new(input),
    });
    engine
        .authorize_and_rewrite(&analyst(), query)
        .expect("normal query on a table with the deepest allowed rule");
}

#[test]
fn partial_mask_shows_at_most_half_the_characters() {
    for (value, masked) in [
        ("1234", "****"),
        ("12345", "***45"),
        ("123456", "***456"),
        ("12345678", "****5678"),
        ("123-45-6789", "*******6789"),
    ] {
        assert_eq!(
            apply_mask_value(
                MaskKind::PartialMask,
                &LiteralValue::Utf8(value.into()),
                b""
            ),
            LiteralValue::Utf8(masked.into())
        );
    }
}

const OIDC_SECRET: [u8; 32] = [0x11; 32];

fn gateway_with_secret(secret: [u8; 32]) -> FederationGateway {
    FederationGateway::new(FederationConfig {
        oidc_secret: Zeroizing::new(secret.to_vec()),
        expected_oidc_issuer: "iss".into(),
        expected_oidc_audience: "aud".into(),
        saml_secret: Zeroizing::new(vec![0x22; 32]),
        expected_saml_issuer: "iss".into(),
        expected_saml_audience: "aud".into(),
        ldap_ttl_secs: 60,
        default_tenant_id: TenantId(1),
        group_role_map: None,
        clock_skew_secs: 0,
        require_explicit_jwt_typ: false,
    })
}

fn claims(sub: &str, jti: &str) -> OidcClaims {
    OidcClaims {
        iss: "iss".into(),
        sub: sub.into(),
        aud: "aud".into(),
        exp: 2_000,
        nbf: None,
        iat: 1_000,
        groups: vec![],
        attributes: BTreeMap::new(),
        tenant_id: None,
        jti: Some(jti.into()),
    }
}

fn hs256_with_kid(secret: &[u8], kid: &str, jti: &str) -> String {
    use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
    use hmac::{Hmac, Mac};
    let header = format!(r#"{{"alg":"HS256","typ":"JWT","kid":"{kid}"}}"#);
    let payload = serde_json::to_vec(&claims("alice", jti)).unwrap();
    let input = format!(
        "{}.{}",
        URL_SAFE_NO_PAD.encode(header),
        URL_SAFE_NO_PAD.encode(payload)
    );
    let mut mac = Hmac::<sha2::Sha256>::new_from_slice(secret).unwrap();
    mac.update(input.as_bytes());
    format!(
        "{input}.{}",
        URL_SAFE_NO_PAD.encode(mac.finalize().into_bytes())
    )
}

#[test]
fn hs256_uses_rotated_jwks_key_and_rejects_alg_confusion() {
    let rotated = [0x33u8; 32];
    let ed_public = [0x44u8; 32];
    let gw = gateway_with_secret(OIDC_SECRET).with_eddsa_jwk("ed-static", ed_public);
    gw.with_jwks_cache_mut(|c| {
        c.insert(
            "h2",
            JwkKey::HmacSha256(Zeroizing::new(rotated.to_vec())),
            1_000,
        );
        c.insert("ed", JwkKey::EdDsa(ed_public), 1_000);
    });
    let verify = |token: &str| gw.verify_oidc_jwt(token, 1_500);

    let no_kid = gw.sign_oidc_jwt(&claims("alice", "no-kid")).unwrap();
    verify(&hs256_with_kid(&rotated, "h2", "a")).expect("rotated HMAC key");
    verify(&no_kid).expect("configured secret when kid is absent");
    assert!(verify(&hs256_with_kid(&OIDC_SECRET, "unknown", "b")).is_err());
    // The old secret does not verify under the rotated kid, nor the rotated key under another kid.
    assert!(verify(&hs256_with_kid(&OIDC_SECRET, "h2", "c")).is_err());
    assert!(verify(&hs256_with_kid(&rotated, "unknown", "d")).is_err());
    // Classic confusion: a public Ed25519 key used as the HMAC secret.
    for kid in ["ed", "ed-static"] {
        assert!(verify(&hs256_with_kid(&ed_public, kid, "e")).is_err());
        assert!(verify(&hs256_with_kid(&OIDC_SECRET, kid, "f")).is_err());
    }
}

#[test]
fn concurrent_process_cannot_open_live_worm_log() {
    const CHILD_PATH: &str = "BOLT_TEST_WORM_PATH";
    let config = |path: &std::path::Path| AuditConfig {
        worm_path: Some(path.to_path_buf()),
        ..AuditConfig::default()
    };
    let key = [9u8; 32];
    if let Some(path) = std::env::var_os(CHILD_PATH) {
        let path = std::path::PathBuf::from(path);
        let err = MerkleAuditLog::new(key, config(&path)).expect_err("second writer");
        assert!(err.to_string().contains("another process"), "{err}");
        let err = bolt_security::recover_truncated_tail(&path, &path.with_extension("torn"))
            .expect_err("recovery of a live log");
        assert!(err.to_string().contains("another process"), "{err}");
        let reader = MerkleAuditLog::new(key, AuditConfig::default()).expect("reader");
        assert_eq!(reader.verify_worm_file(&path).expect("read live log"), 1);
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("live.ndjson");
    let log = MerkleAuditLog::new(key, config(&path)).expect("first writer");
    log.append_payload(1, "{}".into()).expect("append");
    let child = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "--exact",
            "concurrent_process_cannot_open_live_worm_log",
            "--nocapture",
        ])
        .env(CHILD_PATH, &path)
        .output()
        .expect("spawn child");
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    drop(log);
    MerkleAuditLog::new(key, config(&path)).expect("reopen after release");
}

#[test]
fn append_record_with_unknown_dialect_does_not_leak_literals() {
    let scrub = |log: &MerkleAuditLog, sql: &str| {
        let record = AuditRecord {
            timestamp_ms: 1,
            query_id: QueryId(1),
            tenant_id: TenantId(1),
            user: "alice".into(),
            action: "QUERY".into(),
            tables: vec![],
            columns: vec![],
            policy_decisions: vec![],
            sanitized_sql: Some(sql.into()),
            succeeded: true,
        };
        let entry = log.append_record(record).expect("append");
        let stored: AuditRecord = serde_json::from_str(&entry.payload_json).unwrap();
        stored.sanitized_sql.unwrap()
    };
    let log = MerkleAuditLog::new([1; 32], AuditConfig::default()).expect("log");
    for sql in [
        r"SELECT 'a\'secret'",
        r#"SELECT "secret""#,
        "SELECT 1 # secret",
        "SELECT $$secret$$",
    ] {
        let scrubbed = scrub(&log, sql);
        assert!(!scrubbed.contains("secret"), "{sql} -> {scrubbed}");
    }
    assert_eq!(
        scrub(&log, "SELECT a FROM t WHERE b = 'x'"),
        "SELECT a FROM t WHERE b = $1"
    );
}

// ---- APIs added with the fixes above ----

#[test]
fn append_record_uses_configured_dialect() {
    use bolt_security::SqlDialect;
    for (dialect, expected) in [
        (SqlDialect::Standard, "SELECT \"col\""),
        (SqlDialect::MySql, "SELECT $1"),
    ] {
        let log = MerkleAuditLog::new(
            [1; 32],
            AuditConfig {
                sql_dialect: Some(dialect),
                ..AuditConfig::default()
            },
        )
        .expect("log");
        let entry = log
            .append_record(AuditRecord {
                timestamp_ms: 1,
                query_id: QueryId(1),
                tenant_id: TenantId(1),
                user: "alice".into(),
                action: "QUERY".into(),
                tables: vec![],
                columns: vec![],
                policy_decisions: vec![],
                sanitized_sql: Some("SELECT \"col\"".into()),
                succeeded: true,
            })
            .expect("append");
        let stored: AuditRecord = serde_json::from_str(&entry.payload_json).unwrap();
        assert_eq!(stored.sanitized_sql.as_deref(), Some(expected));
    }
}

#[test]
fn unsealed_len_tracks_seals_and_evictions() {
    let kms = LocalHsmKmsProvider::new_craton_hsm(0);
    kms.generate_kek("k").expect("kek");
    let dir = tempfile::tempdir().expect("tempdir");
    let log = MerkleAuditLog::new(
        [1; 32],
        AuditConfig {
            max_buffered_entries: 4,
            worm_path: Some(dir.path().join("a.ndjson")),
            ..AuditConfig::default()
        },
    )
    .expect("log");
    let engine = UnifiedPolicyEngine::new(std::sync::Arc::new(log));
    let log = engine.audit_log();
    let append = |n: u64| (0..n).for_each(|i| drop(log.append_payload(i, "{}".into()).unwrap()));
    assert_eq!((log.len(), log.unsealed_len(), log.capacity()), (0, 0, 4));
    append(3);
    assert_eq!((log.len(), log.unsealed_len()), (3, 3));
    log.seal_checkpoint_before_evict(&kms, "k").expect("seal");
    assert_eq!((log.len(), log.unsealed_len()), (3, 0));
    append(3); // Evicts two sealed entries.
    assert_eq!((log.len(), log.unsealed_len()), (4, 3));
    append(1); // Evicts the last sealed entry.
    assert_eq!((log.len(), log.unsealed_len()), (4, 4));
    assert!(log.append_payload(9, "{}".into()).is_err());

    // A log that buffers nothing reports nothing.
    let unbuffered = MerkleAuditLog::new(
        [1; 32],
        AuditConfig {
            max_buffered_entries: 0,
            fail_closed: false,
            ..AuditConfig::default()
        },
    )
    .expect("log");
    unbuffered.append_payload(1, "{}".into()).expect("append");
    assert_eq!((unbuffered.len(), unbuffered.unsealed_len()), (0, 0));
    assert!(unbuffered.is_empty());
}

#[test]
fn replay_cache_limits_isolate_one_noisy_subject() {
    let gw = gateway_with_secret(OIDC_SECRET).with_replay_cache_limits(3, 2);
    let login = |sub: &str, jti: &str, now: u64| {
        gw.verify_oidc_jwt(&gw.sign_oidc_jwt(&claims(sub, jti)).unwrap(), now)
    };
    login("mallory", "m1", 1_500).expect("first");
    login("mallory", "m2", 1_500).expect("second");
    assert!(login("mallory", "m3", 1_500).is_err());
    login("alice", "a1", 1_500).expect("other subjects can still log in");
    assert!(login("alice", "a1", 1_500).is_err(), "replay");
    assert!(login("bob", "b1", 1_500).is_err(), "total capacity");
}

#[test]
fn policy_version_covers_every_change_and_never_outruns_the_rules() {
    let engine = engine_allowing("t");
    let mut last = engine.policy_version();
    let mut assert_bumped = |engine: &UnifiedPolicyEngine| {
        assert!(engine.policy_version() > last);
        last = engine.policy_version();
    };
    engine
        .try_add_mask_rule(ColumnMaskRule::new("t", "x", MaskKind::Redact))
        .unwrap();
    assert_bumped(&engine);
    engine
        .try_add_rls_rule(RlsRule::new("t", bool_expr(true)))
        .unwrap();
    assert_bumped(&engine);
    engine.register_table_schema(TableIdent::new("t"), vec!["id".into()]);
    assert_bumped(&engine);
    engine.replace_policies(vec![], vec![], vec![]).unwrap();
    assert_bumped(&engine);
    // Registering the same schema again is not a change.
    engine.register_table_schema(TableIdent::new("t"), vec!["id".into()]);
    assert_eq!(engine.policy_version(), last);

    // Version v has the mask exactly when v is odd (relative to `base`).
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    let allow = || vec![AbacPolicy::allow("a", "t")];
    let mask = || vec![ColumnMaskRule::new("t", "ssn", MaskKind::Redact)];
    let base = engine.replace_policies(allow(), vec![], vec![]).unwrap();
    std::thread::scope(|s| {
        let writer = s.spawn(|| {
            for i in 0..2_000 {
                let masks = if i % 2 == 0 { mask() } else { vec![] };
                engine.replace_policies(allow(), vec![], masks).unwrap();
            }
        });
        while !writer.is_finished() {
            let (plan, version) = engine
                .authorize_and_rewrite_versioned(&analyst(), scan(TableIdent::new("t")))
                .expect("allowed");
            let masked = matches!(plan, LogicalPlan::Projection { .. });
            assert_eq!(masked, (version - base) % 2 == 1, "version {version}");
        }
    });
}

#[test]
fn missing_namespace_and_named_two_part_scans_fail_closed() {
    let prod_patients_no_ns = TableIdent {
        catalog: Some("prod".into()),
        namespace: vec![],
        name: "patients".into(),
    };

    // (Some("prod"), [], "patients") vs ALLOW prod.* + DENY/RLS/MASK prod.public.patients or prod.public.*
    for target in ["prod.public.patients", "prod.public.*"] {
        let engine = engine_allowing("prod.*");
        engine
            .try_add_abac_policy(AbacPolicy::deny("d", target).with_role("analyst"))
            .unwrap();
        let res = run(&engine, prod_patients_no_ns.clone());
        assert!(is_denied(&res), "DENY {target}: expected deny, got {res:?}");

        let engine = engine_allowing("prod.*");
        engine
            .try_add_rls_rule(RlsRule::new(target, bool_expr(false)))
            .unwrap();
        let res = run(&engine, prod_patients_no_ns.clone());
        assert!(is_denied(&res), "RLS {target}: expected deny, got {res:?}");

        let engine = engine_allowing("prod.*");
        engine
            .try_add_mask_rule(ColumnMaskRule::new(target, "ssn", MaskKind::Redact))
            .unwrap();
        let res = run(&engine, prod_patients_no_ns.clone());
        assert!(is_denied(&res), "MASK {target}: expected deny, got {res:?}");
    }

    // Valid non-conflicting queries still succeed.
    let engine = engine_allowing("prod.*");
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "prod.public.patients").with_role("analyst"))
        .unwrap();
    assert!(run(&engine, TableIdent::qualified("prod", "sales", "orders")).is_ok());
    assert!(run(
        &engine,
        TableIdent {
            catalog: Some("prod".into()),
            namespace: vec![],
            name: "orders".into(),
        }
    )
    .is_ok());

    // (None, ["pii"], "patients") with ALLOW pii.* vs DENY/RLS/MASK prod.*
    let engine = engine_allowing("pii.*");
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "prod.*").with_role("analyst"))
        .unwrap();
    assert!(
        is_denied(&run(&engine, two_part("pii", "patients"))),
        "DENY prod.* must block 2-part pii.patients even when ALLOW pii.*"
    );

    let engine = engine_allowing("pii.*");
    engine
        .try_add_rls_rule(RlsRule::new("prod.*", bool_expr(false)))
        .unwrap();
    assert!(
        is_denied(&run(&engine, two_part("pii", "patients"))),
        "RLS prod.* must block 2-part pii.patients even when ALLOW pii.*"
    );

    let engine = engine_allowing("pii.*");
    engine
        .try_add_mask_rule(ColumnMaskRule::new("prod.*", "ssn", MaskKind::Redact))
        .unwrap();
    assert!(
        is_denied(&run(&engine, two_part("pii", "patients"))),
        "MASK prod.* must block 2-part pii.patients even when ALLOW pii.*"
    );

    // Non-conflicting exact 2-part deny does not block unrelated ALLOW hr.*.
    let engine = engine_allowing("hr.*");
    engine
        .try_add_abac_policy(AbacPolicy::deny("d", "prod.secret").with_role("analyst"))
        .unwrap();
    assert!(run(&engine, two_part("hr", "employees")).is_ok());
}

#[test]
fn hs256_unknown_or_expired_kid_never_falls_back_to_oidc_secret() {
    let rotated = [0x33u8; 32];
    let ed_public = [0x44u8; 32];
    let gw = gateway_with_secret(OIDC_SECRET);
    gw.with_jwks_cache_mut(|c| {
        c.insert(
            "h-exp",
            JwkKey::HmacSha256(Zeroizing::new(rotated.to_vec())),
            1_000,
        );
        c.insert("ed-exp", JwkKey::EdDsa(ed_public), 1_000);
    });

    // Absent kid still verifies with config.oidc_secret.
    let no_kid = gw.sign_oidc_jwt(&claims("alice", "no-kid")).unwrap();
    gw.verify_oidc_jwt(&no_kid, 1_500)
        .expect("absent kid uses configured oidc_secret");

    // Unknown kid signed with config.oidc_secret MUST fail closed.
    assert!(
        gw.verify_oidc_jwt(&hs256_with_kid(&OIDC_SECRET, "unknown-kid", "u1"), 1_500)
            .is_err(),
        "unknown HS256 kid must not fall back to oidc_secret"
    );

    // Expired HS256 kid (default TTL 3600s -> expired at 4600) MUST fail closed even with oidc_secret.
    assert!(
        gw.verify_oidc_jwt(&hs256_with_kid(&OIDC_SECRET, "h-exp", "u2"), 4_600)
            .is_err(),
        "expired HS256 kid must not fall back to oidc_secret"
    );
    assert!(
        gw.verify_oidc_jwt(&hs256_with_kid(&rotated, "h-exp", "u3"), 4_600)
            .is_err(),
        "expired HS256 kid must be rejected"
    );

    // Expired EdDSA kid presented as HS256 MUST fail closed even with oidc_secret.
    assert!(
        gw.verify_oidc_jwt(&hs256_with_kid(&OIDC_SECRET, "ed-exp", "u4"), 4_600)
            .is_err(),
        "expired EdDSA kid presented as HS256 must not fall back to oidc_secret"
    );
}

#[test]
fn audit_rejects_zero_buffer_when_fail_closed() {
    let dir = tempfile::tempdir().expect("tempdir");
    let err = MerkleAuditLog::new(
        [7; 32],
        AuditConfig {
            max_buffered_entries: 0,
            fail_closed: true,
            worm_path: Some(dir.path().join("zero.ndjson")),
            ..AuditConfig::default()
        },
    )
    .expect_err("max_buffered_entries=0 with fail_closed=true must fail");
    assert!(matches!(err, BoltError::InvalidArgument(_)), "got {err:?}");

    let err_mem = MerkleAuditLog::with_random_key(AuditConfig {
        max_buffered_entries: 0,
        fail_closed: true,
        worm_path: None,
        ..AuditConfig::default()
    })
    .expect_err("in-memory max_buffered_entries=0 with fail_closed=true must fail");
    assert!(
        matches!(err_mem, BoltError::InvalidArgument(_)),
        "got {err_mem:?}"
    );
}

#[test]
fn oidc_and_saml_trim_subject_share_replay_budget_and_reject_control_chars_in_attrs_and_groups() {
    let gw = gateway_with_secret(OIDC_SECRET).with_replay_cache_limits(10, 1);

    // Untrimmed OIDC sub is normalized and shares per_subject replay limit with trimmed sub.
    let mut c1 = claims("  alice  ", "j1");
    c1.jti = Some("j1".into());
    let tok1 = gw.sign_oidc_jwt(&c1).unwrap();
    let s1 = gw
        .exchange_oidc_token(&tok1, QueryId(1), 1_500)
        .expect("trimmed alice accepted");
    assert_eq!(s1.user, "alice");

    let tok2 = gw.sign_oidc_jwt(&claims("alice", "j2")).unwrap();
    assert!(
        gw.exchange_oidc_token(&tok2, QueryId(2), 1_500).is_err(),
        "trimmed 'alice' must share per_subject replay limit with '  alice  '"
    );

    // Untrimmed SAML subject is normalized and shares per_subject replay limit.
    let saml_gw = gateway_with_secret(OIDC_SECRET).with_replay_cache_limits(10, 1);
    let make_saml = |subj: &str, aid: &str| {
        let mut a = bolt_security::SamlAssertion {
            issuer: "iss".into(),
            subject: subj.into(),
            audience: "aud".into(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec!["eng-analysts".into()],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: Some(aid.into()),
        };
        saml_gw.sign_saml_assertion(&mut a).unwrap();
        a
    };
    let s_ctx = saml_gw
        .verify_saml_assertion(&make_saml("  bob  ", "a1"), QueryId(1), 1_500)
        .expect("trimmed bob accepted");
    assert_eq!(s_ctx.user, "bob");
    let err = saml_gw
        .verify_saml_assertion(&make_saml("bob", "a2"), QueryId(2), 1_500)
        .expect_err("trimmed 'bob' must share per_subject replay limit with '  bob  '");
    assert!(
        err.to_string().contains("too many active"),
        "unexpected error: {err}"
    );

    // Control characters in attributes (key/value) and groups are rejected for both OIDC and SAML.
    let gw_ctrl = gateway_with_secret(OIDC_SECRET);
    for (bad_groups, bad_attrs) in [
        (vec!["grp\nadmin".to_string()], BTreeMap::new()),
        (
            vec![],
            BTreeMap::from([("dept\r".to_string(), "eng".to_string())]),
        ),
        (
            vec![],
            BTreeMap::from([("dept".to_string(), "eng\x00".to_string())]),
        ),
    ] {
        let mut c = claims("alice", "ctrl-jti");
        c.groups = bad_groups.clone();
        c.attributes = bad_attrs.clone();
        let tok = gw_ctrl.sign_oidc_jwt(&c).unwrap();
        let err = gw_ctrl
            .verify_oidc_jwt(&tok, 1_500)
            .expect_err("OIDC must reject control chars in groups/attributes");
        assert!(
            err.to_string().contains("control"),
            "unexpected OIDC error: {err}"
        );

        let mut a = bolt_security::SamlAssertion {
            issuer: "iss".into(),
            subject: "alice".into(),
            audience: "aud".into(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: bad_attrs,
            groups: bad_groups,
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: None,
        };
        gw_ctrl.sign_saml_assertion(&mut a).unwrap();
        let err = gw_ctrl
            .verify_saml_assertion(&a, QueryId(1), 1_500)
            .expect_err("SAML must reject control chars in groups/attributes");
        assert!(
            err.to_string().contains("control"),
            "unexpected SAML error: {err}"
        );
    }
}

#[test]
fn concurrent_register_table_schema_matches_authorized_version() {
    let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
    engine
        .try_add_abac_policy(AbacPolicy::allow("a", "t").with_role("analyst"))
        .unwrap();
    engine
        .try_add_mask_rule(ColumnMaskRule::new("t", "ssn", MaskKind::Redact))
        .unwrap();
    let t = TableIdent::new("t");
    engine.register_table_schema(t.clone(), vec!["id".into(), "email".into(), "ssn".into()]);
    let wildcard_scan = || LogicalPlan::TableScan {
        table: t.clone(),
        projection: None,
        snapshot: None,
        branch: None,
    };

    let base = engine.policy_version();
    std::thread::scope(|s| {
        let writer = s.spawn(|| {
            for i in 0..1_000 {
                let cols = if i % 2 == 0 {
                    vec!["id".into(), "ssn".into()]
                } else {
                    vec!["id".into(), "email".into(), "ssn".into()]
                };
                engine.register_table_schema(t.clone(), cols);
            }
        });
        while !writer.is_finished() {
            let (plan, version) = engine
                .authorize_and_rewrite_versioned(&analyst(), wildcard_scan())
                .expect("wildcard expanded with registered schema");
            if version == base {
                continue;
            }
            // Odd delta -> [id, ssn] (2 cols), even delta -> [id, email, ssn] (3 cols).
            let proj_len = match &plan {
                LogicalPlan::Projection { exprs, .. } => exprs.len(),
                other => panic!("expected Projection, got {other:?}"),
            };
            let expected = if (version - base) % 2 == 1 { 2 } else { 3 };
            assert_eq!(proj_len, expected, "version {version}");
        }
    });
}
