// SPDX-License-Identifier: BUSL-1.1

use std::fs;

use bolt_core_spi::QueryId;
use bolt_observability::{
    collect_diagnostic_bundle_with_rules, scrub_pii, scrub_pii_with_high_entropy,
    scrub_pii_with_rules, CustomRedactionRule, DiagnosticBundle, EnterpriseProfiler,
    DEFAULT_MAX_DIAG_BUNDLE_BYTES,
};
use tempfile::tempdir;

#[test]
fn scrub_pii_redacts_truncated_typed_sql_literals_inside_json_strings() {
    for (prefix, secret) in [
        ("E", "my_secret_pw"),
        ("e", "lower_secret_pw"),
        ("X", "deadbeefcafe"),
        ("x", "feedfacedead"),
        ("N", "alice_pii"),
        ("n", "bob_pii"),
        ("B", "01011001"),
        ("b", "11001010"),
    ] {
        let input = format!(r#"{{"sql":"{prefix}'{secret}"}}"#);
        let scrubbed = scrub_pii(&input);
        assert!(
            !scrubbed.contains(secret),
            "leaked truncated {prefix}' literal in {input}: {scrubbed}"
        );
        assert!(
            scrubbed.contains("'[REDACTED]'"),
            "missing redaction marker for {input}: {scrubbed}"
        );
    }

    // Legitimate double-quoted surname identifiers stay intact.
    let obrien = r#"SELECT "O'Brien", "D'Angelo" FROM t WHERE pw = 'hidden'"#;
    let scrubbed = scrub_pii(obrien);
    assert!(scrubbed.contains(r#""O'Brien""#), "got: {scrubbed}");
    assert!(scrubbed.contains(r#""D'Angelo""#), "got: {scrubbed}");
    assert!(!scrubbed.contains("hidden"), "got: {scrubbed}");
}

#[test]
fn scrub_pii_redacts_quoted_email_local_part_ending_with_escaped_backslash() {
    let cases = [
        (r#"user="a\\"@example.com ok"#, r#""a\\"@example.com"#),
        (
            r#"{"from":"\"a\\\\\"@example.com"}"#,
            r#"\"a\\\\\"@example.com"#,
        ),
        (r#"user="a\\\"b"@example.com ok"#, r#""a\\\"b"@example.com"#),
    ];
    for (input, leaked) in cases {
        let scrubbed = scrub_pii(input);
        assert!(
            !scrubbed.contains(leaked),
            "leaked quoted email '{leaked}' from '{input}': {scrubbed}"
        );
        assert!(
            scrubbed.contains("[EMAIL_REDACTED]"),
            "missing [EMAIL_REDACTED] for '{input}': {scrubbed}"
        );
    }
    assert_eq!(
        scrub_pii(r#"user="a\\"@example.com ok"#),
        "user=[EMAIL_REDACTED] ok"
    );
    assert_eq!(
        scrub_pii(r#"{"from":"\"a\\\\\"@example.com"}"#),
        r#"{"from":"[EMAIL_REDACTED]"}"#
    );
    // Adjacent non-email JSON keys with escaped backslash stay intact.
    let non_email = r#"{"a":"x\\","b":"@example.com"}"#;
    assert_eq!(scrub_pii(non_email), non_email);
}

#[test]
fn redact_external_ips_handles_ipv6_double_colon_followed_by_separator_colon() {
    let dir = tempdir().unwrap();
    let input =
        "src=2001:db8:::timeout peer=2607:f8b0:4004:800::: refused lan=fe80::: ok unspec=::: end";
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        input,
        &[],
        &[],
        &[],
        true,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(
        !bundle.nvml_summary.contains("2001:db8::"),
        "leaked external IPv6 prefix: {}",
        bundle.nvml_summary
    );
    assert!(
        !bundle.nvml_summary.contains("2607:f8b0:4004:800::"),
        "leaked external IPv6 address: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("src=[IP_REDACTED]:timeout"),
        "unexpected output: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("peer=[IP_REDACTED]: refused"),
        "unexpected output: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("lan=fe80::: ok"),
        "over-redacted internal IPv6: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("unspec=::: end"),
        "over-redacted unspecified IPv6: {}",
        bundle.nvml_summary
    );
}

#[test]
fn scrub_pii_redacts_json_secret_with_over_72_byte_compound_key() {
    let prefix = "x".repeat(75);
    let secret = "super_secret_over_72_key_value";
    let input = format!(r#"{{"{prefix}_password":"{secret}"}}"#);
    let scrubbed = scrub_pii(&input);
    assert!(
        !scrubbed.contains(secret),
        "leaked secret under >72-byte compound key: {scrubbed}"
    );
    assert!(
        scrubbed.contains(r#""[REDACTED]""#),
        "expected [REDACTED] placeholder: {scrubbed}"
    );

    let escaped = format!(r#"{{"payload":"{{\"{prefix}_secret\":\"{secret}\"}}"}}"#);
    let scrubbed_esc = scrub_pii(&escaped);
    assert!(
        !scrubbed_esc.contains(secret),
        "leaked escaped JSON secret under >72-byte compound key: {scrubbed_esc}"
    );
}

#[test]
fn scrub_pii_with_high_entropy_redacts_aws_secret_and_preserves_paths() {
    let aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
    let aws_single_slash = "aB3dE5fG7hJ9kL1mN3pQ/rS5tU7vW9xY1zA3bC5d";
    let unix_path = "/usr/local/lib/python3.11/site-packages/pkg";
    let rel_path = "var/log/nvidia/driver535/ComputeCache001";
    let rel_path2 = "Users/Victor/Documents/Project2026/File1";
    let win_fwd_path = "C:/Users/Victor/Documents/Project2026/File1";
    let win_backslash_path = r"C:\Users\Victor\AppData\Local\Programs\bolt";
    let raw = format!(
        "k={aws_secret} s={aws_single_slash} u={unix_path} r={rel_path} r2={rel_path2} w={win_fwd_path} wb={win_backslash_path}"
    );
    let scrubbed = scrub_pii_with_high_entropy(&raw);
    assert!(
        !scrubbed.contains(aws_secret),
        "leaked AWS secret: {scrubbed}"
    );
    assert!(
        !scrubbed.contains(aws_single_slash),
        "leaked single-slash base64 secret: {scrubbed}"
    );
    for kept in [
        unix_path,
        rel_path,
        rel_path2,
        win_fwd_path,
        win_backslash_path,
    ] {
        assert!(
            scrubbed.contains(kept),
            "over-redacted path {kept} in: {scrubbed}"
        );
    }
    assert_eq!(scrub_pii_with_high_entropy(&scrubbed), scrubbed);
}

#[test]
fn speedscope_export_gives_phase_matching_root_name_its_own_frame() {
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(77);
    profiler.record_phase(qid, "query_77", 1_000);
    profiler.record_phase(qid, "query_77", 2_000);

    let json: serde_json::Value =
        serde_json::from_str(&profiler.export_speedscope_json(qid).unwrap()).unwrap();
    let frames = json["shared"]["frames"].as_array().unwrap();
    assert_eq!(
        frames.len(),
        2,
        "expected distinct root and phase frames: {frames:?}"
    );
    assert_eq!(frames[0]["name"], "query_77");
    assert_eq!(frames[1]["name"], "query_77");

    let samples = json["profiles"][0]["samples"].as_array().unwrap();
    assert_eq!(samples[0], serde_json::json!([0, 1]));
    assert_eq!(samples[1], serde_json::json!([0, 1]));
}

#[test]
fn scrub_pii_preserves_escaped_sql_ident_with_apostrophe_and_redacts_literal() {
    let raw = r#"{"sql": "SELECT \"O'Brien\" FROM t WHERE col = 'supersecret_row_data'"}"#;
    let scrubbed = scrub_pii(raw);
    assert!(
        !scrubbed.contains("supersecret_row_data"),
        "leaked SQL literal after escaped double-quoted identifier: {scrubbed}"
    );
    assert!(
        scrubbed.contains(r#"\"O'Brien\""#),
        "mangled escaped identifier: {scrubbed}"
    );
    assert!(scrubbed.contains("'[REDACTED]'"), "got: {scrubbed}");

    // Double-escaped JSON nesting (`\\\"O'Brien\\\"`).
    let double_esc =
        r#"{"outer":"{\"sql\":\"SELECT \\\"D'Angelo\\\" FROM t WHERE col = 'nested_secret'\"}"}"#;
    let scrubbed_de = scrub_pii(double_esc);
    assert!(
        !scrubbed_de.contains("nested_secret"),
        "leaked SQL literal after double-escaped identifier: {scrubbed_de}"
    );
    assert!(scrubbed_de.contains("'[REDACTED]'"), "got: {scrubbed_de}");

    // Typed SQL literal wrapped in escaped quotes must still be redacted.
    let typed = r#"{"msg":"\"E'secret'\""}"#;
    assert!(!scrub_pii(typed).contains("secret"));
}

#[test]
fn scrub_pii_redacts_multiline_basic_auth_header_and_json() {
    let yaml = "Authorization:\n  Basic dXNlcjpwYXNz\nnext: ok";
    let scrubbed_yaml = scrub_pii(yaml);
    assert!(
        !scrubbed_yaml.contains("dXNlcjpwYXNz"),
        "leaked multiline Basic auth credentials: {scrubbed_yaml}"
    );
    assert!(scrubbed_yaml.contains("[REDACTED]"), "got: {scrubbed_yaml}");
    assert!(scrubbed_yaml.contains("next: ok"), "got: {scrubbed_yaml}");

    let json = "{\n  \"Authorization\"\n  :\n    \"Basic YWRtaW46c2Vj\"\n}";
    let scrubbed_json = scrub_pii(json);
    assert!(
        !scrubbed_json.contains("YWRtaW46c2Vj"),
        "leaked pretty-printed JSON Basic auth credentials: {scrubbed_json}"
    );
    assert!(
        scrubbed_json.contains("\"Basic [REDACTED]\""),
        "got: {scrubbed_json}"
    );
}

#[test]
fn scrub_pii_handles_even_and_mixed_backslash_runs_before_quotes() {
    // Even backslash run (`\\"`) is a literal escaped backslash followed by a depth-0 quote.
    let kv_even = r#"password=\\"s3cr3t", host=db.internal, port=5432, status=ok"#;
    assert_eq!(
        scrub_pii(kv_even),
        r#"password=\\"[REDACTED]", host=db.internal, port=5432, status=ok"#
    );

    // Mixed run (`\\\\\"`, 5 backslashes = `\\\\` + depth-1 `\"`).
    let kv_mixed = r#"password=\\\\\"s3cr3t\", host=db.internal"#;
    assert_eq!(
        scrub_pii(kv_mixed),
        r#"password=\\\\\"[REDACTED]\", host=db.internal"#
    );

    // Bearer and Basic auth tokens after `\\"`.
    assert_eq!(
        scrub_pii(r#"Bearer \\"tok_abc", ok=1"#),
        r#"Bearer \\"[REDACTED]", ok=1"#
    );
    assert_eq!(
        scrub_pii(r#"Authorization: Basic \\"dXNlcjpwYXNz", ok=1"#),
        r#"Authorization: Basic \\"[REDACTED]", ok=1"#
    );

    // Quoted email local part preceded by `\\` (depth-0) or `\\\\\` (depth-1).
    assert_eq!(
        scrub_pii(r#"user=\\"john doe"@example.com ok"#),
        r#"user=\\[EMAIL_REDACTED] ok"#
    );
    assert_eq!(
        scrub_pii(r#"{"from":"\\\\\"john doe\"@example.com"}"#),
        r#"{"from":"\\\\[EMAIL_REDACTED]"}"#
    );

    // Secret JSON key preceded by `\\\\\` (5 backslashes = `\\\\` + depth-1 `\"`).
    let key_mixed = r#"{"a":"\\\\\"password\":\"secret_val\""}"#;
    let scrubbed_key = scrub_pii(key_mixed);
    assert!(
        !scrubbed_key.contains("secret_val"),
        "leaked secret after mixed backslash run on key: {scrubbed_key}"
    );
    assert!(scrubbed_key.contains("[REDACTED]"), "got: {scrubbed_key}");
}

#[test]
fn scrub_pii_preserves_single_line_json_cert_before_private_key() {
    let cert_begin = "-----BEGIN CERTIFICATE-----";
    let cert_body = "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEA";
    let cert_end = "-----END CERTIFICATE-----";
    let input = format!(
        r#"{{"cert":"{cert_begin}\n{cert_body}\n{cert_end}","key":"-----BEGIN RSA PRIVATE KEY-----\nSUPER_SECRET_KEY_MATERIAL\n-----END RSA PRIVATE KEY-----"}}"#
    );
    let scrubbed = scrub_pii(&input);
    assert!(
        scrubbed.contains(cert_begin),
        "lost public cert begin banner: {scrubbed}"
    );
    assert!(
        scrubbed.contains(cert_body),
        "lost public cert body: {scrubbed}"
    );
    assert!(
        scrubbed.contains(cert_end),
        "lost public cert end banner: {scrubbed}"
    );
    assert!(
        !scrubbed.contains("SUPER_SECRET_KEY_MATERIAL"),
        "leaked private key material: {scrubbed}"
    );
    assert!(
        scrubbed.contains("[REDACTED_PEM_KEY]"),
        "missing PEM redaction marker: {scrubbed}"
    );

    // Malformed `-----BEGIN foo ` directly before a real private key banner still redacts the key.
    let malformed =
        "-----BEGIN foo -----BEGIN PRIVATE KEY-----\nLEAK_ME\n-----END PRIVATE KEY-----";
    let scrubbed_malformed = scrub_pii(malformed);
    assert!(
        !scrubbed_malformed.contains("LEAK_ME"),
        "leaked private key after malformed BEGIN banner: {scrubbed_malformed}"
    );
    assert!(scrubbed_malformed.contains("[REDACTED_PEM_KEY]"));

    // Single-line JSON with a non-private END banner between the key body and the matching END banner.
    let interleaved_end = r#"{"key":"-----BEGIN RSA PRIVATE KEY-----\nSECRET_BODY\n-----END CERTIFICATE-----\n-----END RSA PRIVATE KEY-----","after":"ok"}"#;
    let scrubbed_interleaved = scrub_pii(interleaved_end);
    assert!(
        !scrubbed_interleaved.contains("SECRET_BODY"),
        "leaked secret body: {scrubbed_interleaved}"
    );
    assert!(
        scrubbed_interleaved.contains(r#""after":"ok""#),
        "lost trailing field after interleaved END banner: {scrubbed_interleaved}"
    );
}

#[test]
fn scrub_pii_redacts_apikey_kv_and_json() {
    let kv = "apikey=supersecret123&mode=fast";
    let scrubbed_kv = scrub_pii(kv);
    assert!(
        !scrubbed_kv.contains("supersecret123"),
        "leaked apikey= value: {scrubbed_kv}"
    );
    assert_eq!(scrubbed_kv, "apikey=[REDACTED]&mode=fast");

    let json = r#"{"apikey":"supersecret123"}"#;
    let scrubbed_json = scrub_pii(json);
    assert!(
        !scrubbed_json.contains("supersecret123"),
        "leaked JSON apikey value: {scrubbed_json}"
    );
    assert_eq!(scrubbed_json, r#"{"apikey":"[REDACTED]"}"#);
}

#[test]
fn scrub_pii_redacts_walrus_bracketed_and_continued_literals() {
    assert_eq!(
        scrub_pii("password := \"hunter2 x\" n=1"),
        "password := \"[REDACTED]\" n=1"
    );
    assert_eq!(
        scrub_pii("if token == \"hunter2 x\" {"),
        "if token == \"[REDACTED]\" {"
    );
    assert_eq!(scrub_pii("token:=hunter2 n=1"), "token:=[REDACTED] n=1");

    for text in [
        // Rust `{:?}` and `{:#?}` output of `Option<String>`.
        "Cfg { password: Some(\"correct hunter2\"), port: 5 }",
        "Cfg {\n    password: Some(\n        \"hunter2\",\n    ),\n    port: 5\n}",
        "{\n  \"token\": [\n    \"first\",\n    \"hunter2\"\n  ],\n  \"port\": 5\n}",
        r#"{"msg":"{\"token\": [ \"a b\", \"hunter2\" ], \"port\": 5}"}"#,
        // PostgreSQL joins literals separated by a newline, and the later parts keep `E` escapes.
        "SELECT E'a'\n'it\\'s hunter2', port: 5",
    ] {
        let scrubbed = scrub_pii(text);
        assert!(!scrubbed.contains("hunter2"), "leaked: {scrubbed}");
        assert!(scrubbed.contains("port"), "over-redacted: {scrubbed}");
    }
}

#[test]
fn scrub_pii_redacts_nested_uris_and_sub_delim_slash_passwords() {
    for (input, expected) in [
        // Nested URIs embedded inside query string, fragment, or path of an outer URI.
        (
            "https://proxy.example.com/login?next=postgres://admin:S3CR3T@db:5432/prod",
            "https://proxy.example.com/login?next=postgres://admin:[REDACTED]@db:5432/prod",
        ),
        (
            "postgres://u:p1@db?next=https://u2:S3CR3T2@db2/x",
            "postgres://u:[REDACTED]@db?next=https://u2:[REDACTED]@db2/x",
        ),
        (
            "https://example.com:8443/redir?to=//admin:S3CR3T3@internal/api",
            "https://example.com:8443/redir?to=//admin:[REDACTED]@internal/api",
        ),
        (
            "https://proxy/redirect/postgres://u2:S3CR3T4@db2/x",
            "https://proxy/redirect/postgres://u2:[REDACTED]@db2/x",
        ),
        // Outer URI stops at comma before nested scheme with sub-delim (no OOB panic).
        ("http://a/x://u:p,c@d", "http://a/x://u:[REDACTED]@d"),
        // Non-HTTP URI password containing both sub-delim (`,`, `;`, `)`) and `/` or `#`.
        (
            "postgres://admin:p4,s5/s6@db.internal:5432/prod",
            "postgres://admin:[REDACTED]@db.internal:5432/prod",
        ),
        (
            "postgres://admin:p4;s5/s6@db.internal:5432/prod",
            "postgres://admin:[REDACTED]@db.internal:5432/prod",
        ),
        (
            "postgres://admin:p4)s5/s6@db.internal:5432/prod",
            "postgres://admin:[REDACTED]@db.internal:5432/prod",
        ),
        (
            "postgres://admin:p4,s5#s6@db.internal:5432/prod",
            "postgres://admin:[REDACTED]@db.internal:5432/prod",
        ),
        (
            "postgres://admin:p4,s5/s6@db:5432/prod,redis://:p2@r1:6379/0",
            "postgres://admin:[REDACTED]@db:5432/prod,redis://:[REDACTED]@r1:6379/0",
        ),
        // Non-credential HTTP URLs with commas and emails stay accurately scrubbed.
        (
            "http://h1:80/page,alice@example.com",
            "http://h1:80/page,[EMAIL_REDACTED]",
        ),
        (
            "http://h1:80,postgres://u:pw@h2",
            "http://h1:80,postgres://u:[REDACTED]@h2",
        ),
        (
            "postgres://admin:p4,s5/s6?q=alice@example.com",
            "postgres://admin:p4,s5/s6?q=[EMAIL_REDACTED]",
        ),
        // Nested non-HTTP URI whose own password contains `/`.
        (
            "https://proxy/a?next=postgres://u:p/w@db/prod",
            "https://proxy/a?next=postgres://u:[REDACTED]@db/prod",
        ),
        // HTTP URI whose password contains both sub-delim (`,`) and `/`.
        (
            "https://u:p,s/s@db.internal/prod",
            "https://u:[REDACTED]@db.internal/prod",
        ),
        // Ensure plain HTTP host:port with path+comma+email stays intact.
        (
            "https://example.com:80/page,alice@example.com",
            "https://example.com:80/page,[EMAIL_REDACTED]",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected, "input={input}");
    }

    // Adversarial repeated sub-delim/scheme combinations must remain linear.
    let adv = [
        "a://b,".repeat(15_000),
        format!("{}@db", "a://b,".repeat(10_000)),
        format!("{}@db", "//a:b,".repeat(10_000)),
        format!("postgres://u:p,{}", "x,".repeat(20_000)),
    ];
    let start = std::time::Instant::now();
    for s in &adv {
        let _ = scrub_pii(s);
    }
    assert!(
        start.elapsed().as_secs() < 5,
        "URI redaction exhibited superlinear slowdown: {:?}",
        start.elapsed()
    );
}

#[test]
fn redact_external_ips_redacts_both_endpoints_of_range_separated_ips() {
    let dir = tempdir().unwrap();
    let input =
        "v4=203.0.113.1..203.0.113.2 v6=2001:db8::1..2001:db8::2 mixed=10.0.0.1..203.0.113.9";
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        input,
        &[],
        &[],
        &[],
        true,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(
        bundle.nvml_summary,
        "v4=[IP_REDACTED]..[IP_REDACTED] v6=[IP_REDACTED]..[IP_REDACTED] mixed=10.0.0.1..[IP_REDACTED]"
    );
}

#[test]
fn scrub_pii_redacts_ssn_card_kv_and_formatted_luhn_pans_without_touching_timestamps() {
    let kv = r#"{"ssn": "123456789", "cvv": "456", "card_number": "4532015112830366"} user_ssn=987654321"#;
    let scrubbed_kv = scrub_pii(kv);
    for secret in ["123456789", "456", "4532015112830366", "987654321"] {
        assert!(
            !scrubbed_kv.contains(secret),
            "leaked {secret} in: {scrubbed_kv}"
        );
    }
    assert_eq!(
        scrubbed_kv,
        r#"{"ssn": "[REDACTED]", "cvv": "[REDACTED]", "card_number": "[REDACTED]"} user_ssn=[REDACTED]"#
    );

    // Formatted Luhn PANs (hyphen and space separated, including 15-digit Amex) redact.
    let pans = "visa=4532-0151-1283-0366 mc=4532 0151 1283 0366 amex=3782-822463-10005";
    assert_eq!(
        scrub_pii(pans),
        "visa=[CARD_REDACTED] mc=[CARD_REDACTED] amex=[CARD_REDACTED]"
    );

    // 13-digit and 19-digit unseparated timestamps and non-Luhn formatted numbers stay untouched.
    let safe = "ts_ms=1700000000000 ts_ns=1700000000000000000 bad_luhn=4532-0151-1283-0367 zeros=0000-0000-0000-0000";
    assert_eq!(scrub_pii(safe), safe);
}

#[test]
fn scrub_pii_handles_utf8_multibyte_boundaries_without_panicking() {
    // 4-byte emoji after backslash in E'...' SQL literal.
    assert_eq!(scrub_pii("SELECT E'secret\\🦀'"), "SELECT '[REDACTED]'");

    // Truncated E'...' ending in backslash + 2-byte UTF-8 char.
    assert_eq!(scrub_pii("SELECT E'secret\\é"), "SELECT '[REDACTED]'");

    // Non-ASCII CustomRedactionRule prefix.
    let rules = [CustomRedactionRule {
        prefix: "🔑_".to_string(),
        replacement: "[KEY_REDACTED]".to_string(),
    }];
    assert_eq!(
        scrub_pii_with_rules("tok=🔑_abc123 ok", &rules),
        "tok=[KEY_REDACTED] ok"
    );

    // Quoted UTF-8 email local part.
    assert_eq!(
        scrub_pii(r#"contact="josé müller"@example.com ok"#),
        "contact=[EMAIL_REDACTED] ok"
    );
}

#[test]
fn scrub_pii_redacts_nested_uri_with_sub_delim_and_slash_password() {
    for (input, expected) in [
        (
            "https://example.com:8080?next=postgres://u:p,s/w@db/prod",
            "https://example.com:8080?next=postgres://u:[REDACTED]@db/prod",
        ),
        (
            "https://example.com:8080?next=postgres://u:p;s/w@db/prod",
            "https://example.com:8080?next=postgres://u:[REDACTED]@db/prod",
        ),
        (
            "https://example.com:8080?next=postgres://u:p)s/w@db/prod",
            "https://example.com:8080?next=postgres://u:[REDACTED]@db/prod",
        ),
        (
            "https://example.com:8080?next=postgres://u:p,s/w@db/prod,redis://:pw2@r1:6379/0",
            "https://example.com:8080?next=postgres://u:[REDACTED]@db/prod,redis://:[REDACTED]@r1:6379/0",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected, "input={input}");
    }
}

#[test]
fn scrub_pii_json_unclosed_block_comments_stay_linear() {
    let input = format!(r#"{{"sql":"{} 'top_secret'"}}"#, "/* ".repeat(20_000));
    let start = std::time::Instant::now();
    let scrubbed = scrub_pii(&input);
    assert!(
        start.elapsed().as_secs() < 5,
        "JSON unclosed /* comments took too long: {:?}",
        start.elapsed()
    );
    assert!(
        !scrubbed.contains("top_secret"),
        "leaked literal after unclosed block comments"
    );
    assert!(scrubbed.contains("'[REDACTED]'"));
}

#[test]
fn scrub_pii_redacts_json_escaped_e_string_with_single_quote() {
    let raw = serde_json::json!({"sql": "SELECT E'it\\'s my_secret', port: 5"}).to_string();
    let scrubbed = scrub_pii(&raw);
    assert!(
        !scrubbed.contains("my_secret"),
        "leaked secret after JSON-escaped E-string quote: {scrubbed}"
    );
    assert_eq!(scrubbed, r#"{"sql":"SELECT '[REDACTED]', port: 5"}"#);

    let trailing_bs = serde_json::json!({"sql": "SELECT E'a\\\\', port: 5"}).to_string();
    assert_eq!(
        scrub_pii(&trailing_bs),
        r#"{"sql":"SELECT '[REDACTED]', port: 5"}"#
    );

    let double_nested = serde_json::json!({
        "outer": serde_json::json!({"sql": "SELECT E'it\\'s nested_secret', port: 5"}).to_string()
    })
    .to_string();
    let scrubbed_nested = scrub_pii(&double_nested);
    assert!(
        !scrubbed_nested.contains("nested_secret"),
        "leaked secret in double-nested JSON E-string: {scrubbed_nested}"
    );
    assert!(scrubbed_nested.contains("port: 5"));
}

#[test]
fn scrub_pii_redacts_password_kv_json_escaped_e_string_with_single_quote() {
    let raw = serde_json::json!({"sql": "password=E'it\\'s my_secret', port: 5"}).to_string();
    let scrubbed = scrub_pii(&raw);
    assert!(
        !scrubbed.contains("my_secret"),
        "leaked secret after JSON-escaped password=E'...' quote: {scrubbed}"
    );
    assert_eq!(scrubbed, r#"{"sql":"password='[REDACTED]', port: 5"}"#);

    let double_nested = serde_json::json!({
        "outer": serde_json::json!({"sql": "password=E'it\\'s nested_secret', port: 5"}).to_string()
    })
    .to_string();
    let scrubbed_nested = scrub_pii(&double_nested);
    assert!(
        !scrubbed_nested.contains("nested_secret"),
        "leaked secret in double-nested JSON password=E'...': {scrubbed_nested}"
    );
    assert!(scrubbed_nested.contains("port: 5"));

    // Quoted key followed by `=E'...'` outside the key's quote must still redact cleanly.
    let quoted_key = r#""password"=E'it\'s outer_secret', port: 5"#;
    let scrubbed_key = scrub_pii(quoted_key);
    assert!(
        !scrubbed_key.contains("outer_secret"),
        "leaked secret after quoted key =E'...': {scrubbed_key}"
    );
    assert_eq!(scrubbed_key, r#""password"='[REDACTED]', port: 5"#);
}

#[test]
fn scrub_pii_redacts_full_space_separated_pan_in_unquoted_kv() {
    for (input, expected) in [
        ("card_number=4532 0151 1283 0366", "card_number=[REDACTED]"),
        (
            "card_number: 4532 0151 1283 0366, ok=1",
            "card_number: [REDACTED], ok=1",
        ),
        (
            "password=4532 0151 1283 0366; ok=1",
            "password=[REDACTED]; ok=1",
        ),
        (
            "session=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.4532-0151-1283-0366 ok",
            "session=[REDACTED_JWT] ok",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected, "input={input}");
    }
}

#[test]
fn scrub_pii_jwts_and_pans_stay_linear_on_adversarial_repeats() {
    let jwt_adv = format!("{}.", "eyJ_".repeat(20_000));
    let jwt_adv_dash = "eyJ-".repeat(20_000);
    let pan_adv = "1111 ".repeat(20_000);

    let start = std::time::Instant::now();
    for s in [&jwt_adv, &jwt_adv_dash, &pan_adv] {
        let _ = scrub_pii(s);
    }
    assert!(
        start.elapsed().as_secs() < 5,
        "JWT/PAN redaction exhibited superlinear slowdown: {:?}",
        start.elapsed()
    );

    // Ensure a real JWT immediately following an `eyJ_` prefix or dot still redacts.
    let real_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig_tok";
    assert_eq!(
        scrub_pii(&format!("eyJ.{real_jwt} ok")),
        "eyJ.[REDACTED_JWT] ok"
    );
    assert_eq!(
        scrub_pii(&format!("eyJ_{real_jwt} ok")),
        "[REDACTED_JWT] ok"
    );
    // Ensure a real space-separated PAN after >19 digits still redacts.
    assert_eq!(
        scrub_pii("1111 1111 1111 1111 1111 4532 0151 1283 0366"),
        "1111 1111 1111 1111 1111 [CARD_REDACTED]"
    );
}

#[test]
fn collect_diagnostic_bundle_does_not_create_output_dir_when_budget_rejected() {
    let base = tempdir().unwrap();
    let nested = base.path().join("does").join("not").join("exist");
    let err = collect_diagnostic_bundle_with_rules(&nested, "ok", &[], &[], &[], false, 10)
        .expect_err("tiny budget must fail");
    assert!(
        err.to_string().contains("smaller than minimal envelope"),
        "unexpected error: {err}"
    );
    assert!(
        !nested.exists(),
        "rejected budget call must not leave empty directories behind"
    );

    // Valid budget still creates the nested directory and writes the bundle atomically.
    let path = collect_diagnostic_bundle_with_rules(
        &nested,
        "ok",
        &[],
        &[],
        &[],
        false,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    assert!(path.exists());
}

#[test]
fn scrub_pii_redacts_eyk_prefixed_jwt() {
    // Base64url header starting with `{"` followed by a byte in 0x80..=0xbf encodes to `eyK...`.
    let hdr = "eyKfooBarBazQux";
    let jwt = format!("{hdr}.eyJzdWIiOiIxIn0.sig_tok_123");
    assert_eq!(
        scrub_pii(&format!("auth={jwt} ok")),
        "auth=[REDACTED_JWT] ok"
    );
}

#[test]
fn collect_diagnostic_bundle_snaps_raw_cap_before_space_separated_pan() {
    let max_bytes = 1024;
    let raw_cap = max_bytes * 4;
    for label in ["card_number=", "charged "] {
        let pan = "4532 0151 1283 0366";
        for offset in [7usize, 12, 17, 18] {
            // Place a large secret token before the PAN so scrubbing shrinks it well below
            // `max_bytes`, keeping the raw_cap cut site inside the final bundle JSON.
            let prefix_len = raw_cap - offset - label.len();
            let secret_val_len = prefix_len - "token=".len() - 1;
            let secret = format!("token={} ", "S".repeat(secret_val_len));
            let nvml = format!("{secret}{label}{pan} tail");
            assert_eq!(
                nvml.len(),
                prefix_len + label.len() + pan.len() + " tail".len()
            );
            assert!(
                raw_cap > prefix_len + label.len()
                    && raw_cap < prefix_len + label.len() + pan.len(),
                "raw_cap must cut inside the PAN"
            );

            let dir = tempdir().unwrap();
            let path = collect_diagnostic_bundle_with_rules(
                dir.path(),
                &nvml,
                &[],
                &[],
                &[],
                false,
                max_bytes,
            )
            .unwrap();
            let bundle: DiagnosticBundle =
                serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
            for group in ["4532", "0151", "1283", "0366"] {
                assert!(
                    !bundle.nvml_summary.contains(group),
                    "leaked PAN group {group} for label={label:?} offset={offset}: {}",
                    bundle.nvml_summary
                );
            }
            assert!(
                bundle.nvml_summary.contains("...[TRUNCATED]"),
                "expected truncation marker: {}",
                bundle.nvml_summary
            );
        }
    }
}
