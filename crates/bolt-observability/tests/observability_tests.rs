// SPDX-License-Identifier: BUSL-1.1

use std::fs;

use bolt_core_spi::{DeviceId, KernelProfilerSpi, QueryId, TenantId};
use bolt_observability::{
    collect_diagnostic_bundle, collect_diagnostic_bundle_with_rules, scrub_pii,
    scrub_pii_with_high_entropy, scrub_pii_with_rules, CuptiActivityKind, CustomRedactionRule,
    DiagnosticBundle, EnterpriseMetrics, EnterpriseProfiler, SpillTier,
    DEFAULT_MAX_DIAG_BUNDLE_BYTES,
};
use serde_json::Value;
use tempfile::tempdir;

#[test]
fn profiler_records_spi_events_and_exports_all_formats() {
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let qid = QueryId(42);

    profiler.record_phase(qid, "SQL Parse & <Bind>", 120_000);
    profiler.record_query_compile(qid, 0xABCD_1234, 4096, 850_000, false);
    profiler.record_query_compile(qid, 0xABCD_1234, 4096, 0, true);
    spi.on_ptx_compiled(0xDEAD_BEEF, 2048, 12_000, true);
    spi.on_kernel_launched(qid, 0xABCD_1234, (16, 1, 1), (256, 1, 1), 380_000);
    profiler.record_cupti_activity(qid, CuptiActivityKind::Memcpy, "H2D", 50_000, Some(65536));

    let profile = profiler.query_profile(qid).expect("profile should exist");
    assert_eq!(profile.query_id, qid);
    assert_eq!(profile.total_ns, 550_000);
    assert_eq!(profile.compile_hits, 1);
    assert_eq!(profile.compile_misses, 1);
    assert_eq!(profile.launches.len(), 1);
    assert_eq!(profile.phases.len(), 1);
    let compiles = profiler.compile_records();
    assert_eq!(compiles.len(), 3);
    assert!(compiles[2].cache_hit && compiles[2].compile_ns == 12_000);

    let activities = profiler.cupti_activities(qid);
    assert_eq!(activities.len(), 2);
    assert_eq!(activities[0].kind, CuptiActivityKind::Kernel);
    assert_eq!(activities[1].kind, CuptiActivityKind::Memcpy);
    assert_eq!(activities[1].bytes, Some(65536));

    // Collapsed-stack text format
    let collapsed = profiler.export_collapsed_stacks(qid);
    assert!(collapsed.contains("query_42;SQL Parse & <Bind> 120000"));
    assert!(collapsed.contains("query_42;kernel;0x00000000abcd1234 380000"));
    assert!(collapsed.contains("query_42;cupti_memcpy;H2D 50000"));

    // Speedscope JSON
    let speedscope_str = profiler.export_speedscope_json(qid).unwrap();
    let speedscope: Value = serde_json::from_str(&speedscope_str).unwrap();
    assert_eq!(speedscope["profiles"][0]["type"], "sampled");
    assert_eq!(speedscope["profiles"][0]["unit"], "nanoseconds");
    assert_eq!(speedscope["profiles"][0]["endValue"], 550_000);
    assert_eq!(
        speedscope["profiles"][0]["weights"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    // SVG flamegraph escapes XML characters and clips labels
    let svg = profiler.export_svg_flamegraph(qid);
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.contains("SQL Parse &amp; &lt;Bind&gt;"));
    assert!(svg.contains("<clipPath id=\"clip-"));
    assert!(svg.contains("cupti:H2D"));
    assert!(svg.contains("</svg>"));

    // EXPLAIN (ANALYZE, GPU_PROFILE, FORMAT JSON)
    let explain_str = profiler.export_explain_json(qid).unwrap();
    let explain: Value = serde_json::from_str(&explain_str).unwrap();
    assert_eq!(explain["query_id"], 42);
    assert_eq!(explain["total_ns"], 550_000);
    assert_eq!(explain["compile_hits"], 1);
    assert_eq!(explain["compile_misses"], 1);
    assert_eq!(
        explain["format"],
        "EXPLAIN (ANALYZE, GPU_PROFILE, FORMAT JSON)"
    );
    assert_eq!(explain["cupti_activities"].as_array().unwrap().len(), 2);
}

#[test]
fn profiler_handles_missing_query_cleanly() {
    let profiler = EnterpriseProfiler::new();
    let missing = QueryId(999);

    assert!(profiler.query_profile(missing).is_none());
    assert!(profiler.export_collapsed_stacks(missing).is_empty());

    let svg = profiler.export_svg_flamegraph(missing);
    assert!(svg.contains("<svg") && svg.contains("</svg>"));

    let speedscope: Value =
        serde_json::from_str(&profiler.export_speedscope_json(missing).unwrap()).unwrap();
    assert_eq!(speedscope["profiles"][0]["endValue"], 0);
}

#[test]
fn metrics_export_exact_blueprint_names_across_all_exporters() {
    let metrics = EnterpriseMetrics::new();
    let dev0 = DeviceId(0);
    let tenant7 = TenantId(7);

    // Zero/empty state must not produce NaN and uses valid Prometheus 3.0 UTF-8 quoted syntax.
    assert!(metrics
        .render_prometheus()
        .contains("{\"bolt.jit.cache_hit_ratio\"} 0.000000"));

    metrics.set_vram_allocated(dev0, tenant7, "hbm", 1_048_576);
    metrics.add_spill_bytes_written(dev0, SpillTier::HostPinned, 4096);
    metrics.add_spill_bytes_written(dev0, SpillTier::Nvme, 8192);
    metrics.record_jit_cache_hit();
    metrics.record_jit_cache_hit();
    metrics.record_jit_cache_hit();
    metrics.record_jit_cache_miss();
    metrics.record_ptx_compile_duration_seconds(0.25);
    metrics.record_ptx_compile_duration_seconds(-1.0); // ignored
    metrics.record_ptx_compile_duration_seconds(f64::NAN); // ignored
    metrics.set_gds_dma_throughput_bytes_per_sec(12_500_000_000.0);
    metrics.add_ucx_rdma_bytes(65_536);

    let expected_names = [
        "bolt.vram.pool.allocated_bytes",
        "bolt.spill.bytes_written_total",
        "bolt.jit.cache_hit_ratio",
        "bolt.ptx.compile_duration_seconds",
        "bolt.gds.dma_throughput_bytes_per_sec",
        "bolt.ucx.rdma_bytes_total",
    ];

    let prom = metrics.render_prometheus();
    for name in expected_names {
        assert!(
            prom.contains(&format!("# HELP \"{name}\"")),
            "prometheus missing quoted HELP for {name}"
        );
        assert!(
            prom.contains(&format!("# TYPE \"{name}\"")),
            "prometheus missing quoted TYPE for {name}"
        );
    }
    assert!(prom.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"7\",tier=\"hbm\"} 1048576"
    ));
    assert!(prom
        .contains("{\"bolt.spill.bytes_written_total\",device=\"0\",tier=\"host_pinned\"} 4096"));
    assert!(prom.contains("{\"bolt.spill.bytes_written_total\",device=\"0\",tier=\"nvme\"} 8192"));
    assert!(prom.contains("{\"bolt.jit.cache_hit_ratio\"} 0.750000"));

    let otlp_str = metrics.render_otlp_json();
    let otlp: Value = serde_json::from_str(&otlp_str).unwrap();
    let otlp_metrics = otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        .as_array()
        .unwrap();
    let otlp_names: Vec<&str> = otlp_metrics
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    for name in expected_names {
        assert!(otlp_names.contains(&name), "OTLP missing metric {name}");
    }

    let dsd = metrics.render_dogstatsd();
    for name in expected_names {
        assert!(dsd.contains(name), "DogStatsD missing metric {name}");
    }
    assert!(dsd.contains("device:0,tenant:7,tier:hbm"));
    assert!(dsd.contains("tier:host_pinned"));
    assert!(dsd.contains("tier:nvme"));
}

#[test]
fn scrub_pii_redacts_typed_dollar_and_backslash_sql_literals() {
    // Scrubbing redacts E'...', X'...', N'...', $$...$$, and standard backslash strings.
    let sql_pii = scrub_pii(
        r"SELECT E'super_secret_pw', X'deadbeef', N'alice_pii', $$dollar_secret$$, 'c:\dir\' , 'leak_pw'",
    );
    for secret in [
        "super_secret_pw",
        "deadbeef",
        "alice_pii",
        "dollar_secret",
        "leak_pw",
    ] {
        assert!(
            !sql_pii.contains(secret),
            "leaked secret {secret} in: {sql_pii}"
        );
    }
}

#[test]
fn scrub_pii_strips_sensitive_patterns_and_preserves_technical_data() {
    let raw =
        "user=alice.smith+ops@corp.example.com. auth='Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig' \
               key=AKIAIOSFODNN7EXAMPLE ssn=123-45-6789 \
               SQL: SELECT * FROM users WHERE name = 'O''Brien' AND gpu_id = 0;";
    let scrubbed = scrub_pii(raw);

    assert!(!scrubbed.contains("alice.smith"));
    assert!(!scrubbed.contains("eyJhbGciOiJIUzI1NiJ9"));
    assert!(!scrubbed.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(!scrubbed.contains("123-45-6789"));
    assert!(!scrubbed.contains("O''Brien"));
    assert!(scrubbed.contains("[EMAIL_REDACTED]"));
    assert!(scrubbed.contains("[AWS_KEY_REDACTED]"));
    assert!(scrubbed.contains("[SSN_REDACTED]"));
    assert!(scrubbed.contains("'[REDACTED]'"));
    assert!(scrubbed.contains("AND gpu_id = 0;"));
}

#[test]
fn diag_bundle_writes_scrubbed_json_to_disk() {
    let dir = tempdir().unwrap();
    let nvml = "GPU 0: H100 owner=admin@acme.io bearer SecretToken_12345";
    let ptx = vec!["// comment with ASIA1234567890ABCDEF and ssn 987-65-4321".to_string()];
    let flight = vec!["exec SELECT * FROM accounts WHERE email = 'bob@acme.io'".to_string()];

    let bundle_path = collect_diagnostic_bundle(dir.path(), nvml, &ptx, &flight).unwrap();
    assert!(bundle_path.exists());

    let raw_json = fs::read_to_string(&bundle_path).unwrap();
    assert!(!raw_json.contains("admin@acme.io"));
    assert!(!raw_json.contains("SecretToken_12345"));
    assert!(!raw_json.contains("ASIA1234567890ABCDEF"));
    assert!(!raw_json.contains("987-65-4321"));
    assert!(!raw_json.contains("bob@acme.io"));

    let bundle: DiagnosticBundle = serde_json::from_str(&raw_json).unwrap();
    assert_eq!(bundle.collector, "craton-bolt-diag");
    assert_eq!(bundle.schema_version, 1);
    assert_eq!(bundle.ptx_dumps.len(), 1);
    assert_eq!(bundle.flight_recorder.len(), 1);
}

#[test]
fn scrub_pii_adjacent_emails_unterminated_sql_and_dogstatsd_escaping() {
    // Regression: adjacent emails previously panicked with out-of-order slice bounds.
    let adj = scrub_pii("a@b.co@c.com");
    assert!(adj.contains("[EMAIL_REDACTED]"));

    // Regression: truncated/unterminated SQL string literal must be redacted, while contractions survive.
    let trunc = scrub_pii("can't run: SELECT * FROM users WHERE pw = 'super_secret");
    assert!(trunc.contains("can't"));
    assert!(!trunc.contains("super_secret"));
    assert!(trunc.contains("'[REDACTED]'"));

    // Regression: DogStatsD tag injection via newline/pipe/comma is neutralized.
    let metrics = EnterpriseMetrics::new();
    metrics.set_vram_allocated(DeviceId(0), TenantId(1), "hbm\nfake:999|c", 100);
    let dsd = metrics.render_dogstatsd();
    assert!(!dsd.contains("\nfake:999|c"));
    assert!(dsd.contains("tier:hbm_fake_999_c"));
}

#[test]
fn scrub_pii_blocks_multiline_tagged_dollar_contraction_bypass_dot_email_aws_and_connstr() {
    // 1. Multi-line SQL literal.
    let ml = scrub_pii("SELECT 'line1\nsecret_line2' FROM t");
    assert!(!ml.contains("line1") && !ml.contains("secret_line2"));

    // 2. Tagged PostgreSQL dollar-quoted string.
    let dq = scrub_pii("SELECT $tag$super_secret_dollar$tag$, $1 FROM t");
    assert!(!dq.contains("super_secret_dollar"));
    assert!(dq.contains("$1"));

    // 3. Contraction bypass (`pw'secret'`), while real contractions survive.
    let cb = scrub_pii("can't log in with pw'my_secret_pass' and worker's id");
    assert!(cb.contains("can't"));
    assert!(cb.contains("worker's"));
    assert!(!cb.contains("my_secret_pass"));

    // 4. Leading-dot email.
    let de = scrub_pii("contact=.alice@example.com");
    assert!(!de.contains("alice@example.com"));
    assert!(de.contains("[EMAIL_REDACTED]"));

    // 5. Underscore-prefixed AWS key.
    let aws = scrub_pii("env aws_AKIAIOSFODNN7EXAMPLE=1");
    assert!(!aws.contains("AKIAIOSFODNN7EXAMPLE"));
    assert!(aws.contains("[AWS_KEY_REDACTED]"));

    // 6. Connection-string password with single-label host and special chars (!, #, $).
    let conn = scrub_pii("url=postgres://admin:Sup3r!#$Secret@postgres:5432/prod");
    assert!(!conn.contains("Sup3r!#$Secret"));
    assert!(conn.contains("postgres://admin:[REDACTED]@postgres:5432/prod"));
}

#[test]
fn metrics_dogstatsd_no_repeat_compile_and_profiler_dedup_and_caps() {
    // DogStatsD does not re-emit ptx_compile_duration_seconds|h when no new compile occurred.
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(0.125);
    let first = metrics.render_dogstatsd();
    assert!(first.contains("bolt.ptx.compile_duration_seconds:0.125000|h"));
    let second = metrics.render_dogstatsd();
    assert!(!second.contains("bolt.ptx.compile_duration_seconds:"));

    // Speedscope deduplicates identical frame names.
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(7);
    profiler.record_phase(qid, "Scan", 100);
    profiler.record_phase(qid, "Scan", 200);
    let ss: Value = serde_json::from_str(&profiler.export_speedscope_json(qid).unwrap()).unwrap();
    let frames = ss["shared"]["frames"].as_array().unwrap();
    assert_eq!(
        frames.len(),
        2,
        "expected only root + deduplicated Scan frame"
    );
    assert_eq!(ss["profiles"][0]["samples"].as_array().unwrap().len(), 2);
}

#[test]
fn scrub_pii_fast_path_preserves_clean_inputs_and_redacts_all_secret_types() {
    let clean_inputs = [
        "",
        "GPU 0: H100SM80 kernel launch grid=(16,1,1) block=(256,1,1) elapsed=420us",
        "https://docs.craton.example/bolt/v1?device=0&metric=latency",
        "ptx_hash=0xdeadbeef version=8.4 status=OK",
        "unicode café naïve — no secrets here",
        "not-an-ssn 12-345-6789 and bearerwithoutspace",
    ];
    for input in clean_inputs {
        assert_eq!(scrub_pii(input), input, "clean input mutated: {input}");
    }

    assert_eq!(scrub_pii("BeArEr\tTok_99"), "Bearer [REDACTED]");
    assert_eq!(
        scrub_pii("postgres://u:p@db:5432/app"),
        "postgres://u:[REDACTED]@db:5432/app"
    );
    assert_eq!(scrub_pii("AKIA0123456789ABCDEF"), "[AWS_KEY_REDACTED]");
    assert_eq!(scrub_pii("ASIA0123456789ABCDEF"), "[AWS_KEY_REDACTED]");
    assert_eq!(scrub_pii("ops@acme.io"), "[EMAIL_REDACTED]");
    assert_eq!(scrub_pii("123-45-6789"), "[SSN_REDACTED]");
    assert_eq!(
        scrub_pii("SELECT 'secret', $$hidden$$"),
        "SELECT '[REDACTED]', $$[REDACTED]$$"
    );
}

#[test]
fn metrics_interned_tiers_update_and_remove_series() {
    let metrics = EnterpriseMetrics::new();
    let d0 = DeviceId(0);
    let t1 = TenantId(1);

    metrics.set_vram_allocated(d0, t1, "pool", 1024);
    metrics.set_vram_allocated(d0, t1, "cache", 2048);
    metrics.set_vram_allocated(d0, t1, "scratch", 4096);
    metrics.set_vram_allocated(d0, t1, "pool", 8192);
    assert!(metrics.remove_vram_series(d0, t1, "scratch"));
    assert!(!metrics.remove_vram_series(d0, t1, "scratch"));

    let prom = metrics.render_prometheus();
    assert!(prom.contains("tier=\"pool\"} 8192"));
    assert!(prom.contains("tier=\"cache\"} 2048"));
    assert!(!prom.contains("tier=\"scratch\""));

    let dsd = metrics.render_dogstatsd();
    assert!(dsd.contains("bolt.vram.pool.allocated_bytes:8192|g|#device:0,tenant:1,tier:pool"));
    assert!(dsd.contains("bolt.vram.pool.allocated_bytes:2048|g|#device:0,tenant:1,tier:cache"));
    assert!(!dsd.contains("tier:scratch"));
}

#[test]
fn scrub_pii_handles_sql_comments_identifiers_slash_passwords_kv_and_basic_auth() {
    // Apostrophes in SQL line comments, nested block comments, and double-quoted identifiers
    // must not invert quote parity and leak subsequent string literals.
    let sql = "-- O'Brien's query\n/* outer /* O'Brien */ still comment */ SELECT \"O'Brien\" FROM t WHERE pw = 'supersecret'";
    let scrubbed = scrub_pii(sql);
    assert!(
        !scrubbed.contains("supersecret"),
        "leaked literal: {scrubbed}"
    );
    assert!(scrubbed.contains("-- O'Brien's query\n"));
    assert!(scrubbed.contains("\"O'Brien\""));
    assert!(scrubbed.contains("'[REDACTED]'"));

    // Passwords containing '/' in known URI schemes are redacted without leaking the tail.
    assert_eq!(
        scrub_pii("postgres://admin:p/a/s/s@db.internal:5432/prod"),
        "postgres://admin:[REDACTED]@db.internal:5432/prod"
    );
    assert_eq!(
        scrub_pii("https://svc:a/b@api.example.com/v1/query"),
        "https://svc:[REDACTED]@api.example.com/v1/query"
    );

    // Path '@user' without credentials is left intact.
    let path_at = "https://example.com:8443/@alice/repo";
    assert_eq!(scrub_pii(path_at), path_at);

    // password=... key-value pairs and Authorization: Basic headers.
    assert_eq!(
        scrub_pii("host=db user=app password=s3cr3t; sslmode=require"),
        "host=db user=app password=[REDACTED]; sslmode=require"
    );
    assert_eq!(
        scrub_pii("Authorization: Basic dXNlcjpwYXNz"),
        "Authorization: Basic [REDACTED]"
    );
}

#[test]
fn metrics_dogstatsd_flushes_all_buffered_ptx_compile_samples() {
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(0.125);
    metrics.record_ptx_compile_duration_seconds(0.250);
    metrics.record_ptx_compile_duration_seconds(0.500);

    let first = metrics.render_dogstatsd();
    assert!(first.contains("bolt.ptx.compile_duration_seconds:0.125000|h"));
    assert!(first.contains("bolt.ptx.compile_duration_seconds:0.250000|h"));
    assert!(first.contains("bolt.ptx.compile_duration_seconds:0.500000|h"));

    let second = metrics.render_dogstatsd();
    assert!(!second.contains("bolt.ptx.compile_duration_seconds"));
}

#[test]
fn scrub_pii_wave4a_contractions_json_sql_comments_uris_and_kv_secrets() {
    // 1. Single-letter English contractions (`I'm`, `I'd`, `I've`, `I'll`) must not invert quote parity.
    for prefix in ["I'm", "I'd", "I've", "I'll"] {
        let input = format!("{prefix} running SELECT * FROM u WHERE pw = 'secret'");
        let scrubbed = scrub_pii(&input);
        assert!(scrubbed.contains(prefix), "contraction mangled: {scrubbed}");
        assert!(
            !scrubbed.contains("secret"),
            "leaked literal after {prefix}: {scrubbed}"
        );
        assert!(scrubbed.contains("'[REDACTED]'"));
    }

    // 2. JSON-embedded SQL statements must still have single-quoted literals redacted.
    let json_sql = r#"{"sql": "SELECT * FROM u WHERE pw = 'supersecret'"}"#;
    let scrubbed_json = scrub_pii(json_sql);
    assert!(
        !scrubbed_json.contains("supersecret"),
        "leaked SQL literal in JSON: {scrubbed_json}"
    );
    assert!(scrubbed_json.contains("'[REDACTED]'"));

    // 3. CLI flags (`--flag`), separators (`---`), and file globs (`/var/log/*`) must not
    // disable SQL literal redaction.
    let cli = scrub_pii("--flag 'secret' --- separator 'secret2'");
    assert!(!cli.contains("secret"), "leaked after --flag/---: {cli}");
    assert!(cli.contains("--flag '[REDACTED]'"));

    let glob = scrub_pii("/var/log/* SELECT * FROM u WHERE pw = 'secret'");
    assert!(!glob.contains("secret"), "leaked after file glob: {glob}");
    assert!(glob.contains("'[REDACTED]'"));

    let unclosed_block = scrub_pii("/* unclosed comment SELECT 'secret'");
    assert!(
        !unclosed_block.contains("secret"),
        "leaked after unclosed block comment: {unclosed_block}"
    );

    // 4. URI passwords ending with `/` and non-allowlisted URI schemes with `/` in password.
    assert_eq!(
        scrub_pii("postgres://admin:pass/@db:5432/prod"),
        "postgres://admin:[REDACTED]@db:5432/prod"
    );
    assert_eq!(
        scrub_pii("mongodb://u:p/w@host/db"),
        "mongodb://u:[REDACTED]@host/db"
    );

    // 5. Extended key-value and JSON-style secret patterns (including escaped quotes).
    let json_kv = scrub_pii(
        r#"{"password": "s3cr3t", "secret": "my\"escaped\"secret", "token": "tok123", "api_key": "k456"}"#,
    );
    for leaked in ["s3cr3t", "escaped", "tok123", "k456"] {
        assert!(!json_kv.contains(leaked), "leaked {leaked} in: {json_kv}");
    }
    assert!(json_kv.contains(r#""password": "[REDACTED]""#));
    assert!(json_kv.contains(r#""secret": "[REDACTED]""#));
    assert!(json_kv.contains(r#""token": "[REDACTED]""#));
    assert!(json_kv.contains(r#""api_key": "[REDACTED]""#));

    let eq_kv = scrub_pii(
        "passwd=p1 secret=s2 token=t3 api_key=xyz aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
    );
    for leaked in ["p1", "s2", "t3", "xyz", "wJalrXUtnFEMI"] {
        assert!(!eq_kv.contains(leaked), "leaked {leaked} in: {eq_kv}");
    }
    assert_eq!(
        eq_kv,
        "passwd=[REDACTED] secret=[REDACTED] token=[REDACTED] api_key=[REDACTED] aws_secret_access_key=[REDACTED]"
    );
}

#[test]
fn profiler_evict_query_spi_compile_attribution_and_unique_svg_clip_ids() {
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let q1 = QueryId(10);
    let q2 = QueryId(20);

    // SPI compile attribution flows into per-query EXPLAIN JSON on launch.
    spi.on_ptx_compiled(0xCAFE_0001, 1024, 50_000, false);
    spi.on_ptx_compiled(0xCAFE_0001, 1024, 1_000, true);
    spi.on_kernel_launched(q1, 0xCAFE_0001, (4, 1, 1), (128, 1, 1), 25_000);
    profiler.record_phase(q2, "Scan", 10_000);

    let explain: Value = serde_json::from_str(&profiler.export_explain_json(q1).unwrap()).unwrap();
    assert_eq!(explain["compile_hits"], 1);
    assert_eq!(explain["compile_misses"], 1);

    // SVG clipPath IDs are unique per query so multiple SVGs on one page do not collide.
    let svg1 = profiler.export_svg_flamegraph(q1);
    let svg2 = profiler.export_svg_flamegraph(q2);
    assert!(svg1.contains(r#"id="clip-q10-0""#));
    assert!(svg1.contains(r#"clip-path="url(#clip-q10-0)""#));
    assert!(svg2.contains(r#"id="clip-q20-0""#));
    assert!(svg2.contains(r#"clip-path="url(#clip-q20-0)""#));

    // evict_query removes tracked query state and returns false on repeat eviction.
    assert!(profiler.evict_query(q1));
    assert!(!profiler.evict_query(q1));
    assert!(profiler.query_profile(q1).is_none());
    assert!(profiler.query_profile(q2).is_some());
}

#[test]
fn profiler_and_metrics_capacity_eviction_dogstatsd_peek_and_prom_escaping() {
    // 1. Profiler MAX_TRACKED_QUERIES (4_096) eviction.
    let profiler = EnterpriseProfiler::new();
    for id in 0..4_100u64 {
        profiler.record_phase(QueryId(id), "p", 1);
    }
    assert!(profiler.query_profile(QueryId(0)).is_none());
    assert!(profiler.query_profile(QueryId(3)).is_none());
    assert!(profiler.query_profile(QueryId(4)).is_some());
    assert!(profiler.query_profile(QueryId(4_099)).is_some());

    // 2. Profiler MAX_EVENTS_PER_QUERY (16_384) cap.
    let q = QueryId(99_999);
    for _ in 0..16_390 {
        profiler.record_phase(q, "p", 1);
    }
    assert_eq!(profiler.query_profile(q).unwrap().phases.len(), 16_384);

    // 3. Metrics MAX_SPILL_DEVICES (1_024) eviction.
    let metrics = EnterpriseMetrics::new();
    for dev in 0..1_030u32 {
        metrics.add_spill_bytes_written(DeviceId(dev), SpillTier::Nvme, 64);
    }
    let prom_spill = metrics.render_prometheus();
    assert!(!prom_spill.contains(r#"device="0",tier="nvme""#));
    assert!(!prom_spill.contains(r#"device="5",tier="nvme""#));
    assert!(prom_spill.contains(r#"device="6",tier="nvme""#));
    assert!(prom_spill.contains(r#"device="1029",tier="nvme""#));

    // 4. Metrics MAX_VRAM_SERIES (16_384) eviction.
    let vram_metrics = EnterpriseMetrics::new();
    for tenant in 0..16_388u64 {
        vram_metrics.set_vram_allocated(DeviceId(0), TenantId(tenant), "pool", 128);
    }
    let prom_vram = vram_metrics.render_prometheus();
    assert!(!prom_vram.contains(r#"tenant="0",tier="pool""#));
    assert!(!prom_vram.contains(r#"tenant="3",tier="pool""#));
    assert!(prom_vram.contains(r#"tenant="4",tier="pool""#));
    assert!(prom_vram.contains(r#"tenant="16387",tier="pool""#));

    // 5. render_dogstatsd_peek does not drain pending PTX compile samples.
    let dsd_metrics = EnterpriseMetrics::new();
    dsd_metrics.record_ptx_compile_duration_seconds(0.375);
    let peek1 = dsd_metrics.render_dogstatsd_peek();
    let peek2 = dsd_metrics.render_dogstatsd_peek();
    assert!(peek1.contains("bolt.ptx.compile_duration_seconds:0.375000|h"));
    assert!(peek2.contains("bolt.ptx.compile_duration_seconds:0.375000|h"));
    let flushed = dsd_metrics.render_dogstatsd();
    assert!(flushed.contains("bolt.ptx.compile_duration_seconds:0.375000|h"));
    let after_flush = dsd_metrics.render_dogstatsd_peek();
    assert!(!after_flush.contains("bolt.ptx.compile_duration_seconds:"));

    // 6. Prometheus label value escaping (`\`, `"`, `\n`).
    let esc_metrics = EnterpriseMetrics::new();
    esc_metrics.set_vram_allocated(DeviceId(0), TenantId(1), "a\\b\"c\nd", 512);
    let esc_prom = esc_metrics.render_prometheus();
    assert!(
        esc_prom.contains(r#"tier="a\\b\"c\nd"} 512"#),
        "unexpected Prometheus label escaping: {esc_prom}"
    );
}

#[test]
fn scrub_pii_yaml_headers_compound_kv_trailing_at_uri_and_metrics_otlp_saturation() {
    // 1. Unquoted ':' secret KV pairs (YAML/headers/logs) and compound underscore/hyphen keys.
    let secrets = "password: s3cr3t1\ndb_password=s3cr3t2 client_secret=s3cr3t3 access_token=s3cr3t4\nX-API-Key: s3cr3t5\naws_secret_access_key: s3cr3t6";
    let scrubbed = scrub_pii(secrets);
    for leaked in [
        "s3cr3t1", "s3cr3t2", "s3cr3t3", "s3cr3t4", "s3cr3t5", "s3cr3t6",
    ] {
        assert!(!scrubbed.contains(leaked), "leaked {leaked} in: {scrubbed}");
    }

    // 2. Trailing '@' in query string must not bypass connection-string password redaction.
    let uri = "postgres://admin:Sup3rSecret@db:5432/prod?tag=foo@";
    let scrubbed_uri = scrub_pii(uri);
    assert!(
        !scrubbed_uri.contains("Sup3rSecret"),
        "leaked password with trailing @: {scrubbed_uri}"
    );
    assert_eq!(
        scrubbed_uri,
        "postgres://admin:[REDACTED]@db:5432/prod?tag=foo@"
    );

    // 3. OTLP histogram includes bucketCounts/explicitBounds and UCX counter saturates.
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(0.5);
    metrics.add_ucx_rdma_bytes(u64::MAX - 10);
    metrics.add_ucx_rdma_bytes(100);
    let otlp: Value = serde_json::from_str(&metrics.render_otlp_json()).unwrap();
    let ms = otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        .as_array()
        .unwrap();
    let hist = ms
        .iter()
        .find(|m| m["name"] == "bolt.ptx.compile_duration_seconds")
        .unwrap();
    assert_eq!(hist["histogram"]["dataPoints"][0]["bucketCounts"][4], "1");
    assert_eq!(
        hist["histogram"]["dataPoints"][0]["explicitBounds"]
            .as_array()
            .unwrap()
            .len(),
        7
    );
    let ucx = ms
        .iter()
        .find(|m| m["name"] == "bolt.ucx.rdma_bytes_total")
        .unwrap();
    // OTLP NumberDataPoint.asInt is protobuf sfixed64, so u64 values clamp at i64::MAX.
    assert_eq!(ucx["sum"]["dataPoints"][0]["asInt"], i64::MAX.to_string());

    // 4. Repeated SPI compile + launch cycles cleanly attribute and clear pending entries.
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let qid = QueryId(500);
    for h in 0..200u64 {
        spi.on_ptx_compiled(h, 512, 100, h % 2 == 0);
        spi.on_kernel_launched(qid, h, (1, 1, 1), (32, 1, 1), 50);
    }
    let profile = profiler.query_profile(qid).unwrap();
    assert_eq!(profile.compile_hits, 100);
    assert_eq!(profile.compile_misses, 100);
}

#[test]
fn scrub_pii_redacts_secrets_and_pii_inside_sql_comments() {
    let sql = "-- O'Brien's query: password='comment_secret' token=\"tok_99\" alice@example.com 123-45-6789\n\
               /* Bearer hdr_secret_token api_key='k_123' */ SELECT 'row_secret'";
    let scrubbed = scrub_pii(sql);
    for leaked in [
        "comment_secret",
        "tok_99",
        "alice@example.com",
        "123-45-6789",
        "hdr_secret_token",
        "k_123",
        "row_secret",
    ] {
        assert!(
            !scrubbed.contains(leaked),
            "leaked '{leaked}' inside SQL comment/query: {scrubbed}"
        );
    }
    assert!(scrubbed.contains("-- O'Brien's query:"));
    assert!(scrubbed.contains("SELECT '[REDACTED]'"));
}

#[test]
fn metrics_ptx_compile_histogram_buckets_prometheus_and_otlp() {
    let metrics = EnterpriseMetrics::new();
    // 0.5ms (<=1), 5ms (<=5), 50ms (<=100), 500ms (<=500), 15000ms (+Inf)
    metrics.record_ptx_compile_duration_seconds(0.0005);
    metrics.record_ptx_compile_duration_seconds(0.005);
    metrics.record_ptx_compile_duration_seconds(0.05);
    metrics.record_ptx_compile_duration_seconds(0.5);
    metrics.record_ptx_compile_duration_seconds(15.0);

    let prom = metrics.render_prometheus();
    // Existing summary _sum and _count lines remain preserved.
    assert!(prom.contains("{\"bolt.ptx.compile_duration_seconds_sum\"} 15.555500000\n"));
    assert!(prom.contains("{\"bolt.ptx.compile_duration_seconds_count\"} 5"));
    // Cumulative millisecond histogram buckets.
    for expected in [
        "bolt_jit_ptx_compile_ms_bucket{le=\"1\"} 1",
        "bolt_jit_ptx_compile_ms_bucket{le=\"5\"} 2",
        "bolt_jit_ptx_compile_ms_bucket{le=\"25\"} 2",
        "bolt_jit_ptx_compile_ms_bucket{le=\"100\"} 3",
        "bolt_jit_ptx_compile_ms_bucket{le=\"500\"} 4",
        "bolt_jit_ptx_compile_ms_bucket{le=\"2000\"} 4",
        "bolt_jit_ptx_compile_ms_bucket{le=\"10000\"} 4",
        "bolt_jit_ptx_compile_ms_bucket{le=\"+Inf\"} 5",
        "bolt_jit_ptx_compile_ms_count 5",
    ] {
        assert!(prom.contains(expected), "missing `{expected}` in:\n{prom}");
    }

    let otlp: Value = serde_json::from_str(&metrics.render_otlp_json()).unwrap();
    let ms = otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        .as_array()
        .unwrap();
    let hist = ms
        .iter()
        .find(|m| m["name"] == "bolt.ptx.compile_duration_seconds")
        .unwrap();
    let dp = &hist["histogram"]["dataPoints"][0];
    assert_eq!(dp["count"], "5");
    assert_eq!(
        dp["explicitBounds"],
        serde_json::json!([0.001, 0.005, 0.025, 0.1, 0.5, 2.0, 10.0])
    );
    assert_eq!(
        dp["bucketCounts"],
        serde_json::json!(["1", "1", "0", "1", "1", "0", "0", "1"])
    );
}

#[test]
fn scrub_pii_redacts_pem_private_keys_jwts_and_custom_rules() {
    // 1. PEM private keys (RSA & PKCS#8), truncated PEM, while public CERTIFICATE survives.
    let pem_input = "before\n-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretkeydata\n-----END RSA PRIVATE KEY-----\nafter\n-----BEGIN CERTIFICATE-----\nMIIBIjANBgkqhkiG\n-----END CERTIFICATE-----";
    let pem_scrubbed = scrub_pii(pem_input);
    assert!(!pem_scrubbed.contains("secretkeydata"));
    assert!(pem_scrubbed.contains("before\n[REDACTED_PEM_KEY]\nafter"));
    assert!(pem_scrubbed.contains("-----BEGIN CERTIFICATE-----"));

    let trunc_pem = scrub_pii("prefix -----BEGIN PRIVATE KEY-----\npartial_secret_material");
    assert!(!trunc_pem.contains("partial_secret_material"));
    assert_eq!(trunc_pem, "prefix [REDACTED_PEM_KEY]");

    // 2. Standalone JWT redaction.
    let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U";
    let jwt_scrubbed = scrub_pii(&format!("session={jwt} status=ok"));
    assert!(!jwt_scrubbed.contains("eyJhbGci"));
    assert_eq!(jwt_scrubbed, "session=[REDACTED_JWT] status=ok");

    // 3. Enterprise custom prefix rules combined with built-in PII redactors.
    let rules = vec![
        CustomRedactionRule {
            prefix: "craton_tok_".into(),
            replacement: "[REDACTED_CRATON_TOK]".into(),
        },
        CustomRedactionRule {
            prefix: String::new(),
            replacement: "[IGNORED]".into(),
        },
    ];
    let custom_input =
        "tenant token craton_tok_live_9f8a7b. owner=ops@acme.io jwt=eyJhbGciOiJSUzI1NiJ9.eyJ1aWQiOjF9.sig_xyz";
    let custom_scrubbed = scrub_pii_with_rules(custom_input, &rules);
    assert!(!custom_scrubbed.contains("craton_tok_live_9f8a7b"));
    assert!(!custom_scrubbed.contains("ops@acme.io"));
    assert!(!custom_scrubbed.contains("sig_xyz"));
    assert_eq!(
        custom_scrubbed,
        "tenant token [REDACTED_CRATON_TOK]. owner=[EMAIL_REDACTED] jwt=[REDACTED_JWT]"
    );
}

#[test]
fn scrub_pii_json_dollar_numeric_uri_escaped_kv_unsigned_jwt_and_prom_cr() {
    // 1. JSON-wrapped dollar-quoted SQL literals must not be skipped as simple identifiers,
    //    while single-'$' SQL identifiers still pass through.
    let dq_json = scrub_pii(r#"{"a":"$$secret1$$","b":"$tag$secret2$tag$","c":"col$1"}"#);
    assert!(!dq_json.contains("secret1"), "leaked $$ literal: {dq_json}");
    assert!(
        !dq_json.contains("secret2"),
        "leaked $tag$ literal: {dq_json}"
    );
    assert!(
        dq_json.contains(r#""c":"col$1""#),
        "corrupted ident: {dq_json}"
    );

    // 2. Numeric URI passwords ending with '/' must be redacted on non-HTTP and non-host HTTP URIs.
    assert_eq!(
        scrub_pii("postgres://admin:123456/@db/prod"),
        "postgres://admin:[REDACTED]@db/prod"
    );
    assert_eq!(
        scrub_pii("https://admin:123456/@internal/api"),
        "https://admin:[REDACTED]@internal/api"
    );
    assert_eq!(
        scrub_pii("https://admin:1234/secret/@internal/api"),
        "https://admin:[REDACTED]@internal/api"
    );
    assert_eq!(
        scrub_pii("https://example.com:8443/@alice/repo"),
        "https://example.com:8443/@alice/repo"
    );

    // 3. JSON-escaped secret KV values with spaces and single-quoted dict keys.
    let esc_kv = scrub_pii(r#"{\"password\": \"my secret pw\"}"#);
    assert!(
        !esc_kv.contains("my secret pw"),
        "leaked escaped kv: {esc_kv}"
    );
    assert!(
        !esc_kv.contains("secret"),
        "leaked tail of escaped kv: {esc_kv}"
    );

    let py_dict = scrub_pii("{'password': s3cr3t_val}");
    assert!(
        !py_dict.contains("s3cr3t_val"),
        "leaked dict value: {py_dict}"
    );

    // 4. Unsigned (`alg: none`) JWT with empty signature segment.
    let unsigned_jwt = "eyJhbGciOiJub25lIn0.eyJzdWIiOiIxMjM0NTY3ODkwIn0.";
    assert_eq!(
        scrub_pii(&format!("session={unsigned_jwt} ok")),
        "session=[REDACTED_JWT] ok"
    );

    // 5. Prometheus label escaping neutralizes '\r' without emitting illegal `\\r`.
    let metrics = EnterpriseMetrics::new();
    metrics.set_vram_allocated(DeviceId(0), TenantId(1), "pool\r# HELP fake", 42);
    let prom = metrics.render_prometheus();
    let vram_line = prom
        .lines()
        .find(|l| !l.starts_with('#') && l.contains("bolt.vram.pool.allocated_bytes"))
        .expect("missing vram metric line");
    assert!(
        !vram_line.contains('\r') && !vram_line.contains('\n'),
        "raw CR/LF in Prometheus metric line: {vram_line:?}"
    );
    let mut chars = vram_line.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            let next = chars.next();
            assert!(
                matches!(next, Some('\\' | '"' | 'n')),
                "illegal Prometheus escape \\{next:?} in line: {vram_line}"
            );
        }
    }
    assert!(
        vram_line.contains(r#"tier="pool # HELP fake"} 42"#),
        "CR not neutralized in Prometheus label: {vram_line}"
    );

    // 6. Concurrent PTX compile samples beyond MAX_PENDING_PTX_SAMPLES never stall DogStatsD flush.
    let ring_metrics = std::sync::Arc::new(EnterpriseMetrics::new());
    let handles: Vec<_> = (0..4)
        .map(|_| {
            let m = std::sync::Arc::clone(&ring_metrics);
            std::thread::spawn(move || {
                for _ in 0..600 {
                    m.record_ptx_compile_duration_seconds(0.01);
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    let flushed = ring_metrics.render_dogstatsd();
    assert_eq!(
        flushed
            .lines()
            .filter(|l| l.starts_with("bolt.ptx.compile_duration_seconds:"))
            .count(),
        1_024
    );
    ring_metrics.record_ptx_compile_duration_seconds(0.02);
    let next = ring_metrics.render_dogstatsd();
    assert!(next.contains("bolt.ptx.compile_duration_seconds:0.020000|h"));
}

#[test]
fn scrub_pii_quoted_auth_tokens_double_escaped_json_and_utf8_emails() {
    // 1. Quoted Bearer and Basic auth tokens (double, single, and JSON-escaped quotes).
    for (input, leaked) in [
        (r#"Authorization: Bearer "secret_dquote""#, "secret_dquote"),
        ("Authorization: Bearer 'secret_squote'", "secret_squote"),
        (
            r#"Authorization: Bearer \"secret_escdquote\""#,
            "secret_escdquote",
        ),
        (
            r#"Authorization: Bearer "secret with spaces""#,
            "secret with spaces",
        ),
        (r#"Authorization: Basic "dXNlcjpwYXNz""#, "dXNlcjpwYXNz"),
        ("Authorization: Basic 'dXNlcjpwYXNz'", "dXNlcjpwYXNz"),
        (r#"Authorization: Basic \"dXNlcjpwYXNz\""#, "dXNlcjpwYXNz"),
        (r#"Bearer "standalone_tok""#, "standalone_tok"),
        ("Bearer 'standalone_sq'", "standalone_sq"),
        (r#"Bearer \"standalone_esc\""#, "standalone_esc"),
    ] {
        let scrubbed = scrub_pii(input);
        assert!(
            !scrubbed.contains(leaked),
            "leaked '{leaked}' from '{input}': {scrubbed}"
        );
        assert!(
            scrubbed.contains("[REDACTED]"),
            "missing [REDACTED] for '{input}': {scrubbed}"
        );
    }

    // 2. Double-escaped JSON backslash run-length parity in secret KV values.
    let double_esc = r#"{\\\"password\\\": \\\"a \\\\\\\"b\\\\\\\" c\\\"}"#;
    let scrubbed_de = scrub_pii(double_esc);
    for leaked in ["a ", "b", " c"] {
        assert!(
            !scrubbed_de.contains(leaked),
            "leaked '{leaked}' from double-escaped JSON: {scrubbed_de}"
        );
    }
    assert!(
        scrubbed_de.contains("[REDACTED]"),
        "expected [REDACTED] in: {scrubbed_de}"
    );
    // Single-escaped JSON with inner escaped quotes must also redact the full value.
    let single_esc = r#"{\"password\": \"a \\\"b\\\" c\", \"next\": \"ok\"}"#;
    let scrubbed_se = scrub_pii(single_esc);
    assert!(
        !scrubbed_se.contains('b'),
        "stopped early at inner escaped quote: {scrubbed_se}"
    );
    assert!(
        scrubbed_se.contains(r#"\"next\": \"ok\""#),
        "over-redacted past closing quote: {scrubbed_se}"
    );
    // Regular JSON with escaped backslash before closing quote (`"a\\"`) must stop at closing quote.
    let esc_bs = r#"{"password": "a\\", "ok": "keep"}"#;
    let scrubbed_bs = scrub_pii(esc_bs);
    assert!(
        !scrubbed_bs.contains("a\\\\"),
        "leaked password ending in backslash: {scrubbed_bs}"
    );
    assert!(
        scrubbed_bs.contains(r#""ok": "keep""#),
        "over-redacted past escaped backslash: {scrubbed_bs}"
    );

    // 3. Non-ASCII UTF-8 email local parts (including NFC/NFD accented chars and CJK/Cyrillic).
    for (input, leaked) in [
        ("contact=café@example.com done", "café"),
        ("contact=müller.ops@example.com done", "müller"),
        ("contact=иван@example.com done", "иван"),
        ("contact=山田@example.com done", "山田"),
        ("contact=“café@example.com” done", "café"),
    ] {
        let scrubbed = scrub_pii(input);
        assert!(
            !scrubbed.contains(leaked),
            "leaked UTF-8 local part '{leaked}' in '{input}': {scrubbed}"
        );
        assert!(
            scrubbed.contains("[EMAIL_REDACTED]"),
            "missing [EMAIL_REDACTED] for '{input}': {scrubbed}"
        );
    }
    // Surrounding non-ASCII punctuation must stay intact.
    assert_eq!(
        scrub_pii("contact=“café@example.com” done"),
        "contact=“[EMAIL_REDACTED]” done"
    );
}

#[test]
fn diag_bundle_enforces_byte_budget_and_truncates_oldest_flight_recorder_first() {
    let dir = tempdir().unwrap();
    const { assert!(DEFAULT_MAX_DIAG_BUNDLE_BYTES >= 1024 * 1024) };

    let nvml = "GPU 0: H100 summary";
    let ptx = vec!["// small ptx kernel".to_string()];
    let flight: Vec<String> = (0..40)
        .map(|i| format!("entry-{i:02}: {}", "x".repeat(40)))
        .collect();

    let max_bytes = 900;
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        nvml,
        &ptx,
        &flight,
        &[],
        false,
        max_bytes,
    )
    .unwrap();
    let raw = fs::read_to_string(&path).unwrap();
    assert!(
        raw.len() <= max_bytes,
        "bundle exceeded byte budget: {} > {max_bytes}\n{raw}",
        raw.len()
    );
    let bundle: DiagnosticBundle = serde_json::from_str(&raw).unwrap();
    assert_eq!(bundle.nvml_summary, nvml);
    assert_eq!(bundle.ptx_dumps, ptx);
    // Oldest entries dropped first; newest retained; truncation marker appended.
    assert!(!bundle
        .flight_recorder
        .iter()
        .any(|e| e.contains("entry-00")));
    assert!(
        bundle
            .flight_recorder
            .iter()
            .any(|e| e.contains("entry-39")),
        "expected newest flight_recorder entry retained: {:?}",
        bundle.flight_recorder
    );
    assert!(
        bundle
            .flight_recorder
            .last()
            .is_some_and(|m| m.contains("TRUNCATED")),
        "expected truncation marker appended: {:?}",
        bundle.flight_recorder
    );

    // Oversized PTX dump and NVML summary are capped without exceeding max_bytes.
    let huge_nvml = "n".repeat(20_000);
    let huge_ptx = vec!["p".repeat(20_000)];
    let path2 = collect_diagnostic_bundle_with_rules(
        dir.path(),
        &huge_nvml,
        &huge_ptx,
        &["recent".to_string()],
        &[],
        false,
        600,
    )
    .unwrap();
    let raw2 = fs::read_to_string(&path2).unwrap();
    assert!(
        raw2.len() <= 600,
        "oversized sections exceeded budget: {} > 600",
        raw2.len()
    );
    let bundle2: DiagnosticBundle = serde_json::from_str(&raw2).unwrap();
    assert!(bundle2.nvml_summary.contains("TRUNCATED") || bundle2.nvml_summary.len() < 600);

    // Budget smaller than minimal JSON envelope fails explicitly.
    let err = collect_diagnostic_bundle_with_rules(dir.path(), "nvml", &[], &[], &[], false, 10);
    assert!(err.is_err());

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "expected 0o600 permissions, got {mode:#o}");
    }
}

#[test]
fn diag_bundle_with_rules_applies_custom_rules_and_redacts_only_external_ips() {
    let dir = tempdir().unwrap();
    let rules = vec![CustomRedactionRule {
        prefix: "corp_key_".into(),
        replacement: "[REDACTED_CORP_KEY]".into(),
    }];
    let nvml = "nodes: 10.0.0.5 172.16.0.1 172.31.255.254 192.168.1.10 127.0.0.1 ::1 fd00::1 fe80::1 ::ffff:10.0.0.1";
    let ptx = vec![
        "external: 8.8.8.8 203.0.113.42:5432 172.15.255.255 172.32.0.1 2001:db8::1 [2607:f8b0:4004:800::200e]:443 ::ffff:8.8.8.8 key=corp_key_abc123"
            .to_string(),
    ];

    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        nvml,
        &ptx,
        &[],
        &rules,
        true,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    // RFC 1918, loopback, ULA, link-local, and mapped internal IPs are preserved.
    for kept in [
        "10.0.0.5",
        "172.16.0.1",
        "172.31.255.254",
        "192.168.1.10",
        "127.0.0.1",
        "::1",
        "fd00::1",
        "fe80::1",
        "::ffff:10.0.0.1",
    ] {
        assert!(
            bundle.nvml_summary.contains(kept),
            "internal IP '{kept}' was wrongly redacted: {}",
            bundle.nvml_summary
        );
    }

    // External IPv4/IPv6 and custom rule tokens are redacted.
    for leaked in [
        "8.8.8.8",
        "203.0.113.42",
        "172.15.255.255",
        "172.32.0.1",
        "2001:db8::1",
        "2607:f8b0:4004:800::200e",
        "::ffff:8.8.8.8",
        "corp_key_abc123",
    ] {
        assert!(
            !bundle.ptx_dumps[0].contains(leaked),
            "external IP or token '{leaked}' leaked: {}",
            bundle.ptx_dumps[0]
        );
    }
    assert!(bundle.ptx_dumps[0].contains(":5432"));
    assert!(bundle.ptx_dumps[0].contains("]:443"));
    assert!(bundle.ptx_dumps[0].contains("[REDACTED_CORP_KEY]"));

    // With redact_external_ips = false, public IPs remain intact while custom rules still apply.
    let path_keep = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "",
        &ptx,
        &[],
        &rules,
        false,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle_keep: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path_keep).unwrap()).unwrap();
    assert!(bundle_keep.ptx_dumps[0].contains("8.8.8.8"));
    assert!(bundle_keep.ptx_dumps[0].contains("2001:db8::1"));
    assert!(!bundle_keep.ptx_dumps[0].contains("corp_key_abc123"));
}

#[test]
fn profiler_on_ptx_compiled_for_query_prevents_cross_query_attribution_swap() {
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let shared_hash = 0x5EED_CAFE_u64;
    let q1 = QueryId(101);
    let q2 = QueryId(202);
    let q3 = QueryId(303);

    // Query 1 compiles (miss), then Query 2 compiles same spec_hash (hit).
    spi.on_ptx_compiled_for_query(q1, shared_hash, 4096, 100_000, false);
    spi.on_ptx_compiled_for_query(q2, shared_hash, 4096, 5_000, true);

    // Query 2 launches FIRST; without query-scoped keying it would steal Query 1's miss or merge both.
    spi.on_kernel_launched(q2, shared_hash, (4, 1, 1), (128, 1, 1), 10_000);
    spi.on_kernel_launched(q1, shared_hash, (4, 1, 1), (128, 1, 1), 20_000);

    let p1 = profiler.query_profile(q1).unwrap();
    let p2 = profiler.query_profile(q2).unwrap();
    assert_eq!((p1.compile_hits, p1.compile_misses), (0, 1));
    assert_eq!((p2.compile_hits, p2.compile_misses), (1, 0));

    // Legacy untagged on_ptx_compiled still falls back on launch when no query-scoped entry exists.
    spi.on_ptx_compiled(shared_hash, 4096, 1_000, true);
    spi.on_kernel_launched(q3, shared_hash, (1, 1, 1), (32, 1, 1), 5_000);
    let p3 = profiler.query_profile(q3).unwrap();
    assert_eq!((p3.compile_hits, p3.compile_misses), (1, 0));
}

#[test]
fn profiler_exports_otlp_spans_json_for_phases_launches_and_missing_query() {
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let qid = QueryId(77);

    profiler.record_phase(qid, "CBO Plan", 100_000);
    spi.on_ptx_compiled_for_query(qid, 0xBEEF_0001, 2048, 50_000, false);
    spi.on_kernel_launched(qid, 0xBEEF_0001, (8, 1, 1), (256, 1, 1), 250_000);
    profiler.record_cupti_activity(qid, CuptiActivityKind::Memcpy, "D2H", 40_000, Some(4096));

    let raw = profiler.export_otlp_spans(qid).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let scope_spans = &doc["resourceSpans"][0]["scopeSpans"][0];
    assert_eq!(scope_spans["scope"]["name"], "bolt-observability");
    assert_eq!(
        doc["resourceSpans"][0]["resource"]["attributes"][0]["value"]["stringValue"],
        "craton-bolt-enterprise"
    );

    let spans = scope_spans["spans"].as_array().unwrap();
    // Root query span + 1 phase + 1 kernel launch + 1 standalone CUPTI memcpy.
    assert_eq!(spans.len(), 4);
    let root = &spans[0];
    let trace_id = root["traceId"].as_str().unwrap();
    let root_span_id = root["spanId"].as_str().unwrap();
    assert_eq!(trace_id.len(), 32);
    assert_eq!(root_span_id.len(), 16);
    assert_eq!(root["name"], "query_77");
    let start = nanos(&root["startTimeUnixNano"]);
    let at = |offset: u64| (start + offset).to_string();
    assert_eq!(root["endTimeUnixNano"], at(390_000));

    // Child spans share traceId, reference root_span_id, and carry sequential timestamps.
    assert_eq!(spans[1]["name"], "CBO Plan");
    assert_eq!(spans[1]["parentSpanId"], root_span_id);
    assert_eq!(spans[1]["traceId"], trace_id);
    assert_eq!(spans[1]["startTimeUnixNano"], at(0));
    assert_eq!(spans[1]["endTimeUnixNano"], at(100_000));

    assert_eq!(spans[2]["name"], "kernel:0x00000000beef0001");
    assert_eq!(spans[2]["parentSpanId"], root_span_id);
    assert_eq!(spans[2]["startTimeUnixNano"], at(100_000));
    assert_eq!(spans[2]["endTimeUnixNano"], at(350_000));

    assert_eq!(spans[3]["name"], "cupti_memcpy:D2H");
    assert_eq!(spans[3]["parentSpanId"], root_span_id);
    assert_eq!(spans[3]["startTimeUnixNano"], at(350_000));
    assert_eq!(spans[3]["endTimeUnixNano"], at(390_000));

    // Missing query returns valid single-root OTLP JSON span.
    let missing: Value =
        serde_json::from_str(&profiler.export_otlp_spans(QueryId(999)).unwrap()).unwrap();
    let missing_spans = missing["resourceSpans"][0]["scopeSpans"][0]["spans"]
        .as_array()
        .unwrap();
    assert_eq!(missing_spans.len(), 1);
    assert_eq!(
        missing_spans[0]["endTimeUnixNano"],
        missing_spans[0]["startTimeUnixNano"]
    );
}

#[test]
fn scrub_pii_json_basic_auth_empty_user_uri_eof_unsigned_jwt_and_secret_key() {
    // 1. JSON-quoted, single-quoted, and escaped-JSON Authorization: Basic headers.
    for (input, leaked) in [
        (r#"{"Authorization": "Basic dXNlcjpwYXNz"}"#, "dXNlcjpwYXNz"),
        (r#"{"authorization": "Basic YWRtaW46c2Vj"}"#, "YWRtaW46c2Vj"),
        (r#"{\"Authorization\": \"Basic ZXNjc2Vj\"}"#, "ZXNjc2Vj"),
        ("{'Authorization': 'Basic c2luZ2xlcQ=='}", "c2luZ2xlcQ=="),
        (
            r#"Authorization: "Basic secret with spaces""#,
            "secret with spaces",
        ),
    ] {
        let scrubbed = scrub_pii(input);
        assert!(
            !scrubbed.contains(leaked),
            "leaked '{leaked}' from '{input}': {scrubbed}"
        );
        assert!(
            scrubbed.contains("[REDACTED]"),
            "missing [REDACTED] for '{input}': {scrubbed}"
        );
    }
    assert_eq!(
        scrub_pii(r#"Authorization: "Basic ""#),
        r#"Authorization: "Basic ""#
    );
    assert_eq!(
        scrub_pii(r#"Authorization: "Basic x"#),
        r#"Authorization: "Basic [REDACTED]""#
    );

    // 2. Empty-username URI credentials (e.g., Redis/AMQP URLs) are redacted,
    //    while path segments containing ':' before '@' stay intact.
    assert_eq!(
        scrub_pii("redis://:s3cr3tpass@redis.internal:6379/0"),
        "redis://:[REDACTED]@redis.internal:6379/0"
    );
    assert_eq!(
        scrub_pii("amqp://:mqpass@broker:5672/vhost"),
        "amqp://:[REDACTED]@broker:5672/vhost"
    );
    assert_eq!(
        scrub_pii("https://example.com/a:b@c"),
        "https://example.com/a:b@c"
    );

    // 3. Unsigned (`alg: none`) JWT at exact end-of-input without trailing text.
    assert_eq!(
        scrub_pii("eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0."),
        "[REDACTED_JWT]"
    );
    assert_eq!(
        scrub_pii("session=eyJhbGciOiJub25lIn0.eyJzdWIiOiIxIn0."),
        "session=[REDACTED_JWT]"
    );

    // 4. `secret_key` / `aws_secret_key` / `secret-key` KV pairs.
    let sk = scrub_pii("aws_secret_key=wJalrXUtnFEMI/K7MDENG secret-key: mytok123");
    assert!(!sk.contains("wJalrXUtnFEMI"), "leaked aws_secret_key: {sk}");
    assert!(!sk.contains("mytok123"), "leaked secret-key: {sk}");
    assert_eq!(sk, "aws_secret_key=[REDACTED] secret-key: [REDACTED]");
}

#[test]
fn scrub_pii_pgp_private_key_and_private_key_kv() {
    let pgp = "head\n-----BEGIN PGP PRIVATE KEY BLOCK-----\nlQOYBGSecretPgpBody==\n-----END PGP PRIVATE KEY BLOCK-----\ntail";
    let scrubbed = scrub_pii(pgp);
    assert!(
        !scrubbed.contains("SecretPgpBody"),
        "leaked PGP body: {scrubbed}"
    );
    assert!(scrubbed.contains("head\n") && scrubbed.contains("\ntail"));

    let trunc_pgp = "pre -----BEGIN PGP PRIVATE KEY BLOCK-----\ntruncated_pgp_material";
    let scrubbed_trunc = scrub_pii(trunc_pgp);
    assert!(
        !scrubbed_trunc.contains("truncated_pgp_material"),
        "leaked truncated PGP: {scrubbed_trunc}"
    );

    let kv = scrub_pii(
        "private_key=my_rsa_hex private-key: another_secret tls_private_key=\"quoted_key\"",
    );
    for leaked in ["my_rsa_hex", "another_secret", "quoted_key"] {
        assert!(!kv.contains(leaked), "leaked {leaked} in: {kv}");
    }
    assert_eq!(
        kv,
        "private_key=[REDACTED] private-key: [REDACTED] tls_private_key=\"[REDACTED]\""
    );
}

#[test]
fn scrub_pii_multi_url_delimiters_preserve_context() {
    let line = "urls=[postgres://u1:p1@db1:5432/a,redis://:p2@r1:6379/0;amqp://u3:p3@mq:5672/v}]";
    let scrubbed = scrub_pii(line);
    for leaked in ["p1", "p2", "p3"] {
        assert!(!scrubbed.contains(leaked), "leaked {leaked} in: {scrubbed}");
    }
    assert_eq!(
        scrubbed,
        "urls=[postgres://u1:[REDACTED]@db1:5432/a,redis://:[REDACTED]@r1:6379/0;amqp://u3:[REDACTED]@mq:5672/v}]"
    );
}

#[test]
fn profiler_otlp_trace_id_for_query_zero_is_nonzero_and_distinct() {
    let profiler = EnterpriseProfiler::new();
    let doc0: Value =
        serde_json::from_str(&profiler.export_otlp_spans(QueryId(0)).unwrap()).unwrap();
    let doc1: Value =
        serde_json::from_str(&profiler.export_otlp_spans(QueryId(1)).unwrap()).unwrap();
    let tid0 = doc0["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
        .as_str()
        .unwrap();
    let tid1 = doc1["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
        .as_str()
        .unwrap();
    assert_eq!(tid0.len(), 32);
    assert_ne!(tid0, "00000000000000000000000000000000");
    assert_ne!(tid0, tid1);
    assert_eq!(tid1, "00000000000000000000000000000001");
}

#[test]
fn profiler_svg_strips_illegal_xml_control_chars() {
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(5);
    profiler.record_phase(qid, "A\x00B\x07C\x0bD\x0cE\x1fF & <ok>", 100);
    let svg = profiler.export_svg_flamegraph(qid);
    for ch in svg.chars() {
        assert!(
            !matches!(ch, '\x00'..='\x08' | '\x0b' | '\x0c' | '\x0e'..='\x1f'),
            "illegal XML 1.0 control char U+{:04X} found in SVG",
            ch as u32
        );
    }
    assert!(svg.contains("&amp; &lt;ok&gt;"));
}

#[test]
fn scrub_pii_with_high_entropy_redacts_prefixed_and_random_tokens_without_mangling_ids() {
    let raw = "openai=sk-proj-abc123def456ghi789 gh=ghp_1234567890abcdefghijklmnopqrstuv \
               slack=xoxb-1234567890-abcdef123456 aws_short=AKIA1234567890 \
               rand=aB3kL9mN2pQ7rS5tU8vW1xY4zC6d hex=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b \
               metric=bolt_jit_ptx_compile_ms_bucket uuid=550e8400-e29b-41d4-a716-446655440000 \
               hash=0x00000000abcd1234";

    // Default scrub_pii leaves opt-in prefixed/high-entropy tokens alone.
    let default_out = scrub_pii(raw);
    assert!(default_out.contains("sk-proj-abc123def456ghi789"));
    assert!(default_out.contains("ghp_1234567890abcdefghijklmnopqrstuv"));
    assert!(default_out.contains("aB3kL9mN2pQ7rS5tU8vW1xY4zC6d"));

    // Opt-in high-entropy scrubber removes all prefixed and high-entropy secrets.
    let strict = scrub_pii_with_high_entropy(raw);
    for leaked in [
        "sk-proj-abc123def456ghi789",
        "ghp_1234567890abcdefghijklmnopqrstuv",
        "xoxb-1234567890-abcdef123456",
        "AKIA1234567890",
        "aB3kL9mN2pQ7rS5tU8vW1xY4zC6d",
        "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b",
    ] {
        assert!(!strict.contains(leaked), "leaked {leaked} in: {strict}");
    }
    for kept in [
        "bolt_jit_ptx_compile_ms_bucket",
        "550e8400-e29b-41d4-a716-446655440000",
        "0x00000000abcd1234",
    ] {
        assert!(strict.contains(kept), "over-redacted {kept} in: {strict}");
    }
    // Idempotent.
    assert_eq!(scrub_pii_with_high_entropy(&strict), strict);
}

#[test]
fn diag_bundle_budget_binary_search_handles_thousands_of_entries() {
    let dir = tempdir().unwrap();
    // Keep total raw size below raw_cap (max_bytes * 4) so all 5_000 entries reach enforce_bundle_budget
    // while pretty-printed JSON (~115 KiB) far exceeds max_bytes.
    let flight: Vec<String> = (0..5_000).map(|i| format!("evt-{i:04}: ok")).collect();
    let max_bytes = 20_000;
    let start = std::time::Instant::now();
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "GPU 0: H100",
        &[],
        &flight,
        &[],
        false,
        max_bytes,
    )
    .unwrap();
    let elapsed = start.elapsed();
    let raw = fs::read_to_string(&path).unwrap();
    assert!(
        raw.len() <= max_bytes,
        "bundle exceeded budget: {} > {max_bytes}",
        raw.len()
    );
    let bundle: DiagnosticBundle = serde_json::from_str(&raw).unwrap();
    assert!(bundle
        .flight_recorder
        .iter()
        .any(|e| e.contains("evt-4999")));
    assert!(!bundle
        .flight_recorder
        .iter()
        .any(|e| e.contains("evt-0000")));
    assert!(bundle
        .flight_recorder
        .last()
        .is_some_and(|m| m.contains("TRUNCATED")));
    assert!(
        elapsed.as_secs() < 5,
        "truncating 5000 flight_recorder entries took too long: {elapsed:?}"
    );

    // Also stress-test ptx_dumps prefix binary search (2_000 entries, ~28 KiB raw < 32 KiB raw_cap).
    let ptx_dumps: Vec<String> = (0..2_000).map(|i| format!("// kernel-{i:04}")).collect();
    let path2 = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "GPU 0: H100",
        &ptx_dumps,
        &[],
        &[],
        false,
        8_000,
    )
    .unwrap();
    let raw2 = fs::read_to_string(&path2).unwrap();
    assert!(raw2.len() <= 8_000);
    let bundle2: DiagnosticBundle = serde_json::from_str(&raw2).unwrap();
    assert!(bundle2.ptx_dumps.iter().any(|p| p.contains("kernel-1999")));
    assert!(!bundle2.ptx_dumps.iter().any(|p| p.contains("kernel-0000")));
}

#[test]
fn metrics_and_profiler_cardinality_eviction_counters() {
    let metrics = EnterpriseMetrics::new();
    assert_eq!(metrics.dropped_series_count(), 0);
    for dev in 0..1_030u32 {
        metrics.add_spill_bytes_written(DeviceId(dev), SpillTier::Nvme, 1);
    }
    assert_eq!(metrics.dropped_series_count(), 6);
    for tenant in 0..16_389u64 {
        metrics.set_vram_allocated(DeviceId(0), TenantId(tenant), "hbm", 1);
    }
    assert_eq!(metrics.dropped_series_count(), 6 + 5);

    let profiler = EnterpriseProfiler::new();
    assert_eq!(profiler.evicted_records_count(), 0);
    for id in 0..4_100u64 {
        profiler.record_phase(QueryId(id), "p", 1);
    }
    assert_eq!(profiler.evicted_records_count(), 4);
    let q = QueryId(99_999);
    for _ in 0..16_390 {
        profiler.record_phase(q, "p", 1);
    }
    // 1 extra query eviction (4_100 + q = 4_101 vs 4_096 -> 5) + 6 phase drops.
    assert_eq!(profiler.evicted_records_count(), 5 + 6);
}

#[test]
fn scrub_pii_deterministic_prng_fuzz_utf8_safety_and_secret_removal() {
    struct XorShift64(u64);
    impl XorShift64 {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
            items[(self.next() as usize) % items.len()]
        }
    }

    let mut rng = XorShift64(0xB017_E47E_5EED_CAFE);
    let fragments = [
        " ",
        "\n",
        "\t",
        ",",
        ";",
        ":",
        "=",
        "'",
        "\"",
        "\\",
        "\\\"",
        "''",
        "-- ",
        "/* ",
        " */",
        "$$",
        "$tag$",
        "café",
        "山田",
        "иван",
        "🔑",
        "—",
        "“",
        "”",
        "user",
        "can't",
        "I'm",
        "SELECT",
        "Bearer ",
        "Authorization: Basic ",
        "postgres://",
        "redis://:",
        "email=",
        "password=",
        "private_key:",
        "secret-key=",
        "-----BEGIN ",
        "PRIVATE KEY-----",
        "PGP PRIVATE KEY BLOCK-----",
        "[",
        "]",
        "{",
        "}",
        "(",
        ")",
        "@",
        "/",
        "0xdeadbeef",
    ];
    let canaries: &[(&str, &str)] = &[
        ("password=CANARY_PW_987654", "CANARY_PW_987654"),
        ("private_key: CANARY_PK_112233", "CANARY_PK_112233"),
        ("postgres://u:CANARY_URI_PW@db:5432/x", "CANARY_URI_PW"),
        ("Bearer CANARY_BEARER_TOK", "CANARY_BEARER_TOK"),
        ("canary.user@example.com", "canary.user@example.com"),
        ("123-45-6789", "123-45-6789"),
        ("AKIAIOSFODNN7EXAMPLE", "AKIAIOSFODNN7EXAMPLE"),
        (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJDQU5BUlkifQ.sig",
            "eyJhbGciOiJIUzI1NiJ9",
        ),
        (
            "-----BEGIN PGP PRIVATE KEY BLOCK-----\nCANARY_PGP_BODY\n-----END PGP PRIVATE KEY BLOCK-----",
            "CANARY_PGP_BODY",
        ),
    ];

    for case_idx in 0..500 {
        let count = 2 + (rng.next() as usize % 18);
        let mut input = String::new();
        for _ in 0..count {
            input.push_str(rng.pick(&fragments));
        }

        // Verify pure random mutation never panics and stays valid UTF-8.
        let out = scrub_pii(&input);
        assert!(std::str::from_utf8(out.as_bytes()).is_ok());

        // Also test strict high-entropy scrubber on random input.
        let out_he = scrub_pii_with_high_entropy(&input);
        assert!(std::str::from_utf8(out_he.as_bytes()).is_ok());

        // Embed a canary secret surrounded by safe whitespace/delimiters and ensure removal.
        let (snippet, secret) = canaries[case_idx % canaries.len()];
        let prefix = rng.pick(&["", "log ", "ctx\n", "a=1; ", "msg: "]);
        let suffix = rng.pick(&["", " end", "\nok", ";next", ",tail"]);
        let with_secret = format!("{prefix}{snippet}{suffix}");
        let scrubbed = scrub_pii(&with_secret);
        assert!(
            !scrubbed.contains(secret),
            "case {case_idx}: leaked '{secret}' from {with_secret:?} -> {scrubbed:?}"
        );
    }
}

#[test]
fn scrub_pii_sql_comment_doubled_quote_ipv6_label_prefix_trailing_hyphen_email_and_evict_pending() {
    // 1. Doubled single-quote escapes inside SQL comments must not leak the tail.
    let comment_sq = "-- debug: password='s3cr3t''leaked_tail' /* token='tok_val''more_secret' */";
    let scrubbed_comment = scrub_pii(comment_sq);
    for leaked in ["s3cr3t", "leaked_tail", "tok_val", "more_secret"] {
        assert!(
            !scrubbed_comment.contains(leaked),
            "leaked '{leaked}' in SQL comment: {scrubbed_comment}"
        );
    }
    // Empty single-quoted value must not swallow subsequent keys.
    let empty_sq = "{password:'',ok:'keep'}";
    assert_eq!(
        scrub_pii(empty_sq),
        "{password:'[REDACTED]',ok:'[REDACTED]'}"
    );
    let empty_sq_comment = "-- password='' note=visible";
    assert_eq!(
        scrub_pii(empty_sq_comment),
        "-- password='[REDACTED]' note=visible"
    );

    // 2. Trailing hyphen on email domain must not prevent redaction.
    let trailing_dash = scrub_pii("contact=alice@example.com--note and bob@corp.io-");
    assert!(!trailing_dash.contains("alice@example.com"));
    assert!(!trailing_dash.contains("bob@corp.io"));
    assert!(trailing_dash.contains("[EMAIL_REDACTED]--note"));

    // 3. External IPv6 directly after a key label prefix (`ip:`, `src:`) must be redacted,
    //    while internal IPv6 (`fe80::1`, `fd00::1`) stays intact.
    let dir = tempdir().unwrap();
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "ip:2001:db8::1 src:2607:f8b0:4004:800::200e peer_ip:fe80::1 host:fd00::1",
        &[],
        &[],
        &[],
        true,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(!bundle.nvml_summary.contains("2001:db8::1"));
    assert!(!bundle.nvml_summary.contains("2607:f8b0:4004:800::200e"));
    assert!(bundle.nvml_summary.contains("ip:[IP_REDACTED]"));
    assert!(bundle.nvml_summary.contains("src:[IP_REDACTED]"));
    assert!(bundle.nvml_summary.contains("peer_ip:fe80::1"));
    assert!(bundle.nvml_summary.contains("host:fd00::1"));

    // 4. evict_query removes unconsumed query-scoped pending_spi_compiles entries.
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let qid = QueryId(777);
    spi.on_ptx_compiled_for_query(qid, 0x1234_5678, 512, 1000, false);
    assert!(profiler.evict_query(qid));
    assert!(!profiler.evict_query(qid));
    spi.on_kernel_launched(qid, 0x1234_5678, (1, 1, 1), (32, 1, 1), 10);
    let profile = profiler.query_profile(qid).unwrap();
    assert_eq!(profile.compile_misses, 0);
}

#[test]
fn diag_pre_scrub_ptx_dumps_keeps_newest_and_drops_oldest() {
    let dir = tempdir().unwrap();
    // max_bytes = 2048 -> raw_cap = 8192.
    // 8 dumps of ~1500 bytes each total ~12000 bytes (> raw_cap), triggering pre-scrub dropping.
    let ptx_dumps: Vec<String> = (0..8)
        .map(|i| format!("// dump-{i} {}", "x".repeat(1500)))
        .collect();
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "GPU 0: H100",
        &ptx_dumps,
        &[],
        &[],
        false,
        2_048,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(
        bundle.ptx_dumps.iter().any(|d| d.contains("dump-7")),
        "newest dump-7 must be preserved: {:?}",
        bundle
            .ptx_dumps
            .iter()
            .map(|d| &d[..d.len().min(20)])
            .collect::<Vec<_>>()
    );
    assert!(
        !bundle.ptx_dumps.iter().any(|d| d.contains("dump-0")),
        "oldest dump-0 must be dropped under pre-scrub cap"
    );
}

#[test]
fn dogstatsd_tag_escaping_neutralizes_all_ascii_control_chars() {
    let metrics = EnterpriseMetrics::new();
    metrics.set_vram_allocated(
        DeviceId(0),
        TenantId(1),
        "tier\0nul\ttab\x1besc\x7fdel\r\npipe|comma,colon:end",
        256,
    );
    let dsd = metrics.render_dogstatsd();
    assert!(
        dsd.contains("tier:tier_nul_tab_esc_del__pipe_comma_colon_end"),
        "expected all ASCII control chars and delimiters escaped in DogStatsD output: {dsd}"
    );
    for forbidden in ['\0', '\t', '\x1b', '\x7f'] {
        assert!(
            !dsd.contains(forbidden),
            "forbidden control char {forbidden:?} leaked in DogStatsD output"
        );
    }
}

#[test]
fn scrub_pii_redacts_punycode_nfd_quoted_emails_and_trailing_colon_ipv6() {
    // Punycode TLD emails (including glued trailing `--note` suffix).
    let puny = scrub_pii(
        "a=alice@example.xn--p1ai b=bob@site.xn--p1ai--note c=carol@example.xn--vermgensberatung-pwb",
    );
    assert!(!puny.contains("alice@example.xn--p1ai"), "leaked: {puny}");
    assert!(!puny.contains("bob@site.xn--p1ai"), "leaked: {puny}");
    assert!(
        !puny.contains("carol@example.xn--vermgensberatung-pwb"),
        "leaked: {puny}"
    );
    assert!(puny.contains("b=[EMAIL_REDACTED]--note"), "got: {puny}");

    // NFD decomposed combining-mark local part (`e` + U+0301).
    let nfd = scrub_pii("contact=cafe\u{0301}@example.com done");
    assert_eq!(nfd, "contact=[EMAIL_REDACTED] done");

    // Quoted email local parts (plain, escaped-inside-quoted, and JSON-escaped)
    // without mangling adjacent JSON key/value syntax.
    assert_eq!(
        scrub_pii(r#"user="john doe"@example.com ok"#),
        "user=[EMAIL_REDACTED] ok"
    );
    assert_eq!(
        scrub_pii(r#"user="a\"b"@example.com ok"#),
        "user=[EMAIL_REDACTED] ok"
    );
    assert_eq!(
        scrub_pii(r#"{"from":"\"john doe\"@example.com"}"#),
        r#"{"from":"[EMAIL_REDACTED]"}"#
    );
    let json_non_email = r#"{"a":"x","b":"@example.com"}"#;
    assert_eq!(scrub_pii(json_non_email), json_non_email);

    // External IPv6 followed by a single trailing ':' must still be redacted.
    let dir = tempdir().unwrap();
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "src=2001:db8::1: connection refused peer=2001:db8::2:timeout keep=fe80::1: ok",
        &[],
        &[],
        &[],
        true,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
    .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(!bundle.nvml_summary.contains("2001:db8::1"));
    assert!(!bundle.nvml_summary.contains("2001:db8::2"));
    assert!(bundle
        .nvml_summary
        .contains("src=[IP_REDACTED]: connection"));
    assert!(bundle.nvml_summary.contains("peer=[IP_REDACTED]:timeout"));
    assert!(bundle.nvml_summary.contains("keep=fe80::1: ok"));
}

#[test]
fn scrub_pii_handles_adversarial_redos_inputs_in_linear_time() {
    let inputs = [
        "-----BEGIN ".repeat(20_000),
        format!("-----BEGIN PRIVATE KEY-----{}", "-----END ".repeat(20_000)),
        "a://".repeat(20_000),
        format!("{}@host", "a://".repeat(20_000)),
        "/* ".repeat(20_000),
        format!("{}{}", "/* ".repeat(10_000), "*/".repeat(5_000)),
        "\"".repeat(20_001),
    ];
    let start = std::time::Instant::now();
    for s in &inputs {
        let _ = scrub_pii(s);
    }
    assert!(
        start.elapsed().as_secs() < 5,
        "scrub_pii exhibited superlinear slowdown: {:?}",
        start.elapsed()
    );
}

#[test]
fn metrics_normalizes_negative_zero_across_all_exporters() {
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(-0.0);
    metrics.set_gds_dma_throughput_bytes_per_sec(-0.0);

    let prom = metrics.render_prometheus();
    assert!(
        !prom.contains("-0.00"),
        "negative zero in Prometheus: {prom}"
    );

    let dsd = metrics.render_dogstatsd();
    assert!(!dsd.contains("-0.00"), "negative zero in DogStatsD: {dsd}");

    let otlp = metrics.render_otlp_json();
    assert!(!otlp.contains("-0.0"), "negative zero in OTLP JSON: {otlp}");
}

#[test]
fn diag_bundle_scrub_capped_redacts_uri_straddling_raw_cap() {
    let dir = tempdir().unwrap();
    // max_bytes = 1024 -> raw_cap = 4096. The PEM block collapses to 18 bytes during scrub
    // so enforce_bundle_budget never trims nvml_summary, isolating scrub_capped's truncation.
    let pem = format!(
        "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----",
        "A".repeat(4020)
    );
    let nvml = format!("{pem} postgres://dbuser:supersecret@db:5432/prod");
    assert!(nvml.len() > 4096);

    let path = collect_diagnostic_bundle_with_rules(dir.path(), &nvml, &[], &[], &[], false, 1024)
        .unwrap();
    let bundle: DiagnosticBundle =
        serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    assert!(bundle.nvml_summary.contains("[REDACTED_PEM_KEY]"));
    assert!(bundle.nvml_summary.contains("TRUNCATED"));
    assert!(
        !bundle.nvml_summary.contains("dbuser"),
        "leaked truncated URI username: {}",
        bundle.nvml_summary
    );
    assert!(
        !bundle.nvml_summary.contains("sup"),
        "leaked truncated URI password tail: {}",
        bundle.nvml_summary
    );
}

#[test]
fn scrub_pii_redacts_utf8_idn_email_domains_and_unicode_dollar_quote_tags() {
    // #59: Raw UTF-8 IDN email domains (composed, decomposed combining mark, non-Latin TLD).
    let emails = "a=alice@bücher.de b=alice@exämple.com c=josé@bu\u{0308}cher.de. d=ops@пример.рф e=alice@bücher.de--note f=keep@bücher.x g=keep@bücher.12";
    let scrubbed = scrub_pii(emails);
    assert!(
        scrubbed.contains("a=[EMAIL_REDACTED]"),
        "missed bücher.de: {scrubbed}"
    );
    assert!(
        scrubbed.contains("b=[EMAIL_REDACTED]"),
        "missed exämple.com: {scrubbed}"
    );
    assert!(
        scrubbed.contains("c=[EMAIL_REDACTED]."),
        "missed decomposed IDN or trailing dot trim: {scrubbed}"
    );
    assert!(
        scrubbed.contains("d=[EMAIL_REDACTED]"),
        "missed IDN TLD: {scrubbed}"
    );
    assert!(
        scrubbed.contains("e=[EMAIL_REDACTED]--note"),
        "failed TLD hyphen suffix trim: {scrubbed}"
    );
    assert!(
        scrubbed.contains("f=keep@bücher.x"),
        "single-char TLD should not match: {scrubbed}"
    );
    assert!(
        scrubbed.contains("g=keep@bücher.12"),
        "numeric TLD should not match: {scrubbed}"
    );

    // #96: PostgreSQL Unicode dollar-quote tags.
    let dq = scrub_pii("SELECT $café$super_secret_cafe$café$, $café_2$hidden2$café_2$, $1 FROM t");
    assert!(
        !dq.contains("super_secret_cafe"),
        "leaked $café$ literal: {dq}"
    );
    assert!(!dq.contains("hidden2"), "leaked $café_2$ literal: {dq}");
    assert!(dq.contains("$1"), "positional parameter corrupted: {dq}");
}

#[test]
fn profiler_caps_event_names_drains_lru_pending_compiles_and_escapes_xml_nonchars() {
    let profiler = EnterpriseProfiler::new();
    let q = QueryId(1);

    // #60a: PhaseRecord.name and CuptiActivityRecord.name capped at 256 bytes on UTF-8 boundary.
    // "é" is 2 bytes; 127 * 2 + 1 ("a") = 255 bytes -> adding one more "é" lands at 257 bytes,
    // so capping at 256 must back up to byte 255 rather than splitting a char.
    let long_utf8 = format!("a{}", "é".repeat(200));
    profiler.record_phase(q, &long_utf8, 100);
    profiler.record_cupti_activity(q, CuptiActivityKind::Kernel, &long_utf8, 200, None);

    let profile = profiler.query_profile(q).unwrap();
    assert!(profile.phases[0].name.len() <= 256);
    assert_eq!(profile.phases[0].name.len(), 255);
    let acts = profiler.cupti_activities(q);
    assert!(acts[0].name.len() <= 256);
    assert_eq!(acts[0].name.len(), 255);

    // #60b: LRU eviction of MAX_TRACKED_QUERIES (4_096) drains pending_spi_compiles for evicted query.
    let evict_profiler = EnterpriseProfiler::new();
    let evict_spi: &dyn KernelProfilerSpi = &evict_profiler;
    evict_spi.on_ptx_compiled_for_query(QueryId(0), 0xBEEF, 1024, 10, false);
    evict_profiler.record_phase(QueryId(0), "p0", 1);
    for id in 1..=4_096u64 {
        evict_profiler.record_phase(QueryId(id), "p", 1);
    }
    assert!(evict_profiler.query_profile(QueryId(0)).is_none());
    assert!(
        !evict_profiler.evict_query(QueryId(0)),
        "pending_spi_compiles for LRU-evicted QueryId(0) was not drained"
    );
    // Reusing QueryId(0) must not inherit the evicted compile miss.
    evict_spi.on_kernel_launched(QueryId(0), 0xBEEF, (1, 1, 1), (32, 1, 1), 10);
    assert_eq!(
        evict_profiler
            .query_profile(QueryId(0))
            .unwrap()
            .compile_misses,
        0
    );

    // #97: XML 1.0 non-characters U+FFFE and U+FFFF are replaced with spaces in SVG output.
    let svg_q = QueryId(97);
    profiler.record_phase(svg_q, "bad\u{fffe}mid\u{ffff}end", 100);
    let svg = profiler.export_svg_flamegraph(svg_q);
    assert!(
        !svg.contains('\u{fffe}') && !svg.contains('\u{ffff}'),
        "SVG contained XML 1.0 non-character: {svg:?}"
    );
    assert!(
        svg.contains("bad mid end"),
        "expected non-characters replaced with spaces: {svg}"
    );
}

#[test]
fn scrub_pii_redacts_jwt_with_eyi_or_eya_json_prefix() {
    // Payload `{"1":"admin"}` encodes to `eyIxIjoiYWRtaW4ifQ` (prefix `eyI`).
    let jwt_digit_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyIxIjoiYWRtaW4ifQ.sig_xyz";
    // Payload `{ "sub":"alice"}` encodes to `eyAic3ViIjoiYWxpY2UifQ` (prefix `eyA`).
    let jwt_leading_space = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyAic3ViIjoiYWxpY2UifQ.sig_abc";
    // Header `{"1":"v","alg":"HS256"}` encodes to `eyIxIjoidiIsImFsZyI6IkhTMjU2In0` (prefix `eyI`).
    let jwt_eyi_header = "eyIxIjoidiIsImFsZyI6IkhTMjU2In0.eyJzdWIiOiIxIn0.sig_def";

    for (label, jwt) in [
        ("digit-key payload", jwt_digit_key),
        ("leading-space payload", jwt_leading_space),
        ("eyI header", jwt_eyi_header),
    ] {
        let scrubbed = scrub_pii(&format!("session={jwt} ok"));
        assert_eq!(
            scrubbed, "session=[REDACTED_JWT] ok",
            "missed {label}: {scrubbed}"
        );
    }
}

#[test]
fn scrub_pii_with_high_entropy_redacts_bracket_wrapped_secrets_and_stays_idempotent() {
    let raw = "keys=[sk-proj-abc123def456ghi789] alt=[aB3kL9mN2pQ7rS5tU8vW1xY4zC6d]";
    let scrubbed = scrub_pii_with_high_entropy(raw);
    assert!(
        !scrubbed.contains("sk-proj-abc123def456ghi789"),
        "leaked prefixed token: {scrubbed}"
    );
    assert!(
        !scrubbed.contains("aB3kL9mN2pQ7rS5tU8vW1xY4zC6d"),
        "leaked high-entropy token: {scrubbed}"
    );
    assert_eq!(
        scrubbed,
        "keys=[[HIGH_ENTROPY_REDACTED]] alt=[[HIGH_ENTROPY_REDACTED]]"
    );
    assert_eq!(scrub_pii_with_high_entropy(&scrubbed), scrubbed);
}

#[test]
fn scrub_pii_wave3b_dollar_cap_json_trunc_bearer_kv_aws_custom_and_proto_relative() {
    // #52: Adversarial unclosed dollar-quote tags run in linear time, while valid tags still redact.
    let adv_dollars = "$".to_string() + &"a".repeat(20_000);
    let adv_repeat = "$".to_string() + &"a".repeat(300) + " $a" + &"b".repeat(300);
    let start = std::time::Instant::now();
    let _ = scrub_pii(&adv_dollars);
    let _ = scrub_pii(&adv_repeat);
    let _ = scrub_pii(&format!("${}'secret'", "a".repeat(5_000)));
    assert!(
        start.elapsed().as_secs() < 5,
        "dollar-quote scan took too long: {:?}",
        start.elapsed()
    );
    let over_cap_tag = format!("${}$secret${}$", "t".repeat(130), "t".repeat(130));
    let dq_over = scrub_pii(&format!("{over_cap_tag} 'real_secret'"));
    assert!(
        !dq_over.contains("real_secret"),
        "overlong tag broke redaction: {dq_over}"
    );
    assert!(
        !scrub_pii("SELECT $tag_ok$hidden_val$tag_ok$").contains("hidden_val"),
        "valid dollar-quote tag leaked"
    );

    // #62: Truncated single-quoted SQL literal inside a JSON string must not bypass scrubbing.
    let json_trunc = scrub_pii(r#"{"sql":"'supersecret"}"#);
    assert!(
        !json_trunc.contains("supersecret"),
        "leaked truncated SQL literal inside JSON string: {json_trunc}"
    );
    let json_colon_sq = scrub_pii(r#"{"sql":"q:'supersecret"}"#);
    assert!(
        !json_colon_sq.contains("supersecret"),
        "leaked SQL literal after colon inside JSON string: {json_colon_sq}"
    );
    let obrien = scrub_pii(r#"SELECT "O'Brien" FROM t WHERE pw = 'hidden'"#);
    assert!(obrien.contains(r#""O'Brien""#), "mangled O'Brien: {obrien}");
    assert!(!obrien.contains("hidden"), "leaked literal: {obrien}");

    // #63: Bearer tokens may contain '%' and ':' and still stop at delimiters.
    let b1 = scrub_pii("Bearer tok%2Fabc:def,next");
    assert_eq!(b1, "Bearer [REDACTED],next");
    let b2 = scrub_pii("Bearer key:v2%3Dsecret;tail");
    assert_eq!(b2, "Bearer [REDACTED];tail");
    let b3 = scrub_pii("[Bearer a:b%20c] end");
    assert_eq!(b3, "[Bearer [REDACTED]] end");

    // #64: Hashrocket `=>` and optional newline whitespace in secret KV redaction.
    let kv = scrub_pii(
        "password => 'hr_secret1', token=>hr_secret2; secret:\n  nl_secret3\napi_key =\n  \"nl_secret4\"",
    );
    for leaked in ["hr_secret1", "hr_secret2", "nl_secret3", "nl_secret4"] {
        assert!(!kv.contains(leaked), "leaked '{leaked}' in: {kv}");
    }
    assert!(kv.contains("password => '[REDACTED]'"), "got: {kv}");
    assert!(kv.contains("token=>[REDACTED]"), "got: {kv}");
    assert!(kv.contains("secret:\n  [REDACTED]"), "got: {kv}");
    assert!(kv.contains("api_key =\n  \"[REDACTED]\""), "got: {kv}");

    // #65: CLI flags still redact following SQL literals; empty `--\n` line comment is skipped.
    let cli = scrub_pii("--flag 'cli_secret' --\n'next_secret'");
    assert!(!cli.contains("cli_secret"), "leaked after --flag: {cli}");
    assert!(!cli.contains("next_secret"), "leaked after --\\n: {cli}");

    // Nice-to-have: Custom rules allow leading '_' prefix boundary.
    let rules = vec![CustomRedactionRule {
        prefix: "ctok_".into(),
        replacement: "[REDACTED_CTOK]".into(),
    }];
    assert_eq!(
        scrub_pii_with_rules("env_ctok_abc123 other_ctok_xyz", &rules),
        "env_[REDACTED_CTOK] other_[REDACTED_CTOK]"
    );
    assert_eq!(
        scrub_pii_with_rules("myctok_abc123", &rules),
        "myctok_abc123"
    );

    // Nice-to-have: Extended AWS IAM key prefixes (AROA, AIDA, AGPA, APKA).
    for prefix in ["AKIA", "ASIA", "AROA", "AIDA", "AGPA", "APKA"] {
        let key = format!("{prefix}0123456789ABCDEF");
        assert_eq!(
            scrub_pii(&format!("id={key} ok")),
            "id=[AWS_KEY_REDACTED] ok",
            "missed AWS prefix {prefix}"
        );
    }

    // Nice-to-have: Protocol-relative //user:pass@host URIs without false positives.
    assert_eq!(
        scrub_pii("//admin:s3cr3t@db.internal:5432/prod"),
        "//admin:[REDACTED]@db.internal:5432/prod"
    );
    assert_eq!(
        scrub_pii("url=//u:pw@host/path"),
        "url=//u:[REDACTED]@host/path"
    );
    assert_eq!(
        scrub_pii("//:redispass@redis:6379/0"),
        "//:[REDACTED]@redis:6379/0"
    );
    assert_eq!(
        scrub_pii("//example.com:8443/@alice/repo"),
        "//example.com:8443/@alice/repo"
    );
    assert_eq!(scrub_pii("///path/a:b@c"), "///path/a:b@c");
    assert_eq!(scrub_pii("foo//a:b@c"), "foo//a:b@c");
    let comment_with_email = scrub_pii("// contact alice@example.com");
    assert_eq!(comment_with_email, "// contact [EMAIL_REDACTED]");
}

#[test]
fn profiler_svg_clamps_saturated_frame_widths_to_viewbox() {
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(314);
    let half_plus = u64::MAX / 2 + 1000;
    profiler.record_phase(qid, "p1", half_plus);
    profiler.record_phase(qid, "p2", half_plus);
    profiler.record_phase(qid, "p3", half_plus);

    let svg = profiler.export_svg_flamegraph(qid);
    for line in svg.lines() {
        if let Some(rest) = line.split("<rect x=\"").nth(1) {
            // Skip background rect at y="0" (it appears before `<g>`).
            if !line.contains("<g>") {
                continue;
            }
            let x_str = rest.split('"').next().unwrap();
            let w_str = rest
                .split("width=\"")
                .nth(1)
                .unwrap()
                .split('"')
                .next()
                .unwrap();
            let x: f64 = x_str.parse().unwrap();
            let w: f64 = w_str.parse().unwrap();
            assert!(
                x + w <= 1200.01,
                "SVG frame exceeded 1200px viewBox: x={x}, w={w}, x+w={} in {line}",
                x + w
            );
        }
    }
}

#[test]
fn metrics_rejects_extreme_finite_ptx_durations_and_strips_unicode_separators() {
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(f64::MAX);
    metrics.record_ptx_compile_duration_seconds(1e306);
    metrics.record_ptx_compile_duration_seconds(1e13);

    let prom = metrics.render_prometheus();
    assert!(
        prom.contains("bolt_jit_ptx_compile_ms_count 0"),
        "extreme finite duration should be rejected: {prom}"
    );
    assert!(
        prom.contains("bolt_jit_ptx_compile_ms_sum 0.000"),
        "extreme finite duration polluted sum: {prom}"
    );
    assert!(
        !prom.contains("bolt_jit_ptx_compile_ms_sum +Inf"),
        "sum overflowed to +Inf: {prom}"
    );

    metrics.set_vram_allocated(DeviceId(0), TenantId(1), "t\u{0085}a\u{2028}b\u{2029}c", 64);
    let dsd = metrics.render_dogstatsd();
    assert!(
        dsd.contains("tier:t_a_b_c"),
        "Unicode line separators not stripped in DogStatsD tag: {dsd}"
    );
    for forbidden in ['\u{0085}', '\u{2028}', '\u{2029}'] {
        assert!(!dsd.contains(forbidden));
    }
}

#[test]
fn scrub_pii_compound_quoted_keys_escaped_sq_trailing_dot_ipv4_eya_jwt_and_ipv6_linear() {
    // 1. Compound secret keys in JSON, escaped JSON, and compound Authorization headers.
    let compound_json = r#"{"db_password": "pw_val_1", "client_secret": "cs_val_2", "access_token": "at_val_3", "x-api-key": "ak_val_4", "aws_secret_key": "aws_val_5", "tls_private_key": "pk_val_6", "proxy-authorization": "Basic dXNlcjpwYXNz", "note": "keep_me"}"#;
    let scrubbed_json = scrub_pii(compound_json);
    for leaked in [
        "pw_val_1",
        "cs_val_2",
        "at_val_3",
        "ak_val_4",
        "aws_val_5",
        "pk_val_6",
        "dXNlcjpwYXNz",
    ] {
        assert!(
            !scrubbed_json.contains(leaked),
            "leaked '{leaked}' in compound JSON: {scrubbed_json}"
        );
    }
    assert!(
        scrubbed_json.contains(r#""note": "keep_me""#),
        "over-redacted non-secret field: {scrubbed_json}"
    );

    let esc_compound = r#"{\"db_password\": \"esc_pw_99\", \"ok\": \"visible\"}"#;
    let scrubbed_esc = scrub_pii(esc_compound);
    assert!(
        !scrubbed_esc.contains("esc_pw_99"),
        "leaked escaped compound key: {scrubbed_esc}"
    );
    assert!(
        scrubbed_esc.contains(r#"\"ok\": \"visible\""#),
        "over-redacted past escaped compound key: {scrubbed_esc}"
    );

    let py_compound = "{'access_token': tok_unq_1, 'client_secret': sec_unq_2}";
    let scrubbed_py = scrub_pii(py_compound);
    assert!(
        !scrubbed_py.contains("tok_unq_1") && !scrubbed_py.contains("sec_unq_2"),
        "leaked Python dict compound key: {scrubbed_py}"
    );

    // Non-key string containing compound word must not be treated as a KV separator.
    let non_key = r#"{"msg": "my_db_password", "other": "safe"}"#;
    assert_eq!(scrub_pii(non_key), non_key);

    // 2. Backslash-escaped single quote before closing quote must not swallow next key's quote.
    let esc_sq = scrub_pii(r"password='a\'' ok='secret_val'");
    assert!(
        !esc_sq.contains("secret_val"),
        "leaked secret_val after \\'': {esc_sq}"
    );
    assert!(
        esc_sq.contains("password='[REDACTED]' ok='[REDACTED]'"),
        "unexpected redaction for \\'': {esc_sq}"
    );
    assert_eq!(
        scrub_pii("password='s3cr3t''tail'"),
        "password='[REDACTED]'"
    );
    assert_eq!(scrub_pii(r"password='a\\''tail'"), "password='[REDACTED]'");

    // 3. JWT header starting with `eyA` (`{ "alg":...}`).
    let jwt_eya = "eyAiYWxnIjoiSFMyNTYifQ.eyJzdWIiOiIxIn0.sig_abc";
    assert_eq!(
        scrub_pii(&format!("session={jwt_eya} ok")),
        "session=[REDACTED_JWT] ok"
    );

    // 4. External IPv4 followed by trailing dot (sentence end), keeping hostnames & internal IPs.
    let dir = tempdir().unwrap();
    let path = collect_diagnostic_bundle_with_rules(
        dir.path(),
        "from 203.0.113.42. dns=8.8.8.8. host=203.0.113.42.xip.io lan=10.0.0.1.",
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
        bundle.nvml_summary.contains("from [IP_REDACTED]."),
        "leaked trailing-dot IPv4: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("dns=[IP_REDACTED]."),
        "leaked trailing-dot DNS IPv4: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("host=203.0.113.42.xip.io"),
        "over-redacted hostname: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("lan=10.0.0.1."),
        "over-redacted internal IPv4: {}",
        bundle.nvml_summary
    );

    // 5. Repeated dot-separated IPv6-token inputs run in linear time when IP redaction is enabled.
    let adv_inputs = [
        "a:b.".repeat(10_000),
        "1.".repeat(20_000),
        format!("{}{}", "1.".repeat(5_000), ".".repeat(10_000)),
    ];
    let start = std::time::Instant::now();
    for s in &adv_inputs {
        let _ = collect_diagnostic_bundle_with_rules(
            dir.path(),
            s,
            &[],
            &[],
            &[],
            true,
            DEFAULT_MAX_DIAG_BUNDLE_BYTES,
        )
        .unwrap();
    }
    assert!(
        start.elapsed().as_secs() < 5,
        "external IP redaction exhibited superlinear slowdown: {:?}",
        start.elapsed()
    );
}

#[test]
fn scrub_pii_redacts_kv_sql_literals_bare_cr_comments_and_underscore_prefixed_jwts() {
    // 1. Secret KV pairs with SQL typed-string and dollar-quoted values containing spaces/escapes.
    let kv_sql = scrub_pii(
        r"password=E'my\'secret pass' token=N'alice secret' secret=X'de ad' api_key=B'01 10' passwd=$$dollar secret$$ secret_key=$tag$tagged secret$tag$",
    );
    for leaked in [
        "secret pass",
        "alice secret",
        "de ad",
        "01 10",
        "dollar secret",
        "tagged secret",
    ] {
        assert!(!kv_sql.contains(leaked), "leaked '{leaked}' in: {kv_sql}");
    }

    // 2. Bare CR terminates SQL `--` line comments so following literals are redacted.
    for (input, leaked) in [
        ("--\r'cr_secret1'", "cr_secret1"),
        ("-- comment\rSELECT 'cr_secret2'", "cr_secret2"),
        ("-- O'Brien\r\nSELECT 'crlf_secret'", "crlf_secret"),
    ] {
        let scrubbed = scrub_pii(input);
        assert!(
            !scrubbed.contains(leaked),
            "leaked '{leaked}' from {input:?}: {scrubbed:?}"
        );
        assert!(scrubbed.contains("'[REDACTED]'"), "got: {scrubbed:?}");
    }

    // 3. Underscore-prefixed JWTs are redacted consistently with AWS keys and custom rules.
    let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig_tok";
    assert_eq!(
        scrub_pii(&format!("sess_{jwt} ok")),
        "sess_[REDACTED_JWT] ok"
    );
}

#[test]
fn profiler_standalone_cupti_activities_survive_over_max_launches() {
    let profiler = EnterpriseProfiler::new();
    let spi: &dyn KernelProfilerSpi = &profiler;
    let qid = QueryId(45_001);

    profiler.record_cupti_activity(qid, CuptiActivityKind::Memcpy, "H2D", 50_000, Some(4096));
    for h in 0..16_390u64 {
        spi.on_kernel_launched(qid, h, (1, 1, 1), (32, 1, 1), 1);
    }

    let profile = profiler.query_profile(qid).unwrap();
    assert_eq!(profile.launches.len(), 16_384);
    assert_eq!(
        profile.total_ns,
        16_384 + 50_000,
        "standalone Memcpy activity was evicted from total_ns"
    );

    let activities = profiler.cupti_activities(qid);
    assert_eq!(activities.len(), 16_384 + 1);
    assert!(activities
        .iter()
        .any(|a| a.kind == CuptiActivityKind::Memcpy
            && a.name == "H2D"
            && a.duration_ns == 50_000));

    let explain: Value = serde_json::from_str(&profiler.export_explain_json(qid).unwrap()).unwrap();
    let explain_acts = explain["cupti_activities"].as_array().unwrap();
    assert_eq!(explain_acts.len(), 16_384 + 1);
    assert!(explain_acts.iter().any(|a| a["name"] == "H2D"));
}

#[test]
fn profiler_svg_flamegraph_skips_sub_pixel_frames() {
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(46_001);

    // total = 1_000_020_001 -> "tiny" width ≈ 0.0000012px (< 0.01), "visible_thin" width ≈ 0.024px (>= 0.01).
    profiler.record_phase(qid, "dominant", 1_000_000_000);
    profiler.record_phase(qid, "tiny", 1);
    profiler.record_phase(qid, "visible_thin", 20_000);

    let svg = profiler.export_svg_flamegraph(qid);
    assert!(svg.contains("dominant"), "missing dominant frame in SVG");
    assert!(
        svg.contains("visible_thin"),
        "missing visible_thin frame in SVG"
    );
    assert!(
        !svg.contains("tiny"),
        "sub-pixel frame 'tiny' should be skipped in SVG:\n{svg}"
    );
    assert!(
        !svg.contains("width=\"0.00\""),
        "zero-width rounded frame emitted in SVG:\n{svg}"
    );
}

#[test]
fn scrub_pii_redacts_ipv6_immediately_after_ipv4_without_relaxing_multi_hextet() {
    let dir = tempdir().unwrap();
    let input =
        "a=127.0.0.1:2001:db8::1 b=8.8.8.8:2001:db8::1 c=127.0.0.1:fe80::1 d=fe80::2001:db8::1";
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
        bundle.nvml_summary.contains("a=127.0.0.1:[IP_REDACTED]"),
        "missed external IPv6 after loopback IPv4: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle
            .nvml_summary
            .contains("b=[IP_REDACTED]:[IP_REDACTED]"),
        "missed external IPv6 after external IPv4: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("c=127.0.0.1:fe80::1"),
        "over-redacted internal IPv6 after loopback IPv4: {}",
        bundle.nvml_summary
    );
    assert!(
        bundle.nvml_summary.contains("d=fe80::2001:db8::1"),
        "relaxed inside multi-hextet IPv6 sequence: {}",
        bundle.nvml_summary
    );
}

#[test]
fn scrub_pii_limits_uri_at_scan_before_query_fragment_and_exempts_multi_segment_at_paths() {
    // Query and fragment '@' must not hijack authority parsing or redact URL paths.
    for untouched in [
        "https://example.com:8443/search?q=foo@bar",
        "https://example.com:8443/page#section@top",
        "https://example.com:8443?q=foo@bar",
        "https://example.com:8443#sec@top",
        "https://example.com:8443/org/team/@alice/repo",
        "//example.com:8443/users/@alice/profile",
        "http://localhost:3000/v1/@alice/posts",
    ] {
        assert_eq!(
            scrub_pii(untouched),
            untouched,
            "unexpectedly mutated URL: {untouched}"
        );
    }

    assert_eq!(
        scrub_pii("postgres://admin:secret@db:5432/prod?email=alice@example.com"),
        "postgres://admin:[REDACTED]@db:5432/prod?email=[EMAIL_REDACTED]"
    );
    assert_eq!(
        scrub_pii("https://example.com:8443/user?email=alice@example.com"),
        "https://example.com:8443/user?email=[EMAIL_REDACTED]"
    );

    // Existing slash-in-password and '#' inside password cases remain redacted.
    assert_eq!(
        scrub_pii("https://admin:1234/secret/@internal/api"),
        "https://admin:[REDACTED]@internal/api"
    );
    assert_eq!(
        scrub_pii("https://alice.smith:pass/word/@internal/api"),
        "https://alice.smith:[REDACTED]@internal/api"
    );
    assert_eq!(
        scrub_pii("https://alice.smith:1234/secret/@db.internal/api"),
        "https://alice.smith:[REDACTED]@db.internal/api"
    );
    assert_eq!(
        scrub_pii("https://alice.smith:1234/p@ss/@internal/api"),
        "https://alice.smith:[REDACTED]@internal/api"
    );
    assert_eq!(
        scrub_pii("postgres://admin:Sup3r!#$Secret@postgres:5432/prod"),
        "postgres://admin:[REDACTED]@postgres:5432/prod"
    );
}

#[test]
fn scrub_pii_redacts_uri_passwords_with_sub_delims_and_empty_host() {
    // RFC 3986 allows `,`, `;` and `)` unencoded in userinfo; libpq allows an empty host.
    for (input, expected) in [
        (
            "url=postgres://app:p4,s5;s6)w7@db:5432/prod",
            "url=postgres://app:[REDACTED]@db:5432/prod",
        ),
        (
            "postgres://app:p4@s5,s6@db:5432/prod",
            "postgres://app:[REDACTED]@db:5432/prod",
        ),
        (
            "postgresql://app:s3cr3t@/prod?host=/var/run/postgresql",
            "postgresql://app:[REDACTED]@/prod?host=/var/run/postgresql",
        ),
        (
            "http://h1:80,postgres://u:pw@h2",
            "http://h1:80,postgres://u:[REDACTED]@h2",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_redacts_camel_case_and_common_secret_keys() {
    for input in [
        r#"{"client_secret":"LEAK_ME"}"#,
        r#"{\"db_password\": \"LEAK_ME\"}"#,
        r#"{"Proxy-Authorization": "Basic LEAK_ME"}"#,
        r#"{"accessToken":"LEAK_ME"}"#,
        r#"{"dbPassword": "LEAK_ME"}"#,
        "clientSecret=LEAK_ME",
        "apiKey=LEAK_ME",
        "privateKey: LEAK_ME",
        "secretAccessKey=LEAK_ME",
        "s3.secret_access_key=LEAK_ME",
        "PGPASSWORD=LEAK_ME",
        "UID=sa;PWD=LEAK_ME;",
        "ssh_passphrase=LEAK_ME",
    ] {
        let out = scrub_pii(input);
        assert!(!out.contains("LEAK_ME"), "leaked: {input} -> {out}");
    }
    let benign = "tokens=12 tokenizer=bpe secretary=x";
    assert_eq!(scrub_pii(benign), benign);
}

#[test]
fn scrub_pii_redacts_acronym_camel_case_and_short_secret_keys() {
    for (input, expected) in [
        ("DBPassword=LEAK_ME", "DBPassword=[REDACTED]"),
        ("db2Password=LEAK_ME", "db2Password=[REDACTED]"),
        ("pwd=x", "pwd=[REDACTED]"),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_redacts_percent_encoded_emails() {
    for (input, expected) in [
        (
            "GET /u?email=alice%40example.com&x=1",
            "GET /u?email=[EMAIL_REDACTED]&x=1",
        ),
        (
            "https://bob.b%40corp.example.org:x@h/",
            "https://[EMAIL_REDACTED]:[REDACTED]@h/",
        ),
        (
            "/npm/%40scope/pkg.js 100%40 a%40b",
            "/npm/%40scope/pkg.js 100%40 a%40b",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_redacts_authorization_token_scheme() {
    for (input, expected) in [
        (
            "Authorization: Token abc123",
            "Authorization: Token [REDACTED]",
        ),
        (
            r#"{"Authorization":"token abc123"}"#,
            r#"{"Authorization":"token [REDACTED]"}"#,
        ),
        (
            r#"Authorization: Token token="abc123", nonce="n""#,
            r#"Authorization: Token token="[REDACTED]", nonce="n""#,
        ),
        (
            "authorization: granted for tenant",
            "authorization: granted for tenant",
        ),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_redacts_whole_unquoted_password_with_delimiters() {
    for (input, expected) in [
        ("password=ab,cd;ef", "password=[REDACTED]"),
        ("password=ab)cd}ef next", "password=[REDACTED] next"),
        ("password=)abc", "password=[REDACTED]"),
        ("password=}abc ok", "password=[REDACTED] ok"),
        ("password=)}]abc", "password=[REDACTED]"),
        // Real separators and closing brackets still end the value.
        (
            "password=a,b;user=sa;PWD=c;",
            "password=[REDACTED];user=sa;PWD=[REDACTED];",
        ),
        ("password=x, user=y", "password=[REDACTED], user=y"),
        ("?token=x&page=2", "?token=[REDACTED]&page=2"),
        (
            r#"[{token:x,"id":1}] (password=y), z"#,
            r#"[{token:[REDACTED],"id":1}] (password=[REDACTED]), z"#,
        ),
        ("f(password=)", "f(password=)"),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_new_secret_rules_stay_linear() {
    let inputs = [
        format!("password=x{}", ")".repeat(200_000)),
        format!("password={}", ",a".repeat(100_000)),
        "token-".repeat(40_000) + "token=x",
        "a%40".repeat(50_000) + ".com",
        ".%40b.cc".repeat(25_000),
        "//u:p@,".repeat(30_000),
    ];
    let start = std::time::Instant::now();
    for s in &inputs {
        let _ = scrub_pii(s);
    }
    assert!(
        start.elapsed().as_secs() < 5,
        "superlinear: {:?}",
        start.elapsed()
    );
}

fn flight_bundle(flight: &[String], max_bytes: usize) -> DiagnosticBundle {
    let dir = tempdir().unwrap();
    let path =
        collect_diagnostic_bundle_with_rules(dir.path(), "", &[], flight, &[], false, max_bytes)
            .unwrap();
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn diag_bundle_redacts_private_key_logged_one_line_per_entry() {
    let flight: Vec<String> = [
        "before",
        "INFO -----BEGIN RSA PRIVATE KEY-----",
        "INFO MIIEowIBAAKCAQEA",
        "INFO q83vEjRWeJCrze8S",
        "INFO -----END RSA PRIVATE KEY----- done",
        "after",
    ]
    .map(String::from)
    .to_vec();
    assert_eq!(
        flight_bundle(&flight, DEFAULT_MAX_DIAG_BUNDLE_BYTES).flight_recorder,
        [
            "before",
            "INFO [REDACTED_PEM_KEY]",
            "[REDACTED_PEM_KEY]",
            "[REDACTED_PEM_KEY]",
            "[REDACTED_PEM_KEY] done",
            "after",
        ]
    );
}

#[test]
fn diag_bundle_redacts_key_lines_whose_begin_entry_was_dropped() {
    // max_bytes 1024 keeps about 4096 raw bytes, so BEGIN is in the dropped older part.
    let mut flight = vec!["-----BEGIN PRIVATE KEY-----".to_string()];
    flight.extend((0..100).map(|i| format!("KEYLINE{i:03}{}", "A".repeat(54))));
    flight.push("-----END PRIVATE KEY-----".to_string());
    flight.push("after".to_string());
    let kept = flight_bundle(&flight, 1024).flight_recorder;
    assert!(kept.contains(&"after".to_string()));
    assert!(kept.iter().all(|e| !e.contains("KEYLINE")), "got: {kept:?}");
}

#[test]
fn diag_bundle_unterminated_key_fails_closed_until_end_banner() {
    let mut flight = vec!["-----BEGIN PRIVATE KEY-----".to_string()];
    flight.extend((0..2000).map(|i| format!("log line {i:04} {}", "x".repeat(50))));
    let kept = flight_bundle(&flight, DEFAULT_MAX_DIAG_BUNDLE_BYTES).flight_recorder;
    assert_eq!(kept[1], "[REDACTED_PEM_KEY]");
    assert_eq!(kept.last().map(String::as_str), Some("[REDACTED_PEM_KEY]"));
}

#[test]
fn prometheus_sums_show_sub_microsecond_compiles() {
    let metrics = EnterpriseMetrics::new();
    metrics.record_ptx_compile_duration_seconds(250e-9);
    let prom = metrics.render_prometheus();
    assert!(
        prom.contains("{\"bolt.ptx.compile_duration_seconds_sum\"} 0.000000250\n"),
        "{prom}"
    );
    assert!(
        prom.contains("bolt_jit_ptx_compile_ms_sum 0.000250\n"),
        "{prom}"
    );
}

fn unix_nanos_now() -> u64 {
    let since_epoch = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap();
    since_epoch.as_nanos() as u64
}

fn nanos(v: &Value) -> u64 {
    v.as_str().expect("OTLP nanos are strings").parse().unwrap()
}

#[test]
fn otlp_metric_points_carry_wall_clock_time() {
    let metrics = EnterpriseMetrics::new();
    metrics.set_vram_allocated(DeviceId(0), TenantId(1), "hbm", 1);
    metrics.add_spill_bytes_written(DeviceId(0), SpillTier::Nvme, 1);

    let before = unix_nanos_now();
    let otlp: Value = serde_json::from_str(&metrics.render_otlp_json()).unwrap();
    let after = unix_nanos_now();

    let all = otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
        .as_array()
        .unwrap();
    assert_eq!(all.len(), 6);
    for metric in all {
        let data = ["gauge", "sum", "histogram"]
            .iter()
            .find_map(|kind| metric.get(kind))
            .unwrap();
        let time = nanos(&data["dataPoints"][0]["timeUnixNano"]);
        assert!((before..=after).contains(&time), "{metric}");
    }
}

#[test]
fn otlp_spans_end_at_the_wall_clock_time_of_the_last_event() {
    let profiler = EnterpriseProfiler::new();
    let before = unix_nanos_now();
    profiler.record_phase(QueryId(1), "Plan", 1_000);
    profiler.on_kernel_launched(QueryId(1), 7, (1, 1, 1), (1, 1, 1), 2_000);
    let after = unix_nanos_now();

    let raw = profiler.export_otlp_spans(QueryId(1)).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let root = &doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
    let end = nanos(&root["endTimeUnixNano"]);
    assert!((before..=after).contains(&end));
    assert_eq!(nanos(&root["startTimeUnixNano"]), end - 3_000);
    // Exporting again must describe the same span.
    assert_eq!(profiler.export_otlp_spans(QueryId(1)).unwrap(), raw);
}

#[test]
fn diag_bundle_redacts_a_long_key_body_that_ends_in_the_same_entry() {
    let body = format!(
        "{}\n-----END PRIVATE KEY----- done",
        "KEYBODY".repeat(6_000)
    );
    let flight = ["-----BEGIN PRIVATE KEY-----".to_string(), body];
    let kept = flight_bundle(&flight, DEFAULT_MAX_DIAG_BUNDLE_BYTES).flight_recorder;
    assert_eq!(kept[1], "[REDACTED_PEM_KEY] done");
}
#[test]
fn scrub_pii_redacts_prefixed_authorization_headers_only_with_a_credential() {
    // CGI and WSGI dumps name the header `HTTP_AUTHORIZATION`.
    for scheme in ["Basic", "Token"] {
        for (open, close) in [("", ""), ("'", "'")] {
            let input = format!(
                "{open}HTTP_AUTHORIZATION{close}: {open}{scheme} dXNlcjpodW50ZXIy{close}, next"
            );
            let out = scrub_pii(&input);
            assert!(!out.contains("dXNl"), "{input} -> {out}");
            assert!(out.ends_with(", next"), "{input} -> {out}");
        }
    }
    for clean in [
        "authorization: tokenizer failed at step 3",
        "{\"Authorization\": \"Basic ",
    ] {
        assert_eq!(scrub_pii(clean), clean);
    }
}

#[test]
fn scrub_pii_unquoted_password_ends_at_the_first_real_delimiter() {
    for (input, expected) in [
        ("(password=abc)) next", "(password=[REDACTED])) next"),
        ("password=ab,cd next", "password=[REDACTED] next"),
        ("password=ab),cd next", "password=[REDACTED] next"),
        ("password=ab),user=x", "password=[REDACTED]),user=x"),
    ] {
        assert_eq!(scrub_pii(input), expected);
    }
}

#[test]
fn scrub_pii_email_edge_positions() {
    assert_eq!(
        scrub_pii("@example.com is a domain"),
        "@example.com is a domain"
    );
    // Some mail providers hand out addresses with a dot before the `@`.
    let out = scrub_pii("to hanako.@example.com now");
    assert!(!out.contains("hanako"), "{out}");
}

#[test]
fn scrub_pii_redacts_authorization_digest_aws4_and_apikey_schemes() {
    for (input, expected) in [
        (
            r#"Authorization: Digest username="Mufasa", realm="testrealm@host.com", nonce="dcd98b71", response="6629fae4""#,
            "Authorization: Digest [REDACTED]",
        ),
        (
            "Authorization: Digest username=\"u\", response=\"r\"\nX-Next: ok",
            "Authorization: Digest [REDACTED]\nX-Next: ok",
        ),
        (
            r#"{"Authorization":"Digest username=\"u\", response=\"r\""}"#,
            r#"{"Authorization":"Digest [REDACTED]"}"#,
        ),
        (
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, SignedHeaders=host;x-amz-date, Signature=fe5f80f77d5fa3beca038a248ff027d0445342fe",
            "Authorization: AWS4-HMAC-SHA256 [REDACTED]",
        ),
        (
            r#"{"Authorization":"AWS4-HMAC-SHA256 Credential=AKIA.../s3/aws4_request, Signature=deadbeef"}"#,
            r#"{"Authorization":"AWS4-HMAC-SHA256 [REDACTED]"}"#,
        ),
        (
            "Authorization: ApiKey sk_live_secret_98765",
            "Authorization: ApiKey [REDACTED]",
        ),
        (
            r#"{"Authorization":"ApiKey sk_live_secret_98765"}"#,
            r#"{"Authorization":"ApiKey [REDACTED]"}"#,
        ),
        // Empty credential stays untouched.
        ("Authorization: Digest ", "Authorization: Digest "),
        ("Authorization: ApiKey ", "Authorization: ApiKey "),
    ] {
        assert_eq!(scrub_pii(input), expected, "input={input}");
    }
}

#[test]
fn svg_flamegraph_omits_clip_path_for_narrow_frames() {
    let profiler = EnterpriseProfiler::new();
    let qid = QueryId(77);
    // Width is 1200px: wide phase = 99% (1188px >= 48px), narrow phase = 1% (12px < 48px).
    profiler.record_phase(qid, "wide_phase", 990);
    profiler.record_phase(qid, "tiny_phase", 10);

    let svg = profiler.export_svg_flamegraph(qid);
    let clip_count = svg.matches("<clipPath ").count();
    let text_count = svg.matches("<text ").count();
    // Root frame (1200px) + wide_phase (1188px) = 2 clipPaths; tiny_phase (12px) has none.
    assert_eq!(clip_count, 2, "unexpected clipPath count in SVG:\n{svg}");
    // Title <text> + root <text> + wide_phase <text> = 3.
    assert_eq!(text_count, 3, "unexpected text count in SVG:\n{svg}");
    assert!(svg.contains("tiny_phase (10 ns, 1.0%)"));
}

#[test]
fn export_otlp_spans_concurrent_with_evict_and_record_phase() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    let profiler = Arc::new(EnterpriseProfiler::new());
    let done = Arc::new(AtomicBool::new(false));
    let qid = QueryId(42);

    let p_write = Arc::clone(&profiler);
    let d_write = Arc::clone(&done);
    let writer = thread::spawn(move || {
        for i in 0..2_000u64 {
            p_write.record_phase(qid, "work", 1_000 + (i % 50));
            if i % 7 == 0 {
                p_write.evict_query(qid);
            }
        }
        d_write.store(true, Ordering::Release);
    });

    while !done.load(Ordering::Acquire) {
        let json = profiler.export_otlp_spans(qid).unwrap();
        let doc: Value = serde_json::from_str(&json).unwrap();
        let spans = doc["resourceSpans"][0]["scopeSpans"][0]["spans"]
            .as_array()
            .unwrap();
        assert!(!spans.is_empty());
        let root_start: u64 = spans[0]["startTimeUnixNano"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let root_end: u64 = spans[0]["endTimeUnixNano"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        assert!(root_start > 0, "root startTimeUnixNano must be non-zero");
        assert!(root_end > 0, "root endTimeUnixNano must be non-zero");
        assert!(root_end >= root_start);
        let child_sum: u64 = spans[1..]
            .iter()
            .map(|s| {
                let cs: u64 = s["startTimeUnixNano"].as_str().unwrap().parse().unwrap();
                let ce: u64 = s["endTimeUnixNano"].as_str().unwrap().parse().unwrap();
                ce - cs
            })
            .sum();
        assert_eq!(root_end - root_start, child_sum);
    }
    writer.join().unwrap();
}

#[test]
fn metrics_render_prometheus_and_dogstatsd_snapshot_parity() {
    let metrics = EnterpriseMetrics::new();
    metrics.set_vram_allocated(DeviceId(0), TenantId(1), "hbm", 4096);
    metrics.set_vram_allocated(DeviceId(1), TenantId(2), "custom\"tier", 8192);
    metrics.add_spill_bytes_written(DeviceId(0), SpillTier::Nvme, 2048);
    metrics.add_spill_bytes_written(DeviceId(1), SpillTier::HostPinned, 512);
    metrics.record_jit_cache_hit();
    metrics.record_jit_cache_hit();
    metrics.record_jit_cache_miss();
    metrics.record_ptx_compile_duration_seconds(0.025);
    metrics.set_gds_dma_throughput_bytes_per_sec(1_500_000.0);
    metrics.add_ucx_rdma_bytes(65_536);

    let prom = metrics.render_prometheus();
    let dsd = metrics.render_dogstatsd_peek();

    assert!(prom.contains(
        "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"1\",tier=\"hbm\"} 4096"
    ));
    assert!(prom.contains("{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"2\",tier=\"custom\\\"tier\"} 8192"));
    assert!(prom.contains("{\"bolt.spill.bytes_written_total\",device=\"0\",tier=\"nvme\"} 2048"));
    assert!(
        prom.contains("{\"bolt.spill.bytes_written_total\",device=\"1\",tier=\"host_pinned\"} 512")
    );

    assert!(dsd.contains("bolt.vram.pool.allocated_bytes:4096|g|#device:0,tenant:1,tier:hbm"));
    assert!(
        dsd.contains("bolt.vram.pool.allocated_bytes:8192|g|#device:1,tenant:2,tier:custom\"tier")
    );
    assert!(dsd.contains("bolt.spill.bytes_written_total:2048|g|#device:0,tier:nvme"));
    assert!(dsd.contains("bolt.spill.bytes_written_total:512|g|#device:1,tier:host_pinned"));
    assert!(dsd.contains("bolt.ptx.compile_duration_seconds:0.025000|h"));
}

#[test]
fn scrub_pii_mustfix_json_sql_bounds_and_keyword_adjacent_block_comments() {
    // JSON `\n` escape after `--` must not swallow the rest of the SQL string.
    let json_nl = r#"{"sql": "SELECT -- comment\n'JSON_NL_SECRET' FROM t"}"#;
    let out_nl = scrub_pii(json_nl);
    assert!(
        !out_nl.contains("JSON_NL_SECRET"),
        "leaked after JSON \\n: {out_nl}"
    );
    assert!(
        out_nl.contains("'[REDACTED]'"),
        "missing redaction: {out_nl}"
    );

    // Escaped nested JSON `\\n` after `--`.
    let esc_json_nl = r#"{\"sql\": \"SELECT -- comment\\n'ESC_NL_SECRET' FROM t\"}"#;
    let out_esc_nl = scrub_pii(esc_json_nl);
    assert!(
        !out_esc_nl.contains("ESC_NL_SECRET"),
        "leaked after escaped JSON \\n: {out_esc_nl}"
    );

    // Cross-field `--`, `/*...*/`, `'trunc`, and `$$trunc` must stay bounded within the field.
    for (input, secret) in [
        (
            r#"{"a": "SELECT -- cross", "b": "SELECT 'CROSS_DASH_SECRET'"}"#,
            "CROSS_DASH_SECRET",
        ),
        (
            r#"{"a": "/* unclosed", "b": "SELECT 'CROSS_BLOCK_SECRET'", "c": "*/"}"#,
            "CROSS_BLOCK_SECRET",
        ),
        (
            r#"{"a": "SELECT 'trunc", "b": "visible_field", "c": "'CROSS_Q_SECRET'"}"#,
            "CROSS_Q_SECRET",
        ),
        (
            r#"{"a": "SELECT $$trunc", "b": "visible_field", "c": "$$CROSS_DOLLAR_SECRET$$"}"#,
            "CROSS_DOLLAR_SECRET",
        ),
    ] {
        let out = scrub_pii(input);
        assert!(!out.contains(secret), "leaked {secret} in: {out}");
        if input.contains("visible_field") {
            assert!(
                out.contains("visible_field"),
                "cross-field scan swallowed sibling field: {out}"
            );
        }
    }

    // Keyword-adjacent block comment must not be mistaken for a file glob.
    let adj = scrub_pii("SELECT/* O'Brien */ 'SUPER_SECRET' FROM t");
    assert!(!adj.contains("SUPER_SECRET"), "leaked literal: {adj}");
    assert!(adj.contains("'[REDACTED]'"), "missing redaction: {adj}");
}

#[test]
fn scrub_pii_mustfix_dotted_slash_keys_nested_json_and_prefixed_kv() {
    for (input, leaked) in [
        (r#"{"db.password": "db_s3cr3t"}"#, "db_s3cr3t"),
        (r#"{"s3.secret_access_key": "s3_s3cr3t"}"#, "s3_s3cr3t"),
        (
            r#"{"kubernetes.io/service-account.token": "k8s_tok_99"}"#,
            "k8s_tok_99",
        ),
        (
            r#"{"http.request.header.authorization": "Bearer hdr_tok_88"}"#,
            "hdr_tok_88",
        ),
        (
            r#"{"http.request.header.authorization": "Basic dXNlcjpwYXNz"}"#,
            "dXNlcjpwYXNz",
        ),
        (
            r#"{"secret": {"type": "opaque", "data": "opaque_val"}}"#,
            "opaque_val",
        ),
        (
            "{\n  \"secret\": {\n    \"type\": \"opaque\",\n    \"data\": \"pretty_opaque_val\"\n  }\n}",
            "pretty_opaque_val",
        ),
        (r#"{"token": [1, "array_secret"]}"#, "array_secret"),
        ("password=U&'my secret'", "my secret"),
        ("password=u&'my lower secret'", "my lower secret"),
        (r#"password=b"my secret""#, "my secret"),
        (r#"password=r'my raw secret'"#, "my raw secret"),
        ("SELECT U&'sql_unicode_secret' FROM t", "sql_unicode_secret"),
    ] {
        let out = scrub_pii(input);
        assert!(!out.contains(leaked), "leaked '{leaked}' from '{input}': {out}");
    }
    let arr = scrub_pii(r#"{"token": [1, "array_secret"], "ok": true}"#);
    assert!(
        arr.contains(r#""ok": true"#),
        "swallowed sibling key: {arr}"
    );
}

#[test]
fn scrub_pii_mustfix_bearer_delimiters_and_json_quoted_spaces() {
    for (input, leaked) in [
        ("Authorization: Bearer 42|sanctum_secret", "sanctum_secret"),
        ("Authorization: Bearer a!b$c*d^e", "a!b$c*d^e"),
        (
            r#"{"Authorization": "Bearer secret with spaces"}"#,
            "secret with spaces",
        ),
        (r#"{\"Authorization\": \"Bearer tok#part2\"}"#, "tok#part2"),
    ] {
        let out = scrub_pii(input);
        assert!(
            !out.contains(leaked),
            "leaked '{leaked}' from '{input}': {out}"
        );
        assert!(out.contains("[REDACTED]"), "missing [REDACTED]: {out}");
    }
}

#[test]
fn scrub_pii_mustfix_jwe_and_extended_jws_prefixes() {
    // RFC 7516 Appendix A.1 RSA-OAEP / A128CBC-HS256 5-part JWE.
    let rsa_jwe = concat!(
        "eyJhbGciOiJSU0EtT0FFUCIsImVuYyI6IkExMjhDQkMtSFMyNTYifQ.",
        "OKOawDo13gRp2ojaHV7LFpZcgV7T6DVZKTyKOMTYUmKoTCVJRgckCL9kiMT03JGeipsEdY3mx_etLbbWSrFr05kLzcSr4qKAq7YN7e9jwQRb23nfa6c9d-StnImGyFDbSv04uVuxIp5Zms1gNxKKK2Da14B8S4rzVRltdYwam_lDp5XnZAYpQdb76FdIKLaVmqgfwX7XWRxv2322i-vDxRfqNzo_tETKzpVLzfiwQyeyPGLBIO56YJ7eObdv0je81860ppamavo35UgoRdbYaBcoh9QcfylQr66oc6vFWXRcZ_ZT2LawVCWTIy3brGPi6UklfCpIMfIjf7iGdXKHzg.",
        "48V1_ALb6US04U3b.",
        "5eym8TW_c8SuK0ltJ3rpYIzOeDQz7TALvtu6UG9oMo4vpzs9tX_EFShS8iB7j6jiSdiwkIr3ajwQzaBtQD_A.",
        "XFBoMYUZodetZdvTiFvSkQ"
    );
    // Direct encryption (`alg: "dir"`) JWE with empty encrypted key segment.
    let dir_jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMTI4Q0JDLUhTMjU2In0..AxY8DCtDaGlsbGljb3RoZQ.KDlTtXchhZTGufMYmOYGS4HffxPSUrfmqCHXaI9wOGY.9hH0vg6yejvb0o0yS_c11w";
    // Pretty-printed JSON header/payload JWS starting with `ewo`.
    let pretty_jws = "ewoiYWxnIjogIkhTMjU2Igp9.ewoic3ViIjogIjEyMzQ1Njc4OTAiCn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c";
    // Empty JSON object `{}` (`e30`) JWS payload.
    let empty_payload_jws = "eyJhbGciOiJIUzI1NiJ9.e30.abcDEF123_-";

    for tok in [rsa_jwe, dir_jwe, pretty_jws, empty_payload_jws] {
        let out = scrub_pii(&format!("tok={tok} end"));
        assert_eq!(out, "tok=[REDACTED_JWT] end", "failed for {tok}");
    }
}

#[test]
fn scrub_pii_mustfix_non_http_uri_password_with_slash_and_qf() {
    assert_eq!(
        scrub_pii("postgres://admin:Sup3r/Secret#123@db.internal:5432/prod"),
        "postgres://admin:[REDACTED]@db.internal:5432/prod"
    );
    assert_eq!(
        scrub_pii("postgres://admin:Sup3r/Secret?123@db.internal:5432/prod"),
        "postgres://admin:[REDACTED]@db.internal:5432/prod"
    );
    assert_eq!(
        scrub_pii("postgres://admin:Sup3r/Secret?a=b@db.internal:5432/prod"),
        "postgres://admin:[REDACTED]@db.internal:5432/prod"
    );
    assert_eq!(
        scrub_pii("postgres://db:5432/prod?q=foo@bar"),
        "postgres://db:5432/prod?q=foo@bar"
    );
}
