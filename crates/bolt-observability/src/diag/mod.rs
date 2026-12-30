// SPDX-License-Identifier: BUSL-1.1

//! Support diagnostic bundle collector (`craton-bolt-diag`) with pure-Rust PII scrubbing.

mod redact;

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use bolt_core_spi::{BoltError, BoltResult};
use serde::ser::SerializeSeq;
use serde::{Deserialize, Serialize};

use crate::floor_char_boundary;
use redact::scrub_pii_with_open_key;
pub use redact::{scrub_pii, scrub_pii_with_high_entropy, scrub_pii_with_rules};

/// Default maximum serialized size (16 MiB) for a diagnostic bundle JSON file.
pub const DEFAULT_MAX_DIAG_BUNDLE_BYTES: usize = 16 * 1024 * 1024;
const TRUNCATED_SUFFIX: &str = "...[TRUNCATED]";

/// Scrubbed diagnostic bundle written for 24/7 enterprise support escalation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticBundle {
    pub schema_version: u32,
    pub collector: String,
    pub generated_at_unix_ms: u64,
    pub nvml_summary: String,
    pub ptx_dumps: Vec<String>,
    pub flight_recorder: Vec<String>,
}

/// Enterprise-configurable prefix redaction rule for custom token formats.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomRedactionRule {
    pub prefix: String,
    pub replacement: String,
}

/// Collect NVML summaries, PTX dumps, and flight-recorder buffers into a scrubbed JSON bundle
/// using built-in redactors and [`DEFAULT_MAX_DIAG_BUNDLE_BYTES`].
pub fn collect_diagnostic_bundle(
    output_dir: &Path,
    nvml_summary: &str,
    ptx_dumps: &[String],
    flight_recorder: &[String],
) -> BoltResult<PathBuf> {
    collect_diagnostic_bundle_with_rules(
        output_dir,
        nvml_summary,
        ptx_dumps,
        flight_recorder,
        &[],
        false,
        DEFAULT_MAX_DIAG_BUNDLE_BYTES,
    )
}

const JSON_ELEMENT_OVERHEAD: usize = 4;

fn normalize_output_dir(output_dir: &Path) -> &Path {
    if output_dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        output_dir
    }
}

/// Threshold after which a split private key logs a warning while continuing to fail closed
/// until its closing `-----END ...-----` banner.
const MAX_SPLIT_KEY_BYTES: usize = 32 * 1024;

fn raw_entry_size(entry: &str) -> usize {
    entry.len().saturating_add(JSON_ELEMENT_OVERHEAD)
}

/// Index of the oldest entry in the newest run that starts within `cap` bytes.
fn newest_run_start(entries: &[String], cap: usize) -> usize {
    let mut used = 0usize;
    let mut start = entries.len();
    while start > 0 && used < cap {
        start -= 1;
        used = used.saturating_add(raw_entry_size(&entries[start]));
    }
    start
}

/// Scrubs the newest entries that fit in `raw_cap`. A private key logged one line per entry is
/// tracked across all entries (zero-allocation scan over dropped entries) and fails closed until
/// its matching `-----END ...-----` banner even past `MAX_SPLIT_KEY_BYTES`.
fn scrub_newest_within_cap(
    entries: &[String],
    raw_cap: usize,
    scrub_capped: &impl Fn(&str, Option<&'static str>) -> String,
) -> (Vec<String>, usize) {
    let dropped = newest_run_start(entries, raw_cap);
    let mut kept = Vec::with_capacity(entries.len() - dropped);
    // BEGIN banner of the key left open by the previous entries, and the bytes seen since.
    let mut open_key: Option<(&'static str, usize)> = None;
    for (idx, entry) in entries.iter().enumerate() {
        let prev_banner = open_key.map(|(b, _)| b);
        let state = redact::advance_key_state(entry, prev_banner);
        if idx >= dropped {
            kept.push(scrub_capped(entry, prev_banner));
        }
        open_key = match (state.open_banner, open_key) {
            (Some(banner), _) if state.opened_new => Some((banner, 0)),
            (Some(banner), Some((_, seen))) => {
                let next_seen = seen.saturating_add(raw_entry_size(entry));
                if seen <= MAX_SPLIT_KEY_BYTES && next_seen > MAX_SPLIT_KEY_BYTES {
                    tracing::warn!(
                        seen_bytes = next_seen,
                        "split private key exceeded MAX_SPLIT_KEY_BYTES; failing closed until END banner"
                    );
                }
                Some((banner, next_seen))
            }
            (Some(banner), None) => Some((banner, 0)),
            (None, _) => None,
        };
    }
    (kept, dropped)
}

/// Collect NVML summaries, PTX dumps, and flight-recorder buffers into a scrubbed JSON bundle
/// with custom prefix redaction rules, optional external IP redaction (preserving RFC 1918 and
/// loopback addresses), and a strict serialized byte budget.
///
/// Oldest `flight_recorder` entries are dropped first when enforcing `max_bytes` (with a
/// truncation marker appended), followed by oversized `ptx_dumps` and `nvml_summary`.
pub fn collect_diagnostic_bundle_with_rules(
    output_dir: &Path,
    nvml_summary: &str,
    ptx_dumps: &[String],
    flight_recorder: &[String],
    custom_rules: &[CustomRedactionRule],
    redact_external_ips: bool,
    max_bytes: usize,
) -> BoltResult<PathBuf> {
    let output_dir = normalize_output_dir(output_dir);

    let generated_at_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0);

    // Pre-scrub OOM guard: avoid scrubbing multi-gigabyte inputs that cannot fit in `max_bytes`.
    let raw_cap = max_bytes.saturating_mul(4).max(4096);
    let scrub = |s: &str, open_banner: Option<&'static str>| {
        scrub_pii_with_open_key(s, open_banner, custom_rules, redact_external_ips)
    };
    let scrub_capped = |s: &str, open_banner: Option<&'static str>| {
        if s.len() > raw_cap {
            let mut truncated = scrub(&s[..safe_scrub_cut(s, raw_cap)], open_banner);
            truncated.push_str(TRUNCATED_SUFFIX);
            truncated
        } else {
            scrub(s, open_banner)
        }
    };

    let nvml_scrubbed = scrub_capped(nvml_summary, None);

    // Keep newest entries first so oldest entries are dropped under pressure.
    let (ptx_scrubbed, ptx_dropped) = scrub_newest_within_cap(ptx_dumps, raw_cap, &scrub_capped);

    let (kept_flight, dropped_flight) =
        scrub_newest_within_cap(flight_recorder, raw_cap, &scrub_capped);

    let mut bundle = DiagnosticBundle {
        schema_version: 1,
        collector: "craton-bolt-diag".to_string(),
        generated_at_unix_ms,
        nvml_summary: nvml_scrubbed,
        ptx_dumps: ptx_scrubbed,
        flight_recorder: kept_flight,
    };

    let bytes = enforce_bundle_budget(&mut bundle, ptx_dropped, dropped_flight, max_bytes)?;
    let path = output_dir.join("craton-bolt-diag-bundle.json");
    bolt_core_spi::write_file_atomic(&path, &bytes)?;
    Ok(path)
}

struct SeqView<'a> {
    entries: &'a [String],
    marker: Option<&'a str>,
}

impl Serialize for SeqView<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let len = self.entries.len() + usize::from(self.marker.is_some());
        let mut seq = serializer.serialize_seq(Some(len))?;
        for entry in self.entries {
            seq.serialize_element(entry)?;
        }
        if let Some(marker) = self.marker {
            seq.serialize_element(marker)?;
        }
        seq.end()
    }
}

/// Zero-clone serializable view matching [`DiagnosticBundle`]'s exact JSON schema and field order.
#[derive(Serialize)]
struct BundleView<'a> {
    schema_version: u32,
    collector: &'a str,
    generated_at_unix_ms: u64,
    nvml_summary: &'a str,
    ptx_dumps: SeqView<'a>,
    flight_recorder: SeqView<'a>,
}

fn serialize_bundle(bundle: &DiagnosticBundle) -> BoltResult<Vec<u8>> {
    serde_json::to_vec_pretty(bundle).map_err(|e| BoltError::Serialization(e.to_string()))
}

fn serialize_view(view: &BundleView<'_>) -> BoltResult<Vec<u8>> {
    serde_json::to_vec_pretty(view).map_err(|e| BoltError::Serialization(e.to_string()))
}

/// `,`, `;` and `)` are legal in URI passwords, so they do not end a token here.
fn is_uri_token_delim(b: u8) -> bool {
    b.is_ascii_whitespace() || matches!(b, b'\'' | b'"' | b'>' | b'}' | b']')
}

/// If `pos` sits inside a quoted email local part (`"..."@` or `\"..."\@`), return the
/// opening quote index (including any escape backslashes).
fn find_enclosing_quoted_email_open(bytes: &[u8], pos: usize) -> Option<usize> {
    let limit = bytes.len().min(pos.saturating_add(66));
    let mut q = pos;
    while q < limit {
        match bytes[q] {
            b'\n' | b'\r' => return None,
            b'"' if bytes.get(q + 1) == Some(&b'@') => {
                if let Some(open) = redact::find_quoted_email_open(bytes, q, 0) {
                    if open <= pos {
                        return Some(open);
                    }
                }
            }
            _ => {}
        }
        q += 1;
    }
    None
}

/// When `pos` sits right after (or next to) a short ASCII digit group (`1..=6` digits)
/// separated by single spaces/hyphens, step back across up to 5 contiguous digit groups so
/// space-separated PANs/SSNs straddling `raw_cap` are not sliced into unredacted prefixes.
fn step_back_digit_groups(bytes: &[u8], pos: usize) -> usize {
    let mut cur = pos;
    let mut sep_adjacent = cur < bytes.len() && matches!(bytes[cur], b' ' | b'-');
    if cur > 0 && matches!(bytes[cur - 1], b' ' | b'-') {
        cur -= 1;
        sep_adjacent = true;
    }
    let mut groups = 0usize;
    let mut out = pos;
    while groups < 5 {
        let mut start = cur;
        while start > 0 && bytes[start - 1].is_ascii_digit() {
            start -= 1;
        }
        if !(1..=6).contains(&(cur - start)) {
            break;
        }
        groups += 1;
        out = start;
        if start > 0 && matches!(bytes[start - 1], b' ' | b'-') {
            cur = start - 1;
        } else {
            break;
        }
    }
    if groups >= 2 || (groups == 1 && sep_adjacent) {
        out
    } else {
        pos
    }
}

/// Truncate at a UTF-8 char boundary <= `raw_cap`, snapping back before any mid-token
/// fragment so truncated secrets (URIs, emails, AWS keys, SSNs, JWTs, IPs, custom tokens)
/// cannot leak past the pre-scrub cap.
fn safe_scrub_cut(s: &str, raw_cap: usize) -> usize {
    let cut = floor_char_boundary(s, raw_cap);
    let bytes = s.as_bytes();
    let snapped = if cut < bytes.len() && !is_uri_token_delim(bytes[cut]) {
        let Some(pos) = bytes[..cut].iter().rposition(|&b| is_uri_token_delim(b)) else {
            return 0;
        };
        if bytes[pos] == b'"' && bytes.get(pos + 1) == Some(&b'@') {
            redact::find_quoted_email_open(bytes, pos, 0).unwrap_or(pos + 1)
        } else {
            pos + 1
        }
    } else if cut < bytes.len() && bytes[cut] == b'"' && bytes.get(cut + 1) == Some(&b'@') {
        redact::find_quoted_email_open(bytes, cut, 0).unwrap_or(cut)
    } else {
        cut
    };
    if cut < bytes.len() {
        if let Some(open) = find_enclosing_quoted_email_open(bytes, cut) {
            return snapped.min(open);
        }
        return step_back_digit_groups(bytes, snapped);
    }
    snapped
}

fn json_byte_encoded_len(b: u8) -> usize {
    match b {
        b'"' | b'\\' | b'\x08' | b'\x0c' | b'\n' | b'\r' | b'\t' => 2,
        0x00..=0x1f => 6,
        _ => 1,
    }
}

fn json_encoded_len(s: &str) -> usize {
    s.bytes().fold(2usize, |acc, b| {
        acc.saturating_add(json_byte_encoded_len(b))
    })
}

fn truncate_json_with_marker(s: &str, target_json_len: usize) -> String {
    if target_json_len < TRUNCATED_SUFFIX.len() + 2 {
        return String::new();
    }
    let prefix_budget = target_json_len - TRUNCATED_SUFFIX.len() - 2;
    let mut used = 0usize;
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        let ch_json = if ch.is_ascii() {
            json_byte_encoded_len(ch as u8)
        } else {
            ch.len_utf8()
        };
        if used + ch_json > prefix_budget {
            break;
        }
        used += ch_json;
        end = idx + ch.len_utf8();
    }
    let mut out = String::with_capacity(end + TRUNCATED_SUFFIX.len());
    out.push_str(&s[..end]);
    out.push_str(TRUNCATED_SUFFIX);
    out
}

fn try_fit_dropped_prefix(
    entries: &mut Vec<String>,
    base_dropped: usize,
    base_len_without_entries: usize,
    max_bytes: usize,
    marker_fn: impl Fn(usize) -> String,
    serialize_candidate: impl Fn(&[String], &str) -> BoltResult<Vec<u8>>,
) -> BoltResult<Option<Vec<u8>>> {
    if entries.is_empty() {
        return Ok(None);
    }
    // Precompute exact pretty-printed JSON delta per entry once:
    // `"    " + json_encoded_len(entry) + ",\n"` (6 bytes framing per non-last element).
    let mut prefix = Vec::with_capacity(entries.len() + 1);
    prefix.push(0usize);
    let mut acc = 0usize;
    for entry in entries.iter() {
        acc = acc.saturating_add(json_encoded_len(entry).saturating_add(6));
        prefix.push(acc);
    }
    let total = prefix[entries.len()];
    // When `entries[mid..]` + `marker` is non-empty, `[\n` (2) + `  ]` (3) - `[]` (2)
    // + marker (`4 + json_encoded_len(marker) + 1`, replacing last `,` with no `,`).
    let estimate_len = |mid: usize, marker: &str| -> usize {
        let kept_len = total - prefix[mid];
        base_len_without_entries
            .saturating_add(kept_len)
            .saturating_add(json_encoded_len(marker))
            .saturating_add(8)
    };
    let mut lo = 1usize;
    let mut hi = entries.len();
    let mut best_drop: Option<usize> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let marker = marker_fn(base_dropped + mid);
        if estimate_len(mid, &marker) <= max_bytes {
            best_drop = Some(mid);
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    if let Some(mut drop) = best_drop {
        loop {
            let marker = marker_fn(base_dropped + drop);
            let candidate = serialize_candidate(&entries[drop..], &marker)?;
            if candidate.len() <= max_bytes {
                entries.drain(..drop);
                entries.push(marker);
                return Ok(Some(candidate));
            }
            if drop >= entries.len() {
                break;
            }
            drop += 1;
        }
    }
    Ok(None)
}

fn try_restore_flight_marker(
    bundle: &mut DiagnosticBundle,
    dropped_flight_total: usize,
    max_bytes: usize,
    marker_fn: impl Fn(usize) -> String,
    current_bytes: Vec<u8>,
) -> BoltResult<Vec<u8>> {
    if dropped_flight_total == 0 || !bundle.flight_recorder.is_empty() {
        return Ok(current_bytes);
    }
    bundle.flight_recorder.push(marker_fn(dropped_flight_total));
    let with_marker = serialize_bundle(bundle)?;
    if with_marker.len() <= max_bytes {
        Ok(with_marker)
    } else {
        bundle.flight_recorder.clear();
        Ok(current_bytes)
    }
}

fn enforce_bundle_budget(
    bundle: &mut DiagnosticBundle,
    dropped_ptx: usize,
    dropped_flight: usize,
    max_bytes: usize,
) -> BoltResult<Vec<u8>> {
    let ptx_marker =
        |n: usize| format!("[TRUNCATED: {n} older PTX dump(s) omitted due to bundle budget]");
    let flight_marker =
        |n: usize| format!("[TRUNCATED: {n} oldest flight_recorder entries omitted]");
    let has_initial_ptx_marker = dropped_ptx > 0;
    if has_initial_ptx_marker {
        bundle.ptx_dumps.push(ptx_marker(dropped_ptx));
    }
    let has_initial_marker = dropped_flight > 0;
    if has_initial_marker {
        bundle.flight_recorder.push(flight_marker(dropped_flight));
    }

    let mut bytes = serialize_bundle(bundle)?;
    if bytes.len() <= max_bytes {
        return Ok(bytes);
    }

    // 1. Binary search the smallest prefix of oldest flight_recorder entries to drop using
    //    precomputed per-entry JSON byte lengths so serialization runs only once at the cutoff.
    if has_initial_marker {
        bundle.flight_recorder.pop();
    }
    let flight_empty_len = serialize_view(&BundleView {
        schema_version: bundle.schema_version,
        collector: &bundle.collector,
        generated_at_unix_ms: bundle.generated_at_unix_ms,
        nvml_summary: &bundle.nvml_summary,
        ptx_dumps: SeqView {
            entries: &bundle.ptx_dumps,
            marker: None,
        },
        flight_recorder: SeqView {
            entries: &[],
            marker: None,
        },
    })?
    .len();
    if let Some(fitted) = try_fit_dropped_prefix(
        &mut bundle.flight_recorder,
        dropped_flight,
        flight_empty_len,
        max_bytes,
        flight_marker,
        |entries, marker| {
            serialize_view(&BundleView {
                schema_version: bundle.schema_version,
                collector: &bundle.collector,
                generated_at_unix_ms: bundle.generated_at_unix_ms,
                nvml_summary: &bundle.nvml_summary,
                ptx_dumps: SeqView {
                    entries: &bundle.ptx_dumps,
                    marker: None,
                },
                flight_recorder: SeqView {
                    entries,
                    marker: Some(marker),
                },
            })
        },
    )? {
        return Ok(fitted);
    }

    // If even the flight_recorder marker alone exceeds budget, drop it before shrinking other sections.
    let cleared_flight_total = dropped_flight.saturating_add(bundle.flight_recorder.len());
    bundle.flight_recorder.clear();
    bytes = serialize_bundle(bundle)?;
    if bytes.len() <= max_bytes {
        return Ok(bytes);
    }

    // 2. Cap oversized ptx_dumps entries, then binary search oldest dumps to drop if still over budget.
    let real_ptx_len = bundle
        .ptx_dumps
        .len()
        .saturating_sub(usize::from(has_initial_ptx_marker));
    for dump in &mut bundle.ptx_dumps[..real_ptx_len] {
        if json_encoded_len(dump) > max_bytes {
            *dump = truncate_json_with_marker(dump, max_bytes / 2);
        }
    }
    bytes = serialize_bundle(bundle)?;
    if bytes.len() <= max_bytes {
        return try_restore_flight_marker(
            bundle,
            cleared_flight_total,
            max_bytes,
            flight_marker,
            bytes,
        );
    }
    if has_initial_ptx_marker {
        bundle.ptx_dumps.pop();
    }
    if !bundle.ptx_dumps.is_empty() {
        let ptx_empty_len = serialize_view(&BundleView {
            schema_version: bundle.schema_version,
            collector: &bundle.collector,
            generated_at_unix_ms: bundle.generated_at_unix_ms,
            nvml_summary: &bundle.nvml_summary,
            ptx_dumps: SeqView {
                entries: &[],
                marker: None,
            },
            flight_recorder: SeqView {
                entries: &[],
                marker: None,
            },
        })?
        .len();
        if let Some(fitted) = try_fit_dropped_prefix(
            &mut bundle.ptx_dumps,
            dropped_ptx,
            ptx_empty_len,
            max_bytes,
            ptx_marker,
            |entries, marker| {
                serialize_view(&BundleView {
                    schema_version: bundle.schema_version,
                    collector: &bundle.collector,
                    generated_at_unix_ms: bundle.generated_at_unix_ms,
                    nvml_summary: &bundle.nvml_summary,
                    ptx_dumps: SeqView {
                        entries,
                        marker: Some(marker),
                    },
                    flight_recorder: SeqView {
                        entries: &[],
                        marker: None,
                    },
                })
            },
        )? {
            return try_restore_flight_marker(
                bundle,
                cleared_flight_total,
                max_bytes,
                flight_marker,
                fitted,
            );
        }
        bundle.ptx_dumps.clear();
        bytes = serialize_bundle(bundle)?;
        if bytes.len() <= max_bytes {
            return try_restore_flight_marker(
                bundle,
                cleared_flight_total,
                max_bytes,
                flight_marker,
                bytes,
            );
        }
    }

    // 3. Truncate nvml_summary to fit the remaining budget in one pass using exact JSON length.
    if !bundle.nvml_summary.is_empty() {
        let original = std::mem::take(&mut bundle.nvml_summary);
        let empty_len = serialize_bundle(bundle)?.len();
        if max_bytes >= empty_len {
            let nvml_budget = (max_bytes - empty_len).saturating_add(2);
            bundle.nvml_summary = truncate_json_with_marker(&original, nvml_budget);
            let candidate = serialize_bundle(bundle)?;
            if candidate.len() <= max_bytes {
                return Ok(candidate);
            }
        }
        bundle.nvml_summary.clear();
        bytes = serialize_bundle(bundle)?;
        if bytes.len() <= max_bytes {
            return Ok(bytes);
        }
    }

    Err(BoltError::InvalidArgument(format!(
        "diagnostic bundle byte budget ({max_bytes}) is smaller than minimal envelope ({} bytes)",
        bytes.len()
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn safe_scrub_cut_snaps_back_before_truncated_uri_credentials() {
        let s = "ok postgres://dbuser:sëcrét@db.internal:5432/prod";
        // Cut right inside the multi-byte UTF-8 password (no '@' seen yet).
        let cut = safe_scrub_cut(s, 23);
        assert_eq!(&s[..cut], "ok ");
        assert!(!s[..cut].contains("dbuser"));
        assert!(!s[..cut].contains("së"));

        // Cut right before '@' (at index of '@').
        let at_pos = s.find('@').unwrap();
        assert_eq!(&s[..safe_scrub_cut(s, at_pos)], "ok ");

        // Cut right after '@' (empty host) must also snap back so credentials cannot leak.
        assert_eq!(&s[..safe_scrub_cut(s, at_pos + 1)], "ok ");

        // Cut at URI token delimiter leaves the full URI intact for the scrubber.
        let s_with_space = "ok postgres://dbuser:secret@db/prod next";
        let space_pos = s_with_space.find(" next").unwrap();
        assert_eq!(safe_scrub_cut(s_with_space, space_pos), space_pos);

        // Cut mid-token after '://' must snap back so passwords containing '@' or '/' cannot leak.
        let after_at = s.find("@db").unwrap() + 3;
        assert_eq!(&s[..safe_scrub_cut(s, after_at)], "ok ");

        // Password containing '@' cut mid-password must not leak '@ssw' or username.
        let at_pw = "ok postgres://u:p@ssword@db/prod";
        let mid_pw = at_pw.find("@db").unwrap();
        let cut_mid = safe_scrub_cut(at_pw, mid_pw);
        assert_eq!(&at_pw[..cut_mid], "ok ");
        let scrubbed_mid = scrub_pii(&at_pw[..cut_mid]);
        assert!(!scrubbed_mid.contains("@ssw"));
        assert!(!scrubbed_mid.contains("u:"));

        // Protocol-relative URI cut mid-password also snaps back.
        let proto_rel = "ok //u:p@ssword@db/prod";
        assert_eq!(
            &proto_rel[..safe_scrub_cut(proto_rel, proto_rel.find("@db").unwrap())],
            "ok "
        );

        // Non-URI secrets straddling raw_cap (email, AWS key, SSN, JWT, IP) also snap back.
        for (input, cut) in [
            ("ok alice@example.com", 12),
            ("ok AKIAIOSFODNN7EXAMPLE", 15),
            ("ok 123-45-6789", 11),
            ("ok eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig", 25),
            ("ok 203.0.113.42", 10),
        ] {
            assert_eq!(
                &input[..safe_scrub_cut(input, cut)],
                "ok ",
                "partial secret leaked for {input:?} at cut {cut}"
            );
        }
    }

    #[test]
    fn safe_scrub_cut_snaps_back_when_password_contains_sub_delims() {
        let s = "ok postgres://u:se,cr@db/prod";
        for cut in [s.find(',').unwrap(), s.find("r@").unwrap()] {
            assert_eq!(&s[..safe_scrub_cut(s, cut)], "ok ");
        }
    }

    #[test]
    fn normalize_output_dir_maps_empty_to_dot() {
        assert_eq!(normalize_output_dir(Path::new("")), Path::new("."));
        assert_eq!(
            normalize_output_dir(Path::new("/tmp/x")),
            Path::new("/tmp/x")
        );
    }

    #[test]
    fn scrub_newest_within_cap_counts_json_element_overhead() {
        let empties: Vec<String> = vec![String::new(); 1000];
        let (kept, dropped) = scrub_newest_within_cap(&empties, 400, &|s, _| s.to_string());
        assert_eq!(kept.len(), 100);
        assert_eq!(dropped, 900);
    }

    #[test]
    fn safe_scrub_cut_snaps_back_on_empty_host_after_at() {
        let s = "ok postgres://dbuser:supersecret@db.internal:5432/prod";
        let right_after_at = s.find('@').unwrap() + 1;
        let cut = safe_scrub_cut(s, right_after_at);
        let scrubbed = scrub_pii(&s[..cut]);
        assert_eq!(scrubbed, "ok ");
        assert!(!scrubbed.contains("dbuser"));
        assert!(!scrubbed.contains("supersecret"));
    }

    #[test]
    fn enforce_bundle_budget_marks_dropped_ptx_dumps_when_space_allows() {
        let make_bundle = || DiagnosticBundle {
            schema_version: 1,
            collector: "craton-bolt-diag".to_string(),
            generated_at_unix_ms: 1_700_000_000_000,
            nvml_summary: "gpu0".to_string(),
            ptx_dumps: (0..5)
                .map(|i| format!("ptx-{i}-{}", "x".repeat(40)))
                .collect(),
            flight_recorder: Vec::new(),
        };

        // Pick a budget that fits the newest 2 dumps + truncation marker, dropping the oldest 3.
        let mut probe = make_bundle();
        let marker_3 = "[TRUNCATED: 3 older PTX dump(s) omitted due to bundle budget]";
        probe.ptx_dumps = probe.ptx_dumps[3..].to_vec();
        probe.ptx_dumps.push(marker_3.to_string());
        let budget = serialize_bundle(&probe).unwrap().len();

        let mut bundle = make_bundle();
        let fitted = enforce_bundle_budget(&mut bundle, 0, 0, budget).unwrap();
        assert!(fitted.len() <= budget);
        let parsed: DiagnosticBundle = serde_json::from_slice(&fitted).unwrap();
        assert_eq!(parsed.ptx_dumps.len(), 3);
        assert!(parsed.ptx_dumps[0].starts_with("ptx-3-"));
        assert!(parsed.ptx_dumps[1].starts_with("ptx-4-"));
        assert_eq!(parsed.ptx_dumps[2], marker_3);
        assert_eq!(bundle.ptx_dumps, parsed.ptx_dumps);

        // When even a single dump plus marker does not fit, marker alone still appears if space allows.
        let mut marker_only_probe = make_bundle();
        let marker_5 = "[TRUNCATED: 5 older PTX dump(s) omitted due to bundle budget]";
        marker_only_probe.ptx_dumps = vec![marker_5.to_string()];
        let marker_only_budget = serialize_bundle(&marker_only_probe).unwrap().len();

        let mut bundle_all_dropped = make_bundle();
        let fitted_marker =
            enforce_bundle_budget(&mut bundle_all_dropped, 0, 0, marker_only_budget).unwrap();
        assert!(fitted_marker.len() <= marker_only_budget);
        let parsed_marker: DiagnosticBundle = serde_json::from_slice(&fitted_marker).unwrap();
        assert_eq!(parsed_marker.ptx_dumps, vec![marker_5.to_string()]);
        assert_eq!(bundle_all_dropped.ptx_dumps, parsed_marker.ptx_dumps);

        // Pre-scrub dropped_ptx combines into a single accurate marker without duplication.
        let mut combined_probe = make_bundle();
        let marker_10 = "[TRUNCATED: 10 older PTX dump(s) omitted due to bundle budget]";
        combined_probe.ptx_dumps = combined_probe.ptx_dumps[3..].to_vec();
        combined_probe.ptx_dumps.push(marker_10.to_string());
        let combined_budget = serialize_bundle(&combined_probe).unwrap().len();

        let mut bundle_combined = make_bundle();
        let fitted_combined =
            enforce_bundle_budget(&mut bundle_combined, 7, 0, combined_budget).unwrap();
        assert!(fitted_combined.len() <= combined_budget);
        let parsed_combined: DiagnosticBundle = serde_json::from_slice(&fitted_combined).unwrap();
        assert_eq!(parsed_combined.ptx_dumps.len(), 3);
        assert_eq!(parsed_combined.ptx_dumps[2], marker_10);
        assert_eq!(
            parsed_combined
                .ptx_dumps
                .iter()
                .filter(|s| s.contains("TRUNCATED"))
                .count(),
            1
        );

        // When even the marker alone exceeds budget, ptx_dumps is cleared cleanly.
        let mut empty_probe = make_bundle();
        empty_probe.ptx_dumps.clear();
        let empty_budget = serialize_bundle(&empty_probe).unwrap().len();

        let mut bundle_cleared = make_bundle();
        let fitted_empty = enforce_bundle_budget(&mut bundle_cleared, 0, 0, empty_budget).unwrap();
        assert!(fitted_empty.len() <= empty_budget);
        let parsed_empty: DiagnosticBundle = serde_json::from_slice(&fitted_empty).unwrap();
        assert!(parsed_empty.ptx_dumps.is_empty());
    }

    #[test]
    fn safe_scrub_cut_walks_back_past_quoted_email_local_part_cut_mid_domain() {
        let plain = r#"ok "john doe"@example.com"#;
        let mid_domain = plain.find("example").unwrap() + 3;
        assert_eq!(&plain[..safe_scrub_cut(plain, mid_domain)], "ok ");

        let at_pos = plain.find('@').unwrap();
        assert_eq!(&plain[..safe_scrub_cut(plain, at_pos)], "ok ");
        assert_eq!(&plain[..safe_scrub_cut(plain, at_pos + 1)], "ok ");

        let escaped = r#"{"from":"\"john doe\"@example.com"}"#;
        let escaped_mid = escaped.find("example").unwrap() + 2;
        assert_eq!(
            &escaped[..safe_scrub_cut(escaped, escaped_mid)],
            r#"{"from":""#
        );

        // Escaped backslash at end of quoted local part still snaps back past opening quote.
        let esc_bs = r#"ok "a\\"@example.com"#;
        let esc_bs_mid = esc_bs.find("example").unwrap() + 2;
        assert_eq!(&esc_bs[..safe_scrub_cut(esc_bs, esc_bs_mid)], "ok ");

        // Escaped inner quote must not stop the backward walk early.
        let esc_inner = r#"ok "a\"b"@example.com"#;
        let esc_inner_mid = esc_inner.find("example").unwrap() + 2;
        assert_eq!(
            &esc_inner[..safe_scrub_cut(esc_inner, esc_inner_mid)],
            "ok "
        );

        // Non-email adjacent JSON string with empty local part keeps the quote boundary.
        let json_non_email = r#"{"a":"x","b":"@example.com"}"#;
        let non_email_mid = json_non_email.find("example").unwrap() + 2;
        assert_eq!(
            &json_non_email[..safe_scrub_cut(json_non_email, non_email_mid)],
            r#"{"a":"x","b":""#
        );
    }

    #[test]
    fn enforce_bundle_budget_truncates_control_byte_heavy_ptx_dump_instead_of_dropping() {
        let max_bytes = 600;
        // 150 raw NUL bytes are < 600 raw, but JSON-escape to 902 bytes (> 600).
        let mut bundle = DiagnosticBundle {
            schema_version: 1,
            collector: "craton-bolt-diag".to_string(),
            generated_at_unix_ms: 1_700_000_000_000,
            nvml_summary: "gpu0".to_string(),
            ptx_dumps: vec!["\x00".repeat(150)],
            flight_recorder: Vec::new(),
        };

        let fitted = enforce_bundle_budget(&mut bundle, 0, 0, max_bytes).unwrap();
        assert!(fitted.len() <= max_bytes);
        let parsed: DiagnosticBundle = serde_json::from_slice(&fitted).unwrap();
        assert_eq!(
            parsed.ptx_dumps.len(),
            1,
            "expected truncated dump, not dropped"
        );
        assert!(
            parsed.ptx_dumps[0].ends_with(TRUNCATED_SUFFIX),
            "expected truncation marker on dump, got {:?}",
            parsed.ptx_dumps[0]
        );
        assert!(
            parsed.ptx_dumps[0].starts_with('\x00'),
            "expected leading payload preserved before truncation marker"
        );
    }

    #[test]
    fn truncate_json_with_marker_returns_empty_below_suffix_plus_quotes() {
        let min_with_marker = TRUNCATED_SUFFIX.len() + 2;
        assert_eq!(truncate_json_with_marker("hello world", 0), "");
        assert_eq!(truncate_json_with_marker("hello world", 5), "");
        assert_eq!(
            truncate_json_with_marker("hello world", min_with_marker - 1),
            ""
        );
        assert_eq!(
            truncate_json_with_marker("hello world", min_with_marker),
            TRUNCATED_SUFFIX
        );
        assert_eq!(
            truncate_json_with_marker("hello world", min_with_marker + 3),
            format!("hel{TRUNCATED_SUFFIX}")
        );
    }

    #[test]
    fn enforce_bundle_budget_multibyte_utf8_nvml_around_envelope_and_marker_boundaries() {
        let base_bundle = |nvml: &str| DiagnosticBundle {
            schema_version: 1,
            collector: "craton-bolt-diag".to_string(),
            generated_at_unix_ms: 1_700_000_000_000,
            nvml_summary: nvml.to_string(),
            ptx_dumps: Vec::new(),
            flight_recorder: Vec::new(),
        };
        let nvml = "🦀€é".repeat(40);
        let min_envelope = serialize_bundle(&base_bundle("")).unwrap().len();
        let marker_envelope = min_envelope + TRUNCATED_SUFFIX.len();

        // Strictly below minimal envelope fails cleanly.
        let mut under = base_bundle(&nvml);
        assert!(enforce_bundle_budget(&mut under, 0, 0, min_envelope - 1).is_err());

        // Between minimal envelope and minimal envelope + TRUNCATED_SUFFIX.len():
        // fits with empty nvml_summary instead of a chopped "...[TRUN" fragment.
        for budget in min_envelope..marker_envelope {
            let mut b = base_bundle(&nvml);
            let fitted = enforce_bundle_budget(&mut b, 0, 0, budget).unwrap();
            assert!(
                fitted.len() <= budget,
                "budget={budget}, got {}",
                fitted.len()
            );
            let parsed: DiagnosticBundle = serde_json::from_slice(&fitted).unwrap();
            assert_eq!(
                parsed.nvml_summary, "",
                "expected empty nvml_summary at budget={budget}, got {:?}",
                parsed.nvml_summary
            );
        }

        // At marker_envelope and just inside the first 4-byte UTF-8 char ('🦀'):
        // emits the complete TRUNCATED_SUFFIX without slicing mid-codepoint.
        for budget in marker_envelope..(marker_envelope + 4) {
            let mut b = base_bundle(&nvml);
            let fitted = enforce_bundle_budget(&mut b, 0, 0, budget).unwrap();
            assert!(
                fitted.len() <= budget,
                "budget={budget}, got {}",
                fitted.len()
            );
            let parsed: DiagnosticBundle = serde_json::from_slice(&fitted).unwrap();
            assert_eq!(
                parsed.nvml_summary, TRUNCATED_SUFFIX,
                "budget={budget}, got {:?}",
                parsed.nvml_summary
            );
        }

        // Once there is room for the first 4-byte char ('🦀') + marker, it is preserved.
        let mut b_crab = base_bundle(&nvml);
        let crab_budget = marker_envelope + 4;
        let fitted_crab = enforce_bundle_budget(&mut b_crab, 0, 0, crab_budget).unwrap();
        assert!(fitted_crab.len() <= crab_budget);
        let parsed_crab: DiagnosticBundle = serde_json::from_slice(&fitted_crab).unwrap();
        assert_eq!(parsed_crab.nvml_summary, format!("🦀{TRUNCATED_SUFFIX}"));

        // Room for '🦀' (4) + '€' (3) + marker, plus 1 extra byte into 2-byte 'é'.
        let mut b_euro = base_bundle(&nvml);
        let euro_budget = marker_envelope + 4 + 3 + 1;
        let fitted_euro = enforce_bundle_budget(&mut b_euro, 0, 0, euro_budget).unwrap();
        assert!(fitted_euro.len() <= euro_budget);
        let parsed_euro: DiagnosticBundle = serde_json::from_slice(&fitted_euro).unwrap();
        assert_eq!(parsed_euro.nvml_summary, format!("🦀€{TRUNCATED_SUFFIX}"));
    }

    #[test]
    fn safe_scrub_cut_snaps_back_on_space_inside_quoted_email_local_part() {
        let plain = r#"ok "john doe"@example.com"#;
        let space = plain.find(" doe").unwrap();
        assert_eq!(&plain[..safe_scrub_cut(plain, space)], "ok ");
        assert_eq!(&plain[..safe_scrub_cut(plain, space + 2)], "ok ");
        assert_eq!(
            &plain[..safe_scrub_cut(plain, plain.find('j').unwrap())],
            "ok "
        );

        let escaped = r#"{"from":"\"john doe\"@example.com"}"#;
        let esc_space = escaped.find(" doe").unwrap();
        assert_eq!(
            &escaped[..safe_scrub_cut(escaped, esc_space)],
            r#"{"from":""#
        );

        // Non-email JSON string containing a space must not snap back before an unrelated later email.
        let unrelated = r#"{"msg":"hello world","to":"a b"@example.com}"#;
        let msg_space = unrelated.find(" world").unwrap();
        assert_eq!(safe_scrub_cut(unrelated, msg_space), msg_space);
    }

    #[test]
    fn scrub_newest_within_cap_split_key_end_and_new_begin_resets_budget() {
        // Fill key 1 right up to MAX_SPLIT_KEY_BYTES before the combined END+BEGIN entry.
        let filler_len = MAX_SPLIT_KEY_BYTES - 10;
        let entries = vec![
            "-----BEGIN PRIVATE KEY-----".to_string(),
            "K".repeat(filler_len),
            "KEY1_TAIL\n-----END PRIVATE KEY-----\nmid-ok\n-----BEGIN PGP PRIVATE KEY BLOCK-----\nKEY2_HEAD".to_string(),
            "KEY2_MIDDLE".to_string(),
            "KEY2_TAIL\n-----END PGP PRIVATE KEY BLOCK-----\nafter".to_string(),
        ];
        let (kept, dropped) = scrub_newest_within_cap(&entries, 1024 * 1024, &|s, open| {
            scrub_pii_with_open_key(s, open, &[], false)
        });
        assert_eq!(dropped, 0);
        assert_eq!(kept[0], "[REDACTED_PEM_KEY]");
        assert_eq!(kept[1], "[REDACTED_PEM_KEY]");
        assert!(
            !kept[2].contains("KEY1_TAIL"),
            "leaked key1 tail: {}",
            kept[2]
        );
        assert!(
            !kept[2].contains("KEY2_HEAD"),
            "leaked key2 head: {}",
            kept[2]
        );
        assert!(
            kept[2].contains("[REDACTED_PEM_KEY]"),
            "missing pem redaction: {}",
            kept[2]
        );
        assert!(
            kept[2].contains("mid-ok"),
            "lost text between keys: {}",
            kept[2]
        );
        assert!(
            kept[2].contains("[REDACTED_PGP_KEY]"),
            "missing pgp redaction: {}",
            kept[2]
        );
        assert_eq!(kept[3], "[REDACTED_PGP_KEY]");
        assert_eq!(kept[4], "[REDACTED_PGP_KEY]\nafter");
    }

    #[test]
    fn scrub_newest_within_cap_split_key_exceeding_max_bytes_fails_closed_until_end() {
        let mut entries = vec!["-----BEGIN PRIVATE KEY-----".to_string()];
        // Exceed MAX_SPLIT_KEY_BYTES (32 KiB) with 40 KiB of key material.
        for i in 0..40 {
            entries.push(format!("KEYBODY_{i:03}_{}", "A".repeat(1024)));
        }
        entries.push("KEYBODY_FINAL_SECRET".to_string());
        entries.push("-----END PRIVATE KEY-----\nafter-end".to_string());
        entries.push("plain-after".to_string());

        let (kept, dropped) = scrub_newest_within_cap(&entries, 1024 * 1024, &|s, open| {
            scrub_pii_with_open_key(s, open, &[], false)
        });
        assert_eq!(dropped, 0);
        for (idx, line) in kept[..kept.len() - 2].iter().enumerate() {
            assert_eq!(
                line, "[REDACTED_PEM_KEY]",
                "entry {idx} leaked key material past MAX_SPLIT_KEY_BYTES: {line}"
            );
        }
        assert_eq!(kept[kept.len() - 2], "[REDACTED_PEM_KEY]\nafter-end");
        assert_eq!(kept[kept.len() - 1], "plain-after");
    }

    #[test]
    fn write_bundle_with_retry_skips_stale_temp_files_without_deleting_them() {
        use std::sync::atomic::{AtomicU64, Ordering};

        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let final_path = dir.path().join("craton-bolt-diag-bundle.json");
        let seq = AtomicU64::new(100);
        let c0 = bolt_core_spi::atomic_temp_path(&final_path, pid, 100).unwrap();
        let c1 = bolt_core_spi::atomic_temp_path(&final_path, pid, 101).unwrap();
        fs::write(&c0, b"foreign-0").unwrap();
        fs::write(&c1, b"foreign-1").unwrap();

        bolt_core_spi::write_file_atomic_with_seq(&final_path, br#"{"ok":true}"#, &seq)
            .expect("retry must skip stale temp files");
        assert_eq!(seq.load(Ordering::Relaxed), 103);
        assert_eq!(fs::read(&final_path).unwrap(), br#"{"ok":true}"#);
        assert_eq!(fs::read(&c0).unwrap(), b"foreign-0");
        assert_eq!(fs::read(&c1).unwrap(), b"foreign-1");

        // Pre-populated low sequence slots (1..=16) are avoided on fresh process start.
        let low_stale: Vec<_> = (1..=16u64)
            .map(|s| {
                let p = bolt_core_spi::atomic_temp_path(&final_path, pid, s).unwrap();
                fs::write(&p, b"stale").unwrap();
                p
            })
            .collect();
        collect_diagnostic_bundle(dir.path(), "ok", &[], &[])
            .expect("seeded seq must avoid stale low slots");
        for p in low_stale {
            assert_eq!(fs::read(&p).unwrap(), b"stale");
        }
    }

    #[test]
    fn scrub_newest_within_cap_oversized_entry_without_begin_skips_banner_copy() {
        // Huge entry without any `-----BEGIN ` banner must short-circuit cleanly.
        let oversized = "Z".repeat(2 * 1024 * 1024);
        assert_eq!(redact::unterminated_key_banner(&oversized), None);
        let entries = vec![oversized, "X".repeat(2000), "recent".to_string()];
        let (kept, dropped) = scrub_newest_within_cap(&entries, 1024, &|s, open| {
            scrub_pii_with_open_key(s, open, &[], false)
        });
        assert_eq!(dropped, 1);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[1], "recent");
    }

    #[test]
    fn enforce_bundle_budget_preserves_flight_recorder_truncation_marker_when_ptx_oversized() {
        let mut bundle = DiagnosticBundle {
            schema_version: 1,
            collector: "craton-bolt-diag".to_string(),
            generated_at_unix_ms: 1_700_000_000_000,
            nvml_summary: "gpu0".to_string(),
            ptx_dumps: vec!["P".repeat(10 * 1024)],
            flight_recorder: vec!["evt1".to_string()],
        };

        let fitted = enforce_bundle_budget(&mut bundle, 0, 0, 4096).unwrap();
        assert!(fitted.len() <= 4096);
        let parsed: DiagnosticBundle = serde_json::from_slice(&fitted).unwrap();
        assert_eq!(
            parsed.flight_recorder,
            vec!["[TRUNCATED: 1 oldest flight_recorder entries omitted]".to_string()]
        );
        assert_eq!(bundle.flight_recorder, parsed.flight_recorder);
        assert_eq!(parsed.ptx_dumps.len(), 1);
        assert!(parsed.ptx_dumps[0].ends_with(TRUNCATED_SUFFIX));
    }

    #[test]
    fn try_fit_dropped_prefix_size_estimate_matches_exact_boundary() {
        use std::cell::Cell;

        let empty_bundle = DiagnosticBundle {
            schema_version: 1,
            collector: "craton-bolt-diag".to_string(),
            generated_at_unix_ms: 1_700_000_000_000,
            nvml_summary: "gpu0".to_string(),
            ptx_dumps: Vec::new(),
            flight_recorder: Vec::new(),
        };
        let base_len = serialize_bundle(&empty_bundle).unwrap().len();
        let marker_fn = |n: usize| format!("[dropped:{n}]");

        let serialize_with = |kept: &[String], marker: &str| {
            let mut b = empty_bundle.clone();
            b.flight_recorder.extend(kept.iter().cloned());
            b.flight_recorder.push(marker.to_string());
            serialize_bundle(&b)
        };

        // Exact serialized length for dropping 1 of 1 entries (only the marker remains).
        let exact_drop1 = serialize_with(&[], &marker_fn(1)).unwrap().len();

        // At exact boundary: fits with a single candidate serialization.
        let calls_exact = Cell::new(0usize);
        let mut entries_exact = vec!["only".to_string()];
        let fitted = try_fit_dropped_prefix(
            &mut entries_exact,
            0,
            base_len,
            exact_drop1,
            marker_fn,
            |kept, marker| {
                calls_exact.set(calls_exact.get() + 1);
                serialize_with(kept, marker)
            },
        )
        .unwrap();
        assert_eq!(fitted.as_ref().map(Vec::len), Some(exact_drop1));
        assert_eq!(calls_exact.get(), 1);

        // One byte below exact boundary: must reject in binary search without serializing.
        // With the old +7 underestimate, this called serialize_candidate once and discarded it.
        let calls_under = Cell::new(0usize);
        let mut entries_under = vec!["only".to_string()];
        let rejected = try_fit_dropped_prefix(
            &mut entries_under,
            0,
            base_len,
            exact_drop1 - 1,
            marker_fn,
            |kept, marker| {
                calls_under.set(calls_under.get() + 1);
                serialize_with(kept, marker)
            },
        )
        .unwrap();
        assert!(rejected.is_none());
        assert_eq!(calls_under.get(), 0);
    }

    #[test]
    fn safe_scrub_cut_steps_back_across_digit_groups() {
        let pan = "ok 4532 0151 1283 0366 end";
        for cut in 7..22 {
            assert_eq!(
                &pan[..safe_scrub_cut(pan, cut)],
                "ok ",
                "partial PAN leaked at cut {cut}"
            );
        }

        let kv = "ok card_number=4532 0151 1283 0366 end";
        let pan_start = kv.find("4532").unwrap();
        for cut in (pan_start + 4)..(pan_start + 19) {
            assert_eq!(
                &kv[..safe_scrub_cut(kv, cut)],
                "ok card_number=",
                "partial PAN leaked in kv at cut {cut}"
            );
        }

        let ssn = "ok 123 45 6789 end";
        for cut in 6..14 {
            assert_eq!(
                &ssn[..safe_scrub_cut(ssn, cut)],
                "ok ",
                "partial SSN leaked at cut {cut}"
            );
        }

        let amex = "ok 3782 822463 10005 end";
        for cut in 7..20 {
            assert_eq!(
                &amex[..safe_scrub_cut(amex, cut)],
                "ok ",
                "partial Amex PAN leaked at cut {cut}"
            );
        }

        // Long unseparated numbers (e.g. timestamps > 6 digits) are not stepped back.
        let ts = "ok 1700000000000 next";
        let ts_space = ts.find(" next").unwrap();
        assert_eq!(safe_scrub_cut(ts, ts_space), ts_space);

        // Up to 5 contiguous groups step back cleanly.
        let five = "ok 1111 2222 3333 4444 5555 end";
        let mid_last = five.find("5555").unwrap() + 2;
        assert_eq!(&five[..safe_scrub_cut(five, mid_last)], "ok ");
    }
}
