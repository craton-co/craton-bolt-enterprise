// SPDX-License-Identifier: BUSL-1.1

//! Tamper-evident HMAC-SHA256 hash-chained compliance audit log (SOC 2, HIPAA, PCI-DSS).

use std::collections::{HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use bolt_core_spi::{AuditRecord, BoltError, BoltResult, QueryId, TenantId};
use hmac::{Hmac, Mac};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

use crate::kms::KeyManagementProvider;

type HmacSha256 = Hmac<Sha256>;

/// Hex-encoded 32 zero bytes used as the previous hash for audit entry 0.
pub const GENESIS_HASH_HEX: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// SQL dialect rules controlling literal and comment redaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SqlDialect {
    /// ANSI / PostgreSQL rules: `''` quote escapes, `E'...'` backslash escapes,
    /// `$$...$$` dollar-quoting, nested `/* ... */` comments, and double-quoted identifiers.
    #[default]
    Standard,
    /// MySQL rules: `\` escapes in `'...'` and `"..."` string literals, `#` line comments,
    /// non-nested `/* ... */` comments, and backtick-quoted identifiers.
    MySql,
}

/// Replaces single-quoted string literals, dollar-quoted literals, standalone numeric
/// literals, and SQL comment bodies with `$1`, `$2`, ... / `[REDACTED]` so sensitive
/// PII/PCI literals never leak into audit logs.
///
/// Uses single-pass byte scanning with bulk span copying (all SQL lexical delimiters
/// are ASCII, so UTF-8 multibyte sequences are copied verbatim without char decoding).
///
/// # Example
/// ```
/// use bolt_security::scrub_sql_literals;
///
/// let scrubbed = scrub_sql_literals("SELECT ssn FROM users WHERE ssn = '123-45-6789' AND age = 42");
/// assert_eq!(scrubbed, "SELECT ssn FROM users WHERE ssn = $1 AND age = $2");
/// ```
pub fn scrub_sql_literals(sql: &str) -> String {
    scrub_sql_literals_with_dialect(sql, SqlDialect::Standard)
}

/// Scrubs SQL of unknown dialect: skips the second dialect scan when no dialect-specific
/// lexical markers are present, and otherwise keeps text only when both dialects agree.
fn scrub_sql_literals_any_dialect(sql: &str) -> String {
    let standard = scrub_sql_literals_with_dialect(sql, SqlDialect::Standard);
    // Without these markers both dialects share identical quote/comment parity, so outputs match.
    let dialect_invariant = !sql
        .bytes()
        .any(|b| matches!(b, b'\\' | b'#' | b'"' | b'`' | b'$'))
        && !sql.contains("--")
        && !sql.contains("/*");
    if dialect_invariant || standard == scrub_sql_literals_with_dialect(sql, SqlDialect::MySql) {
        standard
    } else {
        "[REDACTED: SQL dialect not configured]".to_string()
    }
}

/// Dialect-aware variant of [`scrub_sql_literals`].
pub fn scrub_sql_literals_with_dialect(sql: &str, dialect: SqlDialect) -> String {
    let bytes = sql.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;
    let mut span_start = 0usize;
    let mut placeholder_idx: u64 = 1;
    let mut prev_byte: Option<u8> = None;
    let is_mysql = dialect == SqlDialect::MySql;

    while i < len {
        let b = bytes[i];
        match b {
            // SQL line comment (`-- ... \n` or MySQL `# ... \n`): redact comment body.
            // Note: in MySQL `--` requires trailing whitespace/control; redacting unconditionally is intentionally fail-closed.
            b'-' if i + 1 < len && bytes[i + 1] == b'-' => {
                out.push_str(&sql[span_start..i]);
                if is_mysql && is_mysql_double_minus_before_literal(&bytes[i + 2..]) {
                    out.push_str("-- [REDACTED]");
                    i = len;
                } else {
                    i = consume_line_comment(bytes, i + 2, "-- [REDACTED]", !is_mysql, &mut out);
                }
                span_start = i;
                prev_byte = Some(b'\n');
            }
            b'#' if is_mysql => {
                out.push_str(&sql[span_start..i]);
                i = consume_line_comment(bytes, i + 1, "# [REDACTED]", false, &mut out);
                span_start = i;
                prev_byte = Some(b'\n');
            }
            // SQL block comment (`/* ... */`, nested only in Standard/PostgreSQL mode).
            b'/' if i + 1 < len && bytes[i + 1] == b'*' => {
                out.push_str(&sql[span_start..i]);
                i += 2;
                let is_mysql_exec = is_mysql
                    && (bytes.get(i) == Some(&b'!')
                        || (matches!(bytes.get(i), Some(b'M' | b'm'))
                            && bytes.get(i + 1) == Some(&b'!')));
                if is_mysql_exec {
                    while i < len {
                        match bytes[i] {
                            b'*' if bytes.get(i + 1) == Some(&b'/') => {
                                i += 2;
                                break;
                            }
                            b'\'' => i = consume_quoted_bytes(bytes, i + 1, b'\'', true),
                            b'"' => i = consume_quoted_bytes(bytes, i + 1, b'"', true),
                            b'`' => {
                                let (next_i, _) = consume_ident_bytes(bytes, i + 1, b'`');
                                i = next_i;
                            }
                            b'#' => {
                                while i < len && bytes[i] != b'\n' {
                                    i += 1;
                                }
                            }
                            b'-' if bytes.get(i + 1) == Some(&b'-')
                                && bytes.get(i + 2).is_some_and(|c| {
                                    c.is_ascii_whitespace() || c.is_ascii_control()
                                }) =>
                            {
                                while i < len && bytes[i] != b'\n' {
                                    i += 1;
                                }
                            }
                            _ => i += 1,
                        }
                    }
                } else {
                    let mut depth = 1usize;
                    while i < len && depth > 0 {
                        if !is_mysql && i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                            depth += 1;
                            i += 2;
                        } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                            depth -= 1;
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                }
                out.push_str("/* [REDACTED] */");
                span_start = i;
                prev_byte = Some(b' ');
            }
            // PostgreSQL C-style escape string literal (`E'...'` / `e'...'`).
            b'E' | b'e'
                if !is_mysql
                    && !is_ident_or_placeholder_prefix(prev_byte)
                    && i + 1 < len
                    && bytes[i + 1] == b'\'' =>
            {
                out.push_str(&sql[span_start..i]);
                i = consume_quoted_bytes(bytes, i + 2, b'\'', true);
                while let Some(next) = continued_literal_start(bytes, i) {
                    i = consume_quoted_bytes(bytes, next, b'\'', true);
                }
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            // Single-quoted string literal (`''` escapes quotes; MySQL also allows `\`).
            b'\'' => {
                out.push_str(&sql[span_start..i]);
                i = consume_quoted_bytes(bytes, i + 1, b'\'', is_mysql);
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            // PostgreSQL dollar-quoted string literal (`$$...$$` or `$tag$...$tag$`).
            // Matches PG `scan.l` (`dolq_start`/`dolq_cont` allow UTF-8 bytes >= 0x80).
            // Tag length is capped at 128 bytes (>2x PG's 63-byte NAMEDATALEN) to bound scanning.
            b'$' if !is_mysql
                && i + 1 < len
                && (bytes[i + 1] == b'$'
                    || bytes[i + 1].is_ascii_alphabetic()
                    || bytes[i + 1] == b'_'
                    || bytes[i + 1] >= 0x80) =>
            {
                const MAX_DOLLAR_TAG_BYTES: usize = 128;
                let mut j = i + 1;
                let mut closed_tag = false;
                while j < len && j - i < MAX_DOLLAR_TAG_BYTES {
                    let c = bytes[j];
                    j += 1;
                    if c == b'$' {
                        closed_tag = true;
                        break;
                    }
                    if !(c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80) {
                        break;
                    }
                }
                if closed_tag {
                    out.push_str(&sql[span_start..i]);
                    let tag = &bytes[i..j];
                    let tag_len = tag.len();
                    i = j;
                    if let Some(rel) = find_dollar_tag(&bytes[i..], tag) {
                        i += rel + tag_len;
                    } else {
                        i = len;
                    }
                    push_placeholder(&mut out, &mut placeholder_idx);
                    span_start = i;
                    prev_byte = Some(b'0');
                } else {
                    prev_byte = Some(b'$');
                    i += 1;
                }
            }
            // MySQL double-quoted string literal (default mode without ANSI_QUOTES).
            b'"' if is_mysql => {
                out.push_str(&sql[span_start..i]);
                i = consume_quoted_bytes(bytes, i + 1, b'"', true);
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            // Preserve closed double-quoted identifiers (Standard) or backtick identifiers (MySQL)
            // verbatim; redact unterminated identifiers so malformed SQL cannot leak trailing PII.
            b'"' if !is_mysql => {
                let (next_i, closed) = consume_ident_bytes(bytes, i + 1, b'"');
                if closed {
                    i = next_i;
                    prev_byte = Some(b'0');
                } else {
                    out.push_str(&sql[span_start..i]);
                    out.push_str("\"[REDACTED]");
                    i = next_i;
                    span_start = i;
                    prev_byte = Some(b' ');
                }
            }
            b'`' if is_mysql => {
                let (next_i, closed) = consume_ident_bytes(bytes, i + 1, b'`');
                if closed {
                    i = next_i;
                    prev_byte = Some(b'0');
                } else {
                    out.push_str(&sql[span_start..i]);
                    out.push_str("`[REDACTED]");
                    i = next_i;
                    span_start = i;
                    prev_byte = Some(b' ');
                }
            }
            // Unary minus preceding a digit, radix literal (`-0x`/`-0b`/`-0o`), or leading-dot decimal.
            b'-' if is_unary_minus_context(prev_byte)
                && i + 1 < len
                && (bytes[i + 1].is_ascii_digit()
                    || (bytes[i + 1] == b'.' && i + 2 < len && bytes[i + 2].is_ascii_digit())) =>
            {
                out.push_str(&sql[span_start..i]);
                i += 1;
                if bytes[i] == b'.' {
                    i = consume_number_bytes(bytes, i + 1);
                } else {
                    i = consume_int_or_number_bytes(bytes, i);
                }
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            // Leading-dot decimal literal (e.g. `.123456`).
            b'.' if !is_ident_or_placeholder_prefix(prev_byte)
                && i + 1 < len
                && bytes[i + 1].is_ascii_digit() =>
            {
                out.push_str(&sql[span_start..i]);
                i = consume_number_bytes(bytes, i + 1);
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            // Standalone numeric, hex (`0x`), binary (`0b`), or octal (`0o`) literal.
            d if d.is_ascii_digit() && !is_ident_or_placeholder_prefix(prev_byte) => {
                out.push_str(&sql[span_start..i]);
                i = consume_int_or_number_bytes(bytes, i);
                push_placeholder(&mut out, &mut placeholder_idx);
                span_start = i;
                prev_byte = Some(b'0');
            }
            other => {
                prev_byte = Some(other);
                i += 1;
            }
        }
    }

    if span_start < len {
        out.push_str(&sql[span_start..len]);
    }
    out
}

fn find_dollar_tag(haystack: &[u8], tag: &[u8]) -> Option<usize> {
    let tag_len = tag.len();
    let mut offset = 0usize;
    while offset + tag_len <= haystack.len() {
        let rel = haystack[offset..].iter().position(|&b| b == b'$')?;
        let pos = offset + rel;
        if pos + tag_len > haystack.len() {
            return None;
        }
        if &haystack[pos..pos + tag_len] == tag {
            return Some(pos);
        }
        offset = pos + 1;
    }
    None
}

fn push_placeholder(out: &mut String, idx: &mut u64) {
    use std::fmt::Write as _;
    let _ = write!(out, "${}", *idx);
    *idx += 1;
}

fn consume_line_comment(
    bytes: &[u8],
    mut i: usize,
    marker: &str,
    stop_on_cr: bool,
    out: &mut String,
) -> usize {
    let mut terminator: Option<&str> = None;
    while i < bytes.len() {
        let c = bytes[i];
        i += 1;
        if c == b'\n' {
            terminator = Some("\n");
            break;
        }
        if stop_on_cr && c == b'\r' {
            if i < bytes.len() && bytes[i] == b'\n' {
                i += 1;
                terminator = Some("\n");
            } else {
                terminator = Some("\r");
            }
            break;
        }
    }
    out.push_str(marker);
    if let Some(term) = terminator {
        out.push_str(term);
    }
    i
}

/// True when `rest`, the text after a MySQL `--`, is not a comment (no blank follows) and opens a
/// literal or comment on this line. That token may span lines, so stopping at the line end would
/// resume scanning inside it and leak its tail.
fn is_mysql_double_minus_before_literal(rest: &[u8]) -> bool {
    let line = rest.split(|&b| b == b'\n').next().unwrap_or(rest);
    line.first()
        .is_some_and(|b| !b.is_ascii_whitespace() && !b.is_ascii_control())
        && (line.iter().any(|b| matches!(b, b'\'' | b'"' | b'`'))
            || line.windows(2).any(|w| w == b"/*"))
}

/// PostgreSQL joins literals separated by blanks and `--` comments that include a newline; parts
/// after an `E'...'` keep its backslash escapes. Returns the first content byte of the next part.
fn continued_literal_start(bytes: &[u8], mut i: usize) -> Option<usize> {
    let mut has_newline = false;
    while let Some(&b) = bytes.get(i) {
        match b {
            b'\'' => return has_newline.then_some(i + 1),
            b'\n' | b'\r' => has_newline = true,
            b' ' | b'\t' | b'\x0b' | b'\x0c' => {}
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                while bytes
                    .get(i + 1)
                    .is_some_and(|c| !matches!(c, b'\n' | b'\r'))
                {
                    i += 1;
                }
            }
            _ => return None,
        }
        i += 1;
    }
    None
}

fn consume_quoted_bytes(bytes: &[u8], mut i: usize, quote: u8, allow_backslash: bool) -> usize {
    let len = bytes.len();
    while i < len {
        if allow_backslash && bytes[i] == b'\\' {
            i = (i + 2).min(len);
        } else if bytes[i] == quote {
            if i + 1 < len && bytes[i + 1] == quote {
                i += 2;
            } else {
                i += 1;
                break;
            }
        } else {
            i += 1;
        }
    }
    i
}

fn consume_ident_bytes(bytes: &[u8], mut i: usize, quote: u8) -> (usize, bool) {
    let len = bytes.len();
    let mut closed = false;
    while i < len {
        let c = bytes[i];
        i += 1;
        if c == quote {
            if i < len && bytes[i] == quote {
                i += 1;
            } else {
                closed = true;
                break;
            }
        }
    }
    (i, closed)
}

#[inline]
fn consume_int_or_number_bytes(bytes: &[u8], i: usize) -> usize {
    let d = bytes[i];
    let next = i + 1;
    if d == b'0' && next < bytes.len() {
        match bytes[next] {
            b'x' | b'X' => return consume_radix_bytes(bytes, next + 1, |c| c.is_ascii_hexdigit()),
            b'b' | b'B' => {
                return consume_radix_bytes(bytes, next + 1, |c| matches!(c, b'0' | b'1'))
            }
            b'o' | b'O' => {
                return consume_radix_bytes(bytes, next + 1, |c| matches!(c, b'0'..=b'7'));
            }
            _ => {}
        }
    }
    consume_number_bytes(bytes, next)
}

#[inline]
fn is_ident_or_placeholder_prefix(prev: Option<u8>) -> bool {
    matches!(prev, Some(b) if b.is_ascii_alphanumeric() || b == b'_' || b == b'$' || b >= 0x80)
}

#[inline]
fn is_unary_minus_context(prev: Option<u8>) -> bool {
    match prev {
        None => true,
        Some(b) => {
            b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'(' | b'['
                        | b','
                        | b'='
                        | b'<'
                        | b'>'
                        | b'!'
                        | b'+'
                        | b'-'
                        | b'*'
                        | b'/'
                        | b'%'
                        | b'^'
                        | b'|'
                        | b'&'
                        | b'~'
                        | b':'
                        | b';'
                )
        }
    }
}

#[inline]
fn consume_radix_bytes(bytes: &[u8], mut i: usize, is_digit: impl Fn(u8) -> bool) -> usize {
    let len = bytes.len();
    while i < len {
        if is_digit(bytes[i]) {
            i += 1;
        } else if bytes[i] == b'_' && i + 1 < len && is_digit(bytes[i + 1]) {
            i += 2;
        } else {
            break;
        }
    }
    i
}

#[inline]
fn consume_decimal_bytes(bytes: &[u8], i: usize) -> usize {
    consume_radix_bytes(bytes, i, |b| b.is_ascii_digit())
}

fn consume_number_bytes(bytes: &[u8], i: usize) -> usize {
    let len = bytes.len();
    let mut i = consume_decimal_bytes(bytes, i);
    if i < len && bytes[i] == b'.' {
        if i + 1 < len && bytes[i + 1].is_ascii_digit() {
            i = consume_decimal_bytes(bytes, i + 2);
        } else if i + 1 < len && matches!(bytes[i + 1], b'e' | b'E') {
            let mut j = i + 2;
            if j < len && matches!(bytes[j], b'+' | b'-') {
                j += 1;
            }
            if j < len && bytes[j].is_ascii_digit() {
                i += 1;
            }
        }
    }
    if i < len && matches!(bytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < len && matches!(bytes[j], b'+' | b'-') {
            j += 1;
        }
        if j < len && bytes[j].is_ascii_digit() {
            i = consume_decimal_bytes(bytes, j + 1);
        }
    }
    i
}

/// Immutable entry stored in the linear HMAC-SHA256 hash-chained audit trail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditEntry {
    pub index: u64,
    pub prev_hash_hex: String,
    pub timestamp_ms: u64,
    pub payload_json: String,
    pub hash_hex: String,
}

/// KMS-signed binary SHA-256 Merkle root checkpoint covering `[start_index..=end_index]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MerkleCheckpoint {
    pub start_index: u64,
    pub end_index: u64,
    pub tree_size: u64,
    pub root_hex: String,
    pub kms_key_id: String,
    pub kms_signature: Vec<u8>,
}

impl MerkleCheckpoint {
    /// Canonical payload signed by KMS binding `start_index`, `end_index`, `tree_size`, and `root_hex`.
    pub fn signing_payload(&self) -> String {
        checkpoint_signing_payload(
            self.start_index,
            self.end_index,
            self.tree_size,
            &self.root_hex,
        )
    }
}

fn checkpoint_signing_payload(
    start_index: u64,
    end_index: u64,
    tree_size: u64,
    root_hex: &str,
) -> String {
    format!("cp-v1:{start_index}:{end_index}:{tree_size}:{root_hex}")
}

/// Binary SHA-256 Merkle inclusion proof for a single [`AuditEntry`].
///
/// Each sibling pair is `(is_right_sibling, sibling_hash_hex)` from leaf level up to the root.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MerkleInclusionProof {
    pub entry_index: u64,
    pub tree_size: u64,
    pub leaf_position: u64,
    pub leaf_hash_hex: String,
    pub siblings: Vec<(bool, String)>,
}

/// Configuration for [`MerkleAuditLog`].
#[derive(Debug, Clone)]
pub struct AuditConfig {
    pub max_buffered_entries: usize,
    pub fail_closed: bool,
    /// Optional path to the append-only WORM NDJSON file.
    ///
    /// **Single-writer invariant**: at most one writer may open a given file at a time. The log
    /// holds an exclusive OS lock on the file for its lifetime, so a second writer in this or
    /// another process is rejected. Read-only opens still work.
    pub worm_path: Option<PathBuf>,
    /// SQL dialect used to scrub literals in [`MerkleAuditLog::append_record`].
    ///
    /// `None` (default) means unknown: SQL that the dialects would scrub differently is replaced
    /// as a whole, because scrubbing it with the wrong rules leaks literals. Set the dialect to
    /// keep the scrubbed text of such statements.
    pub sql_dialect: Option<SqlDialect>,
}

impl Default for AuditConfig {
    fn default() -> Self {
        Self {
            max_buffered_entries: 10_000,
            fail_closed: true,
            worm_path: None,
            sql_dialect: None,
        }
    }
}

struct AuditState {
    entries: VecDeque<AuditEntry>,
    next_index: u64,
    last_hash: [u8; 32],
    last_hash_hex: String,
    /// Exclusive upper bound of entries whose WORM sync has succeeded (always durable).
    durable_next_index: u64,
    /// Hash of entry `durable_next_index - 1`, or [`GENESIS_HASH_HEX`] if no durable entries exist.
    durable_last_hash_hex: String,
    /// Anchor `(index, prev_hash_hex)` for the oldest currently buffered entry.
    anchor_index: u64,
    anchor_prev_hash_hex: String,
    /// Highest entry index already sealed into a signed Merkle checkpoint.
    last_checkpointed_index: Option<u64>,
}

impl AuditState {
    /// Number of buffered durable entries with index `>= from`; buffered indexes are contiguous.
    fn buffered_from(&self, from: u64) -> usize {
        self.entries.front().map_or(0, |front| {
            let end = self
                .durable_next_index
                .min(front.index + self.entries.len() as u64);
            // Bounded by `entries.len()`, so it fits in `usize`.
            end.saturating_sub(front.index.max(from)) as usize
        })
    }
}

struct WormQueue {
    file: Option<File>,
    pending: Vec<(u64, String)>,
    flushing: bool,
    synced_index: Option<u64>,
    last_err: Option<(u64, String)>,
}

/// Group-commit WORM writer amortizing `sync_data()` across concurrent appenders
/// while guaranteeing strict index order and fail-closed durability before return.
struct WormCommitter {
    mu: Mutex<WormQueue>,
    cvar: Condvar,
}

impl WormCommitter {
    fn new(file: File) -> Self {
        Self {
            mu: Mutex::new(WormQueue {
                file: Some(file),
                pending: Vec::new(),
                flushing: false,
                synced_index: None,
                last_err: None,
            }),
            cvar: Condvar::new(),
        }
    }

    fn enqueue(&self, index: u64, line: String) -> BoltResult<()> {
        let mut q = self.mu.lock();
        if let Some((_, ref msg)) = q.last_err {
            return Err(BoltError::Io(std::io::Error::other(msg.clone())));
        }
        q.pending.push((index, line));
        Ok(())
    }

    fn wait_synced(&self, index: u64) -> Result<(), (u64, BoltError)> {
        let mut q = self.mu.lock();
        loop {
            // Once any WORM flush fails, fail closed on all uncommitted entries so a later
            // batch can never mask an earlier dropped entry or create a chain gap.
            if let Some((err_from, ref msg)) = q.last_err {
                if index >= err_from || q.synced_index.is_none_or(|s| index > s) {
                    return Err((err_from, BoltError::Io(std::io::Error::other(msg.clone()))));
                }
            }
            if q.synced_index.is_some_and(|s| s >= index) {
                return Ok(());
            }
            if !q.flushing && !q.pending.is_empty() {
                q.flushing = true;
                let batch = std::mem::take(&mut q.pending);
                let file = match q.file.take() {
                    Some(f) => f,
                    None => {
                        q.flushing = false;
                        self.cvar.notify_all();
                        return Err((
                            index,
                            BoltError::Internal("WORM file handle missing".into()),
                        ));
                    }
                };
                drop(q);

                struct FlushGuard<'a> {
                    committer: &'a WormCommitter,
                    file: Option<File>,
                    batch_min: u64,
                    completed: bool,
                }
                impl Drop for FlushGuard<'_> {
                    fn drop(&mut self) {
                        if !self.completed {
                            let mut q = self.committer.mu.lock();
                            if let Some(f) = self.file.take() {
                                q.file = Some(f);
                            }
                            q.flushing = false;
                            q.pending.clear();
                            q.last_err = Some((self.batch_min, "WORM flush panicked".to_string()));
                            self.committer.cvar.notify_all();
                        }
                    }
                }

                let batch_min = batch.first().map(|(idx, _)| *idx).unwrap_or(index);
                let batch_max = batch.last().map(|(idx, _)| *idx).unwrap_or(index);
                let mut guard = FlushGuard {
                    committer: self,
                    file: Some(file),
                    batch_min,
                    completed: false,
                };

                let total_bytes: usize = batch.iter().map(|(_, line)| line.len() + 1).sum();
                let mut buf = String::with_capacity(total_bytes);
                for (_, line) in &batch {
                    buf.push_str(line);
                    buf.push('\n');
                }
                let io_res = guard
                    .file
                    .as_mut()
                    .expect("WORM file present in flush guard")
                    .write_all(buf.as_bytes())
                    .and_then(|()| {
                        guard
                            .file
                            .as_mut()
                            .expect("WORM file present in flush guard")
                            .sync_data()
                    });

                q = self.mu.lock();
                q.file = guard.file.take();
                q.flushing = false;
                guard.completed = true;
                match io_res {
                    Ok(()) => {
                        q.synced_index =
                            Some(q.synced_index.map_or(batch_max, |prev| prev.max(batch_max)));
                    }
                    Err(e) => {
                        q.pending.clear();
                        q.last_err = Some((batch_min, e.to_string()));
                    }
                }
                self.cvar.notify_all();
                continue;
            }
            self.cvar.wait(&mut q);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum WormLockKey {
    Path(PathBuf),
    #[cfg(unix)]
    FileId {
        dev: u64,
        ino: u64,
    },
    #[cfg(windows)]
    FileId {
        volume: u32,
        index_high: u32,
        index_low: u32,
    },
}

#[cfg(unix)]
fn worm_file_id_from_file(file: &File) -> std::io::Result<Option<WormLockKey>> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata()?;
    Ok(Some(WormLockKey::FileId {
        dev: meta.dev(),
        ino: meta.ino(),
    }))
}

#[cfg(unix)]
fn worm_file_id_from_path(path: &Path) -> Option<WormLockKey> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path).ok()?;
    Some(WormLockKey::FileId {
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

#[cfg(windows)]
fn worm_file_id_from_file(file: &File) -> std::io::Result<Option<WormLockKey>> {
    let (volume, index_high, index_low) = windows_file_id(file)?;
    Ok(Some(WormLockKey::FileId {
        volume,
        index_high,
        index_low,
    }))
}

#[cfg(windows)]
fn worm_file_id_from_path(path: &Path) -> Option<WormLockKey> {
    let file = OpenOptions::new().read(true).open(path).ok()?;
    worm_file_id_from_file(&file).ok().flatten()
}

#[cfg(not(any(unix, windows)))]
fn worm_file_id_from_file(_file: &File) -> std::io::Result<Option<WormLockKey>> {
    Ok(None)
}

#[cfg(not(any(unix, windows)))]
fn worm_file_id_from_path(_path: &Path) -> Option<WormLockKey> {
    None
}

static OPEN_WORM_PATHS: LazyLock<Mutex<HashSet<WormLockKey>>> =
    LazyLock::new(|| Mutex::new(HashSet::new()));

struct WormPathGuard(Vec<WormLockKey>);

impl WormPathGuard {
    fn bind_file(&mut self, file: &File) -> BoltResult<()> {
        let Some(id_key) = worm_file_id_from_file(file)? else {
            return Ok(());
        };
        if self.0.contains(&id_key) {
            return Ok(());
        }
        let mut open = OPEN_WORM_PATHS.lock();
        if !open.insert(id_key.clone()) {
            return Err(BoltError::InvalidArgument(
                "WORM audit log file is already open in this process via another path".to_string(),
            ));
        }
        self.0.push(id_key);
        Ok(())
    }
}

impl Drop for WormPathGuard {
    fn drop(&mut self) {
        let mut open = OPEN_WORM_PATHS.lock();
        for key in &self.0 {
            open.remove(key);
        }
    }
}

fn acquire_worm_path_guard(path: &Path) -> BoltResult<WormPathGuard> {
    let canonical = canonicalize_path_best_effort(path)?;
    let path_key = WormLockKey::Path(canonical.clone());
    let file_id_key = worm_file_id_from_path(path);
    let mut open = OPEN_WORM_PATHS.lock();
    if open.contains(&path_key) || file_id_key.as_ref().is_some_and(|id| open.contains(id)) {
        return Err(BoltError::InvalidArgument(format!(
            "WORM audit log is already open in this process: {}",
            canonical.display()
        )));
    }
    let mut keys = Vec::with_capacity(2);
    open.insert(path_key.clone());
    keys.push(path_key);
    if let Some(id_key) = file_id_key {
        open.insert(id_key.clone());
        keys.push(id_key);
    }
    Ok(WormPathGuard(keys))
}

/// Append-only linear HMAC-SHA256 tamper-evident hash-chained audit trail with bounded
/// backpressure and a group-committed WORM NDJSON sink.
///
/// **Single-writer invariant**: a second writer on the same `worm_path`, in this or another
/// process, is rejected (see [`AuditConfig::worm_path`]).
///
/// Note: this is a linear hash chain (not a binary Merkle tree); the `MerkleAuditLog` type
/// name is retained for API compatibility.
pub struct MerkleAuditLog {
    hmac_template: HmacSha256,
    config: AuditConfig,
    /// Serializes checkpoint sealing (`checkpoint_lock -> state`) without blocking appends during KMS signing.
    checkpoint_lock: Mutex<()>,
    state: Mutex<AuditState>,
    worm: Option<WormCommitter>,
    // Declared after `worm` so the background committer flushes and closes the file
    // before the in-process canonical-path lock is released on drop.
    _worm_path_guard: Option<WormPathGuard>,
}

impl Drop for MerkleAuditLog {
    fn drop(&mut self) {
        // shortcut: hmac 0.12 lacks a zeroize feature; overwriting with a zero-keyed midstate
        // clears the live struct without unsafe, but cannot clear transient cloned HMAC states.
        if let Ok(zeroed) = HmacSha256::new_from_slice(&[0u8; 32]) {
            self.hmac_template = zeroed;
            std::hint::black_box(&self.hmac_template);
        }
    }
}

impl std::fmt::Debug for MerkleAuditLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.state.lock();
        f.debug_struct("MerkleAuditLog")
            .field("hmac_template", &"<redacted>")
            .field("buffered_entries", &state.entries.len())
            .field("next_index", &state.next_index)
            .field("fail_closed", &self.config.fail_closed)
            .field("worm_path", &self.config.worm_path)
            .finish()
    }
}

/// Borrowed view of [`AuditRecord`] for zero-clone audit appends when callers discard the entry.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct AuditRecordRef<'a, D: Serialize = &'a str> {
    pub timestamp_ms: u64,
    pub query_id: QueryId,
    pub tenant_id: TenantId,
    pub user: &'a str,
    pub action: &'a str,
    pub tables: &'a [String],
    pub columns: &'a [String],
    pub policy_decisions: &'a [D],
    pub sanitized_sql: Option<&'a str>,
    pub succeeded: bool,
}

impl MerkleAuditLog {
    /// Creates a new audit log with the provided 32-byte HMAC key.
    /// If `config.worm_path` already exists with prior entries, resumes from its verified tail.
    pub fn new(mut key: [u8; 32], config: AuditConfig) -> BoltResult<Self> {
        let zeroizing_key = Zeroizing::new(key);
        key.zeroize();
        Self::from_zeroizing_key(zeroizing_key, config)
    }

    fn from_zeroizing_key(key: Zeroizing<[u8; 32]>, config: AuditConfig) -> BoltResult<Self> {
        if config.max_buffered_entries == 0 && config.fail_closed {
            return Err(BoltError::InvalidArgument(
                "AuditConfig max_buffered_entries must be >= 1 when fail_closed is true"
                    .to_string(),
            ));
        }
        let hmac_template = HmacSha256::new_from_slice(key.as_slice())
            .map_err(|e| BoltError::Internal(format!("HMAC init error: {e}")))?;
        let mut next_index = 0u64;
        let mut last_hash_hex = GENESIS_HASH_HEX.to_string();

        let (worm_file, worm_path_guard) = match &config.worm_path {
            Some(path) => {
                if let Some(parent) = path.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                let mut guard = acquire_worm_path_guard(path)?;
                let (mut file, idx, prev, needs_newline) =
                    open_or_create_worm_file(path, &hmac_template, |p| {
                        worm_open_options().append(true).create_new(true).open(p)
                    })?;
                guard.bind_file(&file)?;
                next_index = idx;
                last_hash_hex = prev;
                if needs_newline {
                    file.write_all(b"\n")?;
                    file.sync_data()?;
                }
                (Some(file), Some(guard))
            }
            None => (None, None),
        };

        let last_hash = decode_hash_hex(&last_hash_hex)?;
        // `key` is zeroized on drop as soon as this function returns, keeping only the derived midstate.
        drop(key);

        Ok(Self {
            hmac_template,
            config,
            checkpoint_lock: Mutex::new(()),
            state: Mutex::new(AuditState {
                entries: VecDeque::new(),
                next_index,
                last_hash,
                last_hash_hex: last_hash_hex.clone(),
                durable_next_index: next_index,
                durable_last_hash_hex: last_hash_hex.clone(),
                anchor_index: next_index,
                anchor_prev_hash_hex: last_hash_hex,
                last_checkpointed_index: None,
            }),
            worm: worm_file.map(WormCommitter::new),
            _worm_path_guard: worm_path_guard,
        })
    }

    /// Creates a new audit log with a cryptographically random 32-byte HMAC key.
    pub fn with_random_key(config: AuditConfig) -> BoltResult<Self> {
        let mut key = Zeroizing::new([0u8; 32]);
        getrandom::fill(key.as_mut())
            .map_err(|e| BoltError::Internal(format!("RNG failure generating audit key: {e}")))?;
        Self::from_zeroizing_key(key, config)
    }

    /// Scrubs SQL literals if present using [`AuditConfig::sql_dialect`] and appends a structured
    /// [`AuditRecord`].
    pub fn append_record(&self, record: AuditRecord) -> BoltResult<AuditEntry> {
        self.append_scrubbed_inner(record, self.config.sql_dialect, true)
            .map(|entry| entry.expect("entry returned when requested"))
    }

    /// Like [`Self::append_record`], but skips cloning the stored [`AuditEntry`] on return.
    pub fn append_record_discard(&self, record: AuditRecord) -> BoltResult<()> {
        self.append_scrubbed_inner(record, self.config.sql_dialect, false)
            .map(|_| ())
    }

    /// Like [`Self::append_record_discard`], accepting borrowed strings to avoid caller allocations.
    pub fn append_record_ref_discard<D: Serialize>(
        &self,
        record: AuditRecordRef<'_, D>,
    ) -> BoltResult<()> {
        let scrubbed_sql = record
            .sanitized_sql
            .map(|sql| self.scrub_sql_for_dialect(sql, self.config.sql_dialect))
            .transpose()?;
        let scrubbed = AuditRecordRef {
            sanitized_sql: scrubbed_sql.as_deref(),
            ..record
        };
        let timestamp_ms = scrubbed.timestamp_ms;
        let payload_json = serde_json::to_string(&scrubbed)
            .map_err(|e| BoltError::Serialization(e.to_string()))?;
        self.append_payload_inner(timestamp_ms, payload_json, false)
            .map(|_| ())
    }

    /// Scrubs SQL literals if present using `dialect` rules and appends a structured
    /// [`AuditRecord`].
    pub fn append_record_with_dialect(
        &self,
        record: AuditRecord,
        dialect: SqlDialect,
    ) -> BoltResult<AuditEntry> {
        self.append_scrubbed_inner(record, Some(dialect), true)
            .map(|entry| entry.expect("entry returned when requested"))
    }

    fn scrub_sql_for_dialect(&self, sql: &str, dialect: Option<SqlDialect>) -> BoltResult<String> {
        if sql.len() > MAX_RAW_AUDIT_SQL_BYTES {
            return Err(BoltError::InvalidArgument(format!(
                "audit SQL exceeds MAX_RAW_AUDIT_SQL_BYTES ({MAX_RAW_AUDIT_SQL_BYTES})"
            )));
        }
        Ok(match dialect {
            Some(dialect) => scrub_sql_literals_with_dialect(sql, dialect),
            None => scrub_sql_literals_any_dialect(sql),
        })
    }

    fn append_scrubbed_inner(
        &self,
        mut record: AuditRecord,
        dialect: Option<SqlDialect>,
        return_entry: bool,
    ) -> BoltResult<Option<AuditEntry>> {
        if let Some(sql) = record.sanitized_sql.take() {
            record.sanitized_sql = Some(self.scrub_sql_for_dialect(&sql, dialect)?);
        }
        let timestamp_ms = record.timestamp_ms;
        let payload_json =
            serde_json::to_string(&record).map_err(|e| BoltError::Serialization(e.to_string()))?;
        self.append_payload_inner(timestamp_ms, payload_json, return_entry)
    }

    /// Appends a pre-serialized canonical JSON payload to the hash chain.
    ///
    /// Checks whether fail-closed backpressure or a poisoned WORM sink would reject the next
    /// append, without mutating audit state.
    pub fn ensure_append_capacity(&self) -> BoltResult<()> {
        if !self.config.fail_closed {
            return Ok(());
        }
        {
            let state = self.state.lock();
            let front_evictable = self.worm.is_some()
                && state.entries.front().is_some_and(|e| {
                    state
                        .last_checkpointed_index
                        .is_some_and(|cp| e.index <= cp)
                });
            if state.entries.len() >= self.config.max_buffered_entries && !front_evictable {
                return Err(BoltError::SecurityViolation(
                    "audit log buffer full: fail-closed backpressure rejected event".to_string(),
                ));
            }
        }
        if let Some(worm) = &self.worm {
            if let Some((_, ref msg)) = worm.mu.lock().last_err {
                return Err(BoltError::Io(std::io::Error::other(msg.clone())));
            }
        }
        Ok(())
    }

    /// When the buffer is full and `fail_closed` is set, the event is rejected unless the oldest
    /// entry is both in the WORM file and sealed (see [`Self::seal_checkpoint_before_evict`]).
    pub fn append_payload(
        &self,
        timestamp_ms: u64,
        payload_json: String,
    ) -> BoltResult<AuditEntry> {
        self.append_payload_inner(timestamp_ms, payload_json, true)
            .map(|entry| entry.expect("entry returned when requested"))
    }

    fn append_payload_inner(
        &self,
        timestamp_ms: u64,
        payload_json: String,
        return_entry: bool,
    ) -> BoltResult<Option<AuditEntry>> {
        let mut state = self.state.lock();

        // A sealed entry (sealing requires durability) is already on disk in the WORM file, so it
        // may be evicted; otherwise a long-lived log would reject every event once full.
        let front_evictable = self.worm.is_some()
            && state.entries.front().is_some_and(|e| {
                state
                    .last_checkpointed_index
                    .is_some_and(|cp| e.index <= cp)
            });
        if state.entries.len() >= self.config.max_buffered_entries
            && self.config.fail_closed
            && !front_evictable
        {
            return Err(BoltError::SecurityViolation(
                "audit log buffer full: fail-closed backpressure rejected event".to_string(),
            ));
        }

        let prev_hash_hex = state.last_hash_hex.clone();
        let prev_hash = state.last_hash;
        let index = state.next_index;
        let next_index = index
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("audit log index overflow".into()))?;
        let hash_bytes = compute_entry_hash_with_template(
            &self.hmac_template,
            index,
            &prev_hash,
            timestamp_ms,
            &payload_json,
        );
        let hash_hex = hex::encode(hash_bytes);
        let entry = AuditEntry {
            index,
            prev_hash_hex,
            timestamp_ms,
            payload_json,
            hash_hex,
        };

        // Enqueue serialized WORM line while holding `state` so disk order matches chain index
        // order, then release `state` before group-committing `write_all` + `sync_data()`.
        // Evict only after enqueue succeeds so a poisoned WORM sink cannot drain buffered entries.
        if let Some(worm) = &self.worm {
            let line = serde_json::to_string(&entry)
                .map_err(|e| BoltError::Serialization(e.to_string()))?;
            if line.len() >= MAX_AUDIT_LINE_BYTES {
                return Err(BoltError::InvalidArgument(format!(
                    "audit entry exceeds MAX_AUDIT_LINE_BYTES ({MAX_AUDIT_LINE_BYTES})"
                )));
            }
            worm.enqueue(index, line)?;
        }

        let evicted = if state.entries.len() >= self.config.max_buffered_entries {
            let prev_anchor_index = state.anchor_index;
            let prev_anchor_hash = state.anchor_prev_hash_hex.clone();
            state.entries.pop_front().map(|ev| {
                state.anchor_index = ev.index + 1;
                state.anchor_prev_hash_hex.clone_from(&ev.hash_hex);
                (prev_anchor_index, prev_anchor_hash, ev)
            })
        } else {
            None
        };

        state.next_index = next_index;
        state.last_hash = hash_bytes;
        state.last_hash_hex.clone_from(&entry.hash_hex);
        if self.worm.is_none() {
            state.durable_next_index = next_index;
            state.durable_last_hash_hex.clone_from(&entry.hash_hex);
        }
        let returned_entry = if self.config.max_buffered_entries > 0 {
            let ret = return_entry.then(|| entry.clone());
            state.entries.push_back(entry);
            ret
        } else {
            return_entry.then_some(entry)
        };
        drop(state);

        if let Some(worm) = &self.worm {
            match worm.wait_synced(index) {
                Ok(()) => {
                    let mut state = self.state.lock();
                    if next_index > state.durable_next_index {
                        state.durable_next_index = next_index;
                        state.durable_last_hash_hex = hex::encode(hash_bytes);
                    }
                }
                Err((err_from, err)) => {
                    let mut state = self.state.lock();
                    let mut rollback_to: Option<(u64, String)> = None;
                    while state.entries.back().is_some_and(|e| e.index >= err_from) {
                        if let Some(popped) = state.entries.pop_back() {
                            rollback_to = Some((popped.index, popped.prev_hash_hex));
                        }
                    }
                    if index == err_from && state.next_index > err_from {
                        state.next_index = err_from;
                        state.last_hash = prev_hash;
                        state.last_hash_hex = hex::encode(prev_hash);
                    } else if let Some((idx, prev_h)) = rollback_to {
                        if idx < state.next_index {
                            state.next_index = idx;
                            state.last_hash = decode_hash_hex(&prev_h)?;
                            state.last_hash_hex = prev_h;
                        }
                    } else if state.next_index > index {
                        state.next_index = index;
                        state.last_hash = prev_hash;
                        state.last_hash_hex = hex::encode(prev_hash);
                    }
                    if let Some((prev_idx, prev_h, ev)) = evicted {
                        // Never restore an evicted entry that itself failed to persist (`>= err_from`)
                        // or skip over a newer evicted entry into an empty buffer (would create a gap).
                        if ev.index < err_from
                            && ((state.anchor_index == ev.index + 1
                                && state
                                    .entries
                                    .front()
                                    .is_none_or(|f| f.index == ev.index + 1))
                                || (state.entries.is_empty()
                                    && state.anchor_index >= err_from
                                    && ev.index + 1 == err_from))
                        {
                            state.entries.push_front(ev);
                            state.anchor_index = prev_idx;
                            state.anchor_prev_hash_hex = prev_h;
                        }
                    }
                    // Guard against an uncommitted evicted entry leaving `anchor_index` past `next_index`.
                    let s = &mut *state;
                    if s.entries.is_empty() && s.anchor_index > s.next_index {
                        s.anchor_index = s.next_index;
                        s.anchor_prev_hash_hex.clone_from(&s.last_hash_hex);
                    }
                    return Err(err);
                }
            }
        }

        Ok(returned_entry)
    }

    /// Verifies the integrity of all durably committed buffered entries in the hash chain
    /// iteratively under lock (zero entry cloning).
    pub fn verify_chain(&self) -> BoltResult<()> {
        let state = self.state.lock();
        let durable_next = state.durable_next_index;
        let mut expected_index = state.anchor_index;
        let mut expected_prev: &str = &state.anchor_prev_hash_hex;

        for entry in state.entries.iter().take_while(|e| e.index < durable_next) {
            verify_single_entry_with_template(
                &self.hmac_template,
                entry,
                expected_index,
                expected_prev,
            )?;
            expected_prev = &entry.hash_hex;
            expected_index = expected_index
                .checked_add(1)
                .ok_or_else(|| BoltError::Internal("audit log index overflow".into()))?;
        }
        Ok(())
    }

    /// Verifies an append-only WORM NDJSON file from the genesis hash onward in O(1) memory.
    pub fn verify_worm_file(&self, path: &Path) -> BoltResult<usize> {
        let file = File::open(path)?;
        let (_, _, count) = verify_worm_reader(&self.hmac_template, &mut BufReader::new(file))?;
        Ok(count)
    }

    /// Returns the most recent durably committed chain hash (or [`GENESIS_HASH_HEX`] if empty).
    pub fn latest_root_hex(&self) -> String {
        self.state.lock().durable_last_hash_hex.clone()
    }

    /// Returns a snapshot of currently buffered durably committed audit entries.
    pub fn entries(&self) -> Vec<AuditEntry> {
        let state = self.state.lock();
        let durable_next = state.durable_next_index;
        state
            .entries
            .iter()
            .take_while(|e| e.index < durable_next)
            .cloned()
            .collect()
    }

    /// Returns the number of currently buffered durably committed entries, in O(1).
    pub fn len(&self) -> usize {
        self.state.lock().buffered_from(0)
    }

    /// Returns true if no durably committed entries are currently buffered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns, in O(1), how many buffered entries [`Self::seal_checkpoint_before_evict`] would
    /// seal now. In a fail-closed WORM log these cannot be evicted, so seal well before this
    /// reaches [`Self::capacity`].
    pub fn unsealed_len(&self) -> usize {
        let state = self.state.lock();
        let first_unsealed = state
            .last_checkpointed_index
            .map_or(0, |cp| cp.saturating_add(1));
        state.buffered_from(first_unsealed)
    }

    /// Returns the buffer capacity ([`AuditConfig::max_buffered_entries`]).
    pub fn capacity(&self) -> usize {
        self.config.max_buffered_entries
    }

    /// Returns whether the audit log is configured for fail-closed backpressure.
    pub fn is_fail_closed(&self) -> bool {
        self.config.fail_closed
    }

    /// Computes a domain-separated binary SHA-256 Merkle tree over all currently buffered
    /// durably committed entries' hashes, signs the `tree_size`-bound root via
    /// `kms.sign_audit_root`, and returns the checkpoint with per-entry inclusion proofs.
    pub fn seal_checkpoint(
        &self,
        kms: &dyn KeyManagementProvider,
        kek_id: &str,
    ) -> BoltResult<(MerkleCheckpoint, Vec<MerkleInclusionProof>)> {
        let _cp_guard = self.checkpoint_lock.lock();
        let entries: Vec<(u64, [u8; 32])> = {
            let state = self.state.lock();
            let durable_next = state.durable_next_index;
            state
                .entries
                .iter()
                .take_while(|e| e.index < durable_next)
                .map(|e| Ok((e.index, decode_hash_hex(&e.hash_hex)?)))
                .collect::<BoltResult<Vec<_>>>()?
        };
        if entries.is_empty() {
            return Err(BoltError::InvalidArgument(
                "cannot seal Merkle checkpoint over empty audit log".to_string(),
            ));
        }
        self.seal_entries(&entries, kms, kek_id)
    }

    /// Seals only the active uncheckpointed durably committed buffered entries (index strictly
    /// greater than the last sealed checkpoint) prior to buffer eviction. Returns `Ok(None)` when
    /// there are no uncheckpointed durable entries to seal.
    pub fn seal_checkpoint_before_evict(
        &self,
        kms: &dyn KeyManagementProvider,
        kek_id: &str,
    ) -> BoltResult<Option<(MerkleCheckpoint, Vec<MerkleInclusionProof>)>> {
        let _cp_guard = self.checkpoint_lock.lock();
        let entries: Vec<(u64, [u8; 32])> = {
            let state = self.state.lock();
            let durable_next = state.durable_next_index;
            let last_cp = state.last_checkpointed_index;
            state
                .entries
                .iter()
                .take_while(|e| e.index < durable_next)
                .filter(|e| last_cp.is_none_or(|last| e.index > last))
                .map(|e| Ok((e.index, decode_hash_hex(&e.hash_hex)?)))
                .collect::<BoltResult<Vec<_>>>()?
        };
        if entries.is_empty() {
            return Ok(None);
        }
        self.seal_entries(&entries, kms, kek_id).map(Some)
    }

    fn seal_entries(
        &self,
        entries: &[(u64, [u8; 32])],
        kms: &dyn KeyManagementProvider,
        kek_id: &str,
    ) -> BoltResult<(MerkleCheckpoint, Vec<MerkleInclusionProof>)> {
        let start_index = entries.first().expect("non-empty").0;
        let end_index = entries.last().expect("non-empty").0;
        let tree_size = entries.len() as u64;

        let mut levels: Vec<Vec<[u8; 32]>> = Vec::new();
        let leaves: Vec<[u8; 32]> = entries.iter().map(|(_, h)| hash_merkle_leaf(h)).collect();
        levels.push(leaves);

        while levels.last().expect("at least one level").len() > 1 {
            let prev = levels.last().expect("non-empty");
            let mut next = Vec::with_capacity(prev.len().div_ceil(2));
            let mut i = 0;
            while i < prev.len() {
                let left = &prev[i];
                let right = if i + 1 < prev.len() {
                    &prev[i + 1]
                } else {
                    left
                };
                next.push(hash_merkle_node(left, right));
                i += 2;
            }
            levels.push(next);
        }

        let raw_root = &levels.last().expect("root level")[0];
        let root_hex = hex::encode(hash_merkle_root(raw_root, tree_size));
        let signing_payload =
            checkpoint_signing_payload(start_index, end_index, tree_size, &root_hex);
        let kms_signature = kms.sign_audit_root(kek_id, &signing_payload)?;

        let depth = levels.len() - 1;
        let mut proofs = Vec::with_capacity(entries.len());
        for (leaf_pos, (entry_index, raw_hash)) in entries.iter().enumerate() {
            let mut siblings = Vec::with_capacity(depth);
            let mut idx = leaf_pos;
            for level in &levels[..depth] {
                let is_right_sibling = idx % 2 == 0;
                let sib_idx = if is_right_sibling {
                    (idx + 1).min(level.len() - 1)
                } else {
                    idx - 1
                };
                siblings.push((is_right_sibling, hex::encode(level[sib_idx])));
                idx /= 2;
            }
            proofs.push(MerkleInclusionProof {
                entry_index: *entry_index,
                tree_size,
                leaf_position: leaf_pos as u64,
                leaf_hash_hex: hex::encode(raw_hash),
                siblings,
            });
        }

        let mut state = self.state.lock();
        state.last_checkpointed_index = Some(
            state
                .last_checkpointed_index
                .map_or(end_index, |prev| prev.max(end_index)),
        );
        drop(state);

        let checkpoint = MerkleCheckpoint {
            start_index,
            end_index,
            tree_size,
            root_hex,
            kms_key_id: kek_id.to_string(),
            kms_signature,
        };
        Ok((checkpoint, proofs))
    }
}

fn canonicalize_path_best_effort(path: &Path) -> std::io::Result<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Ok(canon);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for comp in abs.components() {
        match comp {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if matches!(
                    normalized.components().next_back(),
                    Some(std::path::Component::Normal(_))
                ) {
                    normalized.pop();
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    let mut suffix = Vec::new();
    let mut cur = normalized.as_path();
    loop {
        if let Ok(canon) = std::fs::canonicalize(cur) {
            let mut out = canon;
            for comp in suffix.into_iter().rev() {
                out.push(comp);
            }
            return Ok(out);
        }
        match (cur.file_name(), cur.parent()) {
            (Some(name), Some(parent)) if parent != cur => {
                suffix.push(name.to_os_string());
                cur = parent;
            }
            _ => return Ok(normalized),
        }
    }
}

/// Maximum bytes read per WORM NDJSON line during tail recovery, reopen, and verification (including trailing `\n`).
pub const MAX_AUDIT_LINE_BYTES: usize = 1024 * 1024;
/// Maximum raw SQL byte length accepted by [`MerkleAuditLog::append_record`] and
/// [`MerkleAuditLog::append_record_with_dialect`] before literal scrubbing allocates a buffer.
///
/// Set to `4 * MAX_AUDIT_LINE_BYTES` (4 MiB) so queries with large literals that shrink below
/// `MAX_AUDIT_LINE_BYTES` after scrubbing still succeed while bounding pre-scrub allocation.
pub const MAX_RAW_AUDIT_SQL_BYTES: usize = 4 * MAX_AUDIT_LINE_BYTES;
const QUARANTINE_COPY_CHUNK_BYTES: usize = 64 * 1024;

fn is_blank_worm_line(line: &str) -> bool {
    line.trim().is_empty()
}

/// Open options for a WORM writer. On Windows the share mode itself is the lock: other handles may
/// read, but not write, rename, or delete, while this one is open.
fn worm_open_options() -> OpenOptions {
    #[allow(unused_mut)]
    let mut opts = OpenOptions::new();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        opts.share_mode(FILE_SHARE_READ);
    }
    opts
}

/// Takes the exclusive writer lock, which the OS releases when the file is closed or the process
/// dies. Must be held before reading the tail: a writer resuming from a stale tail forks the chain.
// shortcut: `File::try_lock` needs Rust 1.89; use it once the MSRV (1.85) allows.
#[cfg(unix)]
fn lock_worm_file(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }
    // SAFETY: `file` keeps the descriptor open for the duration of the call.
    if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(unix))]
fn lock_worm_file(_file: &File) -> std::io::Result<()> {
    Ok(())
}

fn worm_lock_error(err: std::io::Error, path: &Path) -> BoltError {
    #[cfg(windows)]
    let locked = err.raw_os_error() == Some(32); // ERROR_SHARING_VIOLATION
    #[cfg(not(windows))]
    let locked = err.kind() == std::io::ErrorKind::WouldBlock;
    if locked {
        BoltError::InvalidArgument(format!(
            "WORM audit log is already open in another process: {}",
            path.display()
        ))
    } else {
        err.into()
    }
}

fn open_or_create_worm_file<F>(
    path: &Path,
    hmac_template: &HmacSha256,
    mut create_new: F,
) -> BoltResult<(File, u64, String, bool)>
where
    F: FnMut(&Path) -> std::io::Result<File>,
{
    const MAX_WORM_OPEN_RETRIES: usize = 16;
    for _ in 0..MAX_WORM_OPEN_RETRIES {
        match worm_open_options().read(true).append(true).open(path) {
            Ok(mut existing) => {
                lock_worm_file(&existing).map_err(|e| worm_lock_error(e, path))?;
                let mut needs_newline = false;
                let file_len = existing.metadata()?.len();
                if file_len > 0 {
                    existing.seek(SeekFrom::End(-1))?;
                    let mut last_byte = [0u8; 1];
                    existing.read_exact(&mut last_byte)?;
                    needs_newline = last_byte[0] != b'\n';
                    existing.seek(SeekFrom::Start(0))?;
                }
                let (idx, prev, _) =
                    verify_worm_reader(hmac_template, &mut BufReader::new(&mut existing))?;
                return Ok((existing, idx, prev, needs_newline));
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => match create_new(path) {
                Ok(created) => {
                    lock_worm_file(&created).map_err(|e| worm_lock_error(e, path))?;
                    #[cfg(unix)]
                    sync_parent_dir(path)?;
                    return Ok((created, 0, GENESIS_HASH_HEX.to_string(), false));
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(worm_lock_error(e, path)),
            },
            Err(e) => return Err(worm_lock_error(e, path)),
        }
    }
    Err(BoltError::Io(std::io::Error::other(format!(
        "exceeded retry limit ({MAX_WORM_OPEN_RETRIES}) opening WORM audit log {}",
        path.display()
    ))))
}

fn verify_worm_reader(
    hmac_template: &HmacSha256,
    reader: &mut impl BufRead,
) -> BoltResult<(u64, String, usize)> {
    let mut line_buf = Vec::new();
    let mut expected_index = 0u64;
    let mut expected_prev = GENESIS_HASH_HEX.to_string();
    let mut count = 0usize;
    while read_bounded_worm_line(reader, &mut line_buf)? {
        let line = std::str::from_utf8(&line_buf)
            .map_err(|e| BoltError::Serialization(format!("invalid WORM audit UTF-8: {e}")))?;
        if is_blank_worm_line(line) {
            continue;
        }
        let entry: AuditEntry = serde_json::from_str(line)
            .map_err(|e| BoltError::Serialization(format!("invalid WORM audit line: {e}")))?;
        verify_single_entry_with_template(hmac_template, &entry, expected_index, &expected_prev)?;
        expected_index = entry
            .index
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("audit log index overflow".into()))?;
        expected_prev = entry.hash_hex;
        count += 1;
    }
    Ok((expected_index, expected_prev, count))
}

fn read_bounded_worm_line(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> BoltResult<bool> {
    buf.clear();
    let read = reader
        .by_ref()
        .take(MAX_AUDIT_LINE_BYTES as u64 + 1)
        .read_until(b'\n', buf)?;
    if read == 0 {
        return Ok(false);
    }
    if read > MAX_AUDIT_LINE_BYTES {
        return Err(BoltError::Serialization(format!(
            "audit line exceeds MAX_AUDIT_LINE_BYTES ({MAX_AUDIT_LINE_BYTES})"
        )));
    }
    Ok(true)
}

#[cfg(unix)]
fn sync_parent_dir(path: &Path) -> std::io::Result<()> {
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    File::open(parent)?.sync_all()
}

fn skip_to_newline(reader: &mut impl BufRead) -> std::io::Result<u64> {
    let mut skipped = 0u64;
    loop {
        let chunk = match reader.fill_buf() {
            Ok(c) => c,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if chunk.is_empty() {
            return Ok(skipped);
        }
        if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
            let n = pos + 1;
            reader.consume(n);
            return Ok(skipped + n as u64);
        }
        let len = chunk.len();
        reader.consume(len);
        skipped += len as u64;
    }
}

#[cfg(windows)]
fn windows_file_id(file: &File) -> std::io::Result<(u32, u32, u32)> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct ByHandleFileInformation {
        dw_file_attributes: u32,
        ft_creation_time: FileTime,
        ft_last_access_time: FileTime,
        ft_last_write_time: FileTime,
        dw_volume_serial_number: u32,
        n_file_size_high: u32,
        n_file_size_low: u32,
        n_number_of_links: u32,
        n_file_index_high: u32,
        n_file_index_low: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let mut info = ByHandleFileInformation::default();
    // SAFETY: `file` owns a valid Windows handle for the duration of this call, and `info`
    // is a properly aligned `#[repr(C)]` output buffer matching `BY_HANDLE_FILE_INFORMATION`.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((
        info.dw_volume_serial_number,
        info.n_file_index_high,
        info.n_file_index_low,
    ))
}

/// Quarantines a syntactically torn trailing JSON line from a WORM NDJSON file into
/// `quarantine_path` and truncates `path` to the last clean line boundary.
///
/// Returns the number of bytes quarantined (`0` if the tail is clean, without creating
/// `quarantine_path`). Fails loudly with [`BoltError::Serialization`] and leaves both
/// files untouched if any mid-file line is corrupt. Callers must still verify the HMAC
/// chain via [`MerkleAuditLog::new`] or [`MerkleAuditLog::verify_worm_file`].
pub fn recover_truncated_tail(path: &Path, quarantine_path: &Path) -> BoltResult<usize> {
    let canon_path = canonicalize_path_best_effort(path)?;
    let canon_quarantine = canonicalize_path_best_effort(quarantine_path)?;
    if canon_path == canon_quarantine {
        return Err(BoltError::InvalidArgument(
            "quarantine_path must differ from audit log path".to_string(),
        ));
    }
    // Share the in-process single-writer registry so recovery cannot truncate a live audit log
    // or race against a concurrent recovery on the same path.
    let mut worm_guard = acquire_worm_path_guard(path)?;

    let mut file = worm_open_options()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| worm_lock_error(e, path))?;
    lock_worm_file(&file).map_err(|e| worm_lock_error(e, path))?;
    worm_guard.bind_file(&file)?;
    #[cfg(unix)]
    if let Ok(q_meta) = std::fs::metadata(quarantine_path) {
        use std::os::unix::fs::MetadataExt;
        let f_meta = file.metadata()?;
        if f_meta.dev() == q_meta.dev() && f_meta.ino() == q_meta.ino() {
            return Err(BoltError::InvalidArgument(
                "quarantine_path must not alias audit log file".to_string(),
            ));
        }
    }
    #[cfg(windows)]
    if let Ok(q_file) = OpenOptions::new().read(true).open(quarantine_path) {
        if windows_file_id(&file)? == windows_file_id(&q_file)? {
            return Err(BoltError::InvalidArgument(
                "quarantine_path must not alias audit log file".to_string(),
            ));
        }
    }
    let mut reader = BufReader::new(&mut file);
    let mut buf = Vec::new();
    let mut offset = 0u64;
    let mut pending_corrupt: Option<(u64, String)> = None;
    let line_limit = MAX_AUDIT_LINE_BYTES as u64 + 1;

    loop {
        buf.clear();
        let line_start = offset;
        let read = reader
            .by_ref()
            .take(line_limit)
            .read_until(b'\n', &mut buf)?;
        if read == 0 {
            break;
        }
        offset += read as u64;
        if read > MAX_AUDIT_LINE_BYTES {
            if buf.last() != Some(&b'\n') {
                offset += skip_to_newline(&mut reader)?;
            }
            if let Some((_, prev_msg)) = pending_corrupt {
                return Err(BoltError::Serialization(format!(
                    "mid-file corruption detected in WORM audit log: {prev_msg}"
                )));
            }
            pending_corrupt = Some((
                line_start,
                format!("audit line exceeds MAX_AUDIT_LINE_BYTES ({MAX_AUDIT_LINE_BYTES})"),
            ));
            continue;
        }
        if std::str::from_utf8(&buf).is_ok_and(is_blank_worm_line) {
            continue;
        }
        // Lightweight borrowing validator avoids allocating unescaped `String`s per line.
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        #[allow(dead_code)]
        struct AuditEntryRef<'a> {
            index: u64,
            #[serde(borrow)]
            prev_hash_hex: std::borrow::Cow<'a, str>,
            timestamp_ms: u64,
            #[serde(borrow)]
            payload_json: std::borrow::Cow<'a, str>,
            #[serde(borrow)]
            hash_hex: std::borrow::Cow<'a, str>,
        }
        let parsed = std::str::from_utf8(&buf)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<AuditEntryRef<'_>>(s).map_err(|e| e.to_string()));
        match parsed {
            Ok(_) => {
                if let Some((_, msg)) = pending_corrupt {
                    return Err(BoltError::Serialization(format!(
                        "mid-file corruption detected in WORM audit log: {msg}"
                    )));
                }
            }
            Err(msg) => {
                if let Some((_, prev_msg)) = pending_corrupt {
                    return Err(BoltError::Serialization(format!(
                        "mid-file corruption detected in WORM audit log: {prev_msg}"
                    )));
                }
                pending_corrupt = Some((line_start, msg));
            }
        }
    }
    drop(reader);

    let Some((truncate_offset, _)) = pending_corrupt else {
        return Ok(0);
    };

    file.seek(SeekFrom::Start(truncate_offset))?;

    if let Some(parent) = quarantine_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let quarantined = quarantine_tail_to_path(&mut file, quarantine_path)?;

    file.set_len(truncate_offset)?;
    file.sync_data()?;
    usize::try_from(quarantined)
        .map_err(|_| BoltError::Internal("quarantined byte count exceeds usize".to_string()))
}

fn quarantine_tail_to_path<R: Read>(src: &mut R, quarantine_path: &Path) -> BoltResult<u64> {
    let mut sidecar = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(quarantine_path)?;
    let copy_result = (|| -> BoltResult<u64> {
        let mut chunk = vec![0u8; QUARANTINE_COPY_CHUNK_BYTES];
        let mut quarantined: u64 = 0;
        loop {
            let n = match src.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            sidecar.write_all(&chunk[..n])?;
            quarantined = quarantined.checked_add(n as u64).ok_or_else(|| {
                BoltError::Internal("quarantined byte count overflow".to_string())
            })?;
        }
        sidecar.sync_data()?;
        #[cfg(unix)]
        sync_parent_dir(quarantine_path)?;
        Ok(quarantined)
    })();
    if copy_result.is_err() {
        drop(sidecar);
        let _ = std::fs::remove_file(quarantine_path);
    }
    copy_result
}

fn hash_merkle_leaf(entry_hash: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x00]);
    hasher.update(entry_hash);
    hasher.finalize().into()
}

fn hash_merkle_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x01]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

fn hash_merkle_root(raw_root: &[u8; 32], tree_size: u64) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([0x02]);
    hasher.update(tree_size.to_be_bytes());
    hasher.update(raw_root);
    hasher.finalize().into()
}

/// Verifies a domain-separated binary SHA-256 [`MerkleInclusionProof`] against
/// `expected_root_hex`, enforcing exact `tree_size`, `leaf_position`, tree depth, and
/// odd-tail duplication rules (mitigating CVE-2012-2459).
///
/// This helper does **not** bind `proof.entry_index` to a checkpoint range; callers verifying
/// a proof against a [`MerkleCheckpoint`] should use [`verify_inclusion_proof_against_checkpoint`].
pub fn verify_inclusion_proof(proof: &MerkleInclusionProof, expected_root_hex: &str) -> bool {
    if proof.tree_size == 0 || proof.leaf_position >= proof.tree_size {
        return false;
    }
    let mut expected_depth = 0usize;
    let mut width = proof.tree_size;
    while width > 1 {
        width = width.div_ceil(2);
        expected_depth += 1;
    }
    if proof.siblings.len() != expected_depth {
        return false;
    }
    let Ok(leaf_bytes) = decode_hash_hex(&proof.leaf_hash_hex) else {
        return false;
    };
    let Ok(expected_root) = decode_hash_hex(expected_root_hex) else {
        return false;
    };

    let mut current = hash_merkle_leaf(&leaf_bytes);
    let mut idx = proof.leaf_position;
    let mut level_len = proof.tree_size;
    for (is_right_sibling, sib_hex) in &proof.siblings {
        if *is_right_sibling != (idx % 2 == 0) {
            return false;
        }
        let Ok(sib) = decode_hash_hex(sib_hex) else {
            return false;
        };
        if level_len % 2 == 1 && idx + 1 == level_len && sib != current {
            return false;
        }
        current = if *is_right_sibling {
            hash_merkle_node(&current, &sib)
        } else {
            hash_merkle_node(&sib, &current)
        };
        idx /= 2;
        level_len = level_len.div_ceil(2);
    }
    let rooted = hash_merkle_root(&current, proof.tree_size);
    rooted.ct_eq(&expected_root).unwrap_u8() == 1
}

/// Verifies a [`MerkleInclusionProof`] against a [`MerkleCheckpoint`], binding
/// `proof.tree_size == checkpoint.tree_size`,
/// `checkpoint.end_index - checkpoint.start_index + 1 == checkpoint.tree_size`,
/// `proof.entry_index == checkpoint.start_index + proof.leaf_position`, and
/// `proof.entry_index <= checkpoint.end_index` in addition to the Merkle root check.
///
/// Callers must verify `checkpoint.kms_signature` against a trusted KMS key separately.
pub fn verify_inclusion_proof_against_checkpoint(
    proof: &MerkleInclusionProof,
    checkpoint: &MerkleCheckpoint,
) -> bool {
    if proof.tree_size != checkpoint.tree_size {
        return false;
    }
    if checkpoint
        .end_index
        .checked_sub(checkpoint.start_index)
        .and_then(|d| d.checked_add(1))
        != Some(checkpoint.tree_size)
    {
        return false;
    }
    let Some(expected_index) = checkpoint.start_index.checked_add(proof.leaf_position) else {
        return false;
    };
    if proof.entry_index != expected_index || proof.entry_index > checkpoint.end_index {
        return false;
    }
    verify_inclusion_proof(proof, &checkpoint.root_hex)
}

fn decode_hash_hex(hash_hex: &str) -> BoltResult<[u8; 32]> {
    if hash_hex.len() != 64 {
        return Err(BoltError::SecurityViolation(
            "invalid 32-byte hash hex: expected 64 hex characters".into(),
        ));
    }
    if hash_hex.bytes().any(|b| matches!(b, b'A'..=b'F')) {
        return Err(BoltError::SecurityViolation(
            "invalid 32-byte hash hex: expected canonical lowercase hex".into(),
        ));
    }
    let mut out = [0u8; 32];
    hex::decode_to_slice(hash_hex, &mut out)
        .map_err(|e| BoltError::SecurityViolation(format!("invalid 32-byte hash hex: {e}")))?;
    Ok(out)
}

fn compute_entry_hash_with_template(
    template: &HmacSha256,
    index: u64,
    prev_hash: &[u8; 32],
    timestamp_ms: u64,
    payload_json: &str,
) -> [u8; 32] {
    let mut mac = template.clone();
    mac.update(&index.to_be_bytes());
    mac.update(prev_hash);
    mac.update(&timestamp_ms.to_be_bytes());
    mac.update(payload_json.as_bytes());
    mac.finalize().into_bytes().into()
}

/// Computes `HMAC-SHA256(key, index_be || prev_hash_raw || timestamp_ms_be || canonical_payload)`.
pub fn compute_entry_hash(
    key: &[u8; 32],
    index: u64,
    prev_hash_hex: &str,
    timestamp_ms: u64,
    payload_json: &str,
) -> BoltResult<String> {
    let prev_bytes = decode_hash_hex(prev_hash_hex)?;
    let template = HmacSha256::new_from_slice(key)
        .map_err(|e| BoltError::Internal(format!("HMAC init error: {e}")))?;
    Ok(hex::encode(compute_entry_hash_with_template(
        &template,
        index,
        &prev_bytes,
        timestamp_ms,
        payload_json,
    )))
}

/// Verifies a slice of audit entries starting from index 0 and [`GENESIS_HASH_HEX`].
pub fn verify_entries(key: &[u8; 32], entries: &[AuditEntry]) -> BoltResult<()> {
    let template = HmacSha256::new_from_slice(key)
        .map_err(|e| BoltError::Internal(format!("HMAC init error: {e}")))?;
    verify_entries_with_template(&template, entries, 0, GENESIS_HASH_HEX)
}

fn verify_single_entry_with_template(
    template: &HmacSha256,
    entry: &AuditEntry,
    expected_index: u64,
    expected_prev: &str,
) -> BoltResult<()> {
    if entry.index != expected_index {
        return Err(BoltError::SecurityViolation(format!(
            "audit chain index gap: expected {expected_index}, got {}",
            entry.index
        )));
    }
    if entry
        .prev_hash_hex
        .as_bytes()
        .ct_eq(expected_prev.as_bytes())
        .unwrap_u8()
        != 1
    {
        return Err(BoltError::SecurityViolation(format!(
            "audit chain broken link at index {}",
            entry.index
        )));
    }

    let prev_bytes = decode_hash_hex(&entry.prev_hash_hex)?;
    let computed_bytes = compute_entry_hash_with_template(
        template,
        entry.index,
        &prev_bytes,
        entry.timestamp_ms,
        &entry.payload_json,
    );
    let mut computed_hex = [0u8; 64];
    hex::encode_to_slice(computed_bytes, &mut computed_hex)
        .expect("32-byte digest encodes to 64 hex bytes");
    if entry.hash_hex.as_bytes().ct_eq(&computed_hex).unwrap_u8() != 1 {
        return Err(BoltError::SecurityViolation(format!(
            "audit chain hash mismatch at index {}",
            entry.index
        )));
    }
    Ok(())
}

fn verify_entries_with_template(
    template: &HmacSha256,
    entries: &[AuditEntry],
    mut expected_index: u64,
    initial_prev: &str,
) -> BoltResult<()> {
    let mut expected_prev = initial_prev;

    for entry in entries {
        verify_single_entry_with_template(template, entry, expected_index, expected_prev)?;
        expected_prev = &entry.hash_hex;
        expected_index = expected_index
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("audit log index overflow".into()))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worm_io_failure_rolls_back_in_memory_state_and_rejects_further_enqueues() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("fail_worm.ndjson");
        let key = [0x55u8; 32];
        let log = MerkleAuditLog::new(
            key,
            AuditConfig {
                max_buffered_entries: 16,
                fail_closed: true,
                worm_path: Some(worm_path.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("audit log init");

        let e0 = log.append_payload(1, "{\"ok\":true}".into()).expect("e0");
        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);

        // Replace WORM handle with a read-only File so the next flush fails with an OS I/O error.
        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
        }

        let err = log
            .append_payload(2, "{\"ok\":false}".into())
            .expect_err("write to read-only handle must fail");
        assert!(matches!(err, BoltError::Io(_)));

        // No phantom entry left in memory; state matches durable disk tail.
        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        assert_eq!(log.state.lock().next_index, 1);
        log.verify_chain().expect("in-memory chain remains valid");
        assert_eq!(log.verify_worm_file(&worm_path).expect("disk valid"), 1);

        // Subsequent append is rejected immediately before pushing to pending or mutating state.
        let err2 = log
            .append_payload(3, "{\"after_poison\":true}".into())
            .expect_err("poisoned committer must reject immediately");
        assert!(matches!(err2, BoltError::Io(_)));
        assert_eq!(log.len(), 1);
        assert!(log
            .worm
            .as_ref()
            .expect("worm")
            .mu
            .lock()
            .pending
            .is_empty());
    }

    #[test]
    fn poisoned_worm_does_not_drain_buffer_when_not_fail_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("no_drain_worm.ndjson");
        let key = [0x66u8; 32];
        let log = MerkleAuditLog::new(
            key,
            AuditConfig {
                max_buffered_entries: 1,
                fail_closed: false,
                worm_path: Some(worm_path.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("audit log init");

        let e0 = log.append_payload(1, "{\"ok\":true}".into()).expect("e0");
        assert_eq!(log.len(), 1);

        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
        }

        let err1 = log
            .append_payload(2, "{\"fail\":1}".into())
            .expect_err("write to read-only handle must fail");
        assert!(matches!(err1, BoltError::Io(_)));

        let err2 = log
            .append_payload(3, "{\"fail\":2}".into())
            .expect_err("poisoned committer must reject immediately");
        assert!(matches!(err2, BoltError::Io(_)));

        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        let state = log.state.lock();
        assert_eq!(state.anchor_index, 0);
        assert_eq!(state.next_index, 1);
        drop(state);
        log.verify_chain().expect("in-memory chain remains valid");
        assert_eq!(log.verify_worm_file(&worm_path).expect("disk valid"), 1);
    }

    #[test]
    fn concurrent_eviction_worm_failure_never_retains_uncommitted_entry() {
        use std::sync::Arc;

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("concurrent_evict_worm.ndjson");
        let key = [0x77u8; 32];
        let log = Arc::new(
            MerkleAuditLog::new(
                key,
                AuditConfig {
                    max_buffered_entries: 1,
                    fail_closed: false,
                    worm_path: Some(worm_path.clone()),
                    ..AuditConfig::default()
                },
            )
            .expect("audit log init"),
        );

        let e0 = log.append_payload(1, "{\"ok\":0}".into()).expect("e0");

        // Hold `flushing = true` and swap in a read-only handle so both concurrent threads
        // enqueue and evict into the same failing batch (`err_from = 1`).
        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
            q.flushing = true;
        }

        let l1 = Arc::clone(&log);
        let t1 = std::thread::spawn(move || l1.append_payload(2, "{\"fail\":1}".into()));
        let l2 = Arc::clone(&log);
        let t2 = std::thread::spawn(move || l2.append_payload(3, "{\"fail\":2}".into()));

        // Wait until both threads have enqueued into `pending` (two entries pending).
        loop {
            let pending_len = log.worm.as_ref().expect("worm").mu.lock().pending.len();
            if pending_len == 2 {
                break;
            }
            std::thread::yield_now();
        }

        // Release the flush gate so one thread flushes both pending entries and hits the I/O error.
        {
            let worm = log.worm.as_ref().expect("worm");
            let mut q = worm.mu.lock();
            q.flushing = false;
            worm.cvar.notify_all();
        }

        assert!(matches!(t1.join().unwrap(), Err(BoltError::Io(_))));
        assert!(matches!(t2.join().unwrap(), Err(BoltError::Io(_))));

        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        let state = log.state.lock();
        assert_eq!(state.anchor_index, 0);
        assert_eq!(state.next_index, 1);
        assert_eq!(state.entries.front().map(|e| e.index), Some(0));
        drop(state);
        log.verify_chain().expect("in-memory chain remains valid");
        assert_eq!(log.verify_worm_file(&worm_path).expect("disk valid"), 1);
    }

    #[test]
    fn merkle_checkpoint_and_inclusion_proofs_verify_and_reject_tampering() {
        use crate::kms::LocalHsmKmsProvider;

        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("audit-kek-1", [0xAAu8; 32])
            .expect("provision");

        let log = MerkleAuditLog::new([0x44u8; 32], AuditConfig::default()).expect("log");
        assert!(matches!(
            log.seal_checkpoint(&kms, "audit-kek-1"),
            Err(BoltError::InvalidArgument(_))
        ));

        // Single-entry checkpoint.
        log.append_payload(100, "{\"e\":0}".into()).unwrap();
        let (cp1, proofs1) = log.seal_checkpoint(&kms, "audit-kek-1").expect("seal 1");
        assert_eq!(cp1.start_index, 0);
        assert_eq!(cp1.end_index, 0);
        assert_eq!(proofs1.len(), 1);
        assert!(verify_inclusion_proof(&proofs1[0], &cp1.root_hex));
        kms.verify_audit_root_signature("audit-kek-1", &cp1.signing_payload(), &cp1.kms_signature)
            .expect("kms sig 1 valid");

        // Odd multi-entry checkpoint (5 entries).
        for i in 1..5u64 {
            log.append_payload(100 + i, format!("{{\"e\":{i}}}"))
                .unwrap();
        }
        let (cp5, proofs5) = log.seal_checkpoint(&kms, "audit-kek-1").expect("seal 5");
        assert_eq!(cp5.start_index, 0);
        assert_eq!(cp5.end_index, 4);
        assert_eq!(proofs5.len(), 5);
        kms.verify_audit_root_signature("audit-kek-1", &cp5.signing_payload(), &cp5.kms_signature)
            .expect("kms sig 5 valid");

        // Tampering start_index or end_index must invalidate the KMS checkpoint signature.
        let mut tampered_start = cp5.clone();
        tampered_start.start_index = 1;
        assert!(matches!(
            kms.verify_audit_root_signature(
                "audit-kek-1",
                &tampered_start.signing_payload(),
                &tampered_start.kms_signature,
            ),
            Err(BoltError::SecurityViolation(_))
        ));
        let mut tampered_end = cp5.clone();
        tampered_end.end_index = 5;
        assert!(matches!(
            kms.verify_audit_root_signature(
                "audit-kek-1",
                &tampered_end.signing_payload(),
                &tampered_end.kms_signature,
            ),
            Err(BoltError::SecurityViolation(_))
        ));

        for (i, proof) in proofs5.iter().enumerate() {
            assert_eq!(proof.entry_index, i as u64);
            assert!(
                verify_inclusion_proof(proof, &cp5.root_hex),
                "proof {i} must verify"
            );
        }

        // Tampered leaf hash fails verification.
        let mut bad_leaf = proofs5[2].clone();
        bad_leaf.leaf_hash_hex = GENESIS_HASH_HEX.to_string();
        assert!(!verify_inclusion_proof(&bad_leaf, &cp5.root_hex));

        // Tampered sibling hash fails verification.
        let mut bad_sib = proofs5[2].clone();
        bad_sib.siblings[0].1 = GENESIS_HASH_HEX.to_string();
        assert!(!verify_inclusion_proof(&bad_sib, &cp5.root_hex));

        // Wrong expected root fails verification.
        assert!(!verify_inclusion_proof(&proofs5[0], GENESIS_HASH_HEX));
    }

    #[test]
    fn out_of_order_rollback_does_not_skip_evicted_predecessor() {
        use std::sync::Arc;

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("ooo_rollback.ndjson");
        let key = [0x88u8; 32];
        let log = Arc::new(
            MerkleAuditLog::new(
                key,
                AuditConfig {
                    max_buffered_entries: 2,
                    fail_closed: false,
                    worm_path: Some(worm_path.clone()),
                    ..AuditConfig::default()
                },
            )
            .expect("audit log init"),
        );

        let e0 = log.append_payload(1, "{\"ok\":0}".into()).expect("e0");
        let e1 = log.append_payload(2, "{\"ok\":1}".into()).expect("e1");

        // Force both concurrent appends (e2 evicting e0, e3 evicting e1) into the same failing batch.
        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
            q.flushing = true;
        }

        let l1 = Arc::clone(&log);
        let t1 = std::thread::spawn(move || l1.append_payload(3, "{\"fail\":2}".into()));
        let l2 = Arc::clone(&log);
        let t2 = std::thread::spawn(move || l2.append_payload(4, "{\"fail\":3}".into()));

        loop {
            if log.worm.as_ref().expect("worm").mu.lock().pending.len() == 2 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let worm = log.worm.as_ref().expect("worm");
            let mut q = worm.mu.lock();
            q.flushing = false;
            worm.cvar.notify_all();
        }

        assert!(matches!(t1.join().unwrap(), Err(BoltError::Io(_))));
        assert!(matches!(t2.join().unwrap(), Err(BoltError::Io(_))));

        // Regardless of thread rollback scheduling order, buffer must remain contiguous with no gap
        // between anchor_index and next_index (either [e0, e1] or [e1], never [e0]).
        let state = log.state.lock();
        assert_eq!(state.next_index, 2);
        assert_eq!(state.last_hash_hex, e1.hash_hex);
        let indices: Vec<u64> = state.entries.iter().map(|e| e.index).collect();
        assert!(
            indices == vec![0, 1] || indices == vec![1],
            "unexpected non-contiguous buffer after rollback: {indices:?}"
        );
        if indices == vec![0, 1] {
            assert_eq!(state.anchor_index, 0);
            assert_eq!(state.entries[0].hash_hex, e0.hash_hex);
        } else {
            assert_eq!(state.anchor_index, 1);
            assert_eq!(state.anchor_prev_hash_hex, e0.hash_hex);
        }
        drop(state);
        log.verify_chain().expect("in-memory chain remains valid");
        assert_eq!(log.verify_worm_file(&worm_path).expect("disk valid"), 2);
    }

    #[test]
    fn verify_entries_rejects_u64_max_index_overflow() {
        let key = [0x12u8; 32];
        let template = HmacSha256::new_from_slice(&key).expect("hmac");
        let prev = [0u8; 32];
        let h0 = hex::encode(compute_entry_hash_with_template(
            &template,
            u64::MAX,
            &prev,
            1,
            "{}",
        ));
        let e0 = AuditEntry {
            index: u64::MAX,
            prev_hash_hex: GENESIS_HASH_HEX.to_string(),
            timestamp_ms: 1,
            payload_json: "{}".to_string(),
            hash_hex: h0,
        };
        let err = verify_entries_with_template(&template, &[e0], u64::MAX, GENESIS_HASH_HEX)
            .expect_err("u64::MAX overflow must return error");
        assert!(matches!(err, BoltError::Internal(_)));
    }

    #[test]
    fn decode_hash_hex_reports_generic_32_byte_hash_error() {
        let err = decode_hash_hex("not-hex!").expect_err("invalid hex must fail");
        assert!(
            err.to_string().contains("invalid 32-byte hash hex"),
            "unexpected error: {err}"
        );
        let err_len = decode_hash_hex("deadbeef").expect_err("short hex must fail");
        assert!(
            err_len.to_string().contains("invalid 32-byte hash hex"),
            "unexpected error: {err_len}"
        );
    }

    #[test]
    fn scrub_sql_literals_with_dialect_handles_mysql_rules() {
        let sql = "SELECT `col1`, `ssn` FROM `users` WHERE pw = 'O\\'Brien' AND nick = \"sec\\\"ret\" # don't leak alice@corp.com\nAND note = /* a /* b */ 'leak' AND pin = 42";
        let scrubbed = scrub_sql_literals_with_dialect(sql, SqlDialect::MySql);
        assert!(scrubbed.contains("`col1`"));
        assert!(scrubbed.contains("`ssn`"));
        assert!(scrubbed.contains("`users`"));
        assert!(scrubbed.contains("pw = $1"));
        assert!(scrubbed.contains("nick = $2"));
        assert!(scrubbed.contains("# [REDACTED]\n"));
        assert!(scrubbed.contains("note = /* [REDACTED] */ $3"));
        assert!(scrubbed.contains("pin = $4"));
        for secret in ["Brien", "ret", "alice@corp.com", "leak", "42"] {
            assert!(!scrubbed.contains(secret), "leaked {secret} in {scrubbed}");
        }

        // Standard dialect keeps double-quoted identifiers and nested block comments.
        let std_sql = "SELECT \"col1\" FROM t WHERE a = 'x' /* outer /* inner */ still comment */";
        assert_eq!(
            scrub_sql_literals(std_sql),
            scrub_sql_literals_with_dialect(std_sql, SqlDialect::Standard)
        );
        assert_eq!(
            scrub_sql_literals(std_sql),
            "SELECT \"col1\" FROM t WHERE a = $1 /* [REDACTED] */"
        );
    }

    #[test]
    fn seal_checkpoint_before_evict_seals_only_uncheckpointed_range() {
        use crate::kms::LocalHsmKmsProvider;

        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("cp-kek", [0xBBu8; 32])
            .expect("provision");
        let log = MerkleAuditLog::new([0x33u8; 32], AuditConfig::default()).expect("log");

        // Empty log -> None.
        assert!(log
            .seal_checkpoint_before_evict(&kms, "cp-kek")
            .expect("empty")
            .is_none());

        for i in 0..3u64 {
            log.append_payload(i + 1, format!("{{\"i\":{i}}}")).unwrap();
        }
        let (cp1, proofs1) = log
            .seal_checkpoint_before_evict(&kms, "cp-kek")
            .expect("seal 0..=2")
            .expect("some checkpoint");
        assert_eq!(cp1.start_index, 0);
        assert_eq!(cp1.end_index, 2);
        assert_eq!(proofs1.len(), 3);
        assert!(verify_inclusion_proof(&proofs1[0], &cp1.root_hex));
        kms.verify_audit_root_signature("cp-kek", &cp1.signing_payload(), &cp1.kms_signature)
            .expect("sig valid");

        // No new entries -> None.
        assert!(log
            .seal_checkpoint_before_evict(&kms, "cp-kek")
            .expect("repeat")
            .is_none());

        // New entries 3..=4 -> failed KMS sign must NOT advance checkpoint cursor.
        for i in 3..5u64 {
            log.append_payload(i + 1, format!("{{\"i\":{i}}}")).unwrap();
        }
        assert!(log
            .seal_checkpoint_before_evict(&kms, "missing-kek")
            .is_err());

        let (cp2, proofs2) = log
            .seal_checkpoint_before_evict(&kms, "cp-kek")
            .expect("retry seal 3..=4")
            .expect("some checkpoint");
        assert_eq!(cp2.start_index, 3);
        assert_eq!(cp2.end_index, 4);
        assert_eq!(proofs2.len(), 2);
        assert!(verify_inclusion_proof(&proofs2[1], &cp2.root_hex));

        // Full seal_checkpoint also marks buffered entries as checkpointed.
        log.append_payload(6, "{\"i\":5}".into()).unwrap();
        let (cp_all, _) = log.seal_checkpoint(&kms, "cp-kek").expect("seal all");
        assert_eq!(cp_all.end_index, 5);
        assert!(log
            .seal_checkpoint_before_evict(&kms, "cp-kek")
            .expect("after full seal")
            .is_none());
    }

    #[test]
    fn fail_closed_worm_log_accepts_events_again_after_checkpoint() {
        use crate::kms::LocalHsmKmsProvider;

        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("cp-kek", [0xBBu8; 32])
            .expect("provision");
        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("sealed_evict.ndjson");
        let new_log = |worm_path| {
            MerkleAuditLog::new(
                [0x34u8; 32],
                AuditConfig {
                    max_buffered_entries: 2,
                    fail_closed: true,
                    worm_path,
                    ..AuditConfig::default()
                },
            )
            .expect("log")
        };

        let log = new_log(Some(worm_path.clone()));
        for round in 0..3u64 {
            for i in 0..2u64 {
                log.append_payload(i, format!("{{\"r\":{round}}}"))
                    .expect("sealed entries must free buffer space");
            }
            // Full of unsealed entries: still fail closed.
            assert!(log.append_payload(9, "{}".into()).is_err());
            let (cp, _) = log
                .seal_checkpoint_before_evict(&kms, "cp-kek")
                .expect("seal")
                .expect("some");
            assert_eq!((cp.start_index, cp.end_index), (round * 2, round * 2 + 1));
        }
        log.verify_chain().expect("chain valid after eviction");
        assert_eq!(log.verify_worm_file(&worm_path).expect("worm valid"), 6);

        // Without a WORM sink the buffer is the only copy, so sealing must not allow eviction.
        let mem = new_log(None);
        mem.append_payload(1, "{}".into()).unwrap();
        mem.append_payload(2, "{}".into()).unwrap();
        mem.seal_checkpoint(&kms, "cp-kek").expect("seal");
        assert!(mem.append_payload(3, "{}".into()).is_err());
    }

    #[test]
    fn recover_truncated_tail_quarantines_torn_line_and_rejects_mid_file_corruption() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("worm.ndjson");
        let quarantine = dir.path().join("worm.torn.ndjson");
        let key = [0x44u8; 32];

        {
            let log = MerkleAuditLog::new(
                key,
                AuditConfig {
                    worm_path: Some(worm.clone()),
                    ..AuditConfig::default()
                },
            )
            .unwrap();
            log.append_payload(1, "{\"e\":0}".into()).unwrap();
            log.append_payload(2, "{\"e\":1}".into()).unwrap();
        }

        // Clean file -> 0 bytes quarantined, no sidecar created.
        assert_eq!(recover_truncated_tail(&worm, &quarantine).unwrap(), 0);
        assert!(!quarantine.exists());

        // Append a torn trailing JSON line (no newline, half-written).
        let original = std::fs::read_to_string(&worm).unwrap();
        let torn = r#"{"index":2,"prev_hash_hex":"00"#;
        std::fs::write(&worm, format!("{original}{torn}")).unwrap();

        let recovered_bytes = recover_truncated_tail(&worm, &quarantine).expect("recover tail");
        assert_eq!(recovered_bytes, torn.len());
        assert_eq!(std::fs::read_to_string(&quarantine).unwrap(), torn);

        // Reopen and append entry 2 cleanly.
        let resumed = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("resume after tail recovery");
        let e2 = resumed.append_payload(3, "{\"e\":2}".into()).unwrap();
        assert_eq!(e2.index, 2);
        assert_eq!(resumed.verify_worm_file(&worm).unwrap(), 3);

        // Mid-file corruption must fail loudly without modifying either file.
        let mid_worm = dir.path().join("mid.ndjson");
        let mid_q = dir.path().join("mid.torn.ndjson");
        let lines: Vec<&str> = original.lines().collect();
        let corrupted = format!("{}\n{{NOT_JSON\n{}\n", lines[0], lines[1]);
        std::fs::write(&mid_worm, &corrupted).unwrap();
        let err = recover_truncated_tail(&mid_worm, &mid_q)
            .expect_err("mid-file corruption must fail loudly");
        assert!(matches!(err, BoltError::Serialization(_)));
        assert_eq!(std::fs::read_to_string(&mid_worm).unwrap(), corrupted);
        assert!(!mid_q.exists());
    }

    #[test]
    fn cached_hmac_template_matches_reference_chain_rejects_tampering_and_redacts_debug() {
        let key = [0x3cu8; 32];
        let key_hex = hex::encode(key);
        let log = MerkleAuditLog::new(key, AuditConfig::default()).expect("audit log");

        let dbg = format!("{log:?}");
        assert!(
            dbg.contains("<redacted>"),
            "expected redacted marker in {dbg}"
        );
        assert!(
            !dbg.contains(&key_hex),
            "raw key hex leaked in Debug output: {dbg}"
        );

        let payloads = [
            (1000u64, r#"{"op":"select","rows":10}"#),
            (1001u64, r#"{"op":"insert","rows":1}"#),
            (1002u64, r#"{"op":"update","rows":3}"#),
            (1003u64, r#"{"op":"delete","rows":0}"#),
            (1004u64, r#"{"op":"grant","role":"analyst"}"#),
        ];

        let mut expected_prev_hex = GENESIS_HASH_HEX.to_string();
        let mut expected_prev_bytes = [0u8; 32];
        for (idx, (ts, payload)) in payloads.iter().enumerate() {
            let entry = log
                .append_payload(*ts, (*payload).to_string())
                .expect("append");

            // Independent reference HMAC-SHA256 from scratch.
            let mut ref_mac = HmacSha256::new_from_slice(&key).expect("ref hmac");
            ref_mac.update(&(idx as u64).to_be_bytes());
            ref_mac.update(&expected_prev_bytes);
            ref_mac.update(&ts.to_be_bytes());
            ref_mac.update(payload.as_bytes());
            let ref_bytes: [u8; 32] = ref_mac.finalize().into_bytes().into();
            let ref_hex = hex::encode(ref_bytes);

            assert_eq!(entry.index, idx as u64);
            assert_eq!(entry.prev_hash_hex, expected_prev_hex);
            assert_eq!(entry.hash_hex, ref_hex, "hash mismatch at index {idx}");

            expected_prev_bytes = ref_bytes;
            expected_prev_hex = ref_hex;
        }

        assert_eq!(log.latest_root_hex(), expected_prev_hex);
        log.verify_chain().expect("valid cached-template chain");

        // Tampering with payload, prev_hash_hex, or hash_hex (including uppercase hex) fails.
        {
            let mut state = log.state.lock();
            state.entries[2].payload_json.push(' ');
        }
        assert!(matches!(
            log.verify_chain(),
            Err(BoltError::SecurityViolation(_))
        ));
        {
            let mut state = log.state.lock();
            state.entries[2].payload_json.pop();
            state.entries[2].hash_hex = state.entries[2].hash_hex.to_ascii_uppercase();
        }
        assert!(matches!(
            log.verify_chain(),
            Err(BoltError::SecurityViolation(_))
        ));
        {
            let mut state = log.state.lock();
            state.entries[2].hash_hex = state.entries[2].hash_hex.to_ascii_lowercase();
        }
        log.verify_chain().expect("restored chain valid");
    }

    #[test]
    fn concurrent_worm_failure_never_exposes_or_signs_uncommitted_entry() {
        use crate::kms::LocalHsmKmsProvider;
        use std::sync::Arc;

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("watermark_fail.ndjson");
        let log = Arc::new(
            MerkleAuditLog::new(
                [0x45u8; 32],
                AuditConfig {
                    max_buffered_entries: 16,
                    fail_closed: true,
                    worm_path: Some(worm_path.clone()),
                    ..AuditConfig::default()
                },
            )
            .expect("audit log init"),
        );
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("wm-kek", [0xCCu8; 32])
            .expect("provision");

        let e0 = log.append_payload(1, "{\"ok\":0}".into()).expect("e0");

        // Block flushing with a read-only handle so e1 stays uncommitted while the reader observes.
        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
            q.flushing = true;
        }

        let writer_log = Arc::clone(&log);
        let writer =
            std::thread::spawn(move || writer_log.append_payload(2, "{\"uncommitted\":1}".into()));

        // Wait until e1 has been appended into `state.entries` and enqueued in WORM `pending`.
        loop {
            if log.worm.as_ref().expect("worm").mu.lock().pending.len() == 1 {
                break;
            }
            std::thread::yield_now();
        }

        // Uncommitted e1 MUST be invisible to every read/verify/seal API.
        assert_eq!(log.len(), 1);
        assert_eq!(log.entries().len(), 1);
        assert_eq!(log.entries()[0].index, 0);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        log.verify_chain().expect("durable chain valid");
        let (cp, proofs) = log.seal_checkpoint(&kms, "wm-kek").expect("seal durable");
        assert_eq!(cp.start_index, 0);
        assert_eq!(cp.end_index, 0);
        assert_eq!(cp.tree_size, 1);
        assert_eq!(proofs.len(), 1);
        assert!(verify_inclusion_proof(&proofs[0], &cp.root_hex));

        // Release flush gate; writer fails and rolls back e1.
        {
            let worm = log.worm.as_ref().expect("worm");
            let mut q = worm.mu.lock();
            q.flushing = false;
            worm.cvar.notify_all();
        }
        assert!(matches!(writer.join().unwrap(), Err(BoltError::Io(_))));
        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        log.verify_chain()
            .expect("chain remains valid after rollback");
        assert_eq!(log.verify_worm_file(&worm_path).unwrap(), 1);
    }

    #[test]
    fn merkle_domain_separation_and_tree_size_reject_duplicate_tail_collision() {
        use crate::kms::LocalHsmKmsProvider;

        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("ds-kek", [0xDDu8; 32])
            .expect("provision");
        let log = MerkleAuditLog::new([0x51u8; 32], AuditConfig::default()).expect("log");

        let a = [0x11u8; 32];
        let b = [0x22u8; 32];
        let c = [0x33u8; 32];

        // CVE-2012-2459: [A, B, C] and [A, B, C, C] must produce distinct roots.
        let (cp3, proofs3) = log
            .seal_entries(&[(0, a), (1, b), (2, c)], &kms, "ds-kek")
            .expect("seal 3");
        let (cp4, proofs4) = log
            .seal_entries(&[(0, a), (1, b), (2, c), (3, c)], &kms, "ds-kek")
            .expect("seal 4");
        assert_eq!(cp3.tree_size, 3);
        assert_eq!(cp4.tree_size, 4);
        assert_ne!(cp3.root_hex, cp4.root_hex);

        for p in &proofs3 {
            assert!(verify_inclusion_proof(p, &cp3.root_hex));
            assert!(!verify_inclusion_proof(p, &cp4.root_hex));
        }
        for p in &proofs4 {
            assert!(verify_inclusion_proof(p, &cp4.root_hex));
            assert!(!verify_inclusion_proof(p, &cp3.root_hex));
        }

        // Forged leaf_position and forged tree_size must fail verification.
        let mut wrong_pos = proofs3[2].clone();
        wrong_pos.leaf_position = 3;
        assert!(!verify_inclusion_proof(&wrong_pos, &cp3.root_hex));

        let mut wrong_size = proofs3[0].clone();
        wrong_size.tree_size = 4;
        assert!(!verify_inclusion_proof(&wrong_size, &cp3.root_hex));

        // Domain separation: leaf hash (0x00 || a) != raw internal node (0x01 || l || r).
        let unprefixed_single_root = hex::encode(hash_merkle_root(&a, 1));
        let (cp1, _) = log.seal_entries(&[(0, a)], &kms, "ds-kek").expect("seal 1");
        assert_ne!(cp1.root_hex, unprefixed_single_root);

        // Unpaired odd-tail sibling mismatch fails closed.
        let mut bad_dup_sib = proofs3[2].clone();
        bad_dup_sib.siblings[0].1 = hex::encode(b);
        assert!(!verify_inclusion_proof(&bad_dup_sib, &cp3.root_hex));
    }

    #[test]
    fn recover_truncated_tail_rejects_same_path_without_touching_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("worm.ndjson");
        let torn = r#"{"index":0,"prev_hash_hex":"00"#;
        std::fs::write(&worm, torn).unwrap();

        let dot_alias = dir.path().join(".").join("worm.ndjson");
        let parent_alias = dir
            .path()
            .join("nonexistent_sub")
            .join("..")
            .join("worm.ndjson");
        for same in [&worm, &dot_alias, &parent_alias] {
            let err = recover_truncated_tail(&worm, same)
                .expect_err("identical path and quarantine_path must be rejected");
            assert!(matches!(err, BoltError::InvalidArgument(_)));
            assert_eq!(
                std::fs::read_to_string(&worm).unwrap(),
                torn,
                "audit log must remain untouched on same-path rejection"
            );
        }
    }

    #[test]
    fn scrub_sql_literals_handles_negative_radix_and_unterminated_quoted_idents() {
        assert_eq!(
            scrub_sql_literals("SELECT -0xDEADBEEF, -0b1010_0101, -0o755, -.5"),
            "SELECT $1, $2, $3, $4"
        );
        for leaked in ["DEADBEEF", "1010", "755"] {
            let out = scrub_sql_literals("SELECT -0xDEADBEEF, -0b1010_0101, -0o755");
            assert!(!out.contains(leaked), "leaked {leaked} in {out}");
        }

        // Unterminated double-quoted identifier (Standard) must fail closed instead of leaking tail.
        let std_unterm =
            scrub_sql_literals("SELECT \"unclosed FROM t WHERE ssn = '123-45-6789' AND pin = 42");
        assert_eq!(std_unterm, "SELECT \"[REDACTED]");
        assert!(!std_unterm.contains("123-45-6789"));
        assert!(!std_unterm.contains("42"));

        // Unterminated backtick identifier (MySQL) must fail closed instead of leaking tail.
        let mysql_unterm = scrub_sql_literals_with_dialect(
            "SELECT `unclosed WHERE pw = 'super_secret'",
            SqlDialect::MySql,
        );
        assert_eq!(mysql_unterm, "SELECT `[REDACTED]");
        assert!(!mysql_unterm.contains("super_secret"));
    }

    #[test]
    fn evicted_uncommitted_entry_rollback_resets_anchor_to_genesis() {
        use std::sync::Arc;

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("evict_uncommitted.ndjson");
        let log = Arc::new(
            MerkleAuditLog::new(
                [0x61u8; 32],
                AuditConfig {
                    max_buffered_entries: 1,
                    fail_closed: false,
                    worm_path: Some(worm_path.clone()),
                    ..AuditConfig::default()
                },
            )
            .expect("audit log init"),
        );

        // Hold flushing gate with a read-only handle so e0 (index 0) and e1 (index 1, evicting e0)
        // both enter the same failing batch (`err_from = 0`).
        {
            let ro = File::open(&worm_path).expect("open read-only");
            let mut q = log.worm.as_ref().expect("worm").mu.lock();
            q.file = Some(ro);
            q.flushing = true;
        }

        let l1 = Arc::clone(&log);
        let t1 = std::thread::spawn(move || l1.append_payload(1, "{\"e\":0}".into()));
        let l2 = Arc::clone(&log);
        let t2 = std::thread::spawn(move || l2.append_payload(2, "{\"e\":1}".into()));

        loop {
            if log.worm.as_ref().expect("worm").mu.lock().pending.len() == 2 {
                break;
            }
            std::thread::yield_now();
        }
        {
            let worm = log.worm.as_ref().expect("worm");
            let mut q = worm.mu.lock();
            q.flushing = false;
            worm.cvar.notify_all();
        }

        assert!(matches!(t1.join().unwrap(), Err(BoltError::Io(_))));
        assert!(matches!(t2.join().unwrap(), Err(BoltError::Io(_))));

        let state = log.state.lock();
        assert!(state.entries.is_empty());
        assert_eq!(state.next_index, 0);
        assert_eq!(state.anchor_index, 0);
        assert_eq!(state.anchor_prev_hash_hex, GENESIS_HASH_HEX);
        assert_eq!(state.last_hash_hex, GENESIS_HASH_HEX);
        drop(state);
        log.verify_chain().expect("empty chain remains valid");
    }

    #[test]
    fn decode_hash_hex_rejects_uppercase_hex() {
        let lower = "ab".repeat(32);
        assert!(decode_hash_hex(&lower).is_ok());

        let upper = "AB".repeat(32);
        let err = decode_hash_hex(&upper).expect_err("uppercase hex must fail");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("lowercase"));

        let mut mixed = lower;
        mixed.replace_range(0..1, "A");
        assert!(matches!(
            decode_hash_hex(&mixed),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn recover_truncated_tail_rejects_hardlinked_quarantine_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("audit.ndjson");
        let hardlink = dir.path().join("audit_link.ndjson");
        std::fs::write(&worm, b"{\"torn\":").expect("write worm");
        std::fs::hard_link(&worm, &hardlink).expect("hardlink");

        let err = recover_truncated_tail(&worm, &hardlink)
            .expect_err("hardlinked quarantine must be rejected");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(std::fs::read(&worm).unwrap(), b"{\"torn\":");
    }

    #[cfg(windows)]
    #[test]
    fn recover_truncated_tail_rejects_hardlinked_quarantine_path_windows() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("audit.ndjson");
        let hardlink = dir.path().join("audit_link.ndjson");
        std::fs::write(&worm, b"{\"torn\":").expect("write worm");
        std::fs::hard_link(&worm, &hardlink).expect("hardlink");

        let err = recover_truncated_tail(&worm, &hardlink)
            .expect_err("hardlinked quarantine must be rejected");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(std::fs::read(&worm).unwrap(), b"{\"torn\":");
    }

    #[test]
    fn recover_truncated_tail_streams_oversized_tail_and_rejects_mid_file_oversized_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("oversized.ndjson");
        let quarantine = dir.path().join("oversized.torn.ndjson");
        let key = [0x44u8; 32];

        {
            let log = MerkleAuditLog::new(
                key,
                AuditConfig {
                    worm_path: Some(worm.clone()),
                    ..AuditConfig::default()
                },
            )
            .unwrap();
            log.append_payload(1, "{\"e\":0}".into()).unwrap();
        }
        let valid_prefix = std::fs::read(&worm).unwrap();

        // Append an oversized newline-less tail (larger than MAX_AUDIT_LINE_BYTES + copy chunk).
        let oversized_len = MAX_AUDIT_LINE_BYTES + 128 * 1024;
        {
            let mut f = OpenOptions::new().append(true).open(&worm).unwrap();
            f.write_all(&vec![b'x'; oversized_len]).unwrap();
        }
        let recovered = recover_truncated_tail(&worm, &quarantine).expect("recover oversized tail");
        assert_eq!(recovered, oversized_len);
        assert_eq!(
            std::fs::metadata(&quarantine).unwrap().len(),
            oversized_len as u64
        );
        assert_eq!(std::fs::read(&worm).unwrap(), valid_prefix);

        // Mid-file oversized line followed by a valid entry must fail loudly without modifying files.
        let mid_worm = dir.path().join("mid_oversized.ndjson");
        let mid_q = dir.path().join("mid_oversized.torn.ndjson");
        {
            let mut f = File::create(&mid_worm).unwrap();
            f.write_all(&vec![b'y'; MAX_AUDIT_LINE_BYTES + 16]).unwrap();
            f.write_all(b"\n").unwrap();
            f.write_all(&valid_prefix).unwrap();
        }
        let err = recover_truncated_tail(&mid_worm, &mid_q)
            .expect_err("mid-file oversized line must fail loudly");
        assert!(matches!(err, BoltError::Serialization(_)));
        assert!(!mid_q.exists());
        assert_eq!(
            std::fs::metadata(&mid_worm).unwrap().len(),
            (MAX_AUDIT_LINE_BYTES + 16 + 1 + valid_prefix.len()) as u64
        );
    }

    #[test]
    fn worm_bounded_lines_reject_oversized_append_reopen_and_verify() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("bounded.ndjson");
        let key = [0x91u8; 32];

        let log = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("init");
        let e0 = log.append_payload(1, "{\"ok\":true}".into()).expect("e0");

        // Oversized entry is rejected before mutating state or writing to disk.
        let huge_payload = "x".repeat(MAX_AUDIT_LINE_BYTES);
        let err = log
            .append_payload(2, huge_payload)
            .expect_err("oversized entry must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(log.len(), 1);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        assert_eq!(log.verify_worm_file(&worm).expect("disk valid"), 1);

        // Appending an oversized raw line causes both verify_worm_file and reopen to fail closed.
        drop(log); // The open log holds the file's writer lock.
        let reader = MerkleAuditLog::new(key, AuditConfig::default()).expect("reader");
        {
            let mut f = OpenOptions::new().append(true).open(&worm).unwrap();
            f.write_all(&vec![b'z'; MAX_AUDIT_LINE_BYTES + 1]).unwrap();
        }
        assert!(matches!(
            reader.verify_worm_file(&worm),
            Err(BoltError::Serialization(_))
        ));
        assert!(matches!(
            MerkleAuditLog::new(
                key,
                AuditConfig {
                    worm_path: Some(worm),
                    ..AuditConfig::default()
                },
            ),
            Err(BoltError::Serialization(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn unix_sync_parent_dir_handles_nested_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("new_worm.ndjson");
        File::create(&file).expect("create");
        sync_parent_dir(&file).expect("sync parent dir");
    }

    #[test]
    fn recover_truncated_tail_refuses_to_overwrite_existing_quarantine_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("worm.ndjson");
        let quarantine = dir.path().join("worm.torn.ndjson");
        let torn = r#"{"index":0,"prev_hash_hex":"00"#;
        std::fs::write(&worm, torn).unwrap();
        std::fs::write(&quarantine, b"prior-forensic-evidence").unwrap();

        let err = recover_truncated_tail(&worm, &quarantine)
            .expect_err("must not overwrite existing quarantine file");
        assert!(matches!(err, BoltError::Io(_)));
        assert_eq!(
            std::fs::read(&quarantine).unwrap(),
            b"prior-forensic-evidence"
        );
        assert_eq!(std::fs::read_to_string(&worm).unwrap(), torn);
    }

    #[test]
    fn recover_truncated_tail_matches_verify_worm_on_unicode_blank_line() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("nbsp.ndjson");
        let quarantine = dir.path().join("nbsp.torn.ndjson");
        let key = [0x44u8; 32];
        let log = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .unwrap();
        log.append_payload(1, "{\"e\":0}".into()).unwrap();
        drop(log);

        // Append a Unicode NBSP blank line — verify_worm_file skips it, so recovery must too.
        {
            let mut f = OpenOptions::new().append(true).open(&worm).unwrap();
            f.write_all("\u{00A0}\n".as_bytes()).unwrap();
        }
        assert_eq!(recover_truncated_tail(&worm, &quarantine).unwrap(), 0);
        assert!(!quarantine.exists());
        let reopened = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("reopen with unicode blank line");
        assert_eq!(reopened.verify_worm_file(&worm).unwrap(), 1);
    }

    #[test]
    fn scrub_sql_literals_caps_dollar_quote_tag_length_and_finds_matching_tag() {
        let valid_tag = format!("${}$", "a".repeat(60));
        let sql = format!("SELECT {valid_tag}secret_val{valid_tag} FROM t");
        assert_eq!(scrub_sql_literals(&sql), "SELECT $1 FROM t");

        // Oversized tag (>128 bytes) is not treated as a dollar-quote delimiter,
        // so inner single-quoted literals still get scrubbed without quadratic scanning.
        let huge_tag = format!("${}$", "a".repeat(200));
        let huge_sql = format!("SELECT {huge_tag}'secret_inner'{huge_tag}");
        let scrubbed = scrub_sql_literals(&huge_sql);
        assert!(!scrubbed.contains("secret_inner"));
        assert!(scrubbed.contains("$1"));
    }

    #[test]
    fn scrub_sql_literals_scrubs_postgresql_non_ascii_dollar_quote_tags() {
        assert_eq!(
            scrub_sql_literals("SELECT $café$alice_secret_pw$café$ FROM t"),
            "SELECT $1 FROM t"
        );
        assert_eq!(
            scrub_sql_literals("SELECT $é$top_secret$other$still_secret$é$ WHERE id = 7"),
            "SELECT $1 WHERE id = $2"
        );
        let unclosed = scrub_sql_literals("SELECT $tag_é$unclosed_secret");
        assert_eq!(unclosed, "SELECT $1");
        assert!(!unclosed.contains("unclosed_secret"));
    }

    #[test]
    fn concurrent_checkpoint_seals_serialize_into_disjoint_ranges() {
        use crate::kms::{KmsProviderKind, PlaintextDek, WrappedDataKey};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        struct GatedKms {
            gate_first: AtomicBool,
            entered_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
            release: (Mutex<bool>, Condvar),
        }

        impl KeyManagementProvider for GatedKms {
            fn provider_kind(&self) -> KmsProviderKind {
                KmsProviderKind::CratonHsmPkcs11
            }
            fn generate_data_key(
                &self,
                _key_id: &str,
                _aad: &[u8],
            ) -> BoltResult<(PlaintextDek, WrappedDataKey)> {
                unreachable!()
            }
            fn decrypt_data_key(
                &self,
                _wrapped: &WrappedDataKey,
                _aad: &[u8],
            ) -> BoltResult<PlaintextDek> {
                unreachable!()
            }
            fn sign_audit_root(&self, _key_id: &str, root_hash_hex: &str) -> BoltResult<Vec<u8>> {
                if self.gate_first.swap(false, Ordering::SeqCst) {
                    if let Some(tx) = self.entered_tx.lock().take() {
                        let _ = tx.send(());
                    }
                    let mut released = self.release.0.lock();
                    while !*released {
                        self.release.1.wait(&mut released);
                    }
                }
                Ok(root_hash_hex.as_bytes().to_vec())
            }
        }

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let kms = Arc::new(GatedKms {
            gate_first: AtomicBool::new(true),
            entered_tx: Mutex::new(Some(entered_tx)),
            release: (Mutex::new(false), Condvar::new()),
        });
        let log = Arc::new(MerkleAuditLog::new([0x55u8; 32], AuditConfig::default()).expect("log"));
        log.append_payload(1, "{\"i\":0}".into()).unwrap();
        log.append_payload(2, "{\"i\":1}".into()).unwrap();

        let log_a = Arc::clone(&log);
        let kms_a = Arc::clone(&kms);
        let handle_a = std::thread::spawn(move || {
            log_a
                .seal_checkpoint_before_evict(kms_a.as_ref(), "cp-kek")
                .expect("seal a")
        });

        // Wait until thread A is inside `kms.sign_audit_root` (must not hold `state`).
        entered_rx.recv().expect("thread A entered KMS");

        // Normal appends must still succeed immediately while KMS signing is in flight.
        log.append_payload(3, "{\"i\":2}".into()).unwrap();
        log.append_payload(4, "{\"i\":3}".into()).unwrap();

        // Spawn thread B while thread A is still paused in KMS.
        let log_b = Arc::clone(&log);
        let kms_b = Arc::clone(&kms);
        let handle_b = std::thread::spawn(move || {
            log_b
                .seal_checkpoint_before_evict(kms_b.as_ref(), "cp-kek")
                .expect("seal b")
        });

        // Give thread B a brief chance to contend on checkpoint_lock (or race without it).
        std::thread::sleep(std::time::Duration::from_millis(50));

        // Release thread A from KMS.
        {
            let mut released = kms.release.0.lock();
            *released = true;
            kms.release.1.notify_all();
        }

        let (cp_a, _) = handle_a.join().unwrap().expect("checkpoint A");
        let (cp_b, _) = handle_b.join().unwrap().expect("checkpoint B");
        assert_eq!((cp_a.start_index, cp_a.end_index), (0, 1));
        assert_eq!(
            (cp_b.start_index, cp_b.end_index),
            (2, 3),
            "concurrent seal must serialize behind A and cover only strictly disjoint entries"
        );
    }

    #[test]
    fn scrub_sql_literals_handles_bare_cr_line_comment_per_dialect() {
        // PostgreSQL/Standard terminates `--` comments at bare `\r`, so trailing SQL must remain
        // visible in the audit log while its literals are still scrubbed.
        let pg_sql = "SELECT 1 -- note\rDROP TABLE users; SELECT 'alice_secret_pw'";
        assert_eq!(
            scrub_sql_literals(pg_sql),
            "SELECT $1 -- [REDACTED]\rDROP TABLE users; SELECT $2"
        );
        assert_eq!(
            scrub_sql_literals("SELECT 1 -- note\r\nSELECT 'alice_secret_pw'"),
            "SELECT $1 -- [REDACTED]\nSELECT $2"
        );

        // MySQL does NOT terminate `#` or `--` comments at bare `\r`, so continuing until `\n`
        // prevents quote-parity inversion from exposing literals on the next line.
        let mysql_hash = "SELECT 1 # note\r'x\nSELECT 'alice_secret_pw'";
        assert_eq!(
            scrub_sql_literals_with_dialect(mysql_hash, SqlDialect::MySql),
            "SELECT $1 # [REDACTED]\nSELECT $2"
        );
        let mysql_dash = "SELECT 1 -- note\r'x\nSELECT 'alice_secret_pw'";
        assert_eq!(
            scrub_sql_literals_with_dialect(mysql_dash, SqlDialect::MySql),
            "SELECT $1 -- [REDACTED]\nSELECT $2"
        );
    }

    #[test]
    fn open_or_create_worm_file_retries_and_verifies_on_already_exists() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("race.ndjson");
        let key = [0x66u8; 32];
        let hmac = HmacSha256::new_from_slice(&key).unwrap();

        // Simulate a concurrent writer creating a tampered file between open(NotFound) and create_new.
        let mut attempts = 0usize;
        let err = open_or_create_worm_file(&worm, &hmac, |p| {
            attempts += 1;
            std::fs::write(p, "not-valid-json\n")?;
            Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "raced",
            ))
        })
        .expect_err("must loop back and fail verification of racing tampered file");
        assert_eq!(attempts, 1);
        assert!(matches!(err, BoltError::Serialization(_)));

        // Simulate a concurrent writer creating a valid entry; caller resumes at next_index = 1.
        let valid_worm = dir.path().join("race_valid.ndjson");
        let entry_path = dir.path().join("seed.ndjson");
        let seed_log = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(entry_path.clone()),
                ..AuditConfig::default()
            },
        )
        .unwrap();
        let entry = seed_log
            .append_payload(1, "{\"ok\":true}".to_string())
            .unwrap();
        let valid_bytes = std::fs::read(&entry_path).unwrap();

        let mut valid_attempts = 0usize;
        let (_file, idx, prev, _nl) = open_or_create_worm_file(&valid_worm, &hmac, |p| {
            valid_attempts += 1;
            std::fs::write(p, &valid_bytes)?;
            Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "raced",
            ))
        })
        .expect("must resume from verified racing entry");
        assert_eq!(valid_attempts, 1);
        assert_eq!(idx, 1);
        assert_eq!(prev, entry.hash_hex);

        // Persistent AlreadyExists without a readable file stops at the bounded retry limit.
        let spin_worm = dir.path().join("spin.ndjson");
        let mut spin_attempts = 0usize;
        let spin_err = open_or_create_worm_file(&spin_worm, &hmac, |_p| {
            spin_attempts += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "always races",
            ))
        })
        .expect_err("must stop after retry bound");
        assert_eq!(spin_attempts, 16);
        assert!(matches!(spin_err, BoltError::Io(_)));
    }

    #[test]
    fn quarantine_tail_to_path_removes_partial_sidecar_on_failure() {
        struct FailAfterPartialRead {
            emitted: bool,
        }
        impl Read for FailAfterPartialRead {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if !self.emitted {
                    self.emitted = true;
                    let data = b"partial-tail";
                    buf[..data.len()].copy_from_slice(data);
                    Ok(data.len())
                } else {
                    Err(std::io::Error::other("injected read failure"))
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let quarantine = dir.path().join("worm.torn.ndjson");
        let mut failing = FailAfterPartialRead { emitted: false };
        let err = quarantine_tail_to_path(&mut failing, &quarantine)
            .expect_err("read failure must return Err");
        assert!(matches!(err, BoltError::Io(_)));
        assert!(
            !quarantine.exists(),
            "partial quarantine sidecar must be removed before returning Err"
        );

        // Retry with the same quarantine path succeeds cleanly.
        let mut ok_src = std::io::Cursor::new(b"complete-tail");
        let written = quarantine_tail_to_path(&mut ok_src, &quarantine)
            .expect("retry with same quarantine path must succeed");
        assert_eq!(written, b"complete-tail".len() as u64);
        assert_eq!(std::fs::read(&quarantine).unwrap(), b"complete-tail");
    }

    #[test]
    fn scrub_sql_literals_handles_unary_minus_after_extra_operators() {
        assert_eq!(
            scrub_sql_literals("SELECT a%-5, a^-5, a|-5, a&-5, ~-5, arr[-5], x:=-5"),
            "SELECT a%$1, a^$2, a|$3, a&$4, ~$5, arr[$6], x:=$7"
        );
    }

    #[test]
    fn scrub_sql_literals_preserves_binary_minus_after_literals_and_quoted_idents() {
        assert_eq!(
            scrub_sql_literals(r#"SELECT 'secret'-2, "col"-3, E'esc'-4, $$dq$$-5, /* c */-6"#),
            r#"SELECT $1-$2, "col"-$3, $4-$5, $6-$7, /* [REDACTED] */$8"#
        );
        assert_eq!(
            scrub_sql_literals_with_dialect(
                r#"SELECT "secret"-2, `col`-3, /* c */-4"#,
                SqlDialect::MySql
            ),
            r#"SELECT $1-$2, `col`-$3, /* [REDACTED] */$4"#
        );
    }

    #[test]
    fn merkle_audit_log_rejects_concurrent_in_process_open_of_same_worm_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("single_writer.ndjson");
        let key = [0x22u8; 32];
        let first = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("first open succeeds");

        let err = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect_err("second concurrent in-process open of same worm_path must fail");
        assert!(matches!(
            err,
            BoltError::InvalidArgument(_) | BoltError::SecurityViolation(_)
        ));

        drop(first);

        let reopened = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm),
                ..AuditConfig::default()
            },
        )
        .expect("reopen after drop succeeds");
        reopened.append_payload(1, "{\"ok\":true}".into()).unwrap();
    }

    #[test]
    fn audit_entry_rejects_unknown_fields() {
        let json = format!(
            r#"{{"index":0,"prev_hash_hex":"{GENESIS_HASH_HEX}","timestamp_ms":1,"payload_json":"{{}}","hash_hex":"{GENESIS_HASH_HEX}","extra":123}}"#
        );
        let err = serde_json::from_str::<AuditEntry>(&json)
            .expect_err("AuditEntry with unknown field must fail deserialization");
        assert!(err.to_string().contains("unknown field"));
    }

    #[test]
    fn decode_hash_hex_rejects_wrong_length_early() {
        let err =
            decode_hash_hex(&"ab".repeat(33)).expect_err("66-char hex must fail length check");
        assert!(err.to_string().contains("64"));
        let err_short =
            decode_hash_hex(&"ab".repeat(10)).expect_err("20-char hex must fail length check");
        assert!(err_short.to_string().contains("64"));
    }

    #[test]
    fn append_record_with_dialect_scrubs_mysql_comments_and_double_quotes() {
        let log = MerkleAuditLog::new([0x31u8; 32], AuditConfig::default()).unwrap();
        let record = AuditRecord {
            timestamp_ms: 42,
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: bolt_core_spi::TenantId(1),
            user: "alice".to_string(),
            action: "QUERY".to_string(),
            tables: vec!["users".to_string()],
            columns: vec!["ssn".to_string()],
            policy_decisions: vec!["allow".to_string()],
            sanitized_sql: Some(
                "SELECT * FROM `users` WHERE ssn = \"123-45-6789\" # secret comment\nAND pin = 4321"
                    .to_string(),
            ),
            succeeded: true,
        };
        let entry = log
            .append_record_with_dialect(record, SqlDialect::MySql)
            .expect("append_record_with_dialect succeeds");
        let stored: AuditRecord = serde_json::from_str(&entry.payload_json).unwrap();
        let sql = stored.sanitized_sql.unwrap();
        assert!(!sql.contains("123-45-6789"));
        assert!(!sql.contains("secret comment"));
        assert!(!sql.contains("4321"));
        assert!(sql.contains("# [REDACTED]\n"));
        assert!(sql.contains("`users`"));
    }

    #[test]
    fn verify_inclusion_proof_against_checkpoint_rejects_spoofed_entry_index() {
        let kms = crate::kms::LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("cp-key", [0x77u8; 32])
            .expect("provision");
        let log = MerkleAuditLog::new([0x42u8; 32], AuditConfig::default()).unwrap();
        for i in 0..3u64 {
            log.append_payload(100 + i, format!("{{\"i\":{i}}}"))
                .unwrap();
        }
        let (cp, proofs) = log.seal_checkpoint(&kms, "cp-key").unwrap();
        assert_eq!(proofs.len(), 3);
        for proof in &proofs {
            assert!(verify_inclusion_proof_against_checkpoint(proof, &cp));
        }

        let mut spoofed_index = proofs[1].clone();
        spoofed_index.entry_index = proofs[0].entry_index;
        assert!(
            verify_inclusion_proof(&spoofed_index, &cp.root_hex),
            "raw root verification alone does not bind entry_index"
        );
        assert!(
            !verify_inclusion_proof_against_checkpoint(&spoofed_index, &cp),
            "checkpoint verification must reject spoofed entry_index"
        );

        let mut overflow_cp = cp.clone();
        overflow_cp.start_index = u64::MAX;
        assert!(!verify_inclusion_proof_against_checkpoint(
            &proofs[1],
            &overflow_cp
        ));
    }

    #[test]
    fn recover_truncated_tail_rejects_live_open_worm_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("live.ndjson");
        let quarantine = dir.path().join("live.torn.ndjson");
        let key = [0x44u8; 32];

        let log = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("open live log");
        log.append_payload(1, "{\"e\":0}".into()).unwrap();

        let err = recover_truncated_tail(&worm, &quarantine)
            .expect_err("recovery must refuse a WORM file currently open in this process");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(!quarantine.exists());
        assert_eq!(log.verify_worm_file(&worm).unwrap(), 1);

        drop(log);
        assert_eq!(recover_truncated_tail(&worm, &quarantine).unwrap(), 0);
    }

    #[test]
    fn acquire_worm_path_guard_rejects_hardlink_and_cleans_up_on_drop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm = dir.path().join("orig.ndjson");
        let hardlink = dir.path().join("link.ndjson");
        let quarantine = dir.path().join("link.torn.ndjson");
        let key = [0x55u8; 32];

        // Case 1: file did not exist on first open; hardlink created while open.
        let log1 = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("open orig");
        log1.append_payload(1, "{\"e\":0}".into()).unwrap();
        std::fs::hard_link(&worm, &hardlink).expect("hardlink");

        let err = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(hardlink.clone()),
                ..AuditConfig::default()
            },
        )
        .expect_err("opening hardlink to open WORM file must be rejected");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        let rec_err = recover_truncated_tail(&hardlink, &quarantine)
            .expect_err("recovering hardlink to open WORM file must be rejected");
        assert!(matches!(rec_err, BoltError::InvalidArgument(_)));

        // After drop, both canonical path and file identity keys are released.
        drop(log1);

        // Case 2: file already exists on reopen via hardlink; opening original path is rejected.
        let log2 = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(hardlink.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("reopen via hardlink after drop");
        let err2 = MerkleAuditLog::new(
            key,
            AuditConfig {
                worm_path: Some(worm.clone()),
                ..AuditConfig::default()
            },
        )
        .expect_err("opening original path while hardlink is open must be rejected");
        assert!(matches!(err2, BoltError::InvalidArgument(_)));
        drop(log2);
        assert_eq!(recover_truncated_tail(&worm, &quarantine).unwrap(), 0);
    }

    #[test]
    fn append_record_with_dialect_enforces_raw_sql_ceiling() {
        let log = MerkleAuditLog::new([0x33u8; 32], AuditConfig::default()).unwrap();
        let make_record = |sql: String| AuditRecord {
            timestamp_ms: 42,
            query_id: bolt_core_spi::QueryId(1),
            tenant_id: bolt_core_spi::TenantId(1),
            user: "alice".to_string(),
            action: "QUERY".to_string(),
            tables: vec!["users".to_string()],
            columns: vec![],
            policy_decisions: vec!["allow".to_string()],
            sanitized_sql: Some(sql),
            succeeded: true,
        };

        let max_bytes = 4 * MAX_AUDIT_LINE_BYTES;
        let prefix = "SELECT '";
        let suffix = "'";
        let ok_sql = format!(
            "{prefix}{}{suffix}",
            "a".repeat(max_bytes - prefix.len() - suffix.len())
        );
        assert_eq!(ok_sql.len(), max_bytes);
        let entry = log
            .append_record_with_dialect(make_record(ok_sql), SqlDialect::Standard)
            .expect("SQL at exact raw ceiling should succeed once scrubbed");
        let stored: AuditRecord = serde_json::from_str(&entry.payload_json).unwrap();
        assert_eq!(stored.sanitized_sql.as_deref(), Some("SELECT $1"));

        let oversized_sql = format!(
            "{prefix}{}{suffix}",
            "a".repeat(max_bytes + 1 - prefix.len() - suffix.len())
        );
        assert_eq!(oversized_sql.len(), max_bytes + 1);
        let err = log
            .append_record_with_dialect(make_record(oversized_sql), SqlDialect::Standard)
            .expect_err("SQL above raw ceiling must fail before scrubbing");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(log.len(), 1);
    }

    #[test]
    fn verify_inclusion_proof_against_checkpoint_rejects_inconsistent_range() {
        let kms = crate::kms::LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("cp-key", [0x77u8; 32])
            .expect("provision");
        let log = MerkleAuditLog::new([0x42u8; 32], AuditConfig::default()).unwrap();
        for i in 0..3u64 {
            log.append_payload(100 + i, format!("{{\"i\":{i}}}"))
                .unwrap();
        }
        let (cp, proofs) = log.seal_checkpoint(&kms, "cp-key").unwrap();

        let mut wider_cp = cp.clone();
        wider_cp.end_index += 1;
        assert!(
            !verify_inclusion_proof_against_checkpoint(&proofs[0], &wider_cp),
            "checkpoint with end_index - start_index + 1 != tree_size must be rejected"
        );

        let mut inverted_cp = cp.clone();
        inverted_cp.start_index = 2;
        inverted_cp.end_index = 1;
        assert!(!verify_inclusion_proof_against_checkpoint(
            &proofs[0],
            &inverted_cp
        ));

        let mut overflow_cp = cp;
        overflow_cp.start_index = 0;
        overflow_cp.end_index = u64::MAX;
        assert!(!verify_inclusion_proof_against_checkpoint(
            &proofs[0],
            &overflow_cp
        ));
    }

    #[test]
    fn append_record_discard_and_ref_match_append_record_chain() {
        let log_owned = MerkleAuditLog::new([0x11u8; 32], AuditConfig::default()).unwrap();
        let log_discard = MerkleAuditLog::new([0x11u8; 32], AuditConfig::default()).unwrap();
        let log_ref = MerkleAuditLog::new([0x11u8; 32], AuditConfig::default()).unwrap();

        let tables = vec!["public.orders".to_string()];
        let columns = vec!["amount".to_string()];
        let decisions_owned = vec!["EXECUTE".to_string()];
        let decisions_ref = ["EXECUTE"];

        let rec = AuditRecord {
            timestamp_ms: 1_700_000_000_000,
            query_id: QueryId(7),
            tenant_id: TenantId(9),
            user: "alice".to_string(),
            action: "EXECUTE_PLANNED".to_string(),
            tables: tables.clone(),
            columns: columns.clone(),
            policy_decisions: decisions_owned.clone(),
            sanitized_sql: Some("SELECT * FROM orders WHERE id = 'secret'".to_string()),
            succeeded: true,
        };

        let expected = log_owned.append_record(rec.clone()).unwrap();
        log_discard.append_record_discard(rec).unwrap();
        log_ref
            .append_record_ref_discard(AuditRecordRef {
                timestamp_ms: 1_700_000_000_000,
                query_id: QueryId(7),
                tenant_id: TenantId(9),
                user: "alice",
                action: "EXECUTE_PLANNED",
                tables: &tables,
                columns: &columns,
                policy_decisions: &decisions_ref,
                sanitized_sql: Some("SELECT * FROM orders WHERE id = 'secret'"),
                succeeded: true,
            })
            .unwrap();

        assert_eq!(log_discard.entries(), vec![expected.clone()]);
        assert_eq!(log_ref.entries(), vec![expected]);
        log_owned.verify_chain().unwrap();
        log_discard.verify_chain().unwrap();
        log_ref.verify_chain().unwrap();
    }

    #[test]
    fn scrubber_redacts_mysql_executable_comments_and_non_ascii_pg_typed_literals() {
        for sql in [
            "SELECT /*! '*/', 'secret-1' */ 1",
            "SELECT /*M!50001 '*/', 'secret-2' */ 1",
            "SELECT /*m! '*/', 'secret-3' */ 1",
            "SELECT /*! \"*/\" 'secret-4' */ 1",
            "SELECT /*! `*/` FROM t WHERE s='secret-5' */ 1",
            "SELECT /*! # */ 'secret-6'\n */ 1",
            "SELECT /*! -- */ 'secret-7'\n */ 1",
        ] {
            let out = scrub_sql_literals_with_dialect(sql, SqlDialect::MySql);
            assert!(
                !out.contains("secret-"),
                "MySQL executable comment leaked secret for `{sql}` -> `{out}`"
            );
            assert!(out.contains("/* [REDACTED] */"), "got: `{out}`");
        }

        // Non-ASCII byte before `e'...'` must not mis-treat `e` as PG escape-string prefix.
        let pg_sql = r#"SELECT cafée'c:\temp\' AS x, 'secret-pg' AS y"#;
        let pg_out = scrub_sql_literals_with_dialect(pg_sql, SqlDialect::Standard);
        assert!(
            !pg_out.contains("secret-pg"),
            "PG non-ASCII prefix leaked secret: `{pg_out}`"
        );
        assert!(!pg_out.contains("temp"), "got: `{pg_out}`");
    }

    #[test]
    fn ensure_append_capacity_enforces_fail_closed_buffer_and_worm_poison() {
        let log = MerkleAuditLog::new(
            [0x42u8; 32],
            AuditConfig {
                max_buffered_entries: 1,
                fail_closed: true,
                worm_path: None,
                ..AuditConfig::default()
            },
        )
        .expect("init");
        log.ensure_append_capacity()
            .expect("empty buffer has capacity");
        log.append_payload(1, "{\"a\":1}".into()).expect("append 0");
        let err = log
            .ensure_append_capacity()
            .expect_err("full fail-closed buffer must reject");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err
            .to_string()
            .contains("audit log buffer full: fail-closed backpressure rejected event"));

        let open_log = MerkleAuditLog::new(
            [0x42u8; 32],
            AuditConfig {
                max_buffered_entries: 1,
                fail_closed: false,
                worm_path: None,
                ..AuditConfig::default()
            },
        )
        .expect("init");
        open_log
            .append_payload(1, "{\"a\":1}".into())
            .expect("append 0");
        open_log
            .ensure_append_capacity()
            .expect("fail-open log allows check");

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("cap_worm.ndjson");
        let worm_log = MerkleAuditLog::new(
            [0x42u8; 32],
            AuditConfig {
                max_buffered_entries: 4,
                fail_closed: true,
                worm_path: Some(worm_path),
                ..AuditConfig::default()
            },
        )
        .expect("worm init");
        worm_log.ensure_append_capacity().expect("healthy worm");
        worm_log.worm.as_ref().unwrap().mu.lock().last_err =
            Some((0, "simulated disk full".to_string()));
        let io_err = worm_log
            .ensure_append_capacity()
            .expect_err("poisoned worm must return Io error");
        assert!(matches!(io_err, BoltError::Io(_)));
        assert!(io_err.to_string().contains("simulated disk full"));
    }

    #[test]
    fn zero_buffer_fail_open_worm_failure_rolls_back_chain_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("zero_buf_rollback.ndjson");
        let log = MerkleAuditLog::new(
            [0x77u8; 32],
            AuditConfig {
                max_buffered_entries: 0,
                fail_closed: false,
                worm_path: Some(worm_path.clone()),
                ..AuditConfig::default()
            },
        )
        .expect("init zero-buffer worm log");

        let e0 = log
            .append_payload(100, "{\"ok\":0}".into())
            .expect("append 0");
        assert_eq!(e0.index, 0);
        assert_eq!(log.latest_root_hex(), e0.hash_hex);
        assert!(log.is_empty());

        // Replace WORM file handle with read-only handle to trigger an I/O flush failure.
        {
            let ro = File::open(&worm_path).expect("open read-only");
            log.worm.as_ref().expect("worm").mu.lock().file = Some(ro);
        }

        let err = log
            .append_payload(200, "{\"fail\":1}".into())
            .expect_err("read-only WORM sink must fail");
        assert!(matches!(err, BoltError::Io(_)));

        let state = log.state.lock();
        assert!(state.entries.is_empty());
        assert_eq!(state.next_index, 1);
        assert_eq!(state.durable_next_index, 1);
        assert_eq!(state.last_hash_hex, e0.hash_hex);
        assert_eq!(state.durable_last_hash_hex, e0.hash_hex);
        assert_eq!(state.last_hash, decode_hash_hex(&e0.hash_hex).unwrap());
        drop(state);

        assert_eq!(log.verify_worm_file(&worm_path).unwrap(), 1);
    }

    #[test]
    fn merkle_checkpoint_and_inclusion_proof_reject_unknown_fields() {
        let cp_json = serde_json::json!({
            "start_index": 0,
            "end_index": 0,
            "tree_size": 1,
            "root_hex": GENESIS_HASH_HEX,
            "kms_key_id": "k1",
            "kms_signature": [1, 2, 3],
            "unexpected_field": true
        });
        let cp_err = serde_json::from_value::<MerkleCheckpoint>(cp_json)
            .expect_err("MerkleCheckpoint must reject unknown fields");
        assert!(cp_err.to_string().contains("unknown field"));

        let proof_json = serde_json::json!({
            "entry_index": 0,
            "tree_size": 1,
            "leaf_position": 0,
            "leaf_hash_hex": GENESIS_HASH_HEX,
            "siblings": [],
            "extra": "nope"
        });
        let proof_err = serde_json::from_value::<MerkleInclusionProof>(proof_json)
            .expect_err("MerkleInclusionProof must reject unknown fields");
        assert!(proof_err.to_string().contains("unknown field"));
    }
}
