// SPDX-License-Identifier: BUSL-1.1

//! Pure-Rust PII and secret redaction passes for diagnostic bundles.

use std::borrow::Cow;
use std::collections::HashMap;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::str::FromStr;

use super::CustomRedactionRule;

/// Scrub sensitive tokens and PII from diagnostic text before bundling.
///
/// Strips PEM and PGP private key blocks, bearer tokens, Basic, Token, Digest,
/// AWS4-HMAC-SHA256, and ApiKey auth headers, connection-string passwords, secret
/// key-value pairs (`password=`, `passwd=`,
/// `secret=`, `secret_key=`, `secret-key=`, `private_key=`, `private-key=`,
/// `token=`, `api_key=`, `api-key=`, `apikey=`, `pwd=`, `passphrase=`, `PGPASSWORD=`,
/// `aws_secret_access_key=`, camelCase forms such as `accessToken`, and JSON-style
/// `"key": "..."`), JWT tokens, AWS access keys (`AKIA`/`ASIA`), email addresses,
/// SSN-like patterns (`NNN-NN-NNNN`), and SQL string literals (single-quoted,
/// escaped/typed, multi-line, and tagged dollar-quoted).
///
/// Note on SQL comments: structured secrets and PII (PEM/PGP keys, bearer/basic tokens,
/// URI credentials, secret key-value pairs including quoted values, JWTs, AWS keys,
/// emails, and SSNs) are redacted everywhere including inside SQL `--` and `/* ... */`
/// comments. Raw single-quote literal redaction intentionally skips SQL comments
/// so natural-language apostrophes (e.g., `-- O'Brien's query`) cannot invert
/// quote parity and leak subsequent SQL literals.
///
/// # Examples
///
/// ```
/// use bolt_observability::scrub_pii;
///
/// let raw = "user=alice@example.com url=postgres://app:s3cr3t@db:5432/prod";
/// let scrubbed = scrub_pii(raw);
/// assert!(!scrubbed.contains("alice@example.com"));
/// assert!(!scrubbed.contains("s3cr3t"));
/// assert!(scrubbed.contains("[EMAIL_REDACTED]"));
/// assert!(scrubbed.contains("postgres://app:[REDACTED]@db:5432/prod"));
/// ```
pub fn scrub_pii(text: &str) -> String {
    scrub_pii_with_rules(text, &[])
}

/// Scrub sensitive tokens and PII from diagnostic text, applying additional tenant-defined
/// prefix redaction rules alongside all built-in redactors.
pub fn scrub_pii_with_rules(input: &str, custom_rules: &[CustomRedactionRule]) -> String {
    scrub_pii_inner(input, custom_rules, false)
}

/// Scrub sensitive tokens and PII plus common prefixed secrets (`sk-`, `ghp_`, `xoxb-`,
/// `AKIA`) and high-entropy long secret tokens.
///
/// This opt-in scrubber is stricter than [`scrub_pii`] and leaves default [`scrub_pii`]
/// behavior unchanged.
pub fn scrub_pii_with_high_entropy(input: &str) -> String {
    let base = scrub_pii_inner(input, &[], false);
    if base.len() < 11 {
        return base;
    }
    let mut out = String::with_capacity(base.len());
    redact_high_entropy_tokens_into(&base, &mut out);
    out
}

pub(super) fn scrub_pii_inner(
    input: &str,
    custom_rules: &[CustomRedactionRule],
    redact_external_ips: bool,
) -> String {
    scrub_pii_with_open_key(input, None, custom_rules, redact_external_ips)
}

pub(super) fn scrub_pii_with_open_key(
    input: &str,
    open_banner: Option<&'static str>,
    custom_rules: &[CustomRedactionRule],
    redact_external_ips: bool,
) -> String {
    let mut has_b = false;
    let mut has_ws = false;
    let mut has_colon = false;
    let mut has_eq = false;
    let mut has_upper_a = false;
    let mut has_at = false;
    let mut has_dot = false;
    let mut has_dash = false;
    let mut has_digit = false;
    let mut has_quote_or_dollar = false;

    for &b in input.as_bytes() {
        match b {
            b'b' | b'B' => has_b = true,
            b' ' | b'\t' => has_ws = true,
            b':' => has_colon = true,
            b'=' => has_eq = true,
            b'A' => has_upper_a = true,
            b'@' => has_at = true,
            b'.' => has_dot = true,
            b'-' => has_dash = true,
            b'0'..=b'9' => has_digit = true,
            b'\'' | b'$' => has_quote_or_dollar = true,
            _ => {}
        }
    }

    let mut s = Cow::Borrowed(input);
    let mut scratch = String::new();

    if open_banner.is_some() || (has_dash && s.contains("-----BEGIN ")) {
        run_pass(&mut s, &mut scratch, |inp, out| {
            scan_private_keys(inp, open_banner, Some(out));
        });
    }
    if has_b && has_ws && s.len() >= 8 && contains_ascii_ci(s.as_bytes(), b"bearer") {
        run_pass(&mut s, &mut scratch, redact_bearer_tokens_into);
    }
    if has_colon && has_ws && s.len() >= 20 && contains_ascii_ci(s.as_bytes(), b"authorization") {
        run_pass(&mut s, &mut scratch, redact_auth_header_into);
    }
    if has_colon && has_at && (s.contains("://") || s.contains("//")) {
        run_pass(&mut s, &mut scratch, redact_connection_strings_into);
    }
    if has_dot
        && s.len() >= 10
        && JWT_JSON_PREFIXES
            .iter()
            .any(|p| contains_bytes(s.as_bytes(), p))
    {
        run_pass(&mut s, &mut scratch, redact_jwts_into);
    }
    // Run before secret KV redaction so space-separated PANs (e.g., `card_number=4532 0151 1283 0366`)
    // are scrubbed in full before unquoted KV stops at the first whitespace, and after JWTs so
    // hyphenated digits inside a JWT cannot break JWT matching.
    if (has_dash || has_ws) && has_digit && s.len() >= 15 {
        run_pass(&mut s, &mut scratch, redact_pans_into);
    }
    if (has_eq || has_colon) && s.len() >= 5 && has_secret_kv_hint(s.as_bytes()) {
        run_pass(&mut s, &mut scratch, redact_password_kv_into);
    }
    if has_upper_a && s.len() >= 20 && AWS_KEY_PREFIXES.iter().any(|p| s.contains(p)) {
        run_pass(&mut s, &mut scratch, redact_aws_keys_into);
    }
    if custom_rules
        .iter()
        .any(|r| !r.prefix.is_empty() && s.contains(r.prefix.as_str()))
    {
        run_pass(&mut s, &mut scratch, |inp, out| {
            redact_custom_rules_into(inp, custom_rules, out);
        });
    }
    if has_dot && (has_at || s.contains("%40")) {
        run_pass(&mut s, &mut scratch, redact_emails_into);
    }
    if has_dash && has_digit && s.len() >= 11 {
        run_pass(&mut s, &mut scratch, redact_ssns_into);
    }
    if has_quote_or_dollar {
        run_pass(&mut s, &mut scratch, redact_sql_literals_into);
    }
    if redact_external_ips && (has_dot || has_colon) {
        run_pass(&mut s, &mut scratch, redact_external_ips_into);
    }

    s.into_owned()
}

fn run_pass(
    current: &mut Cow<'_, str>,
    scratch: &mut String,
    pass: impl FnOnce(&str, &mut String),
) {
    scratch.clear();
    scratch.reserve(current.len());
    pass(current.as_ref(), scratch);
    match current {
        Cow::Borrowed(_) => *current = Cow::Owned(std::mem::take(scratch)),
        Cow::Owned(owned) => std::mem::swap(owned, scratch),
    }
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_private_key_suffix(line: &str) -> Option<(usize, bool)> {
    const PGP_SUFFIX: &str = "PRIVATE KEY BLOCK-----";
    const PEM_SUFFIX: &str = "PRIVATE KEY-----";
    if let Some(pos) = line.find(PGP_SUFFIX) {
        return Some((pos + PGP_SUFFIX.len(), true));
    }
    if let Some(pos) = line.find(PEM_SUFFIX) {
        return Some((pos + PEM_SUFFIX.len(), false));
    }
    None
}

fn pem_banner_end(input: &str, from: usize, line_end: &mut usize, next_prefix: &str) -> usize {
    const BANNER_END: &str = "-----";
    if from > *line_end {
        *line_end = input[from..].find('\n').map_or(input.len(), |n| from + n);
    }
    match input[from..*line_end].find(BANNER_END) {
        Some(n) if input[from + n..].starts_with(next_prefix) => from + n,
        Some(n) => from + n + BANNER_END.len(),
        None => *line_end,
    }
}

/// State transition from scanning one entry for split PEM/PGP private key banners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct KeyScanState {
    pub(super) open_banner: Option<&'static str>,
    /// True when `open_banner` was started by a `BEGIN` banner inside this entry (fresh budget).
    pub(super) opened_new: bool,
}

fn banner_for_key(is_pgp: bool) -> &'static str {
    if is_pgp {
        "-----BEGIN PGP PRIVATE KEY BLOCK-----"
    } else {
        "-----BEGIN PRIVATE KEY-----"
    }
}

fn banner_is_pgp(banner: &str) -> bool {
    banner.contains("PGP")
}

/// Find the byte index immediately after the matching `-----END ... PRIVATE KEY[ BLOCK]-----`
/// footer in `input[body_start..]`, or `None` if still open at end of input.
fn find_matching_key_end(input: &str, body_start: usize, is_pgp: bool) -> Option<usize> {
    const END_PREFIX: &str = "-----END ";
    let mut search = body_start;
    let mut end_line_end = 0;
    while let Some(end_rel) = input[search..].find(END_PREFIX) {
        let end_pos = search + end_rel + END_PREFIX.len();
        let end_banner_end = pem_banner_end(input, end_pos, &mut end_line_end, END_PREFIX);
        let footer_line = input[end_pos..end_banner_end].trim_end_matches('\r');
        if let Some((footer_end, footer_is_pgp)) = find_private_key_suffix(footer_line) {
            if footer_is_pgp == is_pgp {
                return Some(end_pos + footer_end);
            }
            search = end_pos + footer_end;
        } else {
            search = end_banner_end;
        }
    }
    None
}

/// The BEGIN banner of the private key that is still open at the end of `text`, if any.
/// Allocates zero bytes and short-circuits immediately when no `-----BEGIN ` banner is present.
pub(super) fn unterminated_key_banner(text: &str) -> Option<&'static str> {
    if !text.contains("-----BEGIN ") {
        return None;
    }
    scan_private_keys(text, None, None).open_banner
}

/// Advance split PEM/PGP key state across `entry` without allocating.
pub(super) fn advance_key_state(entry: &str, open_banner: Option<&'static str>) -> KeyScanState {
    match open_banner {
        None => {
            let next = unterminated_key_banner(entry);
            KeyScanState {
                open_banner: next,
                opened_new: next.is_some(),
            }
        }
        Some(_) => scan_private_keys(entry, open_banner, None),
    }
}

/// Scan (and optionally redact into `out`) PEM and PGP private key blocks.
/// When `initial_open` is `Some`, scanning begins inside that already-open key block.
fn scan_private_keys(
    input: &str,
    initial_open: Option<&'static str>,
    mut out: Option<&mut String>,
) -> KeyScanState {
    const BEGIN_PREFIX: &str = "-----BEGIN ";

    let mut cursor = 0;
    let mut open_banner = None;
    let mut opened_new = false;

    if let Some(banner) = initial_open {
        let is_pgp = banner_is_pgp(banner);
        if let Some(ref mut buf) = out {
            buf.push_str(if is_pgp {
                "[REDACTED_PGP_KEY]"
            } else {
                "[REDACTED_PEM_KEY]"
            });
        }
        if let Some(block_end) = find_matching_key_end(input, 0, is_pgp) {
            cursor = block_end;
        } else {
            return KeyScanState {
                open_banner: Some(banner),
                opened_new: false,
            };
        }
    }

    let mut line_end = 0;
    while let Some(rel) = input[cursor..].find(BEGIN_PREFIX) {
        let start = cursor + rel;
        let after_begin = start + BEGIN_PREFIX.len();
        let banner_end = pem_banner_end(input, after_begin, &mut line_end, BEGIN_PREFIX);
        let header_line = input[after_begin..banner_end].trim_end_matches('\r');
        if let Some((suffix_end, is_pgp)) = find_private_key_suffix(header_line) {
            let body_start = after_begin + suffix_end;
            if let Some(ref mut buf) = out {
                buf.push_str(&input[cursor..start]);
                buf.push_str(if is_pgp {
                    "[REDACTED_PGP_KEY]"
                } else {
                    "[REDACTED_PEM_KEY]"
                });
            }
            // Find the matching `-----END ... PRIVATE KEY[ BLOCK]-----` footer; if truncated,
            // redact to end of input so partial key material cannot leak.
            match find_matching_key_end(input, body_start, is_pgp) {
                Some(block_end) => {
                    cursor = block_end;
                }
                None => {
                    open_banner = Some(banner_for_key(is_pgp));
                    opened_new = true;
                    cursor = input.len();
                    break;
                }
            }
        } else {
            if let Some(ref mut buf) = out {
                buf.push_str(&input[cursor..banner_end]);
            }
            cursor = banner_end;
        }
    }
    if let Some(ref mut buf) = out {
        buf.push_str(&input[cursor..]);
    }
    KeyScanState {
        open_banner,
        opened_new,
    }
}

const JWT_JSON_PREFIXES: &[&[u8]] = &[
    b"eyJ", b"eyI", b"eyA", b"eyL", b"eyK", b"ewo", b"ew0", b"ewk",
];

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn is_jwt_json_prefix(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && JWT_JSON_PREFIXES.contains(&&bytes[..3])
}

fn scan_jwt_seg(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() && is_jwt_byte(bytes[end]) {
        end += 1;
    }
    end
}

fn is_jwt_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')
}

fn redact_jwts_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;

    while i < bytes.len() {
        let at_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if at_start && i + 10 <= bytes.len() && is_jwt_json_prefix(&bytes[i..]) {
            let h_end = scan_jwt_seg(bytes, i + 3);
            if h_end > i + 3 && h_end < bytes.len() && bytes[h_end] == b'.' {
                // 5-part JWE: header.enc_key.iv.ciphertext.tag (empty enc_key allowed for alg:dir).
                if h_end - i >= 12 {
                    let k_end = scan_jwt_seg(bytes, h_end + 1);
                    if bytes.get(k_end) == Some(&b'.') {
                        let iv_end = scan_jwt_seg(bytes, k_end + 1);
                        if iv_end > k_end + 1 && bytes.get(iv_end) == Some(&b'.') {
                            let ct_end = scan_jwt_seg(bytes, iv_end + 1);
                            if ct_end > iv_end + 1 && bytes.get(ct_end) == Some(&b'.') {
                                let tag_end = scan_jwt_seg(bytes, ct_end + 1);
                                if tag_end > ct_end + 1
                                    && (tag_end == bytes.len() || !is_jwt_byte(bytes[tag_end]))
                                {
                                    out.push_str(&input[copy_from..i]);
                                    out.push_str("[REDACTED_JWT]");
                                    i = tag_end;
                                    copy_from = i;
                                    continue;
                                }
                            }
                        }
                    }
                }
                // 3-part JWS: header.payload.signature (empty signature allowed for alg:none).
                if h_end + 5 <= bytes.len() {
                    let p_slice = &bytes[h_end + 1..];
                    let is_e30 = p_slice.starts_with(b"e30");
                    if is_jwt_json_prefix(p_slice) || is_e30 {
                        let p_end = scan_jwt_seg(bytes, h_end + 4);
                        if (p_end > h_end + 4 || is_e30)
                            && p_end < bytes.len()
                            && bytes[p_end] == b'.'
                        {
                            let s_end = scan_jwt_seg(bytes, p_end + 1);
                            if s_end > p_end && (s_end == bytes.len() || !is_jwt_byte(bytes[s_end]))
                            {
                                out.push_str(&input[copy_from..i]);
                                out.push_str("[REDACTED_JWT]");
                                i = s_end;
                                copy_from = i;
                                continue;
                            }
                        }
                    }
                }
            }
            // No later start in `i..h_end` can match: same `h_end` and tail, shorter header.
            i = h_end;
            continue;
        }
        i += 1;
    }
    out.push_str(&input[copy_from..]);
}

fn is_custom_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
}

fn redact_custom_rules_into(input: &str, rules: &[CustomRedactionRule], out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;

    while i < bytes.len() {
        let at_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let mut matched = false;
        if at_start {
            for rule in rules {
                if !rule.prefix.is_empty() && bytes[i..].starts_with(rule.prefix.as_bytes()) {
                    let mut end = i + rule.prefix.len();
                    while end < bytes.len() && is_custom_token_byte(bytes[end]) {
                        end += 1;
                    }
                    while end > i + rule.prefix.len() && bytes[end - 1] == b'.' {
                        end -= 1;
                    }
                    out.push_str(&input[copy_from..i]);
                    out.push_str(&rule.replacement);
                    i = end;
                    copy_from = i;
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            continue;
        }
        let b = bytes[i];
        i += if b.is_ascii() {
            1
        } else {
            input[i..]
                .chars()
                .next()
                .expect("valid utf-8 boundary")
                .len_utf8()
        };
    }
    out.push_str(&input[copy_from..]);
}

fn redact_bearer_tokens_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;

    while i < bytes.len() {
        let at_word_start = i == 0 || !is_word_byte(bytes[i - 1]);
        if at_word_start && i + 6 <= bytes.len() && bytes[i..i + 6].eq_ignore_ascii_case(b"bearer")
        {
            let mut ws = i + 6;
            while ws < bytes.len() && (bytes[ws] == b' ' || bytes[ws] == b'\t') {
                ws += 1;
            }
            if ws > i + 6 {
                if let Some((end, quote)) = scan_auth_token(bytes, ws) {
                    out.push_str(&input[copy_from..i]);
                    out.push_str("Bearer ");
                    push_redacted_auth_token(out, quote);
                    i = end;
                    copy_from = i;
                    continue;
                }
            }
        }
        i += 1;
    }
    out.push_str(&input[copy_from..]);
}

fn is_bearer_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'_'
                | b'.'
                | b'~'
                | b'+'
                | b'/'
                | b'='
                | b'%'
                | b':'
                | b'|'
                | b'!'
                | b'$'
                | b'*'
                | b'^'
        )
}

fn count_backslashes_before(bytes: &[u8], pos: usize) -> usize {
    let mut n = 0;
    while pos > n && bytes[pos - 1 - n] == b'\\' {
        n += 1;
    }
    n
}

/// Normalize a backslash run to the effective JSON-nesting quote escape length
/// (its trailing 1-bits: `0->0, 1->1, 2->0, 3->3, 5->1, ...`).
fn effective_quote_bs(bs: usize) -> usize {
    (1usize << bs.trailing_ones().min(usize::BITS - 1)) - 1
}

type OpenQuote = (usize, usize, u8);

fn parse_open_quote(bytes: &[u8], start: usize) -> Option<OpenQuote> {
    let mut bs = 0;
    while start + bs < bytes.len() && bytes[start + bs] == b'\\' {
        bs += 1;
    }
    let q = *bytes.get(start + bs)?;
    if !matches!(q, b'"' | b'\'') {
        return None;
    }
    let open_bs = effective_quote_bs(bs);
    Some((bs - open_bs, open_bs, q))
}

fn is_matching_quote_escape(open_bs: usize, close_bs: usize) -> bool {
    close_bs >= open_bs && (close_bs - open_bs) % (2 * (open_bs + 1)) == 0
}

/// Scan past a quoted value opened with `open_bs` backslashes and quote `q`.
/// Tracks exact backslash run-length parity so JSON nested to depth `d`
/// (`open_bs = 2^d - 1`, period `2 * (open_bs + 1)`) does not stop early at
/// inner escaped quotes.
fn scan_quoted_value_end(bytes: &[u8], start: usize, open_bs: usize, q: u8) -> usize {
    let mut k = start + open_bs + 1;
    while k < bytes.len() {
        if bytes[k] == q {
            let bs = count_backslashes_before(bytes, k);
            if is_matching_quote_escape(open_bs, bs) {
                if open_bs == 0 && q == b'\'' && k + 1 < bytes.len() && bytes[k + 1] == b'\'' {
                    k += 2;
                    continue;
                }
                return k + 1;
            }
        }
        k += 1;
    }
    bytes.len()
}

fn push_quote(out: &mut String, bs: usize, q: u8) {
    for _ in 0..bs {
        out.push('\\');
    }
    out.push(q as char);
}

fn push_redacted_quoted(out: &mut String, open_bs: usize, q: u8) {
    push_quote(out, open_bs, q);
    out.push_str("[REDACTED]");
    push_quote(out, open_bs, q);
}

fn scan_auth_token(bytes: &[u8], ws: usize) -> Option<(usize, Option<OpenQuote>)> {
    if let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, ws) {
        let end = scan_quoted_value_end(bytes, ws + prefix_bs, open_bs, q);
        return Some((end, Some((prefix_bs, open_bs, q))));
    }
    let mut end = ws;
    while end < bytes.len() && is_bearer_token_byte(bytes[end]) {
        end += 1;
    }
    (end > ws).then_some((end, None))
}

fn push_redacted_auth_token(out: &mut String, quote: Option<OpenQuote>) {
    match quote {
        Some((prefix_bs, open_bs, q)) => {
            for _ in 0..prefix_bs {
                out.push('\\');
            }
            push_redacted_quoted(out, open_bs, q);
        }
        None => out.push_str("[REDACTED]"),
    }
}

fn skip_matching_close_quote(bytes: &[u8], key_start: usize, mut j: usize) -> usize {
    // Without a quote here the walk back below is useless, and quadratic on `token-token-...`.
    if !matches!(bytes.get(j), Some(b'"' | b'\'' | b'\\')) {
        return j;
    }
    let mut open = key_start;
    while open > 0
        && (bytes[open - 1].is_ascii_alphanumeric()
            || matches!(bytes[open - 1], b'_' | b'-' | b'.' | b'/'))
    {
        open -= 1;
    }
    if open > 0 && matches!(bytes[open - 1], b'"' | b'\'') {
        let q = bytes[open - 1];
        let key_bs = effective_quote_bs(count_backslashes_before(bytes, open - 1));
        if j + key_bs < bytes.len()
            && bytes[j..j + key_bs].iter().all(|&b| b == b'\\')
            && bytes[j + key_bs] == q
        {
            j += key_bs + 1;
        }
    }
    j
}

/// Schemes followed by one opaque credential. `Bearer` also has its own standalone pass.
const AUTH_SCHEMES: &[&[u8]] = &[b"bearer", b"basic", b"token", b"apikey"];
/// Schemes followed by multi-parameter credentials extending to the end of the header line.
const MULTI_PARAM_AUTH_SCHEMES: &[&[u8]] = &[b"digest", b"aws4-hmac-sha256"];

fn redact_auth_header_into(input: &str, out: &mut String) {
    let mut i = 0;
    while i < input.len() {
        if let Some(end) = redact_auth_header_at(input, i, out) {
            i = end;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

/// If an `Authorization` header with a known scheme starts at `i`, append it with the credential
/// redacted and return where it ends.
fn redact_auth_header_at(input: &str, i: usize, out: &mut String) -> Option<usize> {
    const NAME: &[u8] = b"authorization";
    let bytes = input.as_bytes();
    if !starts_with_ascii_ci(&bytes[i..], NAME) {
        return None;
    }
    let colon = skip_ascii_ws(bytes, skip_matching_close_quote(bytes, i, i + NAME.len()));
    if bytes.get(colon) != Some(&b':') {
        return None;
    }
    let value = skip_ascii_ws(bytes, colon + 1);
    let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, value) else {
        let (cred, is_multi_param) = auth_credential_start(bytes, value)?;
        let (end, quote) = if is_multi_param {
            let mut end = cred;
            while end < bytes.len() && !matches!(bytes[end], b'\r' | b'\n') {
                end += 1;
            }
            while end > cred && matches!(bytes[end - 1], b' ' | b'\t') {
                end -= 1;
            }
            (end > cred).then_some((end, None))?
        } else {
            scan_auth_token(bytes, cred)?
        };
        out.push_str(&input[i..cred]);
        push_redacted_auth_token(out, quote);
        return Some(end);
    };
    let (cred, _) = auth_credential_start(bytes, value + prefix_bs + open_bs + 1)?;
    let end = scan_quoted_value_end(bytes, value + prefix_bs, open_bs, q);
    let is_empty_closed = end == cred + open_bs + 1
        && bytes[cred..cred + open_bs].iter().all(|&b| b == b'\\')
        && bytes[cred + open_bs] == q;
    if end <= cred || is_empty_closed {
        return None;
    }
    out.push_str(&input[i..cred]);
    out.push_str("[REDACTED]");
    push_quote(out, open_bs, q);
    Some(end)
}

/// Start of the credential after the auth scheme at `pos`, plus whether the scheme uses
/// multi-parameter values extending to the end of the header line. `Token token="..."` is left to
/// the key-value pass.
fn auth_credential_start(bytes: &[u8], pos: usize) -> Option<(usize, bool)> {
    let (scheme, is_multi_param) = AUTH_SCHEMES
        .iter()
        .map(|&s| (s, false))
        .chain(MULTI_PARAM_AUTH_SCHEMES.iter().map(|&s| (s, true)))
        .find(|&(s, _)| starts_with_ascii_ci(&bytes[pos..], s))?;
    let scheme_end = pos + scheme.len();
    let blanks = bytes[scheme_end..]
        .iter()
        .take_while(|b| matches!(b, b' ' | b'\t'))
        .count();
    let cred = scheme_end + blanks;
    (blanks > 0 && !starts_with_ascii_ci(&bytes[cred..], b"token="))
        .then_some((cred, is_multi_param))
}

fn skip_ascii_ws(bytes: &[u8], pos: usize) -> usize {
    pos + bytes[pos..]
        .iter()
        .take_while(|b| b.is_ascii_whitespace())
        .count()
}

const SECRET_KV_KEYS: &[&[u8]] = &[
    b"secret_access_key",
    b"secretaccesskey",
    b"private_key",
    b"private-key",
    b"privatekey",
    b"card_number",
    b"card-number",
    b"cardnumber",
    b"pgpassword",
    b"passphrase",
    b"secretkey",
    b"secret_key",
    b"secret-key",
    b"password",
    b"api_key",
    b"api-key",
    b"apikey",
    b"passwd",
    b"secret",
    b"token",
    b"pwd",
    b"ssn",
    b"cvv",
];

fn contains_ascii_ci(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

fn starts_with_ascii_ci(bytes: &[u8], needle: &[u8]) -> bool {
    bytes.len() >= needle.len() && bytes[..needle.len()].eq_ignore_ascii_case(needle)
}

/// Single-pass case-insensitive scan for any secret key-value hint keyword.
fn has_secret_kv_hint(bytes: &[u8]) -> bool {
    for i in 0..bytes.len() {
        let tail = &bytes[i..];
        let matched = match bytes[i].to_ascii_lowercase() {
            b'p' => {
                starts_with_ascii_ci(tail, b"password")
                    || starts_with_ascii_ci(tail, b"passwd")
                    || starts_with_ascii_ci(tail, b"private_key")
                    || starts_with_ascii_ci(tail, b"private-key")
                    || starts_with_ascii_ci(tail, b"privatekey")
                    || starts_with_ascii_ci(tail, b"passphrase")
                    || starts_with_ascii_ci(tail, b"pwd")
            }
            b's' => starts_with_ascii_ci(tail, b"secret") || starts_with_ascii_ci(tail, b"ssn"),
            b't' => starts_with_ascii_ci(tail, b"token"),
            b'a' => {
                starts_with_ascii_ci(tail, b"api_key")
                    || starts_with_ascii_ci(tail, b"api-key")
                    || starts_with_ascii_ci(tail, b"apikey")
            }
            b'c' => {
                starts_with_ascii_ci(tail, b"cvv")
                    || starts_with_ascii_ci(tail, b"card_number")
                    || starts_with_ascii_ci(tail, b"card-number")
                    || starts_with_ascii_ci(tail, b"cardnumber")
            }
            _ => false,
        };
        if matched {
            return true;
        }
    }
    false
}

fn match_secret_kv_key(bytes: &[u8], i: usize) -> Option<usize> {
    for &key in SECRET_KV_KEYS {
        let end = i + key.len();
        if end <= bytes.len()
            && bytes[i..end].eq_ignore_ascii_case(key)
            && (end == bytes.len() || !is_word_byte(bytes[end]))
        {
            return Some(key.len());
        }
    }
    None
}

/// Allow underscore/hyphen-prefixed compound keys (`db_password`, `x-api-key`) and camelCase ones
/// (`accessToken`, `DBPassword`) while avoiding mid-identifier false positives.
fn is_secret_key_start(bytes: &[u8], i: usize) -> bool {
    i == 0
        || !bytes[i - 1].is_ascii_alphanumeric()
        || (bytes[i].is_ascii_uppercase()
            && (bytes[i - 1].is_ascii_lowercase()
                || bytes.get(i + 1).is_some_and(u8::is_ascii_lowercase)))
}

/// Whether the `,`, `;` or `&` at `pos` separates fields instead of being part of a password.
fn is_field_separator(bytes: &[u8], pos: usize) -> bool {
    let next = pos + 1;
    let key_len = bytes[next..]
        .iter()
        .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        .count();
    match bytes.get(next + key_len) {
        None => key_len == 0,
        Some(b'=' | b':') => key_len > 0,
        Some(b) => {
            key_len == 0 && (b.is_ascii_whitespace() || parse_open_quote(bytes, next).is_some())
        }
    }
}

/// End of an unquoted secret. Delimiters are legal password bytes, so they end the value only
/// where a new field, a quote, whitespace or the end of the text follows.
fn scan_unquoted_value_end(bytes: &[u8], start: usize) -> usize {
    let mut k = start;
    while k < bytes.len() && !bytes[k].is_ascii_whitespace() {
        match bytes[k] {
            b',' | b';' | b'&' if is_field_separator(bytes, k) => return k,
            b')' | b'>' | b'}' | b']' => {
                let closers = k;
                while matches!(bytes.get(k), Some(b')' | b'>' | b'}' | b']')) {
                    k += 1;
                }
                let is_end = match bytes.get(k) {
                    None | Some(b'"' | b'\'') => true,
                    Some(b',' | b';' | b'&') => is_field_separator(bytes, k),
                    Some(b) => b.is_ascii_whitespace(),
                };
                if is_end {
                    return closers;
                }
            }
            b'(' | b'[' => k = scan_bracketed_strings_end(bytes, k + 1),
            _ => k += 1,
        }
    }
    k
}

/// End of the last of the comma-separated quoted strings starting at `pos`, just after an opening
/// bracket (`Some("...")`, `["...", "..."]`), or `pos` when no quoted string follows.
fn scan_bracketed_strings_end(bytes: &[u8], pos: usize) -> usize {
    let mut end = pos;
    let mut next = skip_ascii_ws(bytes, pos);
    while let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, next) {
        end = scan_quoted_value_end(bytes, next + prefix_bs, open_bs, q);
        let comma = skip_ascii_ws(bytes, end);
        if bytes.get(comma) != Some(&b',') {
            break;
        }
        next = skip_ascii_ws(bytes, comma + 1);
    }
    end
}

/// Scan past a balanced `{...}` or `[...]` value, skipping quoted strings.
fn scan_balanced_json_end(bytes: &[u8], start: usize) -> Option<usize> {
    let open = *bytes.get(start)?;
    let close = match open {
        b'{' => b'}',
        b'[' => b']',
        _ => return None,
    };
    let mut k = start + 1;
    let mut depth = 1usize;
    while k < bytes.len() {
        if let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, k) {
            k = scan_quoted_value_end(bytes, k + prefix_bs, open_bs, q);
            continue;
        }
        let b = bytes[k];
        if b == open {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(k + 1);
            }
        }
        k += 1;
    }
    None
}

fn redact_password_kv_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut json_bounds: Vec<(usize, usize)> = Vec::new();

    while i < bytes.len() {
        if advance_json_bounds(input, &mut i, &mut json_bounds, out) {
            continue;
        }
        if is_secret_key_start(bytes, i) {
            if let Some(key_len) = match_secret_kv_key(bytes, i) {
                let mut j = skip_matching_close_quote(bytes, i, i + key_len);
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                let valid_sep = j < bytes.len() && (bytes[j] == b'=' || bytes[j] == b':');
                if valid_sep {
                    let is_eq = bytes[j] == b'=';
                    j += 1;
                    // `=>`, `==`, and `:=`.
                    if j < bytes.len() && (bytes[j] == b'=' || (is_eq && bytes[j] == b'>')) {
                        j += 1;
                    }
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() {
                        if let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, j) {
                            let q_start = j + prefix_bs;
                            let k = scan_quoted_value_end(bytes, q_start, open_bs, q);
                            out.push_str(&input[i..q_start]);
                            push_redacted_quoted(out, open_bs, q);
                            i = k;
                            continue;
                        } else if let Some(tag_end) = parse_dollar_quote_tag(input, j) {
                            let tag = &input[j..tag_end];
                            let k = input[tag_end..]
                                .find(tag)
                                .map_or(input.len(), |rel| tag_end + rel + tag.len());
                            out.push_str(&input[i..j]);
                            out.push_str("$$[REDACTED]$$");
                            i = k;
                            continue;
                        } else if matches!(
                            bytes[j],
                            b'b' | b'B' | b'r' | b'R' | b'u' | b'U' | b'f' | b'F'
                        ) && parse_open_quote(bytes, j + 1).is_some()
                        {
                            let Some((prefix_bs, open_bs, q)) = parse_open_quote(bytes, j + 1)
                            else {
                                unreachable!()
                            };
                            let q_start = j + 1 + prefix_bs;
                            let k = scan_quoted_value_end(bytes, q_start, open_bs, q);
                            out.push_str(&input[i..q_start]);
                            push_redacted_quoted(out, open_bs, q);
                            i = k;
                            continue;
                        } else if let Some(plen) = sql_typed_string_prefix_len(bytes, j) {
                            let (sql_end, bound_open_bs) = json_bounds
                                .iter()
                                .rev()
                                .copied()
                                .find(|&(end, _)| j < end)
                                .map_or((bytes.len(), None), |(end, obs)| (end, Some(obs)));
                            let allow_backslash = matches!(bytes[j], b'E' | b'e');
                            let k = scan_sql_single_quoted_end(
                                &bytes[..sql_end],
                                j + plen + 1,
                                allow_backslash,
                                bound_open_bs,
                            );
                            out.push_str(&input[i..j]);
                            out.push_str("'[REDACTED]'");
                            i = k;
                            continue;
                        } else if matches!(bytes[j], b'{' | b'[') {
                            if let Some(k) = scan_balanced_json_end(bytes, j) {
                                let at_end = matches!(
                                    bytes.get(k),
                                    None | Some(
                                        b',' | b';'
                                            | b'&'
                                            | b')'
                                            | b'>'
                                            | b'}'
                                            | b']'
                                            | b'"'
                                            | b'\''
                                    )
                                ) || bytes[k].is_ascii_whitespace();
                                if at_end {
                                    if &bytes[j..k] == b"[SSN_REDACTED]" {
                                        out.push_str(&input[i..k]);
                                    } else {
                                        out.push_str(&input[i..j]);
                                        out.push_str("[REDACTED]");
                                    }
                                    i = k;
                                    continue;
                                }
                            }
                            let k = scan_unquoted_value_end(bytes, j);
                            if k > j {
                                out.push_str(&input[i..j]);
                                out.push_str("[REDACTED]");
                                i = k;
                                continue;
                            }
                        } else {
                            let k = scan_unquoted_value_end(bytes, j);
                            if k > j {
                                out.push_str(&input[i..j]);
                                if is_ssn_bytes(&bytes[j..k]) {
                                    out.push_str("[SSN_REDACTED]");
                                } else {
                                    out.push_str("[REDACTED]");
                                }
                                i = k;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        if bytes[i] == b'"' {
            let (scan_end, _) = current_json_bound(&json_bounds, bytes.len());
            let open_bs = effective_quote_bs(count_backslashes_before(bytes, i));
            if let Some(bound) = json_quote_bound(bytes, i, open_bs, scan_end) {
                json_bounds.push(bound);
            }
            out.push('"');
            i += 1;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn uri_scheme(bytes: &[u8], colon_pos: usize) -> Option<&[u8]> {
    let mut start = colon_pos;
    while start > 0
        && (bytes[start - 1].is_ascii_alphanumeric()
            || matches!(bytes[start - 1], b'+' | b'-' | b'.'))
    {
        start -= 1;
    }
    (start < colon_pos && bytes[start].is_ascii_alphabetic()).then_some(&bytes[start..colon_pos])
}

fn redact_connection_strings_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut tok_end = 0usize;

    while i < bytes.len() {
        let matched = if i + 3 <= bytes.len() && &bytes[i..i + 3] == b"://" {
            uri_scheme(bytes, i).map(|scheme| {
                let is_http =
                    scheme.eq_ignore_ascii_case(b"http") || scheme.eq_ignore_ascii_case(b"https");
                (3usize, is_http, "://")
            })
        } else if i + 2 <= bytes.len()
            && &bytes[i..i + 2] == b"//"
            && (i == 0
                || (!bytes[i - 1].is_ascii_alphanumeric()
                    && !matches!(bytes[i - 1], b':' | b'/' | b'_' | b'-' | b'.')))
        {
            Some((2usize, true, "//"))
        } else {
            None
        };
        if let Some((prefix_len, is_http, scheme_prefix)) = matched {
            let auth_start = i + prefix_len;
            // Authority slices up to the first `/`, `?`, or `#` are pairwise disjoint across
            // distinct `//` matches, so checking `authority_at` per match stays O(n) while
            // catching nested URIs embedded inside an outer URI's path, query, or fragment.
            let authority_end = bytes[auth_start..]
                .iter()
                .position(|&b| {
                    b.is_ascii_whitespace()
                        || matches!(b, b'/' | b'?' | b'#' | b'\'' | b'"' | b'>' | b'}' | b']')
                })
                .map_or(bytes.len(), |n| auth_start + n);
            let authority_at = bytes[auth_start..authority_end]
                .iter()
                .rposition(|&b| b == b'@')
                .map(|n| auth_start + n);
            let (at_info, auth_end) = if auth_start > tok_end {
                let advance_tok_end = |mut p: usize| {
                    while p < bytes.len()
                        && !bytes[p].is_ascii_whitespace()
                        && !matches!(
                            bytes[p],
                            b'\'' | b'"' | b')' | b'>' | b',' | b';' | b'}' | b']'
                        )
                    {
                        p += 1;
                    }
                    p
                };
                // RFC 3986 allows unencoded `,`, `;` and `)` in userinfo, so start from the last
                // '@' of the authority before looking for the token end.
                let mut end = advance_tok_end(authority_at.unwrap_or(auth_start));
                // Extend past sub-delims (`,`, `;`, `)`) when a password combines them with
                // `/`/`?`/`#` before `@` (for HTTP, only when authority before `/` is not `host:digits`).
                let allow_http_subdelim_ext = is_http && {
                    let auth_prefix = &bytes[auth_start..authority_end];
                    auth_prefix
                        .iter()
                        .position(|&b| b == b':')
                        .is_some_and(|c| {
                            let port_part = &auth_prefix[c + 1..];
                            port_part.is_empty() || !port_part.iter().all(u8::is_ascii_digit)
                        })
                };
                if (!is_http || allow_http_subdelim_ext)
                    && authority_at.is_none()
                    && end < bytes.len()
                    && matches!(bytes[end], b',' | b';' | b')')
                {
                    let mut p = end;
                    let mut found_at = None;
                    while p < bytes.len()
                        && !bytes[p].is_ascii_whitespace()
                        && !matches!(bytes[p], b'\'' | b'"' | b'>' | b'}' | b']')
                    {
                        if bytes[p] == b':' && bytes[p..].starts_with(b"://") {
                            break;
                        }
                        if bytes[p] == b'@' {
                            found_at = Some(p);
                        }
                        p += 1;
                    }
                    if let Some(at) = found_at {
                        end = advance_tok_end(at + 1);
                    }
                }
                tok_end = end;
                let scan_at = |range_end: usize| -> Option<(usize, usize)> {
                    for at_pos in (auth_start..range_end).rev() {
                        if bytes[at_pos] != b'@' {
                            continue;
                        }
                        let host = &bytes[at_pos + 1..tok_end];
                        let host_end = host
                            .iter()
                            .position(|&b| matches!(b, b'/' | b'?' | b'#'))
                            .unwrap_or(host.len());
                        if host_end > 0 {
                            return Some((at_pos, host_end));
                        }
                    }
                    None
                };
                let qf_pos = bytes[auth_start..tok_end]
                    .iter()
                    .position(|&b| matches!(b, b'?' | b'#'))
                    .map_or(tok_end, |rel| auth_start + rel);
                // Prefer '@' before '?'/'#' so query/fragment '@' cannot hijack authority
                // parsing; fall back across '?'/'#' only when no '/' precedes it and it is not
                // an HTTP `host:port?`/`#` URL (preserving passwords containing '#').
                let mut tok_last_at = scan_at(qf_pos).or_else(|| {
                    let before_qf = &bytes[auth_start..qf_pos];
                    if qf_pos == tok_end {
                        return None;
                    }
                    if let Some(slash) = before_qf.iter().position(|&b| b == b'/') {
                        let first_seg = &before_qf[..slash];
                        let has_non_digit_after_colon = !is_http
                            && first_seg.iter().position(|&b| b == b':').is_some_and(|c| {
                                first_seg[c + 1..].iter().any(|b| !b.is_ascii_digit())
                            });
                        return has_non_digit_after_colon
                            .then(|| scan_at(tok_end))
                            .flatten()
                            .filter(|&(at_pos, host_end)| {
                                bytes[qf_pos] == b'#'
                                    || !bytes[qf_pos + 1..at_pos].contains(&b'=')
                                    || at_pos + 1 + host_end < tok_end
                                    || bytes[at_pos + 1..at_pos + 1 + host_end].contains(&b':')
                            });
                    }
                    let is_http_host_port = is_http
                        && before_qf.iter().position(|&b| b == b':').is_some_and(|c| {
                            let host_part = &before_qf[..c];
                            let port_part = &before_qf[c + 1..];
                            (host_part.contains(&b'.')
                                || host_part.eq_ignore_ascii_case(b"localhost"))
                                && !port_part.is_empty()
                                && port_part.iter().all(u8::is_ascii_digit)
                        });
                    (!is_http_host_port).then(|| scan_at(tok_end)).flatten()
                });
                // libpq allows an empty host (`postgres://user:pw@/db?host=/socket`).
                if tok_last_at.is_none() {
                    tok_last_at = authority_at.map(|at| (at, 0));
                }
                (tok_last_at, tok_end)
            } else {
                let mut local_at = authority_at.map(|at| {
                    let host = &bytes[at + 1..authority_end];
                    let host_end = host
                        .iter()
                        .position(|&b| matches!(b, b',' | b';' | b')'))
                        .unwrap_or(host.len());
                    (at, host_end)
                });
                let mut local_end = authority_end;
                if local_at.is_none() && !is_http {
                    // Nested non-HTTP URI whose own password contains `/` (e.g. `?next=postgres://u:p/w@db/x`).
                    let mut p = auth_start;
                    let mut found_at = None;
                    while p < bytes.len()
                        && !bytes[p].is_ascii_whitespace()
                        && !matches!(bytes[p], b'\'' | b'"' | b'>' | b'}' | b']' | b'?' | b'#')
                    {
                        if bytes[p] == b':' && bytes[p..].starts_with(b"://") {
                            break;
                        }
                        if bytes[p] == b'@' {
                            found_at = Some(p);
                        }
                        p += 1;
                    }
                    if let Some(at) = found_at {
                        let host = &bytes[at + 1..p];
                        let host_end = host
                            .iter()
                            .position(|&b| matches!(b, b'/' | b'?' | b'#' | b',' | b';' | b')'))
                            .unwrap_or(host.len());
                        if host_end > 0 {
                            local_at = Some((at, host_end));
                            local_end = p;
                        }
                    }
                }
                (local_at, local_end)
            };
            if let Some((at_pos, host_end)) = at_info.filter(|&(p, _)| p >= auth_start) {
                let auth = &bytes[auth_start..auth_end];
                let at_rel = at_pos - auth_start;
                let host_authority = &auth[at_rel + 1..at_rel + 1 + host_end];
                let userinfo = &auth[..at_rel];
                if let Some(colon_rel) = userinfo.iter().position(|&b| b == b':') {
                    if colon_rel + 1 < at_rel && !userinfo[..colon_rel].contains(&b'/') {
                        let user_or_host = &userinfo[..colon_rel];
                        let pass = &userinfo[colon_rel + 1..];
                        let looks_like_host = user_or_host.contains(&b'.')
                            || user_or_host.eq_ignore_ascii_case(b"localhost");
                        let first_slash = pass.iter().position(|&b| b == b'/');
                        let looks_like_path_at = is_http
                            && looks_like_host
                            && first_slash.is_some_and(|s| {
                                s > 0
                                    && pass.ends_with(b"/")
                                    && pass[..s].iter().all(u8::is_ascii_digit)
                                    && !pass[s..].iter().any(|&b| matches!(b, b'@' | b'?' | b'#'))
                            })
                            && !host_authority.contains(&b'.')
                            && !host_authority.contains(&b':');
                        if !looks_like_path_at {
                            out.push_str(scheme_prefix);
                            out.push_str(&input[auth_start..auth_start + colon_rel + 1]);
                            out.push_str("[REDACTED]");
                            i = auth_start + at_rel;
                            continue;
                        }
                    }
                }
            }
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

const AWS_KEY_PREFIXES: &[&str] = &["AKIA", "ASIA", "AROA", "AIDA", "AGPA", "APKA"];

fn redact_aws_keys_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        // Allow underscore-prefixed keys like `aws_AKIA...` while still requiring
        // non-alphanumeric boundaries so longer random tokens aren't split mid-word.
        let at_start = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if at_start
            && i + 20 <= bytes.len()
            && AWS_KEY_PREFIXES
                .iter()
                .any(|p| &bytes[i..i + 4] == p.as_bytes())
            && bytes[i + 4..i + 20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && (i + 20 == bytes.len() || !bytes[i + 20].is_ascii_alphanumeric())
        {
            out.push_str("[AWS_KEY_REDACTED]");
            i += 20;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn is_high_entropy_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+')
}

fn is_base64_slash_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'+' | b'/')
}

fn looks_base64_slash_secret(token: &[u8]) -> bool {
    if token.len() != 40
        || token[0] == b'/'
        || token[token.len() - 1] == b'/'
        || !token.contains(&b'/')
    {
        return false;
    }
    let mut path_like_segments = 0usize;
    for seg in token.split(|&b| b == b'/') {
        if seg.is_empty() {
            return false;
        }
        if seg[0].is_ascii_alphabetic()
            && seg[1..]
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        {
            path_like_segments += 1;
        }
    }
    if path_like_segments >= 2 {
        return false;
    }
    let has_lower = token.iter().any(u8::is_ascii_lowercase);
    let has_upper = token.iter().any(u8::is_ascii_uppercase);
    let has_digit = token.iter().any(u8::is_ascii_digit);
    has_lower && has_upper && has_digit && shannon_entropy(token) >= 4.0
}

fn is_uuid_bytes(bytes: &[u8]) -> bool {
    bytes.len() == 36
        && bytes[8] == b'-'
        && bytes[13] == b'-'
        && bytes[18] == b'-'
        && bytes[23] == b'-'
        && bytes
            .iter()
            .enumerate()
            .all(|(idx, &b)| matches!(idx, 8 | 13 | 18 | 23) || b.is_ascii_hexdigit())
}

fn shannon_entropy(bytes: &[u8]) -> f64 {
    let mut counts = [0u32; 128];
    for &b in bytes {
        if (b as usize) < 128 {
            counts[b as usize] += 1;
        }
    }
    let len = bytes.len() as f64;
    counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / len;
            -p * p.log2()
        })
        .sum()
}

fn is_prefixed_secret_token(token: &[u8]) -> bool {
    const PREFIXES: &[&[u8]] = &[b"sk-", b"ghp_", b"xoxb-", b"AKIA"];
    PREFIXES
        .iter()
        .any(|p| token.len() >= p.len() + 8 && token.starts_with(p))
}

fn looks_high_entropy_secret(token: &[u8]) -> bool {
    if is_prefixed_secret_token(token) {
        return true;
    }
    if token.len() < 24 || is_uuid_bytes(token) {
        return false;
    }
    if token.len() <= 24 && (token.starts_with(b"0x") || token.starts_with(b"0X")) {
        return false;
    }
    let mut has_lower = false;
    let mut has_upper = false;
    let mut has_digit = false;
    let mut has_sym = false;
    for &b in token {
        if b.is_ascii_lowercase() {
            has_lower = true;
        } else if b.is_ascii_uppercase() {
            has_upper = true;
        } else if b.is_ascii_digit() {
            has_digit = true;
        } else {
            has_sym = true;
        }
    }
    let classes = usize::from(has_lower)
        + usize::from(has_upper)
        + usize::from(has_digit)
        + usize::from(has_sym);
    let can_be_3class = classes >= 3;
    let can_be_long = token.len() >= 32 && has_digit && (has_lower || has_upper);
    if !can_be_3class && !can_be_long {
        return false;
    }
    let entropy = shannon_entropy(token);
    (can_be_3class && entropy >= 3.8) || (can_be_long && entropy >= 3.5)
}

fn redact_high_entropy_tokens_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;

    while i < bytes.len() {
        let b = bytes[i];
        // Detect unlabelled 40-char base64 secrets containing `/` (e.g., AWS secret access keys)
        // without splitting on `/` or matching path-like strings.
        if is_base64_slash_byte(b)
            && (i == 0 || !is_base64_slash_byte(bytes[i - 1]))
            && i + 40 <= bytes.len()
            && (i + 40 == bytes.len() || !is_base64_slash_byte(bytes[i + 40]))
            && bytes[i..i + 40].iter().all(|&c| is_base64_slash_byte(c))
            && looks_base64_slash_secret(&bytes[i..i + 40])
        {
            out.push_str(&input[copy_from..i]);
            out.push_str("[HIGH_ENTROPY_REDACTED]");
            i += 40;
            copy_from = i;
            continue;
        }
        if is_high_entropy_token_byte(b) {
            let mut end = i + 1;
            while end < bytes.len() && is_high_entropy_token_byte(bytes[end]) {
                end += 1;
            }
            // Include trailing base64 padding (`=` / `==`) only at the end of a token so
            // `key=value` delimiters stay intact.
            let mut pad = 0usize;
            while pad < 2 && end + pad < bytes.len() && bytes[end + pad] == b'=' {
                pad += 1;
            }
            if pad > 0
                && (end + pad == bytes.len() || !is_high_entropy_token_byte(bytes[end + pad]))
            {
                end += pad;
            }
            if looks_high_entropy_secret(&bytes[i..end]) {
                out.push_str(&input[copy_from..i]);
                out.push_str("[HIGH_ENTROPY_REDACTED]");
                copy_from = end;
            }
            i = end;
            continue;
        }
        i += 1;
    }
    out.push_str(&input[copy_from..]);
}

pub(super) fn find_quoted_email_open(
    bytes: &[u8],
    close_q: usize,
    min_bound: usize,
) -> Option<usize> {
    if bytes.get(close_q) != Some(&b'"') {
        return None;
    }
    let close_bs = count_backslashes_before(bytes, close_q);
    let min_pos = min_bound.max(close_q.saturating_sub(66));
    let mut p = close_q;
    while p > min_pos {
        p -= 1;
        if matches!(bytes[p], b'\n' | b'\r') {
            break;
        }
        if bytes[p] == b'"' {
            let bs = effective_quote_bs(count_backslashes_before(bytes, p));
            if !is_matching_quote_escape(bs, close_bs) {
                continue;
            }
            let inner = &bytes[p + 1..close_q];
            let has_content = inner
                .iter()
                .any(|&b| b.is_ascii_alphanumeric() || b >= 0x80);
            if has_content && p >= min_bound.saturating_add(bs) {
                return Some(p - bs);
            }
            break;
        }
    }
    None
}

fn redact_emails_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut last_end = 0usize;
    let mut i = 0;

    while i < bytes.len() {
        let at_len = if bytes[i] == b'@' {
            1
        } else if bytes[i..].starts_with(b"%40") {
            3
        } else {
            0
        };
        if at_len > 0 {
            let domain = i + at_len;
            let mut end = domain;
            for ch in input[domain..].chars() {
                if is_email_domain_char(ch) {
                    end += ch.len_utf8();
                } else {
                    break;
                }
            }
            while end > domain && matches!(bytes[end - 1], b'.' | b'-') {
                end -= 1;
            }
            // Strip comment/suffix text glued after a TLD hyphen (e.g., `alice@example.com--note`).
            if let Some(dot_rel) = bytes[domain..end].iter().rposition(|&b| b == b'.') {
                let tld_start = domain + dot_rel + 1;
                let tld = &bytes[tld_start..end];
                if starts_with_ascii_ci(tld, b"xn--") {
                    if let Some(extra_dash) = tld[4..].windows(2).position(|w| w == b"--") {
                        end = tld_start + 4 + extra_dash;
                    }
                } else if let Some(dash_rel) = tld.iter().position(|&b| b == b'-') {
                    end = tld_start + dash_rel;
                }
            }
            // Check the domain before walking back: `%40` bytes are local-part bytes too, so walking
            // back from every one of them would be quadratic.
            if !is_valid_email_domain(&input[domain..end]) {
                i += 1;
                continue;
            }
            let mut start = i;
            // Never walk backward into an already-matched email span (prevents overlapping slice panic).
            while start > last_end {
                let Some(ch) = input[last_end..start].chars().next_back() else {
                    break;
                };
                if is_email_local_char(ch) {
                    start -= ch.len_utf8();
                } else {
                    break;
                }
            }
            // Trim leading dots (e.g., `.alice@example.com`) instead of skipping redaction.
            while start < i && bytes[start] == b'.' {
                start += 1;
            }
            // Support RFC 5322 quoted local parts (e.g., `"john doe"@example.com` or `\"a b\"@example.com`).
            if start == i && start > last_end && bytes[start - 1] == b'"' {
                if let Some(open) = find_quoted_email_open(bytes, start - 1, last_end) {
                    start = open;
                }
            }
            if start < i {
                spans.push((start, end));
                last_end = end;
                i = end;
                continue;
            }
        }
        i += 1;
    }

    replace_spans_into(input, &spans, "[EMAIL_REDACTED]", out);
}

fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn is_email_local_char(ch: char) -> bool {
    if ch.is_ascii() {
        is_email_local_byte(ch as u8)
    } else {
        ch.is_alphanumeric() || is_combining_mark(ch)
    }
}

fn is_email_domain_char(ch: char) -> bool {
    if ch.is_ascii() {
        ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-')
    } else {
        ch.is_alphanumeric() || is_combining_mark(ch)
    }
}

fn is_valid_email_domain(domain: &str) -> bool {
    let Some((host, tld)) = domain.rsplit_once('.') else {
        return false;
    };
    let valid_tld = if starts_with_ascii_ci(tld.as_bytes(), b"xn--") {
        tld.len() >= 6
            && tld.as_bytes()[4..]
                .iter()
                .all(|b| b.is_ascii_alphanumeric() || *b == b'-')
            && !tld.ends_with('-')
    } else {
        let mut chars = tld.chars();
        let at_least_two = chars.next().is_some() && chars.next().is_some();
        at_least_two
            && tld.chars().all(|ch| {
                if ch.is_ascii() {
                    ch.is_ascii_alphabetic()
                } else {
                    ch.is_alphabetic() || is_combining_mark(ch)
                }
            })
    };
    !host.is_empty() && !host.starts_with(['.', '-']) && !host.ends_with('-') && valid_tld
}

fn is_ssn_bytes(bytes: &[u8]) -> bool {
    bytes.len() == 11
        && bytes[0..3].iter().all(u8::is_ascii_digit)
        && bytes[3] == b'-'
        && bytes[4..6].iter().all(u8::is_ascii_digit)
        && bytes[6] == b'-'
        && bytes[7..11].iter().all(u8::is_ascii_digit)
}

fn redact_ssns_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let valid_left = i == 0 || (!bytes[i - 1].is_ascii_digit() && bytes[i - 1] != b'-');
        let valid_right = i + 11 == bytes.len()
            || (i + 11 < bytes.len() && !bytes[i + 11].is_ascii_digit() && bytes[i + 11] != b'-');

        if valid_left && i + 11 <= bytes.len() && valid_right && is_ssn_bytes(&bytes[i..i + 11]) {
            out.push_str("[SSN_REDACTED]");
            i += 11;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn passes_luhn(digits: &[u8]) -> bool {
    if !digits.iter().any(|&d| d != b'0') {
        return false;
    }
    let mut sum = 0u32;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut v = u32::from(d - b'0');
        if double {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
        double = !double;
    }
    sum % 10 == 0
}

fn redact_pans_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;
    let mut digits = [0u8; 20];

    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let left_ok = i == 0 || (!bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'-');
            if left_ok {
                let mut pos = i;
                let mut digit_len = 0usize;
                let mut groups = 0usize;
                let mut sep: Option<u8> = None;
                let mut valid_groups = true;

                loop {
                    let g_start = pos;
                    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                        if digit_len < digits.len() {
                            digits[digit_len] = bytes[pos];
                        }
                        digit_len += 1;
                        pos += 1;
                    }
                    let g_len = pos - g_start;
                    if g_len == 0 || g_len > 6 || (groups == 0 && g_len < 3) || digit_len > 19 {
                        valid_groups = false;
                        break;
                    }
                    groups += 1;

                    let next_sep = bytes.get(pos).copied().filter(|&b| b == b'-' || b == b' ');
                    match (sep, next_sep) {
                        (None, Some(s)) if bytes.get(pos + 1).is_some_and(u8::is_ascii_digit) => {
                            sep = Some(s);
                            pos += 1;
                        }
                        (Some(s), Some(ns))
                            if s == ns && bytes.get(pos + 1).is_some_and(u8::is_ascii_digit) =>
                        {
                            if g_len < 3 {
                                valid_groups = false;
                                break;
                            }
                            pos += 1;
                        }
                        _ => break,
                    }
                }

                let right_ok = pos == bytes.len()
                    || (!bytes[pos].is_ascii_alphanumeric() && bytes[pos] != b'-');
                if valid_groups
                    && groups >= 3
                    && (13..=19).contains(&digit_len)
                    && right_ok
                    && passes_luhn(&digits[..digit_len])
                {
                    out.push_str(&input[copy_from..i]);
                    out.push_str("[CARD_REDACTED]");
                    i = pos;
                    copy_from = i;
                    continue;
                }
            }
        }
        i += 1;
    }
    out.push_str(&input[copy_from..]);
}

const MAX_DOLLAR_QUOTE_TAG_BYTES: usize = 128;

fn sql_typed_string_prefix_len(bytes: &[u8], i: usize) -> Option<usize> {
    if i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_') {
        return None;
    }
    if matches!(
        bytes[i],
        b'E' | b'e' | b'X' | b'x' | b'N' | b'n' | b'B' | b'b'
    ) && bytes.get(i + 1) == Some(&b'\'')
    {
        return Some(1);
    }
    if matches!(bytes[i], b'U' | b'u')
        && bytes.get(i + 1) == Some(&b'&')
        && bytes.get(i + 2) == Some(&b'\'')
    {
        return Some(2);
    }
    None
}

fn scan_sql_single_quoted_end(
    bytes: &[u8],
    start: usize,
    allow_backslash: bool,
    bound_open_bs: Option<usize>,
) -> usize {
    let mut j = start;
    let mut bs_run = 0usize;
    while j < bytes.len() {
        if allow_backslash && bytes[j] == b'\\' {
            bs_run += 1;
            j += 1;
            continue;
        }
        if bytes[j] == b'\'' {
            let escaped = allow_backslash
                && if let Some(obs) = bound_open_bs {
                    let unit = 2 * (obs + 1);
                    bs_run % 2 == 1 || bs_run % (2 * unit) == unit
                } else {
                    bs_run % 2 == 1
                };
            bs_run = 0;
            if escaped {
                j += 1;
                continue;
            }
            if j + 1 < bytes.len() && bytes[j + 1] == b'\'' {
                j += 2;
                continue;
            }
            j += 1;
            match continued_literal_start(bytes, j).filter(|_| allow_backslash) {
                Some(next) => {
                    j = next;
                    continue;
                }
                None => return j,
            }
        }
        bs_run = 0;
        j += 1;
    }
    bytes.len()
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

fn parse_dollar_quote_tag(input: &str, start: usize) -> Option<usize> {
    let rest = input[start..].strip_prefix('$')?;
    let mut chars = rest.char_indices();
    let (_, first) = chars.next()?;
    if first == '$' {
        return Some(start + 2);
    }
    if !(first.is_alphabetic() || first == '_') {
        return None;
    }
    for (idx, ch) in chars {
        if idx > MAX_DOLLAR_QUOTE_TAG_BYTES {
            return None;
        }
        if ch == '$' {
            return Some(start + 1 + idx + 1);
        }
        if !(ch.is_alphanumeric() || ch == '_') {
            return None;
        }
    }
    None
}

fn has_valid_ident_apostrophe(inner: &[u8]) -> bool {
    if !inner.is_empty() && sql_typed_string_prefix_len(inner, 0).is_some() {
        return false;
    }
    let mut seen = false;
    for (idx, &b) in inner.iter().enumerate() {
        if b == b'\'' {
            if seen
                || idx == 0
                || idx + 1 == inner.len()
                || !inner[idx - 1].is_ascii_alphanumeric()
                || !inner[idx + 1].is_ascii_alphanumeric()
            {
                return false;
            }
            seen = true;
        }
    }
    true
}

fn is_english_contraction(bytes: &[u8], quote_pos: usize) -> bool {
    if quote_pos == 0 || !bytes[quote_pos - 1].is_ascii_alphabetic() {
        return false;
    }
    let mut end = quote_pos + 1;
    while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
        end += 1;
    }
    // Must not be followed by a digit or closing quote (e.g., `pw's'`, `I'm1`).
    if matches!(bytes.get(end), Some(b) if b.is_ascii_alphanumeric() || *b == b'\'') {
        return false;
    }
    let suffix = &bytes[quote_pos + 1..end];
    // Single-letter `I` contractions (`I'm`, `I'd`, `I've`, `I'll`).
    let is_single_i = matches!(bytes[quote_pos - 1], b'I' | b'i')
        && (quote_pos == 1 || !bytes[quote_pos - 2].is_ascii_alphanumeric());
    if is_single_i {
        return suffix.eq_ignore_ascii_case(b"m")
            || suffix.eq_ignore_ascii_case(b"d")
            || suffix.eq_ignore_ascii_case(b"ve")
            || suffix.eq_ignore_ascii_case(b"ll");
    }
    if quote_pos < 2 || !bytes[quote_pos - 2].is_ascii_alphabetic() {
        return false;
    }
    // Only allow real English contraction suffixes so `pw'secret'` is never treated as a contraction.
    matches!(suffix.len(), 1 | 2)
        && (suffix.eq_ignore_ascii_case(b"s")
            || suffix.eq_ignore_ascii_case(b"t")
            || suffix.eq_ignore_ascii_case(b"d")
            || suffix.eq_ignore_ascii_case(b"m")
            || suffix.eq_ignore_ascii_case(b"re")
            || suffix.eq_ignore_ascii_case(b"ve")
            || suffix.eq_ignore_ascii_case(b"ll"))
}

fn build_block_comment_ends(bytes: &[u8], start: usize) -> HashMap<usize, usize> {
    let mut ends = HashMap::new();
    let mut stack = Vec::new();
    let mut j = start;
    while j + 1 < bytes.len() {
        if bytes[j] == b'/' && bytes[j + 1] == b'*' {
            stack.push(j);
            j += 2;
        } else if bytes[j] == b'*' && bytes[j + 1] == b'/' {
            if let Some(open) = stack.pop() {
                ends.insert(open, j + 2);
            }
            j += 2;
        } else {
            j += 1;
        }
    }
    ends
}

fn is_preceded_by_path_glob(bytes: &[u8], i: usize) -> bool {
    if i == 0 {
        return false;
    }
    if bytes[i - 1] == b'/' {
        return true;
    }
    let mut p = i;
    while p > 0
        && (bytes[p - 1].is_ascii_alphanumeric() || matches!(bytes[p - 1], b'.' | b'_' | b'-'))
    {
        p -= 1;
    }
    let seg = &bytes[p..i];
    if seg.is_empty() {
        return false;
    }
    seg == b"." || seg == b".." || (p > 0 && bytes[p - 1] == b'/')
}

fn current_json_bound(json_bounds: &[(usize, usize)], len: usize) -> (usize, Option<usize>) {
    json_bounds
        .last()
        .map_or((len, None), |&(end, obs)| (end, Some(obs)))
}

fn advance_json_bounds(
    input: &str,
    i: &mut usize,
    json_bounds: &mut Vec<(usize, usize)>,
    out: &mut String,
) -> bool {
    let mut closed_json_quote = None;
    while json_bounds.last().is_some_and(|&(end, _)| *i >= end) {
        let (end, obs) = json_bounds.pop().unwrap();
        if *i == end {
            closed_json_quote = Some(obs);
        }
    }
    if let Some(obs) = closed_json_quote {
        let close_end = (*i + obs + 1).min(input.len());
        out.push_str(&input[*i..close_end]);
        *i = close_end;
        return true;
    }
    false
}

fn json_quote_bound(
    bytes: &[u8],
    i: usize,
    open_bs: usize,
    scan_end: usize,
) -> Option<(usize, usize)> {
    let close_end = scan_quoted_value_end(bytes, i - open_bs, open_bs, b'"');
    let content_end = if close_end > open_bs
        && bytes[close_end - 1] == b'"'
        && is_matching_quote_escape(open_bs, count_backslashes_before(bytes, close_end - 1))
    {
        close_end - 1 - open_bs
    } else {
        close_end
    };
    (content_end > i + 1 && content_end <= scan_end).then_some((content_end, open_bs))
}

fn redact_sql_literals_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut block_comment_ends: Option<HashMap<usize, usize>> = None;
    let mut json_bounds: Vec<(usize, usize)> = Vec::new();

    while i < bytes.len() {
        if advance_json_bounds(input, &mut i, &mut json_bounds, out) {
            continue;
        }
        let (scan_end, bound_open_bs) = current_json_bound(&json_bounds, bytes.len());

        // Skip SQL line comments (`-- ...\n`) only when `--` is followed by whitespace
        // and not preceded by `-`, so CLI flags (`--flag`) and separators (`---`) do not
        // disable SQL literal redaction.
        // shortcut: --comment without trailing whitespace is indistinguishable from CLI --flag (e.g. --flag 'secret'); upgrade when SQL-only context is known.
        let preceded_by_dash = i > 0 && bytes[i - 1] == b'-';
        if !preceded_by_dash
            && i + 2 < scan_end
            && bytes[i] == b'-'
            && bytes[i + 1] == b'-'
            && bytes[i + 2].is_ascii_whitespace()
        {
            let mut j = i + 2;
            while j < scan_end && !matches!(bytes[j], b'\n' | b'\r') {
                if let Some(obs) = bound_open_bs {
                    if matches!(bytes[j], b'n' | b'r') {
                        let unit = obs + 1;
                        let bs = count_backslashes_before(bytes, j);
                        if bs >= unit && (bs - unit) % (2 * unit) == 0 {
                            break;
                        }
                    }
                }
                j += 1;
            }
            if j < scan_end {
                j += 1;
            }
            out.push_str(&input[i..j]);
            i = j;
            continue;
        }

        // Skip SQL block comments (`/* ... */`, supporting PostgreSQL nesting) only when
        // not preceded by a path glob (`/`, `<seg>/...`, `.`, `..`) and a matching `*/` exists.
        if !is_preceded_by_path_glob(bytes, i)
            && i + 1 < scan_end
            && bytes[i] == b'/'
            && bytes[i + 1] == b'*'
        {
            let matched_end = if let Some(ends) = &block_comment_ends {
                ends.get(&i).copied().filter(|&end| end <= scan_end)
            } else {
                let mut j = i + 2;
                let mut depth = 1usize;
                while j < scan_end && depth > 0 {
                    if j + 1 < scan_end && bytes[j] == b'/' && bytes[j + 1] == b'*' {
                        depth += 1;
                        j += 2;
                    } else if j + 1 < scan_end && bytes[j] == b'*' && bytes[j + 1] == b'/' {
                        depth -= 1;
                        j += 2;
                    } else {
                        j += 1;
                    }
                }
                if depth == 0 {
                    Some(j)
                } else {
                    block_comment_ends = Some(build_block_comment_ends(bytes, i));
                    None
                }
            };
            if let Some(end) = matched_end {
                out.push_str(&input[i..end]);
                i = end;
                continue;
            }
        }

        // Skip simple double-quoted SQL identifiers (`"..."`, with `""` escapes),
        // but scan inside JSON strings or double-quoted SQL statements.
        if bytes[i] == b'"' {
            let open_bs = effective_quote_bs(count_backslashes_before(bytes, i));
            let max_j = i.saturating_add(65).saturating_add(open_bs);
            let mut j = i + 1;
            let mut closed = false;
            while j < bytes.len() && j <= max_j {
                if bytes[j] == b'"' {
                    if open_bs == 0 {
                        if j + 1 < bytes.len() && bytes[j + 1] == b'"' {
                            j += 2;
                            continue;
                        }
                        j += 1;
                        closed = true;
                        break;
                    } else if count_backslashes_before(bytes, j) == open_bs {
                        j += 1;
                        closed = true;
                        break;
                    }
                }
                j += 1;
            }
            if closed && j >= i + 2 + open_bs {
                let inner = &bytes[i + 1..j - 1 - open_bs];
                let dollar_count = inner.iter().filter(|&&b| b == b'$').count();
                let is_simple_ident = inner.len() <= 64
                    && has_valid_ident_apostrophe(inner)
                    && dollar_count < 2
                    && !inner.iter().any(|&b| {
                        b.is_ascii_whitespace()
                            || matches!(b, b'=' | b';' | b'(' | b')' | b',' | b'\\')
                    });
                if is_simple_ident {
                    out.push_str(&input[i..j]);
                    i = j;
                    continue;
                }
            }
            if let Some(bound) = json_quote_bound(bytes, i, open_bs, scan_end) {
                json_bounds.push(bound);
            }
            out.push('"');
            i += 1;
            continue;
        }

        // PostgreSQL dollar-quoted string literals (`$$...$$` and `$tag$...$tag$`).
        if let Some(tag_end) = parse_dollar_quote_tag(&input[..scan_end], i) {
            let tag = &input[i..tag_end];
            let j = input[tag_end..scan_end]
                .find(tag)
                .map_or(scan_end, |rel| tag_end + rel + tag.len());
            out.push_str("$$[REDACTED]$$");
            i = j;
            continue;
        }

        // PostgreSQL typed/escaped string prefixes (`E'...'`, `X'...'`, `N'...'`, `B'...'`, `U&'...'`).
        if let Some(plen) = sql_typed_string_prefix_len(&bytes[..scan_end], i) {
            let allow_backslash = matches!(bytes[i], b'E' | b'e');
            let j = scan_sql_single_quoted_end(
                &bytes[..scan_end],
                i + plen + 1,
                allow_backslash,
                bound_open_bs,
            );
            out.push_str("'[REDACTED]'");
            i = j;
            continue;
        }

        if bytes[i] == b'\'' && !is_english_contraction(&bytes[..scan_end], i) {
            // Standard SQL strings (`standard_conforming_strings = on`): `\` is literal,
            // only `''` escapes a quote, and strings may span multiple lines.
            // shortcut: assumes standard_conforming_strings=on (E'...' handles \'); upgrade if legacy backslash-escaped plain SQL literals must be distinguished.
            let j = scan_sql_single_quoted_end(&bytes[..scan_end], i + 1, false, None);
            // Redact both closed and truncated/unterminated SQL string literals.
            out.push_str("'[REDACTED]'");
            i = j;
            continue;
        }
        let ch = input[i..].chars().next().expect("valid utf-8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn is_internal_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_private() || ip.is_loopback() || ip.is_unspecified()
}

fn is_internal_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_internal_ipv4(v4);
    }
    let seg0 = ip.segments()[0];
    ip.is_loopback()
        || ip.is_unspecified()
        || (seg0 & 0xfe00) == 0xfc00 // RFC 4193 ULA (fc00::/7)
        || (seg0 & 0xffc0) == 0xfe80 // RFC 4291 link-local (fe80::/10)
}

fn is_ipv6_token_byte(b: u8) -> bool {
    b.is_ascii_hexdigit() || b == b':' || b == b'.'
}

fn is_ipv4_token_byte(b: u8) -> bool {
    b.is_ascii_digit() || b == b'.'
}

fn redact_external_ips_into(input: &str, out: &mut String) {
    let bytes = input.as_bytes();
    let mut i = 0;
    let mut copy_from = 0;
    let mut v6_run_end = 0usize;
    let mut v6_trim_end = 0usize;
    let mut prev_v4_end: Option<usize> = None;

    while i < bytes.len() {
        let b = bytes[i];
        // Try IPv6 first (handles both plain IPv6 and IPv4-mapped `::ffff:a.b.c.d`).
        if b.is_ascii_hexdigit() || b == b':' {
            let left_ok_v6 = if i == 0 {
                true
            } else if bytes[i - 1] == b':' {
                if prev_v4_end == Some(i - 1) {
                    true
                } else {
                    // Allow IPv6 literals directly after label prefixes (e.g., `ip:2001:db8::1`,
                    // `src:2607:...`) without matching suffixes inside another IPv6 address.
                    let mut label_start = i - 1;
                    while label_start > 0
                        && (bytes[label_start - 1].is_ascii_alphanumeric()
                            || matches!(bytes[label_start - 1], b'_' | b'-'))
                    {
                        label_start -= 1;
                    }
                    bytes[label_start..i - 1]
                        .iter()
                        .any(|&c| c.is_ascii_alphabetic() && !c.is_ascii_hexdigit())
                }
            } else {
                !bytes[i - 1].is_ascii_alphanumeric()
            };
            if left_ok_v6 {
                if i >= v6_run_end {
                    let mut r = i;
                    while r < bytes.len()
                        && is_ipv6_token_byte(bytes[r])
                        && !(bytes[r] == b'.' && bytes.get(r + 1) == Some(&b'.'))
                    {
                        r += 1;
                    }
                    v6_run_end = r;
                    while r > i && bytes[r - 1] == b'.' {
                        r -= 1;
                    }
                    v6_trim_end = r;
                }
                let end = v6_trim_end.max(i);
                // Trim a single trailing ':' (e.g. `2001:db8::1:` or `2001:db8:::`), keeping valid `::`.
                let mut trim_end = end;
                if trim_end > i + 1
                    && bytes[trim_end - 1] == b':'
                    && (bytes[trim_end - 2] != b':'
                        || (trim_end > i + 2 && bytes[trim_end - 3] == b':'))
                {
                    trim_end -= 1;
                }
                let trimmed_colon = trim_end < end;
                let right_ok_v6 = trim_end == bytes.len()
                    || (!bytes[trim_end].is_ascii_alphanumeric()
                        && (trimmed_colon || bytes[trim_end] != b':'));
                let candidate = &input[i..trim_end];
                if right_ok_v6
                    && candidate.len() <= 64
                    && candidate.bytes().filter(|&b| b == b':').count() >= 2
                {
                    if let Ok(ip6) = Ipv6Addr::from_str(candidate) {
                        if !is_internal_ipv6(ip6) {
                            out.push_str(&input[copy_from..i]);
                            out.push_str("[IP_REDACTED]");
                            copy_from = trim_end;
                        }
                        i = trim_end;
                        continue;
                    }
                }
            }
        }

        // Try IPv4.
        if b.is_ascii_digit() {
            let left_ok_v4 = i == 0
                || (!bytes[i - 1].is_ascii_alphanumeric()
                    && (bytes[i - 1] != b'.' || (i >= 2 && bytes[i - 2] == b'.')));
            if left_ok_v4 {
                let mut end = i;
                while end < bytes.len()
                    && is_ipv4_token_byte(bytes[end])
                    && !(bytes[end] == b'.' && bytes.get(end + 1) == Some(&b'.'))
                {
                    end += 1;
                }
                let raw_end = end;
                while end > i && bytes[end - 1] == b'.' {
                    end -= 1;
                }
                let right_ok_v4 = raw_end == bytes.len()
                    || (!bytes[raw_end].is_ascii_alphanumeric()
                        && (bytes[raw_end] != b'.' || bytes.get(raw_end + 1) == Some(&b'.')));
                let candidate = &input[i..end];
                if right_ok_v4
                    && (7..=15).contains(&candidate.len())
                    && candidate.bytes().filter(|&b| b == b'.').count() == 3
                {
                    if let Ok(ip4) = Ipv4Addr::from_str(candidate) {
                        if !is_internal_ipv4(ip4) {
                            out.push_str(&input[copy_from..i]);
                            out.push_str("[IP_REDACTED]");
                            copy_from = end;
                        }
                        prev_v4_end = Some(end);
                        i = end;
                        continue;
                    }
                }
            }
        }

        i += 1;
    }
    out.push_str(&input[copy_from..]);
}

fn replace_spans_into(input: &str, spans: &[(usize, usize)], replacement: &str, out: &mut String) {
    if spans.is_empty() {
        out.push_str(input);
        return;
    }
    let mut cursor = 0;
    for &(start, end) in spans {
        out.push_str(&input[cursor..start]);
        out.push_str(replacement);
        cursor = end;
    }
    out.push_str(&input[cursor..]);
}
