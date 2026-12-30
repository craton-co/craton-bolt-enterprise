// SPDX-License-Identifier: BUSL-1.1

//! Unified RBAC/ABAC policy engine, RLS logical-plan rewriter, and dynamic data masking.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use bolt_core_spi::plan::{BinaryOp, LiteralValue};
use bolt_core_spi::{
    AuditRecord, BoltError, BoltResult, Expr, LogicalPlan, SecurityAndGovernanceHook,
    SessionContext, MAX_LOGICAL_PLAN_DEPTH,
};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::audit::{AuditConfig, AuditRecordRef, MerkleAuditLog};

/// Dynamic column masking transformer kinds (mirroring PTX-fusible masking ops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaskKind {
    Redact,
    PartialMask,
    Sha256Salted,
    Nullify,
    RoundBucket { bucket_size: i64 },
}

impl MaskKind {
    /// Canonical SQL/PTX mask function name emitted inside [`Expr::MaskCall`].
    pub fn func_name(&self) -> &'static str {
        match self {
            Self::Redact => "REDACT",
            Self::PartialMask => "PARTIAL_MASK",
            Self::Sha256Salted => "SHA256_SALTED",
            Self::Nullify => "NULLIFY",
            Self::RoundBucket { .. } => "ROUND_BUCKET",
        }
    }

    /// Mask invocation name including parameters (e.g. `ROUND_BUCKET(10)`) for [`Expr::MaskCall`].
    pub fn call_name(&self) -> String {
        match self {
            Self::RoundBucket { bucket_size } => format!("ROUND_BUCKET({bucket_size})"),
            _ => self.func_name().to_string(),
        }
    }
}

/// Applies a dynamic masking transformation to a literal value.
///
/// For [`MaskKind::Sha256Salted`], `salt` is length-prefixed before the canonical value
/// encoding to prevent concatenation ambiguity. For [`MaskKind::RoundBucket`], a
/// non-positive `bucket_size` fails closed by returning [`LiteralValue::Null`]; on `Float64`
/// (and float-string `Utf8`) inputs, `bucket_size` values above `2^53` round via IEEE-754 `f64`.
pub fn apply_mask_value(kind: MaskKind, value: &LiteralValue, salt: &[u8]) -> LiteralValue {
    match kind {
        MaskKind::Nullify => LiteralValue::Null,
        MaskKind::Redact => match value {
            LiteralValue::Null => LiteralValue::Null,
            _ => LiteralValue::Utf8("[REDACTED]".to_string()),
        },
        MaskKind::PartialMask => match value {
            LiteralValue::Null => LiteralValue::Null,
            LiteralValue::Bool(_) => LiteralValue::Utf8("*".to_string()),
            LiteralValue::Utf8(s) => LiteralValue::Utf8(partial_mask_str(s)),
            LiteralValue::Int64(n) => LiteralValue::Utf8(partial_mask_str(&n.to_string())),
            LiteralValue::Float64(f) => LiteralValue::Utf8(partial_mask_str(&f.to_string())),
        },
        MaskKind::Sha256Salted => {
            if matches!(value, LiteralValue::Null) {
                return LiteralValue::Null;
            }
            let mut hasher = Sha256::new();
            hasher.update((salt.len() as u64).to_be_bytes());
            hasher.update(salt);
            match value {
                LiteralValue::Null => unreachable!(),
                LiteralValue::Bool(b) => {
                    hasher.update([0x01, u8::from(*b)]);
                }
                LiteralValue::Int64(n) => {
                    hasher.update([0x02]);
                    hasher.update(n.to_be_bytes());
                }
                LiteralValue::Float64(f) => {
                    hasher.update([0x03]);
                    // Canonicalize NaN payloads to f64::NAN and -0.0 to +0.0.
                    let norm = if f.is_nan() {
                        f64::NAN
                    } else if *f == 0.0 {
                        0.0
                    } else {
                        *f
                    };
                    hasher.update(norm.to_be_bytes());
                }
                LiteralValue::Utf8(s) => {
                    hasher.update([0x04]);
                    hasher.update((s.len() as u64).to_be_bytes());
                    hasher.update(s.as_bytes());
                }
            }
            LiteralValue::Utf8(hex::encode(hasher.finalize()))
        }
        MaskKind::RoundBucket { bucket_size } => {
            if bucket_size <= 0 {
                return LiteralValue::Null;
            }
            let round_i64 = |n: i64| -> LiteralValue {
                let q = n.div_euclid(bucket_size);
                match q.checked_mul(bucket_size) {
                    Some(v) => LiteralValue::Int64(v),
                    None => LiteralValue::Null,
                }
            };
            let round_f64 = |f: f64| -> LiteralValue {
                if !f.is_finite() {
                    return LiteralValue::Null;
                }
                let b = bucket_size as f64;
                let rounded = (f / b).floor() * b;
                if rounded.is_finite() {
                    let norm = if rounded == 0.0 { 0.0 } else { rounded };
                    LiteralValue::Float64(norm)
                } else {
                    LiteralValue::Null
                }
            };
            match value {
                LiteralValue::Int64(n) => round_i64(*n),
                LiteralValue::Float64(f) => round_f64(*f),
                LiteralValue::Utf8(s) => {
                    if let Ok(n) = s.trim().parse::<i64>() {
                        round_i64(n)
                    } else if let Ok(f) = s.trim().parse::<f64>() {
                        round_f64(f)
                    } else {
                        LiteralValue::Null
                    }
                }
                LiteralValue::Null | LiteralValue::Bool(_) => LiteralValue::Null,
            }
        }
    }
}

fn partial_mask_str(s: &str) -> String {
    if s.is_ascii() {
        let len = s.len();
        if len <= 4 {
            return "*".repeat(len);
        }
        let keep_from = len - (len / 2).min(4);
        let mut masked = String::with_capacity(len);
        for _ in 0..keep_from {
            masked.push('*');
        }
        masked.push_str(&s[keep_from..]);
        return masked;
    }
    let char_count = s.chars().count();
    if char_count <= 4 {
        return "*".repeat(char_count);
    }
    // At most half: showing 4 of `12345` would reveal nearly the whole value.
    let keep_from = char_count - (char_count / 2).min(4);
    let mut masked = String::with_capacity(s.len());
    for (i, ch) in s.chars().enumerate() {
        if i < keep_from {
            masked.push('*');
        } else {
            masked.push(ch);
        }
    }
    masked
}

/// Row-Level Security rule injected directly above `LogicalPlan::TableScan`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RlsRule {
    pub table: String,
    pub exempt_roles: Vec<String>,
    pub predicate: Expr,
}

impl RlsRule {
    pub fn new(table: impl Into<String>, predicate: Expr) -> Self {
        Self {
            table: table.into(),
            exempt_roles: Vec::new(),
            predicate,
        }
    }

    pub fn with_exempt_role(mut self, role: impl Into<String>) -> Self {
        self.exempt_roles.push(role.into());
        self
    }
}

/// Dynamic column masking rule rewriting exposed column expressions to `Expr::MaskCall`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColumnMaskRule {
    pub table: String,
    pub column: String,
    pub kind: MaskKind,
    pub exempt_roles: Vec<String>,
}

impl ColumnMaskRule {
    pub fn new(table: impl Into<String>, column: impl Into<String>, kind: MaskKind) -> Self {
        Self {
            table: table.into(),
            column: column.into(),
            kind,
            exempt_roles: Vec::new(),
        }
    }

    pub fn with_exempt_role(mut self, role: impl Into<String>) -> Self {
        self.exempt_roles.push(role.into());
        self
    }
}

/// Role + principal-attribute authorization rule (explicit deny overrides allow).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AbacPolicy {
    pub id: String,
    pub table: String,
    pub allowed_roles: Vec<String>,
    pub required_attributes: BTreeMap<String, String>,
    pub deny: bool,
}

impl AbacPolicy {
    pub fn allow(id: impl Into<String>, table: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            table: table.into(),
            allowed_roles: Vec::new(),
            required_attributes: BTreeMap::new(),
            deny: false,
        }
    }

    pub fn deny(id: impl Into<String>, table: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            table: table.into(),
            allowed_roles: Vec::new(),
            required_attributes: BTreeMap::new(),
            deny: true,
        }
    }

    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.allowed_roles.push(role.into());
        self
    }

    pub fn with_attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.required_attributes.insert(key.into(), value.into());
        self
    }
}

/// Zero-allocation hash/equality interface bridging owned `Vec<String>` keys and borrowed
/// `&[Cow<'_, str>]` lookups in `HashMap` without heap allocation.
trait SegmentKey {
    fn seg_len(&self) -> usize;
    fn seg_at(&self, index: usize) -> &str;
}

impl PartialEq for dyn SegmentKey + '_ {
    fn eq(&self, other: &Self) -> bool {
        let n = self.seg_len();
        if n != other.seg_len() {
            return false;
        }
        (0..n).all(|i| self.seg_at(i) == other.seg_at(i))
    }
}

impl Eq for dyn SegmentKey + '_ {}

impl Hash for dyn SegmentKey + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let n = self.seg_len();
        n.hash(state);
        for i in 0..n {
            self.seg_at(i).hash(state);
        }
    }
}

#[derive(Clone, Debug)]
struct OwnedSegmentKey(Vec<String>);

impl SegmentKey for OwnedSegmentKey {
    fn seg_len(&self) -> usize {
        self.0.len()
    }

    fn seg_at(&self, index: usize) -> &str {
        self.0[index].as_str()
    }
}

impl PartialEq for OwnedSegmentKey {
    fn eq(&self, other: &Self) -> bool {
        (self as &dyn SegmentKey) == (other as &dyn SegmentKey)
    }
}

impl Eq for OwnedSegmentKey {}

impl Hash for OwnedSegmentKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        (self as &dyn SegmentKey).hash(state);
    }
}

impl<'a> Borrow<dyn SegmentKey + 'a> for OwnedSegmentKey {
    fn borrow(&self) -> &(dyn SegmentKey + 'a) {
        self
    }
}

struct BorrowedSegments<'a, 'b>(&'b [Cow<'a, str>]);

impl SegmentKey for BorrowedSegments<'_, '_> {
    fn seg_len(&self) -> usize {
        self.0.len()
    }

    fn seg_at(&self, index: usize) -> &str {
        self.0[index].as_ref()
    }
}

/// Inline storage for the common 1-3 segment (`catalog.schema.table`) case with `Vec` overflow.
enum TableSegments<'a> {
    Inline { buf: [Cow<'a, str>; 3], len: u8 },
    Heap(Vec<Cow<'a, str>>),
}

impl<'a> TableSegments<'a> {
    fn as_slice(&self) -> &[Cow<'a, str>] {
        match self {
            Self::Inline { buf, len } => &buf[..usize::from(*len)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    fn into_owned_key(self) -> OwnedSegmentKey {
        let vec = match self {
            Self::Inline { buf, len } => buf
                .into_iter()
                .take(usize::from(len))
                .map(Cow::into_owned)
                .collect(),
            Self::Heap(v) => v.into_iter().map(Cow::into_owned).collect(),
        };
        OwnedSegmentKey(vec)
    }
}

/// Pre-normalized table identifier computed once per `TableScan` using per-segment
/// normalization so embedded dots inside quoted segment names cannot collide across boundaries.
///
/// Common 1-3 segment lowercase unquoted ASCII identifiers perform zero heap allocations.
struct NormalizedTable<'a> {
    ident: &'a bolt_core_spi::TableIdent,
    segments: TableSegments<'a>,
}

impl<'a> NormalizedTable<'a> {
    fn from_ident(table: &'a bolt_core_spi::TableIdent) -> Self {
        let total = usize::from(table.catalog.is_some()) + table.namespace.len() + 1;
        let segments = if total <= 3 {
            let mut buf = [Cow::Borrowed(""), Cow::Borrowed(""), Cow::Borrowed("")];
            let mut idx = 0usize;
            if let Some(c) = &table.catalog {
                buf[idx] = normalize_ident_segment_cow(c);
                idx += 1;
            }
            for ns in &table.namespace {
                buf[idx] = normalize_ident_segment_cow(ns);
                idx += 1;
            }
            buf[idx] = normalize_ident_segment_cow(&table.name);
            idx += 1;
            TableSegments::Inline {
                buf,
                len: idx as u8,
            }
        } else {
            let mut segments = Vec::with_capacity(total);
            if let Some(c) = &table.catalog {
                segments.push(normalize_ident_segment_cow(c));
            }
            for ns in &table.namespace {
                segments.push(normalize_ident_segment_cow(ns));
            }
            segments.push(normalize_ident_segment_cow(&table.name));
            TableSegments::Heap(segments)
        };
        Self {
            ident: table,
            segments,
        }
    }

    fn segments(&self) -> &[Cow<'a, str>] {
        self.segments.as_slice()
    }

    fn segment_key(&self) -> BorrowedSegments<'a, '_> {
        BorrowedSegments(self.segments.as_slice())
    }

    fn into_owned_key(self) -> OwnedSegmentKey {
        self.segments.into_owned_key()
    }

    fn full_name(&self) -> Cow<'a, str> {
        if self.ident.catalog.is_none() && self.ident.namespace.is_empty() {
            Cow::Borrowed(self.ident.name.as_str())
        } else {
            Cow::Owned(self.ident.full_name())
        }
    }
}

/// Pre-parsed table pattern compiled on rule registration for segment-safe matching.
enum TablePattern {
    Any,
    Prefix(Vec<String>),
    Exact(Vec<String>),
}

impl TablePattern {
    fn parse(pattern: &str) -> Self {
        let raw_parts = split_ident_parts(pattern);
        if raw_parts.len() == 1 && raw_parts[0].trim() == "*" {
            Self::Any
        } else if raw_parts.len() >= 2 && raw_parts.last().is_some_and(|s| s.trim() == "*") {
            let prefix: Vec<String> = raw_parts[..raw_parts.len() - 1]
                .iter()
                .map(|s| normalize_ident_segment(s))
                .collect();
            if prefix.iter().all(|s| !s.is_empty()) {
                Self::Prefix(prefix)
            } else {
                Self::Exact(raw_parts.into_iter().map(normalize_ident_segment).collect())
            }
        } else {
            Self::Exact(raw_parts.into_iter().map(normalize_ident_segment).collect())
        }
    }

    fn matches(&self, table: &NormalizedTable<'_>) -> bool {
        self.matches_segments(table.segments())
    }

    fn matches_segments<S: AsRef<str>>(&self, segs: &[S]) -> bool {
        match self {
            Self::Any => true,
            Self::Prefix(prefix) => segs.len() > prefix.len() && same_start(segs, prefix),
            Self::Exact(exact) => segs.len() == exact.len() && same_start(segs, exact),
        }
    }

    /// True when this pattern names tables with more segments than `segs`, and `segs` could be the
    /// short form of one of them (`patients` for `prod.pii.patients` or `prod.pii.*`).
    fn matches_longer_name_of<S: AsRef<str>>(&self, segs: &[S]) -> bool {
        match self {
            Self::Any => false,
            Self::Prefix(prefix) => {
                (prefix.len() + 1)
                    .checked_sub(segs.len())
                    .is_some_and(|missing| {
                        missing > 0 && same_start(&segs[..segs.len() - 1], &prefix[missing..])
                    })
            }
            Self::Exact(exact) => {
                exact.len() > segs.len() && same_start(segs, &exact[exact.len() - segs.len()..])
            }
        }
    }

    /// True when the scan does not match this pattern as written but may still name a table it
    /// covers: a missing catalog or schema, or dots inside one segment (`"prod.pii.patients"`).
    fn may_cover_unmatched(
        &self,
        table: &NormalizedTable<'_>,
        flat: Option<&[Cow<'_, str>]>,
    ) -> bool {
        let segs = table.segments();
        if self.matches_segments(segs) {
            return false;
        }
        let missing_cat_possible = |s: &[Cow<'_, str>]| matches!(self, Self::Prefix(p) if !p.is_empty() && p.len() < s.len() && same_start(s, &p[1..]));
        // Scan may omit one or more intermediate namespaces when the root matches and any
        // supplied intermediate segments form an ordered subsequence (e.g. `prod.pii.patients`
        // vs `prod.us.pii.patients` or `prod.us.pii.*`).
        let missing_ns_possible = |s: &[Cow<'_, str>]| {
            s.len() >= 2
                && match self {
                    Self::Any => false,
                    Self::Prefix(p) => {
                        p.len() >= s.len()
                            && p[0] == s[0].as_ref()
                            && is_ordered_subseq(&s[1..s.len() - 1], &p[1..])
                    }
                    Self::Exact(e) => {
                        e.len() > s.len()
                            && e[0] == s[0].as_ref()
                            && e[e.len() - 1] == s[s.len() - 1].as_ref()
                            && is_ordered_subseq(&s[1..s.len() - 1], &e[1..e.len() - 1])
                    }
                }
        };
        let check_segs = (table.ident.catalog.is_none() && missing_cat_possible(segs))
            || (table.ident.catalog.is_some() && missing_ns_possible(segs))
            || self.matches_longer_name_of(segs);
        let check_flat = flat.is_some_and(|f| {
            self.matches_segments(f)
                || self.matches_longer_name_of(f)
                || (table.ident.catalog.is_none() && missing_cat_possible(f))
                || missing_ns_possible(f)
        });
        check_segs || check_flat
    }
}

/// Compares `segs` and `pattern` up to the shorter length.
fn same_start<S: AsRef<str>>(segs: &[S], pattern: &[String]) -> bool {
    segs.iter().zip(pattern).all(|(a, b)| a.as_ref() == b)
}

/// True when every segment in `sub` appears in `full` in the same relative order.
fn is_ordered_subseq(sub: &[Cow<'_, str>], full: &[String]) -> bool {
    let mut it = full.iter();
    sub.iter().all(|s| it.any(|f| f == s.as_ref()))
}

struct CompiledAbacPolicy {
    id: String,
    pattern: TablePattern,
    allowed_roles: BTreeSet<String>,
    required_attributes: BTreeMap<String, String>,
    deny: bool,
}

impl CompiledAbacPolicy {
    fn from_policy(policy: AbacPolicy) -> Self {
        Self {
            id: policy.id,
            pattern: TablePattern::parse(&policy.table),
            allowed_roles: policy.allowed_roles.into_iter().collect(),
            required_attributes: policy.required_attributes,
            deny: policy.deny,
        }
    }

    fn matches(&self, table: &NormalizedTable<'_>, session: &SessionContext) -> bool {
        self.pattern.matches(table) && self.matches_session(session)
    }

    fn matches_session(&self, session: &SessionContext) -> bool {
        let role_ok = self.allowed_roles.is_empty() || has_any_role(session, &self.allowed_roles);
        if !role_ok {
            return false;
        }
        self.required_attributes
            .iter()
            .all(|(k, v)| session.attributes.get(k) == Some(v))
    }
}

struct CompiledRlsRule {
    pattern: TablePattern,
    exempt_roles: BTreeSet<String>,
    predicate: Expr,
}

impl CompiledRlsRule {
    fn from_rule(rule: RlsRule) -> Self {
        Self {
            pattern: TablePattern::parse(&rule.table),
            exempt_roles: rule.exempt_roles.into_iter().collect(),
            predicate: rule.predicate,
        }
    }

    fn applies_to(&self, table: &NormalizedTable<'_>, session: &SessionContext) -> bool {
        self.pattern.matches(table) && self.restricts(session)
    }
}

struct CompiledMaskRule {
    pattern: TablePattern,
    column: String,
    norm_column: String,
    kind: MaskKind,
    exempt_roles: BTreeSet<String>,
}

impl CompiledMaskRule {
    fn from_rule(rule: ColumnMaskRule) -> Self {
        let norm_column = normalize_col_name(&rule.column);
        Self {
            pattern: TablePattern::parse(&rule.table),
            column: rule.column,
            norm_column,
            kind: rule.kind,
            exempt_roles: rule.exempt_roles.into_iter().collect(),
        }
    }

    fn applies_to(&self, table: &NormalizedTable<'_>, session: &SessionContext) -> bool {
        self.pattern.matches(table) && self.restricts(session)
    }
}

trait HasTablePattern {
    fn table_pattern(&self) -> &TablePattern;
    /// True when the rule limits what `session` may see on the tables it covers.
    fn restricts(&self, session: &SessionContext) -> bool;
}

impl HasTablePattern for CompiledAbacPolicy {
    fn table_pattern(&self) -> &TablePattern {
        &self.pattern
    }

    fn restricts(&self, session: &SessionContext) -> bool {
        self.deny && self.matches_session(session)
    }
}

impl HasTablePattern for CompiledRlsRule {
    fn table_pattern(&self) -> &TablePattern {
        &self.pattern
    }

    fn restricts(&self, session: &SessionContext) -> bool {
        !has_any_role(session, &self.exempt_roles)
    }
}

impl HasTablePattern for CompiledMaskRule {
    fn table_pattern(&self) -> &TablePattern {
        &self.pattern
    }

    fn restricts(&self, session: &SessionContext) -> bool {
        !has_any_role(session, &self.exempt_roles)
    }
}

/// O(1) exact-match rule index paired with a last-segment index and wildcard fallback slice.
struct IndexedRules<T> {
    exact_rules: Vec<T>,
    exact: HashMap<OwnedSegmentKey, Vec<usize>>,
    exact_by_last: HashMap<String, Vec<usize>>,
    wildcard: Vec<T>,
}

impl<T> Default for IndexedRules<T> {
    fn default() -> Self {
        Self {
            exact_rules: Vec::new(),
            exact: HashMap::new(),
            exact_by_last: HashMap::new(),
            wildcard: Vec::new(),
        }
    }
}

impl<T: HasTablePattern> IndexedRules<T> {
    fn push(&mut self, rule: T) {
        match rule.table_pattern() {
            TablePattern::Exact(segments) => {
                let idx = self.exact_rules.len();
                if let Some(last) = segments.last() {
                    self.exact_by_last
                        .entry(last.clone())
                        .or_default()
                        .push(idx);
                }
                let key = OwnedSegmentKey(segments.clone());
                self.exact.entry(key).or_default().push(idx);
                self.exact_rules.push(rule);
            }
            TablePattern::Any | TablePattern::Prefix(_) => self.wildcard.push(rule),
        }
    }

    fn matching<'a>(&'a self, table: &NormalizedTable<'_>) -> impl Iterator<Item = &'a T> {
        let key = table.segment_key();
        let exact_iter = self
            .exact
            .get(&key as &dyn SegmentKey)
            .map(Vec::as_slice)
            .unwrap_or(&[])
            .iter()
            .map(|&idx| &self.exact_rules[idx]);
        exact_iter.chain(self.wildcard.iter())
    }

    /// True when a rule restricting `session` may cover `table` without matching it as written.
    fn may_restrict_unmatched(
        &self,
        table: &NormalizedTable<'_>,
        flat: Option<&[Cow<'_, str>]>,
        session: &SessionContext,
    ) -> bool {
        let segs_last = table.segments().last().map(Cow::as_ref);
        let flat_last = flat
            .and_then(|f| f.last().map(Cow::as_ref))
            .filter(|l| Some(*l) != segs_last);
        let matches_rule = |rule: &T| {
            rule.table_pattern().may_cover_unmatched(table, flat) && rule.restricts(session)
        };
        let exact_matches = |last: Option<&str>| {
            last.and_then(|l| self.exact_by_last.get(l))
                .is_some_and(|idxs| idxs.iter().any(|&idx| matches_rule(&self.exact_rules[idx])))
        };
        exact_matches(segs_last)
            || exact_matches(flat_last)
            || self.wildcard.iter().any(matches_rule)
    }
}

#[derive(Default)]
struct PolicySet {
    abac_policies: IndexedRules<CompiledAbacPolicy>,
    rls_rules: IndexedRules<CompiledRlsRule>,
    mask_rules: IndexedRules<CompiledMaskRule>,
}

impl PolicySet {
    /// See [`IndexedRules::may_restrict_unmatched`].
    fn may_restrict_unmatched(
        &self,
        table: &NormalizedTable<'_>,
        session: &SessionContext,
    ) -> bool {
        let segs = table.segments();
        let any_restricts = |flat: Option<&[Cow<'_, str>]>| {
            self.abac_policies
                .may_restrict_unmatched(table, flat, session)
                || self.rls_rules.may_restrict_unmatched(table, flat, session)
                || self.mask_rules.may_restrict_unmatched(table, flat, session)
        };
        if !segs.iter().any(|s| s.contains('.')) {
            return any_restricts(None);
        }
        // First preserve quoted dots (e.g. `prod.pii."sec.rets"` -> `["prod", "pii", "sec.rets"]`).
        let flat_quoted: Vec<Cow<'_, str>> = segs
            .iter()
            .flat_map(|s| {
                if s.contains('.') {
                    split_ident_parts(s)
                        .into_iter()
                        .map(normalize_ident_segment_cow)
                        .collect()
                } else {
                    vec![Cow::Borrowed(s.as_ref())]
                }
            })
            .collect();
        if any_restricts(Some(&flat_quoted)) {
            return true;
        }
        fn split_cow_dots(s: Cow<'_, str>) -> Vec<Cow<'_, str>> {
            if s.contains('.') {
                match s {
                    Cow::Borrowed(b) => b.split('.').map(Cow::Borrowed).collect(),
                    Cow::Owned(o) => o.split('.').map(|p| Cow::Owned(p.to_string())).collect(),
                }
            } else {
                vec![s]
            }
        }
        // Leading-split candidate: split embedded dots in leading segments while preserving the
        // final segment's quoted dot (e.g. `"prod.pii"."sec.rets"` or `Some("prod.pii")` + `"sec.rets"`
        // -> `["prod", "pii", "sec.rets"]`). Check both `segs` (before unquoted dot-splitting) and
        // `flat_quoted`.
        let leading_split_restricts = |parts: &[Cow<'_, str>]| -> bool {
            let Some((last, leading)) = parts.split_last() else {
                return false;
            };
            if leading.is_empty() || !last.contains('.') || !leading.iter().any(|s| s.contains('.'))
            {
                return false;
            }
            let mut candidate: Vec<Cow<'_, str>> =
                leading.iter().cloned().flat_map(split_cow_dots).collect();
            candidate.push(last.clone());
            any_restricts(Some(&candidate))
        };
        if leading_split_restricts(segs) || leading_split_restricts(&flat_quoted) {
            return true;
        }
        // Also check fully split segments when a quoted segment still embeds dots.
        if !flat_quoted.iter().any(|s| s.contains('.')) {
            return false;
        }
        let flat_split: Vec<Cow<'_, str>> =
            flat_quoted.into_iter().flat_map(split_cow_dots).collect();
        any_restricts(Some(&flat_split))
    }
}

type TableSchemaMap = HashMap<OwnedSegmentKey, Vec<String>>;

/// Plan levels an RLS predicate must leave free for the query it is injected into.
const RLS_QUERY_DEPTH_RESERVE: usize = MAX_LOGICAL_PLAN_DEPTH / 2;

/// Rejects names that would compile to a pattern that never matches, silently disabling the rule.
/// Only `*` and a trailing `.*` are wildcards, and only in table patterns.
fn validate_ident_pattern(ident: &str, allow_trailing_star: bool) -> BoltResult<()> {
    let parts = split_ident_parts(ident);
    let bad = parts.iter().enumerate().any(|(i, raw)| {
        let seg = raw.trim();
        let quoted = [(b'"', b'"'), (b'`', b'`'), (b'[', b']')]
            .into_iter()
            .any(|(open, close)| unescape_quoted_segment(seg, open, close).is_some());
        let is_wildcard = allow_trailing_star && seg == "*" && i + 1 == parts.len();
        normalize_ident_segment_cow(seg).is_empty()
            || (!quoted && seg.bytes().any(|b| matches!(b, b'"' | b'`' | b'[' | b']')))
            || (seg.contains('*') && !quoted && !is_wildcard)
    });
    if bad {
        return Err(BoltError::InvalidArgument(format!(
            "empty segment or unsupported wildcard in policy pattern '{ident}'"
        )));
    }
    Ok(())
}

fn validate_abac_policy(policy: &AbacPolicy) -> BoltResult<()> {
    if policy.id.trim().is_empty() {
        return Err(BoltError::InvalidArgument(
            "ABAC policy id must be non-empty".to_string(),
        ));
    }
    validate_ident_pattern(&policy.table, true)
}

fn validate_expr_max_depth(expr: &Expr, max_depth: usize) -> BoltResult<()> {
    let mut stack = vec![(expr, 1usize)];
    while let Some((node, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(BoltError::InvalidArgument(format!(
                "RLS predicate nesting depth exceeds maximum of {max_depth}"
            )));
        }
        let next = depth + 1;
        match node {
            Expr::Column(_) | Expr::Literal(_) => {}
            Expr::Binary { left, right, .. } => {
                stack.push((right, next));
                stack.push((left, next));
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::AggCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push((inner, next)),
        }
    }
    Ok(())
}

fn validate_rls_rule(rule: &RlsRule) -> BoltResult<()> {
    validate_ident_pattern(&rule.table, true)?;
    validate_expr_max_depth(
        &rule.predicate,
        MAX_LOGICAL_PLAN_DEPTH - RLS_QUERY_DEPTH_RESERVE,
    )
}

fn validate_mask_rule(rule: &ColumnMaskRule) -> BoltResult<()> {
    validate_ident_pattern(&rule.table, true)?;
    if split_ident_parts(&rule.column).len() != 1 {
        return Err(BoltError::InvalidArgument(format!(
            "column mask rule column '{}' must be a single identifier",
            rule.column
        )));
    }
    validate_ident_pattern(&rule.column, false)
}

struct RewriteTrace {
    tables: BTreeSet<String>,
    columns: BTreeSet<String>,
    decisions: Vec<String>,
}

impl RewriteTrace {
    fn new() -> Self {
        Self {
            tables: BTreeSet::new(),
            columns: BTreeSet::new(),
            decisions: Vec::new(),
        }
    }

    fn check_plan_depth(&mut self, plan: &LogicalPlan) -> BoltResult<()> {
        plan.validate_combined_depth()
            .inspect_err(|_| self.decisions.push("DENY:plan-depth-exceeded".to_string()))
    }
}

enum RlsTrim {
    Clean,
    Project(Vec<String>),
    Unknown,
}

struct RewriteOutput {
    plan: LogicalPlan,
    /// Unmasked columns that must still be wrapped with `MaskCall` before escaping.
    masks: BTreeMap<String, MaskKind>,
    /// Output columns/aliases already masked below this node; never double-wrapped,
    /// but blocked as `Join` and `Sort` keys to prevent correlation probing.
    masked_outputs: BTreeSet<String>,
    /// True when an output expression references a masked column without a tracked
    /// identifier/alias name (e.g., unaliased `Binary`/`AggCall`/`Not`), so outer
    /// `Sort`/`Join` still reject ordinals and unparsed expression keys.
    has_unnamed_masked_output: bool,
    /// When `has_unnamed_masked_output` is true, normalized output names known to be unmasked
    /// (excluding `"?column?"` and masked names); any other name is treated as masked.
    unmasked_outputs: BTreeSet<String>,
    rls_trim: RlsTrim,
}

/// Unified default-deny RBAC/ABAC, RLS, and Dynamic Data Masking policy engine.
pub struct UnifiedPolicyEngine {
    policies: RwLock<PolicySet>,
    schemas: RwLock<TableSchemaMap>,
    policy_version: AtomicU64,
    audit_log: Arc<MerkleAuditLog>,
}

impl UnifiedPolicyEngine {
    /// Creates a policy engine wired to the supplied tamper-evident audit log.
    pub fn new(audit_log: Arc<MerkleAuditLog>) -> Self {
        Self {
            policies: RwLock::new(PolicySet::default()),
            schemas: RwLock::new(HashMap::new()),
            policy_version: AtomicU64::new(0),
            audit_log,
        }
    }

    /// Creates a policy engine backed by an in-memory random-key audit log.
    ///
    /// Nothing empties this log, so it is not fail-closed: once full it drops the oldest entries
    /// instead of denying every query. Use [`Self::new`] with a WORM log to keep all entries.
    pub fn with_ephemeral_audit() -> BoltResult<Self> {
        let log = MerkleAuditLog::with_random_key(AuditConfig {
            fail_closed: false,
            ..AuditConfig::default()
        })?;
        Ok(Self::new(Arc::new(log)))
    }

    /// Registers a table's column list for schema-aware `SELECT *` expansion (masking sensitive
    /// columns instead of denying) and `Join` RLS-column trimming when a side has
    /// `projection: None`.
    pub fn register_table_schema(&self, table: bolt_core_spi::TableIdent, columns: Vec<String>) {
        let key = NormalizedTable::from_ident(&table).into_owned_key();
        let mut schemas = self.schemas.write();
        if schemas.get(&key) != Some(&columns) {
            schemas.insert(key, columns);
            self.bump_version();
        }
    }

    /// Returns the policy version, incremented on each policy, rule, or schema change, without
    /// taking the policy lock.
    ///
    /// To bind a plan to the rules it was authorized under, take the version from
    /// [`Self::authorize_and_rewrite_versioned`]; reading it here after authorizing could pair
    /// old rules with a newer version.
    pub fn policy_version(&self) -> u64 {
        self.policy_version.load(Ordering::Acquire)
    }

    /// Must be called while holding the write lock of the state that changed.
    fn bump_version(&self) -> u64 {
        self.policy_version.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Atomically validates and replaces all ABAC, RLS, and column-masking rules under a
    /// single write lock, returning the new [`policy_version`](Self::policy_version).
    pub fn replace_policies(
        &self,
        abac: Vec<AbacPolicy>,
        rls: Vec<RlsRule>,
        masks: Vec<ColumnMaskRule>,
    ) -> BoltResult<u64> {
        for p in &abac {
            validate_abac_policy(p)?;
        }
        for r in &rls {
            validate_rls_rule(r)?;
        }
        for m in &masks {
            validate_mask_rule(m)?;
        }

        let mut compiled = PolicySet::default();
        for p in abac {
            compiled
                .abac_policies
                .push(CompiledAbacPolicy::from_policy(p));
        }
        for r in rls {
            compiled.rls_rules.push(CompiledRlsRule::from_rule(r));
        }
        for m in masks {
            compiled.mask_rules.push(CompiledMaskRule::from_rule(m));
        }

        let mut guard = self.policies.write();
        *guard = compiled;
        Ok(self.bump_version())
    }

    /// Validates and adds an ABAC policy, rejecting an empty `id` or invalid `table` pattern.
    pub fn try_add_abac_policy(&self, policy: AbacPolicy) -> BoltResult<u64> {
        validate_abac_policy(&policy)?;
        let mut guard = self.policies.write();
        guard
            .abac_policies
            .push(CompiledAbacPolicy::from_policy(policy));
        Ok(self.bump_version())
    }

    /// Validates and adds an RLS rule, rejecting an invalid `table` pattern or excessive
    /// predicate depth.
    pub fn try_add_rls_rule(&self, rule: RlsRule) -> BoltResult<u64> {
        validate_rls_rule(&rule)?;
        let mut guard = self.policies.write();
        guard.rls_rules.push(CompiledRlsRule::from_rule(rule));
        Ok(self.bump_version())
    }

    /// Validates and adds a column masking rule, rejecting an invalid `table` or `column`.
    pub fn try_add_mask_rule(&self, rule: ColumnMaskRule) -> BoltResult<u64> {
        validate_mask_rule(&rule)?;
        let mut guard = self.policies.write();
        guard.mask_rules.push(CompiledMaskRule::from_rule(rule));
        Ok(self.bump_version())
    }

    pub fn audit_log(&self) -> Arc<MerkleAuditLog> {
        Arc::clone(&self.audit_log)
    }

    pub fn audit_log_ref(&self) -> &MerkleAuditLog {
        &self.audit_log
    }

    /// Records the outcome; an audit failure is an error only when the log is fail-closed.
    fn record_rewrite_audit(
        &self,
        session: &SessionContext,
        trace: RewriteTrace,
        succeeded: bool,
    ) -> BoltResult<()> {
        let tables: Vec<String> = trace.tables.into_iter().collect();
        let columns: Vec<String> = trace.columns.into_iter().collect();
        let audit = AuditRecordRef {
            timestamp_ms: now_unix_ms(),
            query_id: session.query_id,
            tenant_id: session.tenant_id,
            user: &session.user,
            action: "AUTHORIZE_AND_REWRITE",
            tables: &tables,
            columns: &columns,
            policy_decisions: &trace.decisions,
            sanitized_sql: None,
            succeeded,
        };
        match self.audit_log.append_record_ref_discard(audit) {
            Err(err) if self.audit_log.is_fail_closed() => Err(err),
            _ => Ok(()),
        }
    }

    fn authorize_table(
        policies: &PolicySet,
        table: &NormalizedTable<'_>,
        full_name: &str,
        session: &SessionContext,
    ) -> Result<String, String> {
        // An empty catalog or schema is a missing one, so it must not dodge the rules below.
        if table.segments().iter().any(|s| s.is_empty()) {
            return Err(format!("DENY:empty-table-name-segment:{full_name}"));
        }
        let mut matched_allow: Option<&str> = None;

        for policy in policies.abac_policies.matching(table) {
            if !policy.matches(table, session) {
                continue;
            }
            if policy.deny {
                return Err(format!("DENY:{}:{full_name}", policy.id));
            }
            if matched_allow.is_none() {
                matched_allow = Some(policy.id.as_str());
            }
        }

        // A short name must not slip past a deny, RLS, or mask rule written for the full name.
        if matched_allow.is_some() && policies.may_restrict_unmatched(table, session) {
            return Err(format!("DENY:qualify-the-table-name:{full_name}"));
        }

        match matched_allow {
            Some(id) => Ok(format!("ALLOW:{id}:{full_name}")),
            None => Err(format!("DENY:default-deny:{full_name}")),
        }
    }

    fn rewrite_node(
        policies: &PolicySet,
        schemas: &TableSchemaMap,
        session: &SessionContext,
        plan: LogicalPlan,
        trace: &mut RewriteTrace,
    ) -> BoltResult<RewriteOutput> {
        enum RewriteFrame {
            Filter {
                predicate: Expr,
            },
            Projection {
                exprs: Vec<Expr>,
            },
            Aggregate {
                group_by: Vec<Expr>,
                aggr_exprs: Vec<Expr>,
            },
            Sort {
                by: Vec<String>,
            },
            Limit {
                count: usize,
            },
            JoinRight {
                right: LogicalPlan,
                on_left: String,
                on_right: String,
            },
            JoinFinish {
                left_out: RewriteOutput,
                on_left: String,
                on_right: String,
            },
        }

        let placeholder_plan = || LogicalPlan::ExchangeScan {
            stage_id: bolt_core_spi::StageId(0),
        };
        let placeholder_expr = || Expr::Literal(LiteralValue::Null);
        let mut frames: Vec<RewriteFrame> = Vec::new();
        let mut current = plan;
        let mut result: RewriteOutput;
        'descend: loop {
            match &mut current {
                LogicalPlan::TableScan {
                    table,
                    projection,
                    snapshot,
                    branch,
                } => {
                    let table = std::mem::replace(table, bolt_core_spi::TableIdent::new(""));
                    let mut projection = std::mem::take(projection);
                    let snapshot = *snapshot;
                    let branch = std::mem::take(branch);
                    let norm_table = NormalizedTable::from_ident(&table);
                    let full_name = norm_table.full_name();
                    let full_name_str = full_name.as_ref();
                    trace.tables.insert(full_name_str.to_owned());

                    match Self::authorize_table(policies, &norm_table, full_name_str, session) {
                        Ok(decision) => trace.decisions.push(decision),
                        Err(reason) => {
                            trace.decisions.push(reason.clone());
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' denied access to table '{full_name_str}' ({reason})",
                                session.user
                            )));
                        }
                    }

                    let mut active_masks: BTreeMap<String, MaskKind> = BTreeMap::new();
                    for rule in policies.mask_rules.matching(&norm_table) {
                        if !rule.applies_to(&norm_table, session) {
                            continue;
                        }
                        trace.decisions.push(format!(
                            "MASK:{full_name_str}.{}:{}",
                            rule.column,
                            rule.kind.call_name()
                        ));
                        active_masks
                            .entry(rule.norm_column.clone())
                            .and_modify(|existing| *existing = stricter_mask(*existing, rule.kind))
                            .or_insert(rule.kind);
                    }

                    // Schema-aware SELECT * expansion when masks are active and schema is registered.
                    if !active_masks.is_empty() && projection_is_unexpanded(&projection) {
                        let schema_key = norm_table.segment_key();
                        if let Some(schema_cols) = schemas.get(&schema_key as &dyn SegmentKey) {
                            projection = Some(schema_cols.clone());
                            trace
                                .decisions
                                .push(format!("EXPAND_SCHEMA:{full_name_str}"));
                        }
                    }

                    if let Some(cols) = &projection {
                        for col in cols {
                            trace.columns.insert(col.clone());
                        }
                    }

                    let mut orig_projection: Option<Option<Vec<String>>> = None;
                    let mut rls_injected_col = false;
                    let mut rls_preds: Vec<Expr> = Vec::new();
                    for rule in policies.rls_rules.matching(&norm_table) {
                        if !rule.applies_to(&norm_table, session) {
                            continue;
                        }
                        trace.decisions.push(format!("RLS:{full_name_str}"));
                        // Ensure columns referenced by RLS predicates are included in TableScan.projection.
                        let mut rls_cols = BTreeSet::new();
                        collect_expr_columns(&rule.predicate, &mut rls_cols);
                        for col in &rls_cols {
                            trace.columns.insert(col.clone());
                        }
                        if let Some(cols) = projection.as_mut() {
                            let has_wildcard = cols.iter().any(|c| is_wildcard_col(c));
                            if !has_wildcard {
                                for col in rls_cols {
                                    let norm_rls = normalize_col_name_cow(&col);
                                    if !cols.iter().any(|c| {
                                        normalize_col_name_cow(c).as_ref() == norm_rls.as_ref()
                                    }) {
                                        orig_projection.get_or_insert_with(|| Some(cols.clone()));
                                        cols.push(col);
                                        rls_injected_col = true;
                                    }
                                }
                            }
                        }
                        rls_preds.push(rule.predicate.clone());
                    }
                    let combined_rls = combine_and_balanced(rls_preds)?;

                    let scan = LogicalPlan::TableScan {
                        table,
                        projection,
                        snapshot,
                        branch,
                    };

                    // Inject RLS filter immediately over TableScan so Aggregates/Joins above
                    // can never observe or infer unauthorized rows.
                    let rewritten = match combined_rls {
                        Some(predicate) => LogicalPlan::Filter {
                            predicate,
                            input: Box::new(scan),
                        },
                        None => scan,
                    };

                    let trimmed_proj = if rls_injected_col {
                        orig_projection
                            .flatten()
                            .map_or(RlsTrim::Clean, RlsTrim::Project)
                    } else {
                        RlsTrim::Clean
                    };
                    result = RewriteOutput {
                        plan: rewritten,
                        masks: active_masks,
                        masked_outputs: BTreeSet::new(),
                        has_unnamed_masked_output: false,
                        unmasked_outputs: BTreeSet::new(),
                        rls_trim: trimmed_proj,
                    };
                }
                LogicalPlan::Filter { predicate, input } => {
                    let predicate = std::mem::replace(predicate, placeholder_expr());
                    let next = std::mem::replace(input.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::Filter { predicate });
                    current = next;
                    continue 'descend;
                }
                LogicalPlan::Projection { exprs, input } => {
                    let exprs = std::mem::take(exprs);
                    let next = std::mem::replace(input.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::Projection { exprs });
                    current = next;
                    continue 'descend;
                }
                LogicalPlan::Aggregate {
                    group_by,
                    aggr_exprs,
                    input,
                } => {
                    let group_by = std::mem::take(group_by);
                    let aggr_exprs = std::mem::take(aggr_exprs);
                    let next = std::mem::replace(input.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::Aggregate {
                        group_by,
                        aggr_exprs,
                    });
                    current = next;
                    continue 'descend;
                }
                LogicalPlan::Join {
                    left,
                    right,
                    on_left,
                    on_right,
                } => {
                    let on_left = std::mem::take(on_left);
                    let on_right = std::mem::take(on_right);
                    let next_right = std::mem::replace(right.as_mut(), placeholder_plan());
                    let next_left = std::mem::replace(left.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::JoinRight {
                        right: next_right,
                        on_left,
                        on_right,
                    });
                    current = next_left;
                    continue 'descend;
                }
                LogicalPlan::Sort { by, input } => {
                    let by = std::mem::take(by);
                    let next = std::mem::replace(input.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::Sort { by });
                    current = next;
                    continue 'descend;
                }
                LogicalPlan::Limit { count, input } => {
                    let count = *count;
                    let next = std::mem::replace(input.as_mut(), placeholder_plan());
                    frames.push(RewriteFrame::Limit { count });
                    current = next;
                    continue 'descend;
                }
                LogicalPlan::ExchangeScan { stage_id } => {
                    return Err(BoltError::PermissionDenied(format!(
                        "pre-fragmented ExchangeScan({stage_id:?}) cannot bypass logical plan authorization"
                    )));
                }
            }

            while let Some(frame) = frames.pop() {
                match frame {
                    RewriteFrame::Filter { predicate } => {
                        let RewriteOutput {
                            plan: new_input,
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        } = result;
                        if !masks.is_empty() {
                            if let Err(bad) = check_expr_column_idents(&predicate, false) {
                                return Err(BoltError::PermissionDenied(format!(
                                    "user '{}' cannot reference unparsed expression, positional ordinal, wildcard, or malformed identifier '{bad}' in WHERE on tables with active column masks",
                                    session.user
                                )));
                            }
                        }
                        // Mask column references in user predicates so selective filters cannot leak PII.
                        let new_pred = apply_masks_to_expr(predicate, &masks, &mut trace.columns);
                        result = RewriteOutput {
                            plan: LogicalPlan::Filter {
                                predicate: new_pred,
                                input: Box::new(new_input),
                            },
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        };
                    }
                    RewriteFrame::Projection { exprs } => {
                        let RewriteOutput {
                            plan: new_input,
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        } = result;
                        let mut expanded_exprs = exprs;
                        if !masks.is_empty() && expanded_exprs.iter().any(expr_contains_wildcard) {
                            let schema_cols = underlying_scan_table(&new_input).and_then(|t| {
                                let scan_proj = match &trimmed_proj {
                                    RlsTrim::Project(cols)
                                        if !cols.iter().any(|c| is_wildcard_col(c)) =>
                                    {
                                        Some(cols.clone())
                                    }
                                    _ => match unwrap_underlying_scan_projection(&new_input) {
                                        Some(Some(cols))
                                            if !cols.iter().any(|c| is_wildcard_col(c)) =>
                                        {
                                            Some(cols)
                                        }
                                        _ => None,
                                    },
                                };
                                let norm = NormalizedTable::from_ident(t);
                                let cols = scan_proj.or_else(|| {
                                    let key = norm.segment_key();
                                    schemas.get(&key as &dyn SegmentKey).cloned()
                                });
                                cols.map(|c| (norm, c))
                            });
                            if let Some((norm, cols)) = &schema_cols {
                                expand_wildcard_exprs(&mut expanded_exprs, cols, |c| {
                                    is_wildcard_matching_table(c, norm)
                                });
                            }
                        }
                        if !masks.is_empty() && expanded_exprs.iter().any(expr_contains_wildcard) {
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' cannot use wildcard projection ('*') on tables with active column masks",
                                session.user
                            )));
                        }
                        if !masks.is_empty() {
                            for expr in &expanded_exprs {
                                if let Err(bad) = check_expr_column_idents(expr, false) {
                                    return Err(BoltError::PermissionDenied(format!(
                                        "user '{}' cannot project unparsed expression, positional ordinal, or malformed identifier '{bad}' on tables with active column masks",
                                        session.user
                                    )));
                                }
                            }
                        }
                        let out_rls_trim = RlsTrim::Clean;
                        if expanded_exprs.iter().any(expr_contains_wildcard)
                            && !matches!(trimmed_proj, RlsTrim::Clean)
                        {
                            match trimmed_proj {
                                RlsTrim::Project(cols)
                                    if expand_wildcard_exprs(&mut expanded_exprs, &cols, |c| {
                                        c.trim() == "*"
                                    }) => {}
                                RlsTrim::Project(_) | RlsTrim::Unknown => {
                                    trace
                                        .decisions
                                        .push("DENY:rls-requires-explicit-projection".to_string());
                                    return Err(BoltError::PermissionDenied(format!(
                                        "user '{}' must use an explicit Projection when querying tables with RLS-injected columns",
                                        session.user
                                    )));
                                }
                                RlsTrim::Clean => {}
                            }
                        }
                        // Propagate already-masked output names/aliases separately from unmasked `masks`
                        // so outer Projections never double-wrap while outer Join/Sort still block probing.
                        // Strict relational algebra invariant: planners must place `Sort` below
                        // `Projection` when sorting on unprojected masked base-table columns.
                        let mut next_masked_outputs = BTreeSet::new();
                        let mut next_unmasked_outputs = BTreeSet::new();
                        let has_wildcard = expanded_exprs.iter().any(expr_contains_wildcard);
                        if !masked_outputs.is_empty() && has_wildcard {
                            next_masked_outputs.extend(masked_outputs.iter().cloned());
                        }
                        if has_unnamed_masked_output && has_wildcard {
                            next_unmasked_outputs.extend(unmasked_outputs.iter().cloned());
                        }
                        let mut next_has_unnamed = has_unnamed_masked_output && has_wildcard;
                        next_has_unnamed |= collect_masked_output_names(
                            &expanded_exprs,
                            &masks,
                            &masked_outputs,
                            has_unnamed_masked_output,
                            &unmasked_outputs,
                            &mut next_masked_outputs,
                            &mut next_unmasked_outputs,
                        );
                        if next_has_unnamed {
                            finalize_unmasked_outputs(
                                &mut next_unmasked_outputs,
                                &next_masked_outputs,
                            );
                        } else {
                            next_unmasked_outputs.clear();
                        }
                        // Every output expression in Projection passes through `apply_masks_to_expr`,
                        // so no unmasked column can escape above this node.
                        let new_exprs = expanded_exprs
                            .into_iter()
                            .map(|expr| apply_masks_to_expr(expr, &masks, &mut trace.columns))
                            .collect();
                        result = RewriteOutput {
                            plan: LogicalPlan::Projection {
                                exprs: new_exprs,
                                input: Box::new(new_input),
                            },
                            masks: BTreeMap::new(),
                            masked_outputs: next_masked_outputs,
                            has_unnamed_masked_output: next_has_unnamed,
                            unmasked_outputs: next_unmasked_outputs,
                            rls_trim: out_rls_trim,
                        };
                    }
                    RewriteFrame::Aggregate {
                        group_by,
                        aggr_exprs,
                    } => {
                        let RewriteOutput {
                            plan: new_input,
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        } = result;
                        let has_disallowed_wildcard = group_by.iter().any(expr_contains_wildcard)
                            || aggr_exprs.iter().any(aggr_expr_has_disallowed_wildcard);
                        if !masks.is_empty() && has_disallowed_wildcard {
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' cannot use wildcard ('*') in GROUP BY or non-COUNT aggregate on tables with active column masks",
                                session.user
                            )));
                        }
                        if !masks.is_empty() {
                            for expr in &group_by {
                                if let Err(bad) = check_expr_column_idents(expr, false) {
                                    return Err(BoltError::PermissionDenied(format!(
                                        "user '{}' cannot reference unparsed expression, positional ordinal, or malformed identifier '{bad}' in GROUP BY on tables with active column masks",
                                        session.user
                                    )));
                                }
                            }
                            for expr in &aggr_exprs {
                                if let Err(bad) = check_expr_column_idents(expr, true) {
                                    return Err(BoltError::PermissionDenied(format!(
                                        "user '{}' cannot reference unparsed expression, positional ordinal, or malformed identifier '{bad}' in aggregate on tables with active column masks",
                                        session.user
                                    )));
                                }
                            }
                        }
                        if has_disallowed_wildcard && !matches!(trimmed_proj, RlsTrim::Clean) {
                            trace
                                .decisions
                                .push("DENY:rls-requires-explicit-projection".to_string());
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' cannot use wildcard ('*') in GROUP BY or non-COUNT aggregate over RLS-injected columns",
                                session.user
                            )));
                        }
                        let out_rls_trim = RlsTrim::Clean;
                        let mut next_masked_outputs = BTreeSet::new();
                        let mut next_unmasked_outputs = BTreeSet::new();
                        if !masked_outputs.is_empty() && has_disallowed_wildcard {
                            next_masked_outputs.extend(masked_outputs.iter().cloned());
                        }
                        if has_unnamed_masked_output && has_disallowed_wildcard {
                            next_unmasked_outputs.extend(unmasked_outputs.iter().cloned());
                        }
                        let mut next_has_unnamed =
                            has_unnamed_masked_output && has_disallowed_wildcard;
                        next_has_unnamed |= collect_masked_output_names(
                            &group_by,
                            &masks,
                            &masked_outputs,
                            has_unnamed_masked_output,
                            &unmasked_outputs,
                            &mut next_masked_outputs,
                            &mut next_unmasked_outputs,
                        );
                        next_has_unnamed |= collect_masked_output_names(
                            &aggr_exprs,
                            &masks,
                            &masked_outputs,
                            has_unnamed_masked_output,
                            &unmasked_outputs,
                            &mut next_masked_outputs,
                            &mut next_unmasked_outputs,
                        );
                        if next_has_unnamed {
                            finalize_unmasked_outputs(
                                &mut next_unmasked_outputs,
                                &next_masked_outputs,
                            );
                        } else {
                            next_unmasked_outputs.clear();
                        }
                        let new_group_by = group_by
                            .into_iter()
                            .map(|expr| apply_masks_to_expr(expr, &masks, &mut trace.columns))
                            .collect();
                        let new_aggr_exprs = aggr_exprs
                            .into_iter()
                            .map(|expr| apply_masks_to_expr(expr, &masks, &mut trace.columns))
                            .collect();
                        result = RewriteOutput {
                            plan: LogicalPlan::Aggregate {
                                group_by: new_group_by,
                                aggr_exprs: new_aggr_exprs,
                                input: Box::new(new_input),
                            },
                            masks: BTreeMap::new(),
                            masked_outputs: next_masked_outputs,
                            has_unnamed_masked_output: next_has_unnamed,
                            unmasked_outputs: next_unmasked_outputs,
                            rls_trim: out_rls_trim,
                        };
                    }
                    RewriteFrame::JoinRight {
                        right,
                        on_left,
                        on_right,
                    } => {
                        frames.push(RewriteFrame::JoinFinish {
                            left_out: result,
                            on_left,
                            on_right,
                        });
                        current = right;
                        continue 'descend;
                    }
                    RewriteFrame::JoinFinish {
                        left_out,
                        on_left,
                        on_right,
                    } => {
                        let RewriteOutput {
                            plan: mut new_left,
                            masks: mut merged_masks,
                            masked_outputs: mut merged_masked_outputs,
                            has_unnamed_masked_output: left_has_unnamed,
                            unmasked_outputs: left_unmasked_outputs,
                            rls_trim: left_trimmed,
                        } = left_out;
                        let RewriteOutput {
                            plan: mut new_right,
                            masks: right_masks,
                            masked_outputs: right_masked_outputs,
                            has_unnamed_masked_output: right_has_unnamed,
                            unmasked_outputs: right_unmasked_outputs,
                            rls_trim: right_trimmed,
                        } = result;
                        trace.columns.insert(on_left.clone());
                        trace.columns.insert(on_right.clone());
                        // Prevent join-key probing side-channels on masked PII columns (including aliases
                        // and unparsed expressions/ordinals matching `LogicalPlan::Sort`).
                        let left_has_masks = !merged_masks.is_empty()
                            || !merged_masked_outputs.is_empty()
                            || left_has_unnamed;
                        let right_has_masks = !right_masks.is_empty()
                            || !right_masked_outputs.is_empty()
                            || right_has_unnamed;
                        if (left_has_masks && !is_simple_ident_ref(&on_left))
                            || (right_has_masks && !is_simple_ident_ref(&on_right))
                        {
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' cannot join on unparsed expression or positional ordinal '{}' / '{}' when input has masked columns",
                                session.user, on_left, on_right
                            )));
                        }
                        let norm_on_left = normalize_col_name_cow(&on_left);
                        let norm_on_right = normalize_col_name_cow(&on_right);
                        if merged_masks.contains_key(norm_on_left.as_ref())
                            || merged_masked_outputs.contains(norm_on_left.as_ref())
                            || (left_has_unnamed
                                && !left_unmasked_outputs.contains(norm_on_left.as_ref()))
                            || right_masks.contains_key(norm_on_right.as_ref())
                            || right_masked_outputs.contains(norm_on_right.as_ref())
                            || (right_has_unnamed
                                && !right_unmasked_outputs.contains(norm_on_right.as_ref()))
                        {
                            return Err(BoltError::PermissionDenied(format!(
                                "user '{}' cannot join on masked column(s) '{}' / '{}'",
                                session.user, on_left, on_right
                            )));
                        }
                        for (col, kind) in right_masks {
                            merged_masks
                                .entry(col)
                                .and_modify(|existing| *existing = stricter_mask(*existing, kind))
                                .or_insert(kind);
                        }
                        merged_masked_outputs.extend(right_masked_outputs);

                        // Strip RLS-injected columns from each join side immediately when the join key
                        // is already present in that side's original projection; otherwise defer trimming
                        // to an outer Projection above the Join so the join key remains available.
                        // When the opposite side has `projection: None`, fall back to registered schema.
                        // Side masks intentionally stay in `merged_masks` (not applied inside this
                        // trimming Projection): `Expr::Column` is unqualified so applying+clearing a side
                        // mask could double-mask same-named columns across sides, and bare Joins with
                        // active masks must continue failing closed without an explicit outer Projection.
                        let mut need_join_trim = false;
                        let left_out_cols = match left_trimmed {
                            RlsTrim::Project(cols)
                                if cols.iter().any(|c| {
                                    normalize_col_name_cow(c).as_ref() == norm_on_left.as_ref()
                                }) =>
                            {
                                new_left = LogicalPlan::Projection {
                                    exprs: cols.iter().cloned().map(Expr::Column).collect(),
                                    input: Box::new(new_left),
                                };
                                Some(cols)
                            }
                            RlsTrim::Project(cols) => {
                                need_join_trim = true;
                                Some(cols)
                            }
                            RlsTrim::Unknown => {
                                need_join_trim = true;
                                None
                            }
                            RlsTrim::Clean => resolve_output_columns(&new_left, schemas),
                        };
                        let right_out_cols = match right_trimmed {
                            RlsTrim::Project(cols)
                                if cols.iter().any(|c| {
                                    normalize_col_name_cow(c).as_ref() == norm_on_right.as_ref()
                                }) =>
                            {
                                new_right = LogicalPlan::Projection {
                                    exprs: cols.iter().cloned().map(Expr::Column).collect(),
                                    input: Box::new(new_right),
                                };
                                Some(cols)
                            }
                            RlsTrim::Project(cols) => {
                                need_join_trim = true;
                                Some(cols)
                            }
                            RlsTrim::Unknown => {
                                need_join_trim = true;
                                None
                            }
                            RlsTrim::Clean => resolve_output_columns(&new_right, schemas),
                        };

                        let join_trimmed = if need_join_trim {
                            match (left_out_cols, right_out_cols) {
                                (Some(mut l), Some(r)) => {
                                    l.extend(r);
                                    RlsTrim::Project(l)
                                }
                                _ => RlsTrim::Unknown,
                            }
                        } else {
                            RlsTrim::Clean
                        };

                        let join_has_unnamed = left_has_unnamed || right_has_unnamed;
                        // An unnamed masked expression on either side has an unknown generated
                        // output name that can collide with any unqualified column name from the
                        // other side; fail closed in outer Sort/Join unless the planner aliases it.
                        let merged_unmasked_outputs = BTreeSet::new();

                        result = RewriteOutput {
                            plan: LogicalPlan::Join {
                                left: Box::new(new_left),
                                right: Box::new(new_right),
                                on_left,
                                on_right,
                            },
                            masks: merged_masks,
                            masked_outputs: merged_masked_outputs,
                            has_unnamed_masked_output: join_has_unnamed,
                            unmasked_outputs: merged_unmasked_outputs,
                            rls_trim: join_trimmed,
                        };
                    }
                    RewriteFrame::Sort { by } => {
                        let RewriteOutput {
                            plan: new_input,
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        } = result;
                        let has_masks = !masks.is_empty()
                            || !masked_outputs.is_empty()
                            || has_unnamed_masked_output;
                        for col in &by {
                            trace.columns.insert(col.clone());
                            let target = strip_sort_modifiers(col);
                            if has_masks && !is_simple_ident_ref(target) {
                                return Err(BoltError::PermissionDenied(format!(
                                    "user '{}' cannot ORDER BY unparsed expression or positional ordinal '{col}' when input has masked columns",
                                    session.user
                                )));
                            }
                            let norm = normalize_col_name_cow(target);
                            if masks.contains_key(norm.as_ref())
                                || masked_outputs.contains(norm.as_ref())
                                || (has_unnamed_masked_output
                                    && !unmasked_outputs.contains(norm.as_ref()))
                            {
                                return Err(BoltError::PermissionDenied(format!(
                                    "user '{}' cannot ORDER BY masked column '{col}'",
                                    session.user
                                )));
                            }
                        }
                        result = RewriteOutput {
                            plan: LogicalPlan::Sort {
                                by,
                                input: Box::new(new_input),
                            },
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        };
                    }
                    RewriteFrame::Limit { count } => {
                        let RewriteOutput {
                            plan: new_input,
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        } = result;
                        result = RewriteOutput {
                            plan: LogicalPlan::Limit {
                                count,
                                input: Box::new(new_input),
                            },
                            masks,
                            masked_outputs,
                            has_unnamed_masked_output,
                            unmasked_outputs,
                            rls_trim: trimmed_proj,
                        };
                    }
                }
            }
            return Ok(result);
        }
    }

    /// Like [`SecurityAndGovernanceHook::authorize_and_rewrite`], also returning the
    /// [`Self::policy_version`] of exactly the rules and schemas that were applied. The plan is
    /// stale once `policy_version()` differs from it.
    pub fn authorize_and_rewrite_versioned(
        &self,
        session: &SessionContext,
        plan: LogicalPlan,
    ) -> BoltResult<(LogicalPlan, u64)> {
        let mut trace = RewriteTrace::new();
        let result = self.rewrite_plan(session, plan, &mut trace);
        // Fail-closed audit backpressure propagates error before execution proceeds.
        self.record_rewrite_audit(session, trace, result.is_ok())?;
        result
    }

    fn rewrite_plan(
        &self,
        session: &SessionContext,
        plan: LogicalPlan,
        trace: &mut RewriteTrace,
    ) -> BoltResult<(LogicalPlan, u64)> {
        trace.check_plan_depth(&plan)?;
        let (output, version) = {
            let policies = self.policies.read();
            let schemas = self.schemas.read();
            // Read under both locks, so no change can land between the rules and their version.
            let version = self.policy_version();
            let output = Self::rewrite_node(&policies, &schemas, session, plan, trace)?;
            (output, version)
        };
        let rewritten = Self::enforce_root_output(session, output, trace)?;
        // Rewriting (RLS Filter, MaskCall, trimming Projection) can push a near-limit
        // plan over MAX_LOGICAL_PLAN_DEPTH; fail closed.
        trace.check_plan_depth(&rewritten)?;
        Ok((rewritten, version))
    }

    /// Enforce the masks still active at the root (including under nested Filter / Sort / Limit
    /// wrappers) before rows are returned, and strip any RLS-only columns injected into
    /// `TableScan.projection`.
    fn enforce_root_output(
        session: &SessionContext,
        output: RewriteOutput,
        trace: &mut RewriteTrace,
    ) -> BoltResult<LogicalPlan> {
        let RewriteOutput {
            plan,
            masks,
            rls_trim,
            ..
        } = output;
        let trimmed = match rls_trim {
            RlsTrim::Project(cols) => Some(cols),
            RlsTrim::Clean => None,
            RlsTrim::Unknown => {
                let decision = if masks.is_empty() {
                    "DENY:rls-requires-explicit-projection"
                } else {
                    "DENY:mask-requires-explicit-projection"
                };
                trace.decisions.push(decision.to_string());
                return Err(BoltError::PermissionDenied(format!(
                    "user '{}' must use an explicit Projection or register table schemas when joining on RLS-injected columns",
                    session.user
                )));
            }
        };
        let exprs: Option<Vec<Expr>> = if masks.is_empty() {
            trimmed.map(|cols| cols.into_iter().map(Expr::Column).collect())
        } else {
            let must_trim = trimmed.is_some();
            let Some(cols) = unwrap_underlying_scan_projection(&plan)
                .flatten()
                .map(|scan_cols| trimmed.unwrap_or(scan_cols))
                .filter(|cols| !cols.iter().any(|c| is_wildcard_col(c)))
            else {
                // Fail closed: SELECT * or bare Join/complex root cannot safely
                // return unenumerated masked columns without an explicit Projection.
                trace
                    .decisions
                    .push("DENY:mask-requires-explicit-projection".to_string());
                return Err(BoltError::PermissionDenied(format!(
                    "user '{}' must use an explicit Projection when querying tables or joins with active column masks",
                    session.user
                )));
            };
            if let Some(bad) = cols.iter().find(|c| !is_simple_ident_ref(c)) {
                trace
                    .decisions
                    .push("DENY:mask-requires-explicit-projection".to_string());
                return Err(BoltError::PermissionDenied(format!(
                    "user '{}' cannot project unparsed expression, positional ordinal, or malformed identifier '{bad}' on tables with active column masks",
                    session.user
                )));
            }
            let is_masked = |c: &String| masks.contains_key(normalize_col_name_cow(c).as_ref());
            (must_trim || cols.iter().any(is_masked)).then(|| {
                cols.into_iter()
                    .map(|c| apply_masks_to_expr(Expr::Column(c), &masks, &mut trace.columns))
                    .collect()
            })
        };
        Ok(match exprs {
            Some(exprs) => LogicalPlan::Projection {
                exprs,
                input: Box::new(plan),
            },
            None => plan,
        })
    }
}

impl SecurityAndGovernanceHook for UnifiedPolicyEngine {
    /// Authorizes and rewrites `plan`, enforcing `LogicalPlan::validate_combined_depth` before traversal
    /// and emitting an audit record on both allow and deny outcomes (including
    /// `DENY:plan-depth-exceeded`).
    fn authorize_and_rewrite(
        &self,
        session: &SessionContext,
        plan: LogicalPlan,
    ) -> BoltResult<LogicalPlan> {
        self.authorize_and_rewrite_versioned(session, plan)
            .map(|(rewritten, _)| rewritten)
    }

    fn record_audit_event(&self, event: AuditRecord) -> BoltResult<()> {
        self.audit_log.append_record_discard(event)
    }
}

fn unescape_quoted_segment(trimmed: &str, open: u8, close: u8) -> Option<String> {
    let bytes = trimmed.as_bytes();
    if bytes.len() < 2 || bytes[0] != open || bytes[bytes.len() - 1] != close {
        return None;
    }
    let inner = &bytes[1..bytes.len() - 1];
    if !inner.contains(&close) {
        return std::str::from_utf8(inner).ok().map(str::to_owned);
    }
    let mut out = Vec::with_capacity(inner.len());
    let mut i = 0usize;
    while i < inner.len() {
        if inner[i] == close {
            if i + 1 < inner.len() && inner[i + 1] == close {
                out.push(close);
                i += 2;
            } else {
                // Reject malformed multi-token segments such as `"a" "b"`.
                return None;
            }
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn normalize_ident_segment_cow(raw: &str) -> Cow<'_, str> {
    let trimmed = raw.trim();
    for (open, close) in [(b'"', b'"'), (b'`', b'`'), (b'[', b']')] {
        if let Some(unescaped) = unescape_quoted_segment(trimmed, open, close) {
            return Cow::Owned(unescaped.trim().to_lowercase());
        }
    }
    if trimmed
        .bytes()
        .all(|b| b.is_ascii() && !b.is_ascii_uppercase())
    {
        return Cow::Borrowed(trimmed);
    }
    Cow::Owned(trimmed.to_lowercase())
}

fn normalize_ident_segment(seg: &str) -> String {
    normalize_ident_segment_cow(seg).into_owned()
}

fn split_ident_parts(input: &str) -> Vec<&str> {
    let bytes = input.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                let close = if q == b'[' { b']' } else { q };
                if b == close {
                    if i + 1 < bytes.len() && bytes[i + 1] == close {
                        i += 2;
                        continue;
                    }
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'`' | b'[' => quote = Some(b),
                b'.' => {
                    parts.push(&input[start..i]);
                    start = i + 1;
                }
                _ => {}
            },
        }
        i += 1;
    }
    parts.push(&input[start..]);
    parts
}

fn normalize_col_name_cow(col: &str) -> Cow<'_, str> {
    if !col
        .as_bytes()
        .iter()
        .any(|&b| matches!(b, b'.' | b'"' | b'`' | b'['))
    {
        return normalize_ident_segment_cow(col);
    }
    let parts = split_ident_parts(col);
    let bare = parts.last().copied().unwrap_or(col);
    normalize_ident_segment_cow(bare)
}

fn normalize_col_name(col: &str) -> String {
    normalize_col_name_cow(col).into_owned()
}

fn strip_trailing_token<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let s = s.trim_end();
    if s.len() <= kw.len() {
        return None;
    }
    let split = s.len() - kw.len();
    if !s.is_char_boundary(split) {
        return None;
    }
    let (prefix, suffix) = s.split_at(split);
    if suffix.eq_ignore_ascii_case(kw)
        && prefix.ends_with(|c: char| c.is_whitespace() || matches!(c, '"' | '`' | ']'))
    {
        let trimmed = prefix.trim_end();
        if !trimmed.is_empty() {
            return Some(trimmed);
        }
    }
    None
}

fn strip_trailing_quoted_ident(s: &str, open: u8, close: u8) -> Option<&str> {
    let bytes = s.as_bytes();
    if bytes.last().copied() != Some(close) {
        return None;
    }
    let mut i = bytes.len() - 1;
    while i > 0 {
        i -= 1;
        if bytes[i] == close {
            if i > 0 && bytes[i - 1] == close {
                i -= 1;
                continue;
            }
            if open == close {
                return Some(&s[..i]);
            }
        }
        if open != close && bytes[i] == open {
            return Some(&s[..i]);
        }
    }
    None
}

fn strip_trailing_collate(s: &str) -> &str {
    let mut cur = s.trim_end();
    loop {
        let before_seg = strip_trailing_quoted_ident(cur, b'"', b'"')
            .or_else(|| strip_trailing_quoted_ident(cur, b'`', b'`'))
            .or_else(|| strip_trailing_quoted_ident(cur, b'[', b']'))
            .or_else(|| {
                let end = cur.len();
                let mut start = end;
                for (idx, ch) in cur.char_indices().rev() {
                    if ch.is_alphanumeric() || matches!(ch, '_' | '$' | '-') {
                        start = idx;
                    } else {
                        break;
                    }
                }
                (start < end).then_some(&cur[..start])
            });
        let Some(rest) = before_seg else {
            return s;
        };
        let rest_trimmed = rest.trim_end();
        if let Some(before_dot) = rest_trimmed.strip_suffix('.') {
            cur = before_dot.trim_end();
            continue;
        }
        return strip_trailing_token(rest, "COLLATE").unwrap_or(s);
    }
}

fn strip_sort_modifiers(raw: &str) -> &str {
    let mut s = raw.trim();
    if let Some(before_nulls_dir) =
        strip_trailing_token(s, "FIRST").or_else(|| strip_trailing_token(s, "LAST"))
    {
        if let Some(before_nulls) = strip_trailing_token(before_nulls_dir, "NULLS") {
            s = before_nulls;
        }
    }
    if let Some(before_dir) =
        strip_trailing_token(s, "ASC").or_else(|| strip_trailing_token(s, "DESC"))
    {
        s = before_dir;
    }
    strip_trailing_collate(s)
}

fn is_simple_ident_ref(target: &str) -> bool {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return false;
    }
    for raw_part in split_ident_parts(trimmed) {
        let seg = raw_part.trim();
        if seg.is_empty() {
            return false;
        }
        let quoted_ok = unescape_quoted_segment(seg, b'"', b'"')
            .or_else(|| unescape_quoted_segment(seg, b'`', b'`'))
            .or_else(|| unescape_quoted_segment(seg, b'[', b']'));
        if let Some(inner) = quoted_ok {
            if inner.trim().is_empty() {
                return false;
            }
            continue;
        }
        // Reject positional ordinals (`1`, `2`, ...) and unparsed expressions (parens/operators/spaces/quotes).
        if seg.bytes().all(|b| b.is_ascii_digit())
            || !seg
                .chars()
                .all(|c| c.is_alphanumeric() || c == '_' || c == '$')
        {
            return false;
        }
    }
    true
}

fn expand_wildcard_exprs(
    exprs: &mut Vec<Expr>,
    cols: &[String],
    is_target: impl Fn(&str) -> bool,
) -> bool {
    if cols.iter().any(|c| is_wildcard_col(c))
        || !exprs
            .iter()
            .all(|e| matches!(e, Expr::Column(c) if is_target(c)) || !expr_contains_wildcard(e))
    {
        return false;
    }
    let prev = std::mem::take(exprs);
    let mut next = Vec::with_capacity(prev.len() + cols.len());
    for expr in prev {
        if matches!(&expr, Expr::Column(c) if is_target(c)) {
            next.extend(cols.iter().cloned().map(Expr::Column));
        } else {
            next.push(expr);
        }
    }
    *exprs = next;
    true
}

fn combine_and_balanced(mut preds: Vec<Expr>) -> BoltResult<Option<Expr>> {
    if preds.is_empty() {
        return Ok(None);
    }
    while preds.len() > 1 {
        let mut next = Vec::with_capacity(preds.len().div_ceil(2));
        let mut iter = preds.into_iter();
        while let Some(left) = iter.next() {
            if let Some(right) = iter.next() {
                next.push(Expr::Binary {
                    left: Box::new(left),
                    op: BinaryOp::And,
                    right: Box::new(right),
                });
            } else {
                next.push(left);
            }
        }
        preds = next;
    }
    let combined = preds.pop();
    if let Some(ref predicate) = combined {
        predicate.validate_depth()?;
    }
    Ok(combined)
}

fn check_expr_column_idents(expr: &Expr, exempt_count_star: bool) -> Result<(), &str> {
    let mut stack = vec![(expr, false)];
    while let Some((cur, in_count_arg)) = stack.pop() {
        match cur {
            Expr::Column(c) => {
                if in_count_arg && c.trim() == "*" {
                    continue;
                }
                if !is_simple_ident_ref(c) {
                    return Err(c.as_str());
                }
            }
            Expr::AggCall { func, arg } => {
                let is_count_star = exempt_count_star
                    && func.trim().eq_ignore_ascii_case("COUNT")
                    && matches!(arg.as_ref(), Expr::Column(c) if c.trim() == "*");
                stack.push((arg, is_count_star));
            }
            Expr::Binary { left, right, .. } => {
                stack.push((right, false));
                stack.push((left, false));
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push((inner, false)),
            Expr::Literal(_) => {}
        }
    }
    Ok(())
}

fn expr_references_masked(
    expr: &Expr,
    masks: &BTreeMap<String, MaskKind>,
    masked_outputs: &BTreeSet<String>,
    has_unnamed_masked_output: bool,
    unmasked_outputs: &BTreeSet<String>,
) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Column(c) => {
                let norm = normalize_col_name_cow(c);
                if masks.contains_key(norm.as_ref())
                    || masked_outputs.contains(norm.as_ref())
                    || (has_unnamed_masked_output && !unmasked_outputs.contains(norm.as_ref()))
                {
                    return true;
                }
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::AggCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push(inner),
            Expr::Literal(_) => {}
        }
    }
    false
}

fn collect_masked_output_names(
    exprs: &[Expr],
    masks: &BTreeMap<String, MaskKind>,
    masked_outputs: &BTreeSet<String>,
    has_unnamed_masked_output: bool,
    unmasked_outputs: &BTreeSet<String>,
    out_masked: &mut BTreeSet<String>,
    out_unmasked: &mut BTreeSet<String>,
) -> bool {
    let mut has_unnamed = false;
    for expr in exprs {
        if expr_references_masked(
            expr,
            masks,
            masked_outputs,
            has_unnamed_masked_output,
            unmasked_outputs,
        ) {
            if let Some(name) = expr_output_name(expr) {
                out_masked.insert(normalize_col_name(&name));
            } else {
                // Postgres names unaliased aggregates after the function; still return true
                // so ordinals and expression-form keys (`MIN(ssn)`) remain blocked.
                let mut cur = expr;
                while let Expr::MaskCall { arg, .. } = cur {
                    cur = arg.as_ref();
                }
                if let Expr::AggCall { func, .. } = cur {
                    out_masked.insert(normalize_col_name(func));
                }
                has_unnamed = true;
            }
        } else if let Some(name) = expr_output_name(expr) {
            let norm = normalize_col_name(&name);
            if norm != "?column?" {
                out_unmasked.insert(norm);
            }
        }
    }
    has_unnamed
}

fn finalize_unmasked_outputs(unmasked: &mut BTreeSet<String>, masked: &BTreeSet<String>) {
    unmasked.remove("?column?");
    for k in masked {
        unmasked.remove(k);
    }
}

fn expr_contains_wildcard(expr: &Expr) -> bool {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Column(c) => {
                if is_wildcard_col(c) {
                    return true;
                }
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::AggCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push(inner),
            Expr::Literal(_) => {}
        }
    }
    false
}

fn aggr_expr_has_disallowed_wildcard(expr: &Expr) -> bool {
    match expr {
        Expr::AggCall { func, arg } if func.trim().eq_ignore_ascii_case("COUNT") => {
            // `COUNT(*)` counts rows without exposing column values; reject other wildcard shapes.
            !matches!(arg.as_ref(), Expr::Column(c) if c.trim() == "*")
                && expr_contains_wildcard(arg)
        }
        Expr::Alias { expr: inner, .. } => aggr_expr_has_disallowed_wildcard(inner),
        _ => expr_contains_wildcard(expr),
    }
}

fn apply_masks_to_expr(
    mut expr: Expr,
    masks: &BTreeMap<String, MaskKind>,
    columns: &mut BTreeSet<String>,
) -> Expr {
    let mut stack = vec![&mut expr];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Column(col) => {
                columns.insert(col.clone());
                let mask_call = masks
                    .get(normalize_col_name_cow(col).as_ref())
                    .map(MaskKind::call_name);
                if let Some(func) = mask_call {
                    let arg = std::mem::replace(cur, Expr::Literal(LiteralValue::Null));
                    *cur = Expr::MaskCall {
                        func,
                        arg: Box::new(arg),
                    };
                }
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::AggCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push(inner),
            Expr::Literal(_) => {}
        }
    }
    expr
}

fn collect_expr_columns(expr: &Expr, out: &mut BTreeSet<String>) {
    let mut stack = vec![expr];
    while let Some(cur) = stack.pop() {
        match cur {
            Expr::Column(c) => {
                out.insert(c.clone());
            }
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Not(inner)
            | Expr::MaskCall { arg: inner, .. }
            | Expr::AggCall { arg: inner, .. }
            | Expr::Alias { expr: inner, .. } => stack.push(inner),
            Expr::Literal(_) => {}
        }
    }
}

fn is_wildcard_col(col: &str) -> bool {
    let trimmed = col.trim();
    if trimmed == "*" {
        return true;
    }
    // Catch both `t.*` and spaced `t. *` without matching quoted identifiers like `t."col*"`.
    trimmed
        .strip_suffix('*')
        .is_some_and(|rest| rest.trim_end().ends_with('.'))
}

fn is_wildcard_matching_table(col: &str, table: &NormalizedTable<'_>) -> bool {
    let trimmed = col.trim();
    if trimmed == "*" {
        return true;
    }
    let Some(prefix) = trimmed
        .strip_suffix('*')
        .and_then(|rest| rest.trim_end().strip_suffix('.'))
    else {
        return false;
    };
    let qual_parts: Vec<Cow<'_, str>> = split_ident_parts(prefix)
        .into_iter()
        .map(normalize_ident_segment_cow)
        .collect();
    if qual_parts.is_empty() || qual_parts.iter().any(|s| s.is_empty()) {
        return false;
    }
    let segs = table.segments();
    qual_parts.len() <= segs.len()
        && segs[segs.len() - qual_parts.len()..]
            .iter()
            .zip(&qual_parts)
            .all(|(a, b)| a == b)
}

fn projection_is_unexpanded(projection: &Option<Vec<String>>) -> bool {
    match projection {
        None => true,
        Some(cols) => cols.iter().any(|c| is_wildcard_col(c)),
    }
}

fn underlying_scan_table(plan: &LogicalPlan) -> Option<&bolt_core_spi::TableIdent> {
    match plan {
        LogicalPlan::TableScan { table, .. } => Some(table),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. } => underlying_scan_table(input),
        _ => None,
    }
}

fn expr_output_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Column(c) if !is_wildcard_col(c) => Some(c.clone()),
        Expr::Alias { name, .. } => Some(name.clone()),
        Expr::MaskCall { arg, .. } => expr_output_name(arg),
        _ => None,
    }
}

fn resolve_output_columns(plan: &LogicalPlan, schemas: &TableSchemaMap) -> Option<Vec<String>> {
    match plan {
        LogicalPlan::TableScan {
            table, projection, ..
        } => match projection {
            Some(cols) if !cols.iter().any(|c| is_wildcard_col(c)) => Some(cols.clone()),
            _ => {
                let norm = NormalizedTable::from_ident(table);
                let key = norm.segment_key();
                schemas.get(&key as &dyn SegmentKey).cloned()
            }
        },
        LogicalPlan::Projection { exprs, .. } => exprs.iter().map(expr_output_name).collect(),
        LogicalPlan::Aggregate {
            group_by,
            aggr_exprs,
            ..
        } => group_by
            .iter()
            .chain(aggr_exprs.iter())
            .map(expr_output_name)
            .collect(),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. } => resolve_output_columns(input, schemas),
        LogicalPlan::Join { .. } | LogicalPlan::ExchangeScan { .. } => None,
    }
}

fn unwrap_underlying_scan_projection(plan: &LogicalPlan) -> Option<Option<Vec<String>>> {
    match plan {
        LogicalPlan::TableScan { projection, .. } => Some(projection.clone()),
        LogicalPlan::Filter { input, .. }
        | LogicalPlan::Sort { input, .. }
        | LogicalPlan::Limit { input, .. } => unwrap_underlying_scan_projection(input),
        _ => None,
    }
}

fn mask_strictness(kind: MaskKind) -> u8 {
    match kind {
        MaskKind::Nullify => 5,
        MaskKind::RoundBucket { bucket_size } if bucket_size <= 0 => 5,
        MaskKind::Redact => 4,
        MaskKind::Sha256Salted => 3,
        MaskKind::PartialMask => 2,
        MaskKind::RoundBucket { .. } => 1,
    }
}

fn stricter_mask(a: MaskKind, b: MaskKind) -> MaskKind {
    match (a, b) {
        (MaskKind::RoundBucket { bucket_size: sa }, MaskKind::RoundBucket { bucket_size: sb }) => {
            // Non-positive bucket_size fails closed to NULL; otherwise larger bucket coarsens more.
            if sa <= 0 {
                a
            } else if sb <= 0 || sb > sa {
                b
            } else {
                a
            }
        }
        _ if mask_strictness(b) > mask_strictness(a) => b,
        _ => a,
    }
}

fn has_any_role(session: &SessionContext, roles: &BTreeSet<String>) -> bool {
    if roles.is_empty() || session.roles.is_empty() {
        return false;
    }
    session.roles.iter().any(|held| roles.contains(held))
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analyst_session() -> SessionContext {
        use bolt_core_spi::{QueryId, TenantId};
        SessionContext {
            query_id: QueryId(1),
            tenant_id: TenantId(7),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        }
    }

    #[test]
    fn mask_value_canonicalizes_nan_and_negative_zero() {
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0xfff8_0000_0000_0002);
        assert!(nan_a.is_nan() && nan_b.is_nan());
        assert_eq!(
            apply_mask_value(MaskKind::Sha256Salted, &LiteralValue::Float64(nan_a), b"s"),
            apply_mask_value(MaskKind::Sha256Salted, &LiteralValue::Float64(nan_b), b"s"),
        );

        let rounded = apply_mask_value(
            MaskKind::RoundBucket { bucket_size: 10 },
            &LiteralValue::Float64(-0.0),
            b"",
        );
        match rounded {
            LiteralValue::Float64(v) => {
                assert_eq!(
                    v.to_bits(),
                    0.0f64.to_bits(),
                    "must canonicalize -0.0 to +0.0"
                );
            }
            other => panic!("expected Float64(+0.0), got {other:?}"),
        }
    }

    #[test]
    fn atomic_policy_hot_reload_swaps_rules_and_increments_version() {
        use bolt_core_spi::{QueryId, TableIdent, TenantId};

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        assert_eq!(engine.policy_version(), 0);

        let session = SessionContext {
            query_id: QueryId(1),
            tenant_id: TenantId(1),
            user: "bob".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "public", "orders"),
            projection: Some(vec!["id".to_string(), "email".to_string()]),
            snapshot: None,
            branch: None,
        };

        // Initially default-deny.
        assert!(matches!(
            engine.authorize_and_rewrite(&session, scan_orders()),
            Err(BoltError::PermissionDenied(_))
        ));

        // Hot-reload v1: allow analyst on prod.public.orders with mask on email.
        let v1 = engine
            .replace_policies(
                vec![AbacPolicy::allow("p1", "prod.public.orders").with_role("analyst")],
                vec![],
                vec![ColumnMaskRule::new(
                    "prod.public.orders",
                    "email",
                    MaskKind::Redact,
                )],
            )
            .expect("reload v1");
        assert_eq!(v1, 1);
        assert_eq!(engine.policy_version(), 1);
        let rewritten = engine
            .authorize_and_rewrite(&session, scan_orders())
            .expect("allowed under v1");
        assert!(matches!(rewritten, LogicalPlan::Projection { .. }));

        // Invalid reload must fail without mutating active rules or policy_version.
        let err = engine
            .replace_policies(vec![AbacPolicy::allow("", "public.orders")], vec![], vec![])
            .expect_err("empty policy id must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(engine.policy_version(), 1);
        engine
            .authorize_and_rewrite(&session, scan_orders())
            .expect("v1 rules still active after failed reload");

        // Hot-reload v2: replace with empty rules -> default-deny restored.
        let v2 = engine
            .replace_policies(vec![], vec![], vec![])
            .expect("reload v2");
        assert_eq!(v2, 2);
        assert_eq!(engine.policy_version(), 2);
        assert!(matches!(
            engine.authorize_and_rewrite(&session, scan_orders()),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn authorize_and_rewrite_and_replace_policies_reject_excessive_depth() {
        use bolt_core_spi::{TableIdent, MAX_LOGICAL_PLAN_DEPTH};

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        let session = analyst_session();

        let mut plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        for _ in 0..=MAX_LOGICAL_PLAN_DEPTH {
            plan = LogicalPlan::Limit {
                count: 10,
                input: Box::new(plan),
            };
        }
        assert!(matches!(
            engine.authorize_and_rewrite(&session, plan),
            Err(BoltError::InvalidArgument(_))
        ));
        let entries = engine.audit_log().entries();
        let last = entries
            .last()
            .expect("depth rejection must emit audit entry");
        assert!(
            last.payload_json.contains("DENY:plan-depth-exceeded"),
            "expected DENY:plan-depth-exceeded in audit payload, got: {}",
            last.payload_json
        );

        let mut pred = Expr::Literal(LiteralValue::Bool(true));
        for _ in 0..=MAX_LOGICAL_PLAN_DEPTH {
            pred = Expr::Not(Box::new(pred));
        }
        assert!(matches!(
            engine.replace_policies(vec![], vec![RlsRule::new("orders", pred)], vec![]),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn partial_mask_str_streams_multibyte_utf8_correctly() {
        assert_eq!(partial_mask_str("123-45-6789"), "*******6789");
        assert_eq!(partial_mask_str("héllo🌍world"), "*******orld");
        assert_eq!(partial_mask_str("éàü"), "***");
        assert_eq!(partial_mask_str("1234"), "****");
        assert_eq!(partial_mask_str(""), "");
    }

    #[test]
    fn quoted_identifiers_with_dots_cannot_bypass_deny_or_masking() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-pii", "prod.pii.*").with_role("analyst"))
            .expect("valid rule");
        engine
            .try_add_abac_policy(
                AbacPolicy::deny("deny-dotted", "prod.pii.\"sec.rets\"").with_role("analyst"),
            )
            .expect("valid rule");
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "\"p.ssn\"",
                MaskKind::Redact,
            ))
            .expect("valid rule");
        let session = analyst_session();

        let denied = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "sec.rets"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, denied),
            Err(BoltError::PermissionDenied(_))
        ));

        let masked = LogicalPlan::Projection {
            exprs: vec![Expr::Column("patients.\"p.ssn\"".to_string())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: Some(vec!["\"p.ssn\"".to_string()]),
                snapshot: None,
                branch: None,
            }),
        };
        match &engine
            .authorize_and_rewrite(&session, masked)
            .expect("masked query succeeds")
        {
            LogicalPlan::Projection { exprs, .. } => {
                assert!(matches!(&exprs[0], Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected Projection, got {other:?}"),
        }
    }

    #[test]
    fn schema_wildcard_does_not_match_dotted_table_name_segment() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(
                AbacPolicy::allow("allow-sub", "prod.public.sub.*").with_role("analyst"),
            )
            .expect("valid rule");
        assert!(engine
            .try_add_abac_policy(AbacPolicy::allow("allow-empty", ".*").with_role("analyst"))
            .is_err());
        let session = analyst_session();

        // A table literally named "sub.secrets" in prod.public must NOT match prod.public.sub.*.
        let spoofed = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "public", "sub.secrets"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, spoofed),
            Err(BoltError::PermissionDenied(_))
        ));

        // Empty prefix ".*" must NOT match an empty-catalog table.
        let empty_cat = LogicalPlan::TableScan {
            table: TableIdent {
                catalog: Some(String::new()),
                namespace: vec![],
                name: "secrets".to_string(),
            },
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, empty_cat),
            Err(BoltError::PermissionDenied(_))
        ));

        // Legitimate table inside prod.public.sub namespace still matches.
        let real_sub = LogicalPlan::TableScan {
            table: TableIdent {
                catalog: Some("prod".to_string()),
                namespace: vec!["public".to_string(), "sub".to_string()],
                name: "events".to_string(),
            },
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        engine
            .authorize_and_rewrite(&session, real_sub)
            .expect("prod.public.sub.events allowed");
    }

    #[test]
    fn unicode_case_folding_prevents_deny_and_mask_bypass() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .expect("valid rule");
        engine
            .try_add_abac_policy(
                AbacPolicy::deny("deny-cafe", "prod.pii.café").with_role("analyst"),
            )
            .expect("valid rule");
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.users",
                "émail",
                MaskKind::Redact,
            ))
            .expect("valid rule");
        let session = analyst_session();

        let cafe_upper = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "Café"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, cafe_upper),
            Err(BoltError::PermissionDenied(_))
        ));

        let masked = LogicalPlan::Projection {
            exprs: vec![Expr::Column("Émail".to_string())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "users"),
                projection: Some(vec!["Émail".to_string()]),
                snapshot: None,
                branch: None,
            }),
        };
        match &engine
            .authorize_and_rewrite(&session, masked)
            .expect("masked query succeeds")
        {
            LogicalPlan::Projection { exprs, .. } => {
                assert!(matches!(&exprs[0], Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected Projection, got {other:?}"),
        }
    }

    #[test]
    fn try_add_rls_rule_rejects_excessive_depth() {
        use bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid rule");
        let mut pred = Expr::Literal(LiteralValue::Bool(true));
        for _ in 0..=MAX_LOGICAL_PLAN_DEPTH {
            pred = Expr::Not(Box::new(pred));
        }
        assert!(matches!(
            engine.try_add_rls_rule(RlsRule::new("orders", pred)),
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(engine.policy_version(), 1);
    }

    #[test]
    fn try_add_rule_methods_validate_inputs_without_mutating_state() {
        use bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        assert!(matches!(
            engine.try_add_abac_policy(AbacPolicy::allow("  ", "orders")),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            engine.try_add_abac_policy(AbacPolicy::allow("p1", "")),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            engine.try_add_rls_rule(RlsRule::new("", Expr::Literal(LiteralValue::Bool(true)))),
            Err(BoltError::InvalidArgument(_))
        ));
        let mut deep = Expr::Literal(LiteralValue::Bool(true));
        for _ in 0..=MAX_LOGICAL_PLAN_DEPTH {
            deep = Expr::Not(Box::new(deep));
        }
        assert!(matches!(
            engine.try_add_rls_rule(RlsRule::new("orders", deep)),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            engine.try_add_mask_rule(ColumnMaskRule::new("orders", " ", MaskKind::Redact)),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            engine.try_add_mask_rule(ColumnMaskRule::new("", "ssn", MaskKind::Redact)),
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(engine.policy_version(), 0);

        assert_eq!(
            engine
                .try_add_abac_policy(AbacPolicy::allow("p1", "orders").with_role("analyst"))
                .expect("valid abac"),
            1
        );
        assert_eq!(
            engine
                .try_add_rls_rule(RlsRule::new(
                    "orders",
                    Expr::Literal(LiteralValue::Bool(true))
                ))
                .expect("valid rls"),
            2
        );
        assert_eq!(
            engine
                .try_add_mask_rule(ColumnMaskRule::new("orders", "ssn", MaskKind::Redact))
                .expect("valid mask"),
            3
        );
    }

    #[test]
    fn schema_registration_expands_select_star_with_masks_and_trims_join_rls_column() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();

        engine.register_table_schema(
            TableIdent::qualified("prod", "pii", "patients"),
            vec!["id".into(), "ssn".into()],
        );
        engine.register_table_schema(
            TableIdent::qualified("prod", "pii", "customers"),
            vec!["id".into(), "name".into()],
        );

        let analyst = analyst_session();

        // 1. Bare SELECT * (projection: None) on masked table expands and masks ssn instead of denying.
        let bare_star = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        match &engine
            .authorize_and_rewrite(&analyst, bare_star)
            .expect("schema-expanded SELECT * succeeds")
        {
            LogicalPlan::Projection { exprs, input } => {
                assert_eq!(exprs[0], Expr::Column("id".into()));
                assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
                match input.as_ref() {
                    LogicalPlan::TableScan { projection, .. } => {
                        assert_eq!(*projection, Some(vec!["id".to_string(), "ssn".to_string()]));
                    }
                    other => panic!("expected TableScan, got {other:?}"),
                }
            }
            other => panic!("expected masking Projection, got {other:?}"),
        }

        // 2. Projection([Column("*")]) on masked table with registered schema expands and masks ssn.
        let proj_star = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };
        match &engine
            .authorize_and_rewrite(&analyst, proj_star)
            .expect("schema-expanded Projection(*) succeeds")
        {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(exprs[0], Expr::Column("id".into()));
                assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected masking Projection, got {other:?}"),
        }

        // 3. Join trims RLS-injected `tenant_id` even when opposite side has `projection: None`.
        let join_plan = LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
            right: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "customers"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
            on_left: "tenant_id".into(),
            on_right: "id".into(),
        };
        match &engine
            .authorize_and_rewrite(&analyst, join_plan)
            .expect("join with opposite projection: None trims RLS col")
        {
            LogicalPlan::Projection { exprs, input } => {
                assert_eq!(
                    *exprs,
                    vec![
                        Expr::Column("id".into()),
                        Expr::Column("id".into()),
                        Expr::Column("name".into()),
                    ]
                );
                assert!(matches!(input.as_ref(), LogicalPlan::Join { .. }));
            }
            other => panic!("expected outer Projection trimming RLS col, got {other:?}"),
        }
    }

    #[test]
    fn normalized_table_borrowed_ascii_and_owned_paths_produce_identical_decisions() {
        use bolt_core_spi::{QueryId, TableIdent, TenantId};

        // Verify zero-alloc Borrowed fast path vs Owned fallback on segment normalization.
        assert!(matches!(
            normalize_ident_segment_cow("orders_2025"),
            Cow::Borrowed("orders_2025")
        ));
        assert!(matches!(
            normalize_ident_segment_cow("  orders  "),
            Cow::Borrowed("orders")
        ));
        assert!(matches!(
            normalize_ident_segment_cow("Orders"),
            Cow::Owned(ref s) if s == "orders"
        ));
        assert!(matches!(
            normalize_ident_segment_cow("\"Orders\""),
            Cow::Owned(ref s) if s == "orders"
        ));
        assert!(matches!(
            normalize_ident_segment_cow("`Orders`"),
            Cow::Owned(ref s) if s == "orders"
        ));
        assert!(matches!(
            normalize_ident_segment_cow("[Orders]"),
            Cow::Owned(ref s) if s == "orders"
        ));
        assert!(matches!(
            normalize_ident_segment_cow("Café"),
            Cow::Owned(ref s) if s == "café"
        ));

        // Verify inline (<=3 segments) vs heap (>3 segments) storage.
        let three_seg = TableIdent::qualified("prod", "public", "orders");
        let norm_inline = NormalizedTable::from_ident(&three_seg);
        assert!(matches!(
            norm_inline.segments,
            TableSegments::Inline { len: 3, .. }
        ));
        assert!(norm_inline
            .segments()
            .iter()
            .all(|s| matches!(s, Cow::Borrowed(_))));

        let four_seg = TableIdent {
            catalog: Some("prod".into()),
            namespace: vec!["us".into(), "public".into()],
            name: "orders".into(),
        };
        let norm_heap = NormalizedTable::from_ident(&four_seg);
        assert!(matches!(norm_heap.segments, TableSegments::Heap(_)));

        // Verify identical allow/deny/RLS/DDM decisions across borrowed ASCII, uppercase, quoted,
        // Unicode, and >3-segment tables.
        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(
                AbacPolicy::allow("allow-orders", "prod.public.orders").with_role("analyst"),
            )
            .unwrap();
        engine
            .try_add_abac_policy(
                AbacPolicy::allow("allow-deep", "prod.us.public.orders").with_role("analyst"),
            )
            .unwrap();
        engine
            .try_add_abac_policy(
                AbacPolicy::allow("allow-cafe", "prod.public.café").with_role("analyst"),
            )
            .unwrap();
        engine
            .try_add_abac_policy(
                AbacPolicy::deny("deny-secrets", "prod.public.secrets").with_role("analyst"),
            )
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.public.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.public.orders",
                "email",
                MaskKind::Redact,
            ))
            .unwrap();

        let session = SessionContext {
            query_id: QueryId(42),
            tenant_id: TenantId(7),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };

        let variants = [
            TableIdent::qualified("prod", "public", "orders"),
            TableIdent::qualified("PROD", "Public", "ORDERS"),
            TableIdent::qualified("\"prod\"", "`Public`", "[Orders]"),
        ];
        for ident in variants {
            let plan = LogicalPlan::TableScan {
                table: ident,
                projection: Some(vec!["id".into(), "email".into()]),
                snapshot: None,
                branch: None,
            };
            let rewritten = engine
                .authorize_and_rewrite(&session, plan)
                .expect("variant should be allowed with RLS + DDM");
            match &rewritten {
                LogicalPlan::Projection { exprs, input } => {
                    assert_eq!(exprs[0], Expr::Column("id".into()));
                    assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
                    assert!(matches!(input.as_ref(), LogicalPlan::Filter { .. }));
                }
                other => panic!("expected Projection(Filter(TableScan)), got {other:?}"),
            }
        }

        // Deny works identically for borrowed lowercase vs owned uppercase/quoted.
        for denied_ident in [
            TableIdent::qualified("prod", "public", "secrets"),
            TableIdent::qualified("PROD", "\"PUBLIC\"", "Secrets"),
        ] {
            let plan = LogicalPlan::TableScan {
                table: denied_ident,
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            };
            assert!(matches!(
                engine.authorize_and_rewrite(&session, plan),
                Err(BoltError::PermissionDenied(_))
            ));
        }

        // Unicode owned path and >3-segment heap path both match exact index.
        for allowed_ident in [TableIdent::qualified("prod", "public", "Café"), four_seg] {
            let plan = LogicalPlan::TableScan {
                table: allowed_ident,
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            };
            engine
                .authorize_and_rewrite(&session, plan)
                .expect("unicode and 4-segment tables allowed");
        }
    }

    #[test]
    fn join_with_untrimmed_rls_and_unknown_opposite_schema_fails_closed() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();
        let session = analyst_session();

        // Right side has projection: None and no registered schema -> RLS-injected tenant_id
        // cannot be trimmed without an outer Projection, so root must fail closed.
        let bare_join = LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
            right: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "customers"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
            on_left: "tenant_id".into(),
            on_right: "id".into(),
        };
        let err = engine
            .authorize_and_rewrite(&session, bare_join.clone())
            .expect_err("untrimmed RLS column must fail closed at root");
        assert!(matches!(err, BoltError::PermissionDenied(_)));
        let entries = engine.audit_log().entries();
        assert!(entries
            .last()
            .unwrap()
            .payload_json
            .contains("DENY:rls-requires-explicit-projection"));

        // Wrapping the same join in an explicit outer Projection succeeds.
        let explicit = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(bare_join),
        };
        engine
            .authorize_and_rewrite(&session, explicit)
            .expect("explicit outer Projection consumes untrimmed RLS");
    }

    #[test]
    fn spaced_wildcard_and_non_positive_round_bucket_strictness() {
        use bolt_core_spi::TableIdent;

        assert!(is_wildcard_col("patients. *"));
        assert!(is_wildcard_col("*"));
        assert!(is_wildcard_col("patients.*"));
        assert!(!is_wildcard_col("t.\"col*\""));
        assert!(!is_wildcard_col("col*"));

        // Non-positive RoundBucket fails closed to NULL, so it must outrank PartialMask/Redact.
        assert_eq!(
            stricter_mask(
                MaskKind::RoundBucket { bucket_size: 0 },
                MaskKind::PartialMask
            ),
            MaskKind::RoundBucket { bucket_size: 0 }
        );
        assert_eq!(
            stricter_mask(MaskKind::Redact, MaskKind::RoundBucket { bucket_size: -5 }),
            MaskKind::RoundBucket { bucket_size: -5 }
        );

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        let spaced_star = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["patients. *".into()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, spaced_star),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn masked_projection_aliases_block_outer_join_and_sort_without_double_masking() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let scan_patients = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "s".into()]),
            snapshot: None,
            branch: None,
        };
        let masked_alias_proj = || LogicalPlan::Projection {
            exprs: vec![
                Expr::Alias {
                    expr: Box::new(Expr::Column("id".into())),
                    name: "user_id".into(),
                },
                Expr::Alias {
                    expr: Box::new(Expr::Column("ssn".into())),
                    name: "s".into(),
                },
            ],
            input: Box::new(scan_patients()),
        };

        // Standalone masked alias projection succeeds.
        assert!(engine
            .authorize_and_rewrite(&session, masked_alias_proj())
            .is_ok());

        // Outer Join and Sort on legitimate non-PII alias succeed.
        let join_ok = LogicalPlan::Join {
            left: Box::new(masked_alias_proj()),
            right: Box::new(scan_orders()),
            on_left: "user_id".into(),
            on_right: "id".into(),
        };
        assert!(engine.authorize_and_rewrite(&session, join_ok).is_ok());
        let sort_ok = LogicalPlan::Sort {
            by: vec!["user_id ASC".into()],
            input: Box::new(masked_alias_proj()),
        };
        assert!(engine.authorize_and_rewrite(&session, sort_ok).is_ok());

        // Outer Join on masked alias (direct and re-aliased) is denied.
        let join_alias = LogicalPlan::Join {
            left: Box::new(masked_alias_proj()),
            right: Box::new(scan_orders()),
            on_left: "s".into(),
            on_right: "s".into(),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, join_alias),
            Err(BoltError::PermissionDenied(_))
        ));
        let re_aliased = LogicalPlan::Projection {
            exprs: vec![Expr::Alias {
                expr: Box::new(Expr::Column("s".into())),
                name: "s2".into(),
            }],
            input: Box::new(masked_alias_proj()),
        };
        let join_realias = LogicalPlan::Join {
            left: Box::new(re_aliased),
            right: Box::new(scan_orders()),
            on_left: "s2".into(),
            on_right: "s".into(),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, join_realias),
            Err(BoltError::PermissionDenied(_))
        ));

        // Outer Sort on masked alias (with SQL direction modifiers) is denied.
        let sort_alias = LogicalPlan::Sort {
            by: vec!["s DESC NULLS LAST".into()],
            input: Box::new(masked_alias_proj()),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, sort_alias),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn projection_star_uses_explicit_scan_projection_instead_of_full_schema() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.patients",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();
        engine.register_table_schema(
            TableIdent::qualified("prod", "pii", "patients"),
            vec!["id".into(), "ssn".into(), "email".into()],
        );
        let session = analyst_session();

        let plan = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let rewritten = engine
            .authorize_and_rewrite(&session, plan)
            .expect("rewrite");
        match &rewritten {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(
                    exprs.len(),
                    2,
                    "must not expand unprojected email or RLS tenant_id"
                );
                assert_eq!(exprs[0], Expr::Column("id".into()));
                assert!(matches!(&exprs[1], Expr::MaskCall { func, .. } if func == "REDACT"));
            }
            other => panic!("expected Projection, got {other:?}"),
        }
    }

    #[test]
    fn sort_by_strips_sql_direction_and_nulls_modifiers() {
        use bolt_core_spi::TableIdent;

        assert_eq!(strip_sort_modifiers("ssn DESC"), "ssn");
        assert_eq!(strip_sort_modifiers("ssn asc"), "ssn");
        assert_eq!(
            strip_sort_modifiers("patients.SSN   DESC   NULLS   LAST "),
            "patients.SSN"
        );
        assert_eq!(
            strip_sort_modifiers("patients.\"ssn\" asc nulls first"),
            "patients.\"ssn\""
        );
        assert_eq!(strip_sort_modifiers("\"ssn desc\""), "\"ssn desc\"");
        assert_eq!(strip_sort_modifiers("desc"), "desc");
        assert_eq!(strip_sort_modifiers("ssn_desc"), "ssn_desc");
        assert_eq!(strip_sort_modifiers("ssn LAST"), "ssn LAST");

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        for expr in [
            "ssn DESC",
            "ssn asc",
            "patients.SSN desc nulls first",
            "patients.\"ssn\" ASC NULLS LAST",
        ] {
            let plan = LogicalPlan::Sort {
                by: vec![expr.into()],
                input: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "patients"),
                    projection: Some(vec!["id".into(), "ssn".into()]),
                    snapshot: None,
                    branch: None,
                }),
            };
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "expected denial for ORDER BY {expr}"
            );
        }
    }

    #[test]
    fn spaced_wildcard_denied_in_projection_and_aggregate_under_masks() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        let scan = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: None,
            snapshot: None,
            branch: None,
        };

        // Projection([patients. *]) without registered schema must fail closed.
        let proj = LogicalPlan::Projection {
            exprs: vec![Expr::Column("patients. *".into())],
            input: Box::new(scan()),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, proj),
            Err(BoltError::PermissionDenied(_))
        ));

        // Aggregate GROUP BY / MIN / COUNT with spaced wildcard must fail closed.
        for agg in [
            LogicalPlan::Aggregate {
                group_by: vec![Expr::Column("patients. *".into())],
                aggr_exprs: vec![],
                input: Box::new(scan()),
            },
            LogicalPlan::Aggregate {
                group_by: vec![],
                aggr_exprs: vec![Expr::AggCall {
                    func: "MIN".into(),
                    arg: Box::new(Expr::Column("patients. *".into())),
                }],
                input: Box::new(scan()),
            },
            LogicalPlan::Aggregate {
                group_by: vec![],
                aggr_exprs: vec![Expr::AggCall {
                    func: "COUNT".into(),
                    arg: Box::new(Expr::Column("patients. *".into())),
                }],
                input: Box::new(scan()),
            },
        ] {
            assert!(matches!(
                engine.authorize_and_rewrite(&session, agg),
                Err(BoltError::PermissionDenied(_))
            ));
        }
    }

    #[test]
    fn wildcard_projection_and_aggregate_preserve_masked_outputs_for_outer_sort_and_join() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let scan_patients = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "s".into()]),
            snapshot: None,
            branch: None,
        };

        // SELECT * FROM (SELECT ssn AS s FROM patients) ORDER BY s / JOIN ... ON s
        let wrapped_star = || LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![Expr::Alias {
                    expr: Box::new(Expr::Column("ssn".into())),
                    name: "s".into(),
                }],
                input: Box::new(scan_patients()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["s".into()],
                    input: Box::new(wrapped_star()),
                }
            ),
            Err(BoltError::PermissionDenied(_))
        ));
        assert!(matches!(
            engine.authorize_and_rewrite(
                &session,
                LogicalPlan::Join {
                    left: Box::new(wrapped_star()),
                    right: Box::new(scan_orders()),
                    on_left: "s".into(),
                    on_right: "s".into(),
                }
            ),
            Err(BoltError::PermissionDenied(_))
        ));

        // Nested user-supplied MaskCall still tracks the masked output name for outer Sort.
        let nested_mask = LogicalPlan::Sort {
            by: vec!["ssn".into()],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![Expr::MaskCall {
                    func: "NOOP1".into(),
                    arg: Box::new(Expr::MaskCall {
                        func: "NOOP2".into(),
                        arg: Box::new(Expr::Column("ssn".into())),
                    }),
                }],
                input: Box::new(scan_patients()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, nested_mask),
            Err(BoltError::PermissionDenied(_))
        ));

        // Aggregate GROUP BY / aliased agg on masked column blocks outer Sort and Join.
        let agg = || LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("ssn".into())],
            aggr_exprs: vec![Expr::Alias {
                expr: Box::new(Expr::AggCall {
                    func: "MIN".into(),
                    arg: Box::new(Expr::Column("ssn".into())),
                }),
                name: "s".into(),
            }],
            input: Box::new(scan_patients()),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["ssn".into()],
                    input: Box::new(agg()),
                }
            ),
            Err(BoltError::PermissionDenied(_))
        ));
        assert!(matches!(
            engine.authorize_and_rewrite(
                &session,
                LogicalPlan::Join {
                    left: Box::new(agg()),
                    right: Box::new(scan_orders()),
                    on_left: "s".into(),
                    on_right: "s".into(),
                }
            ),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn wildcard_projection_and_aggregate_do_not_leak_rls_injected_columns() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();
        let session = analyst_session();

        // Bare `*` Projection over RLS scan trims tenant_id instead of leaking it via `*`.
        let star_rls = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        match &engine
            .authorize_and_rewrite(&session, star_rls)
            .expect("bare * over RLS expands to original projection")
        {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(*exprs, vec![Expr::Column("id".into())]);
            }
            other => panic!("expected Projection, got {other:?}"),
        }

        // Qualified `orders.*` over RLS scan fails closed (cannot trim safely).
        let qual_star_rls = LogicalPlan::Projection {
            exprs: vec![Expr::Column("orders.*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, qual_star_rls),
            Err(BoltError::PermissionDenied(_))
        ));

        // Wildcard Projection over Join with RlsTrim::Unknown fails closed.
        let join_star = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::Join {
                left: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "orders"),
                    projection: Some(vec!["id".into()]),
                    snapshot: None,
                    branch: None,
                }),
                right: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "customers"),
                    projection: None,
                    snapshot: None,
                    branch: None,
                }),
                on_left: "tenant_id".into(),
                on_right: "id".into(),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, join_star),
            Err(BoltError::PermissionDenied(_))
        ));

        // Aggregate GROUP BY * over RLS scan fails closed; COUNT(*) stays allowed.
        let agg_star = LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("*".into())],
            aggr_exprs: vec![],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, agg_star),
            Err(BoltError::PermissionDenied(_))
        ));
        let agg_count_star = LogicalPlan::Aggregate {
            group_by: vec![],
            aggr_exprs: vec![Expr::AggCall {
                func: "COUNT".into(),
                arg: Box::new(Expr::Column("*".into())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        assert!(engine
            .authorize_and_rewrite(&session, agg_count_star)
            .is_ok());
    }

    #[test]
    fn sort_by_quoted_col_without_space_before_modifier_cannot_bypass_mask() {
        use bolt_core_spi::TableIdent;

        assert_eq!(strip_sort_modifiers("\"ssn\"DESC"), "\"ssn\"");
        assert_eq!(strip_sort_modifiers("`ssn`ASC"), "`ssn`");
        assert_eq!(strip_sort_modifiers("[ssn]DESC NULLS LAST"), "[ssn]");
        assert_eq!(
            strip_sort_modifiers("patients.\"ssn\"NULLS FIRST"),
            "patients.\"ssn\""
        );
        assert_eq!(strip_sort_modifiers("ssn\u{00A0}DESC"), "ssn");

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        for expr in [
            "\"ssn\"DESC",
            "`ssn`ASC",
            "[ssn]DESC NULLS LAST",
            "patients.\"ssn\"NULLS FIRST",
            "ssn\u{00A0}DESC",
        ] {
            let plan = LogicalPlan::Sort {
                by: vec![expr.into()],
                input: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "patients"),
                    projection: Some(vec!["id".into(), "ssn".into()]),
                    snapshot: None,
                    branch: None,
                }),
            };
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "expected denial for ORDER BY {expr}"
            );
        }
    }

    #[test]
    fn sort_by_strips_collate_and_rejects_unparsed_expr_or_ordinal_under_masks() {
        use bolt_core_spi::TableIdent;

        assert_eq!(strip_sort_modifiers("ssn COLLATE \"C\""), "ssn");
        assert_eq!(
            strip_sort_modifiers("patients.\"ssn\" COLLATE pg_catalog.\"C\" DESC NULLS LAST"),
            "patients.\"ssn\""
        );
        assert_eq!(strip_sort_modifiers("ssn COLLATE nocase ASC"), "ssn");
        assert_eq!(strip_sort_modifiers("\"ssn\"COLLATE \"C\""), "\"ssn\"");
        assert_eq!(
            strip_sort_modifiers("\"ssn collate c\""),
            "\"ssn collate c\""
        );
        assert_eq!(strip_sort_modifiers("collate DESC"), "collate");

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        let make_sort = |by: &str| LogicalPlan::Sort {
            by: vec![by.into()],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };

        // Valid unmasked sort stays allowed (with and without COLLATE / direction).
        for ok_expr in ["id", "id ASC", "patients.\"id\" COLLATE \"C\" DESC"] {
            assert!(
                engine
                    .authorize_and_rewrite(&session, make_sort(ok_expr))
                    .is_ok(),
                "expected unmasked ORDER BY {ok_expr} to succeed"
            );
        }

        // Masked COLLATE, unparsed expressions, malformed quotes, and ordinals fail closed.
        for bad_expr in [
            "ssn COLLATE \"C\"",
            "patients.\"ssn\" COLLATE pg_catalog.\"C\" DESC",
            "LOWER(ssn)",
            "ssn + 1",
            "ssn || ''",
            "1",
            "2 DESC",
            "\"a\" \"b\"",
        ] {
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, make_sort(bad_expr)),
                    Err(BoltError::PermissionDenied(_))
                ),
                "expected denial for ORDER BY {bad_expr}"
            );
        }

        // Positional ordinal remains allowed when input has NO masked columns.
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-pub", "prod.pub.*").with_role("analyst"))
            .unwrap();
        let unmasked_sort = LogicalPlan::Sort {
            by: vec!["1 DESC".into()],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pub", "items"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        assert!(engine
            .authorize_and_rewrite(&session, unmasked_sort)
            .is_ok());
    }

    #[test]
    fn collect_masked_output_names_captures_alias_inside_mask_call() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let plan = LogicalPlan::Sort {
            by: vec!["s_alias".into()],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![Expr::MaskCall {
                    func: "NOOP1".into(),
                    arg: Box::new(Expr::MaskCall {
                        func: "NOOP2".into(),
                        arg: Box::new(Expr::Alias {
                            expr: Box::new(Expr::Column("ssn".into())),
                            name: "s_alias".into(),
                        }),
                    }),
                }],
                input: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "patients"),
                    projection: Some(vec!["id".into(), "ssn".into()]),
                    snapshot: None,
                    branch: None,
                }),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, plan),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn rls_combines_over_127_rules_into_balanced_tree_below_depth_limit() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        for i in 0..200i64 {
            engine
                .try_add_rls_rule(RlsRule::new(
                    "prod.pii.orders",
                    Expr::Binary {
                        left: Box::new(Expr::Column("tenant_id".into())),
                        op: BinaryOp::Gt,
                        right: Box::new(Expr::Literal(LiteralValue::Int64(i + 1000))),
                    },
                ))
                .unwrap();
        }
        let session = analyst_session();
        let plan = LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "tenant_id".into()]),
            snapshot: None,
            branch: None,
        };
        let rewritten = engine
            .authorize_and_rewrite(&session, plan)
            .expect("balanced RLS tree must rewrite cleanly");
        rewritten
            .validate_combined_depth()
            .expect("200 balanced RLS rules stay far below MAX_LOGICAL_PLAN_DEPTH");
        match &rewritten {
            LogicalPlan::Filter { predicate, .. } => {
                predicate
                    .validate_depth()
                    .expect("balanced predicate stays well under depth cap");
            }
            other => panic!("expected Filter at root, got {other:?}"),
        }
    }

    #[test]
    fn resolve_output_columns_extracts_projection_and_aggregate_names_for_join_rls_trim() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(7))),
                },
            ))
            .unwrap();
        let session = analyst_session();

        // Right side is an Aggregate with explicit group_by column and aliased AggCall.
        let right_agg = LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("cust_id".into())],
            aggr_exprs: vec![Expr::Alias {
                expr: Box::new(Expr::AggCall {
                    func: "COUNT".into(),
                    arg: Box::new(Expr::Column("*".into())),
                }),
                name: "order_cnt".into(),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "customers"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };
        let join_agg = LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "orders"),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            }),
            right: Box::new(right_agg),
            on_left: "tenant_id".into(),
            on_right: "cust_id".into(),
        };
        match &engine
            .authorize_and_rewrite(&session, join_agg)
            .expect("join with Aggregate right trims RLS col cleanly")
        {
            LogicalPlan::Projection { exprs, input } => {
                assert_eq!(
                    *exprs,
                    vec![
                        Expr::Column("id".into()),
                        Expr::Column("cust_id".into()),
                        Expr::Column("order_cnt".into()),
                    ]
                );
                assert!(matches!(input.as_ref(), LogicalPlan::Join { .. }));
            }
            other => panic!("expected outer Projection, got {other:?}"),
        }

        // Right side is a Projection with explicit column and alias.
        let right_proj = LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("cid".into()),
                Expr::Alias {
                    expr: Box::new(Expr::Column("name".into())),
                    name: "cust_name".into(),
                },
            ],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "customers"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };
        let schemas = TableSchemaMap::new();
        assert_eq!(
            resolve_output_columns(&right_proj, &schemas),
            Some(vec!["cid".to_string(), "cust_name".to_string()])
        );
    }

    #[test]
    fn normalize_ident_segment_cow_preserves_malformed_multi_quoted_segment() {
        assert_eq!(
            normalize_ident_segment_cow("\"a\" \"b\"").as_ref(),
            "\"a\" \"b\""
        );
        assert_eq!(
            normalize_ident_segment_cow("\"pat\"\"ients\"").as_ref(),
            "pat\"ients"
        );
    }

    #[test]
    fn join_rejects_unparsed_expression_collate_and_ordinal_on_masked_side() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let scan_patients = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "target".into()]),
            snapshot: None,
            branch: None,
        };

        // Valid simple/qualified/quoted unmasked join keys stay allowed with an outer Projection.
        for (l, r) in [
            ("id", "id"),
            ("patients.id", "orders.id"),
            ("\"id\"", "`id`"),
        ] {
            let join = LogicalPlan::Projection {
                exprs: vec![Expr::Column("id".into())],
                input: Box::new(LogicalPlan::Join {
                    left: Box::new(scan_patients()),
                    right: Box::new(scan_orders()),
                    on_left: l.into(),
                    on_right: r.into(),
                }),
            };
            assert!(
                engine.authorize_and_rewrite(&session, join).is_ok(),
                "expected valid join on {l} / {r} to succeed"
            );
        }

        // Unparsed expressions, COLLATE, ordinals, and malformed quotes fail closed on either masked side.
        for bad in [
            "LOWER(ssn)",
            "ssn || ''",
            "ssn COLLATE \"C\"",
            "ssn + 0",
            "1",
            "\"a\" \"b\"",
        ] {
            let left_bad = LogicalPlan::Projection {
                exprs: vec![Expr::Column("id".into())],
                input: Box::new(LogicalPlan::Join {
                    left: Box::new(scan_patients()),
                    right: Box::new(scan_orders()),
                    on_left: bad.into(),
                    on_right: "target".into(),
                }),
            };
            let err_l = engine
                .authorize_and_rewrite(&session, left_bad)
                .expect_err("expected denial for masked left join key");
            assert!(matches!(err_l, BoltError::PermissionDenied(_)));
            assert!(
                err_l.to_string().contains("unparsed expression"),
                "unexpected error for left key {bad}: {err_l}"
            );
            let right_bad = LogicalPlan::Projection {
                exprs: vec![Expr::Column("id".into())],
                input: Box::new(LogicalPlan::Join {
                    left: Box::new(scan_orders()),
                    right: Box::new(scan_patients()),
                    on_left: "target".into(),
                    on_right: bad.into(),
                }),
            };
            let err_r = engine
                .authorize_and_rewrite(&session, right_bad)
                .expect_err("expected denial for masked right join key");
            assert!(matches!(err_r, BoltError::PermissionDenied(_)));
            assert!(
                err_r.to_string().contains("unparsed expression"),
                "unexpected error for right key {bad}: {err_r}"
            );
        }
    }

    #[test]
    fn unnamed_masked_projection_and_aggregate_outputs_block_outer_sort_and_join() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let scan_patients = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "target".into()]),
            snapshot: None,
            branch: None,
        };

        let unaliased_proj = || LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("id".into()),
                Expr::Binary {
                    left: Box::new(Expr::Column("ssn".into())),
                    op: BinaryOp::Add,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(0))),
                },
            ],
            input: Box::new(scan_patients()),
        };
        let unaliased_agg = || LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("id".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "MIN".into(),
                arg: Box::new(Expr::Column("ssn".into())),
            }],
            input: Box::new(scan_patients()),
        };
        let wrapped_star_proj = || LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(unaliased_proj()),
        };

        // Sorting/joining on unmasked `id` remains allowed.
        assert!(engine
            .authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["id ASC".into()],
                    input: Box::new(unaliased_proj()),
                }
            )
            .is_ok());
        assert!(engine
            .authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["id".into()],
                    input: Box::new(unaliased_agg()),
                }
            )
            .is_ok());

        // Ordinals and expression keys over unaliased masked Projection / Aggregate / SELECT * fail closed.
        for bad_sort in [
            LogicalPlan::Sort {
                by: vec!["1".into()],
                input: Box::new(unaliased_proj()),
            },
            LogicalPlan::Sort {
                by: vec!["ssn + 0".into()],
                input: Box::new(unaliased_proj()),
            },
            LogicalPlan::Sort {
                by: vec!["1".into()],
                input: Box::new(wrapped_star_proj()),
            },
            LogicalPlan::Sort {
                by: vec!["1".into()],
                input: Box::new(unaliased_agg()),
            },
            LogicalPlan::Sort {
                by: vec!["MIN(ssn)".into()],
                input: Box::new(unaliased_agg()),
            },
            LogicalPlan::Sort {
                by: vec!["min".into()],
                input: Box::new(unaliased_agg()),
            },
        ] {
            assert!(matches!(
                engine.authorize_and_rewrite(&session, bad_sort),
                Err(BoltError::PermissionDenied(_))
            ));
        }

        for (left, on_left) in [
            (unaliased_proj(), "1"),
            (unaliased_agg(), "1"),
            (unaliased_agg(), "min"),
        ] {
            let join = LogicalPlan::Projection {
                exprs: vec![Expr::Column("id".into())],
                input: Box::new(LogicalPlan::Join {
                    left: Box::new(left),
                    right: Box::new(scan_orders()),
                    on_left: on_left.into(),
                    on_right: "target".into(),
                }),
            };
            assert!(matches!(
                engine.authorize_and_rewrite(&session, join),
                Err(BoltError::PermissionDenied(_))
            ));
        }

        // Dropping the unnamed masked expression in an outer Projection clears the flag.
        let dropped = LogicalPlan::Sort {
            by: vec!["1".into()],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![Expr::Column("id".into())],
                input: Box::new(unaliased_proj()),
            }),
        };
        assert!(engine.authorize_and_rewrite(&session, dropped).is_ok());
    }

    #[test]
    fn wildcard_projection_under_mask_uses_scan_or_rls_projection_without_registered_schema() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.users",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();

        // Explicit non-wildcard TableScan::projection expands `*` even without schemas.get().
        let scan_proj_plan = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "users"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let rewritten = engine
            .authorize_and_rewrite(&session, scan_proj_plan)
            .expect("explicit scan projection should expand wildcard without schema registry");
        match &rewritten {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(exprs.len(), 2);
                assert!(matches!(&exprs[0], Expr::Column(c) if c == "id"));
                assert!(matches!(&exprs[1], Expr::MaskCall { .. }));
            }
            other => panic!("expected Projection, got {other:?}"),
        }

        // Same when RLS adds a predicate column and produces RlsTrim::Project.
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.users",
                Expr::Binary {
                    left: Box::new(Expr::Column("region".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Utf8("us".into()))),
                },
            ))
            .unwrap();
        let rls_proj_plan = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "users"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let rewritten_rls = engine
            .authorize_and_rewrite(&session, rls_proj_plan)
            .expect("RlsTrim::Project should expand wildcard without schema registry");
        match &rewritten_rls {
            LogicalPlan::Projection { exprs, .. } => {
                assert_eq!(exprs.len(), 2);
                assert!(matches!(&exprs[0], Expr::Column(c) if c == "id"));
                assert!(matches!(&exprs[1], Expr::MaskCall { .. }));
            }
            other => panic!("expected Projection, got {other:?}"),
        }

        // Without an explicit scan projection or registered schema, `*` still fails closed.
        let bare_plan = LogicalPlan::Projection {
            exprs: vec![Expr::Column("*".into())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "users"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, bare_plan),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn aggregate_disallowed_wildcard_preserves_masked_outputs_for_outer_sort_and_join() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let masked_alias_proj = || LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("id".into()),
                Expr::Alias {
                    expr: Box::new(Expr::Column("ssn".into())),
                    name: "s".into(),
                },
            ],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let scan_orders = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into(), "s".into()]),
            snapshot: None,
            branch: None,
        };

        let agg_group_star = || LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("*".into())],
            aggr_exprs: vec![],
            input: Box::new(masked_alias_proj()),
        };
        let agg_min_star = || LogicalPlan::Aggregate {
            group_by: vec![],
            aggr_exprs: vec![Expr::AggCall {
                func: "MIN".into(),
                arg: Box::new(Expr::Column("*".into())),
            }],
            input: Box::new(masked_alias_proj()),
        };

        // Both GROUP BY * and MIN(*) over an already-masked projection must still block
        // outer Sort and Join on the masked alias `s`.
        for agg in [agg_group_star(), agg_min_star()] {
            assert!(matches!(
                engine.authorize_and_rewrite(
                    &session,
                    LogicalPlan::Sort {
                        by: vec!["s DESC".into()],
                        input: Box::new(agg.clone()),
                    }
                ),
                Err(BoltError::PermissionDenied(_))
            ));
            assert!(matches!(
                engine.authorize_and_rewrite(
                    &session,
                    LogicalPlan::Join {
                        left: Box::new(agg),
                        right: Box::new(scan_orders()),
                        on_left: "s".into(),
                        on_right: "s".into(),
                    }
                ),
                Err(BoltError::PermissionDenied(_))
            ));
        }

        // Sorting on the unmasked `id` column remains allowed.
        assert!(engine
            .authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["id ASC".into()],
                    input: Box::new(agg_group_star()),
                }
            )
            .is_ok());

        // COUNT(*) does not carry forward masked columns it cannot expose.
        let agg_count_star = LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("id".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "COUNT".into(),
                arg: Box::new(Expr::Column("*".into())),
            }],
            input: Box::new(masked_alias_proj()),
        };
        assert!(engine
            .authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["id".into()],
                    input: Box::new(agg_count_star),
                }
            )
            .is_ok());
    }

    #[test]
    fn combine_and_balanced_rejects_combined_rls_exceeding_max_depth() {
        let max_depth_expr = || {
            (1..MAX_LOGICAL_PLAN_DEPTH).fold(Expr::Literal(LiteralValue::Bool(true)), |e, _| {
                Expr::Not(Box::new(e))
            })
        };
        assert!(max_depth_expr().validate_depth().is_ok());
        assert!(matches!(
            combine_and_balanced(vec![max_depth_expr(), max_depth_expr()]),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn authorize_and_rewrite_rejects_and_audits_rewritten_plan_exceeding_max_depth() {
        use bolt_core_spi::{TableIdent, MAX_LOGICAL_PLAN_DEPTH};

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .unwrap();
        let mut rls_pred = Expr::Literal(LiteralValue::Bool(true));
        for _ in 1..30 {
            rls_pred = Expr::Not(Box::new(rls_pred));
        }
        engine
            .try_add_rls_rule(RlsRule::new("orders", rls_pred))
            .expect("30-deep RLS rule is valid on its own");

        // Build a 100-deep plan (valid on input); injecting the 30-deep RLS Filter pushes
        // combined depth past MAX_LOGICAL_PLAN_DEPTH (128).
        let mut plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        for _ in 1..100 {
            plan = LogicalPlan::Limit {
                count: 10,
                input: Box::new(plan),
            };
        }
        assert!(plan.validate_combined_depth().is_ok());

        let err = engine
            .authorize_and_rewrite(&analyst_session(), plan)
            .expect_err("rewritten plan exceeding combined depth must fail closed");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        let entries = engine.audit_log().entries();
        let last = entries.last().expect("audit entry emitted");
        assert!(last.payload_json.contains("DENY:plan-depth-exceeded"));
        assert!(last.payload_json.contains("\"succeeded\":false"));

        // Mask wrapping on a near-limit plan (depth 128) also fails closed instead of returning 129.
        let mask_engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        mask_engine
            .try_add_abac_policy(AbacPolicy::allow("allow-users", "users").with_role("analyst"))
            .unwrap();
        mask_engine
            .try_add_mask_rule(ColumnMaskRule::new("users", "ssn", MaskKind::Redact))
            .unwrap();
        let mut mask_plan = LogicalPlan::Projection {
            exprs: vec![Expr::Column("ssn".to_string())],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("users"),
                projection: Some(vec!["ssn".to_string()]),
                snapshot: None,
                branch: None,
            }),
        };
        for _ in 2..MAX_LOGICAL_PLAN_DEPTH {
            mask_plan = LogicalPlan::Limit {
                count: 10,
                input: Box::new(mask_plan),
            };
        }
        assert!(mask_plan.validate_combined_depth().is_ok());
        let mask_err = mask_engine
            .authorize_and_rewrite(&analyst_session(), mask_plan)
            .expect_err("MaskCall pushing combined depth past MAX_LOGICAL_PLAN_DEPTH must fail");
        assert!(matches!(mask_err, BoltError::InvalidArgument(_)));
        let mask_entries = mask_engine.audit_log().entries();
        let mask_last = mask_entries.last().expect("audit entry emitted");
        assert!(mask_last.payload_json.contains("DENY:plan-depth-exceeded"));
        assert!(mask_last.payload_json.contains("\"succeeded\":false"));
    }

    #[test]
    fn iterative_expr_walkers_handle_depth_128_binary_and_not_chains() {
        let mut masks = BTreeMap::new();
        masks.insert("ssn".to_string(), MaskKind::Redact);
        let masked_outputs = BTreeSet::new();

        // Depth-128 Not chain wrapping masked column "ssn".
        let mut not_chain = Expr::Column("ssn".to_string());
        for _ in 0..128 {
            not_chain = Expr::Not(Box::new(not_chain));
        }
        assert!(expr_references_masked(
            &not_chain,
            &masks,
            &masked_outputs,
            false,
            &BTreeSet::new()
        ));
        assert!(!expr_contains_wildcard(&not_chain));
        let mut not_cols = BTreeSet::new();
        collect_expr_columns(&not_chain, &mut not_cols);
        assert_eq!(not_cols, BTreeSet::from(["ssn".to_string()]));

        let mut masked_not_cols = BTreeSet::new();
        let rewritten_not = apply_masks_to_expr(not_chain, &masks, &mut masked_not_cols);
        assert_eq!(masked_not_cols, BTreeSet::from(["ssn".to_string()]));
        let mut cur = &rewritten_not;
        for _ in 0..128 {
            match cur {
                Expr::Not(inner) => cur = inner,
                other => panic!("expected Expr::Not, got {other:?}"),
            }
        }
        assert!(matches!(
            cur,
            Expr::MaskCall { func, arg }
                if func == "REDACT" && matches!(arg.as_ref(), Expr::Column(c) if c == "ssn")
        ));

        // Depth-128 Binary chain with wildcard and masked column at the deepest leaf.
        let mut bin_chain = Expr::Binary {
            left: Box::new(Expr::Column("ssn".to_string())),
            op: BinaryOp::And,
            right: Box::new(Expr::Column("t.*".to_string())),
        };
        for i in 1..128 {
            bin_chain = Expr::Binary {
                left: Box::new(Expr::Column(format!("c{i}"))),
                op: BinaryOp::And,
                right: Box::new(bin_chain),
            };
        }
        assert!(expr_references_masked(
            &bin_chain,
            &masks,
            &masked_outputs,
            false,
            &BTreeSet::new()
        ));
        assert!(expr_contains_wildcard(&bin_chain));

        let mut bin_cols = BTreeSet::new();
        collect_expr_columns(&bin_chain, &mut bin_cols);
        assert_eq!(bin_cols.len(), 129);
        assert!(bin_cols.contains("ssn"));
        assert!(bin_cols.contains("t.*"));
        assert!(bin_cols.contains("c1"));
        assert!(bin_cols.contains("c127"));

        let mut masked_bin_cols = BTreeSet::new();
        let rewritten_bin = apply_masks_to_expr(bin_chain, &masks, &mut masked_bin_cols);
        assert_eq!(masked_bin_cols, bin_cols);
        let mut cur = &rewritten_bin;
        for _ in 1..128 {
            match cur {
                Expr::Binary { right, .. } => cur = right,
                other => panic!("expected Expr::Binary, got {other:?}"),
            }
        }
        match cur {
            Expr::Binary { left, right, .. } => {
                assert!(matches!(
                    left.as_ref(),
                    Expr::MaskCall { func, arg }
                        if func == "REDACT" && matches!(arg.as_ref(), Expr::Column(c) if c == "ssn")
                ));
                assert!(matches!(right.as_ref(), Expr::Column(c) if c == "t.*"));
            }
            other => panic!("expected leaf Expr::Binary, got {other:?}"),
        }

        // Unmasked depth-128 Not chain returns false.
        let mut clean_chain = Expr::Column("name".to_string());
        for _ in 0..128 {
            clean_chain = Expr::Not(Box::new(clean_chain));
        }
        assert!(!expr_references_masked(
            &clean_chain,
            &masks,
            &masked_outputs,
            false,
            &BTreeSet::new()
        ));
        assert!(!expr_contains_wildcard(&clean_chain));
    }

    #[test]
    fn quoted_dotted_and_padded_table_ident_cannot_bypass_restricting_rules() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_abac_policy(AbacPolicy::deny("deny-patients", "prod.pii.patients"))
            .unwrap();
        let session = analyst_session();
        for bad_ident in [
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#""prod"."pii"."patients""#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#" "prod.pii" . "patients" "#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#""prod"."patients""#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#""pii"."patients""#.to_string(),
            },
        ] {
            let plan = LogicalPlan::TableScan {
                table: bad_ident.clone(),
                projection: Some(vec!["id".into()]),
                snapshot: None,
                branch: None,
            };
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "expected deny for {bad_ident:?}"
            );
        }

        // Also cover missing_cat_possible on flattened 3-segment name vs 2-segment prefix deny.
        let engine2 = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine2
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .unwrap();
        engine2
            .try_add_abac_policy(AbacPolicy::deny("deny-prefix", "prod.pii.*"))
            .unwrap();
        let plan2 = LogicalPlan::TableScan {
            table: TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#""pii"."sub"."patients""#.to_string(),
            },
            projection: Some(vec!["id".into()]),
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            engine2.authorize_and_rewrite(&session, plan2),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn unnamed_masked_output_blocks_sort_join_and_outer_realias() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let scan = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(vec!["id".into(), "ssn".into()]),
            snapshot: None,
            branch: None,
        };
        let unnamed_proj = || LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("id".into()),
                Expr::Binary {
                    left: Box::new(Expr::Column("ssn".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Utf8("x".into()))),
                },
            ],
            input: Box::new(scan()),
        };

        // Sorting on quoted/unknown engine name must fail closed.
        let sort_engine_name = LogicalPlan::Sort {
            by: vec![r#""?column?""#.into()],
            input: Box::new(unnamed_proj()),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, sort_engine_name),
            Err(BoltError::PermissionDenied(_))
        ));

        // Outer re-aliasing of `"?column?"` to `"safe"` must still block Sort on `"safe"`.
        let realias_sort = LogicalPlan::Sort {
            by: vec!["safe".into()],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![
                    Expr::Column("id".into()),
                    Expr::Alias {
                        expr: Box::new(Expr::Column(r#""?column?""#.into())),
                        name: "safe".into(),
                    },
                ],
                input: Box::new(unnamed_proj()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, realias_sort),
            Err(BoltError::PermissionDenied(_))
        ));

        // Explicit unmasked column `"id"` stays usable in Sort and Join.
        let sort_id = LogicalPlan::Sort {
            by: vec!["id".into()],
            input: Box::new(unnamed_proj()),
        };
        assert!(engine.authorize_and_rewrite(&session, sort_id).is_ok());

        let join_on_engine_name = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(LogicalPlan::Join {
                left: Box::new(unnamed_proj()),
                right: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "other"),
                    projection: Some(vec!["k".into()]),
                    snapshot: None,
                    branch: None,
                }),
                on_left: r#""expr_0""#.into(),
                on_right: "k".into(),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, join_on_engine_name),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn unparsed_exprs_ordinals_and_wildcards_fail_closed_under_masks() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        let session = analyst_session();
        let scan = |proj: Vec<&str>| LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "patients"),
            projection: Some(proj.into_iter().map(String::from).collect()),
            snapshot: None,
            branch: None,
        };

        for bad in [
            "(ssn)",
            "LOWER(ssn)",
            "ssn::text",
            "1",
            r#""bad"#,
            "patients.*",
        ] {
            let filter_plan = LogicalPlan::Filter {
                predicate: Expr::Column(bad.into()),
                input: Box::new(scan(vec!["id", "ssn"])),
            };
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, filter_plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "Filter should reject {bad}"
            );

            let proj_plan = LogicalPlan::Projection {
                exprs: vec![Expr::Column(bad.into())],
                input: Box::new(scan(vec!["id", "ssn"])),
            };
            if bad == "patients.*" {
                // `patients.*` expands against explicit `TableScan.projection` before ident check;
                // without an explicit projection or schema it must fail closed.
                let unexpanded = LogicalPlan::Projection {
                    exprs: vec![Expr::Column(bad.into())],
                    input: Box::new(LogicalPlan::TableScan {
                        table: TableIdent::qualified("prod", "pii", "patients"),
                        projection: None,
                        snapshot: None,
                        branch: None,
                    }),
                };
                assert!(matches!(
                    engine.authorize_and_rewrite(&session, unexpanded),
                    Err(BoltError::PermissionDenied(_))
                ));
            } else {
                assert!(
                    matches!(
                        engine.authorize_and_rewrite(&session, proj_plan),
                        Err(BoltError::PermissionDenied(_))
                    ),
                    "Projection should reject {bad}"
                );
            }

            let grp_plan = LogicalPlan::Aggregate {
                group_by: vec![Expr::Column(bad.into())],
                aggr_exprs: vec![],
                input: Box::new(scan(vec!["id", "ssn"])),
            };
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, grp_plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "Aggregate GROUP BY should reject {bad}"
            );

            let root_plan = scan(vec!["id", bad]);
            assert!(
                matches!(
                    engine.authorize_and_rewrite(&session, root_plan),
                    Err(BoltError::PermissionDenied(_))
                ),
                "Root TableScan.projection should reject {bad}"
            );
        }

        // COUNT(*) remains allowed in Aggregate.aggr_exprs over masked tables.
        let count_star_plan = LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("id".into())],
            aggr_exprs: vec![Expr::AggCall {
                func: "COUNT".into(),
                arg: Box::new(Expr::Column("*".into())),
            }],
            input: Box::new(scan(vec!["id", "ssn"])),
        };
        assert!(engine
            .authorize_and_rewrite(&session, count_star_plan)
            .is_ok());
    }

    #[test]
    fn policy_registration_rejects_malformed_quotes_and_multipart_mask_column() {
        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        for bad_table in [
            r#"prod."pii.patients"#,
            r#"prod.`pii.patients"#,
            "prod.[pii",
            "prod.pii]",
        ] {
            assert!(matches!(
                engine.try_add_abac_policy(AbacPolicy::allow("p", bad_table)),
                Err(BoltError::InvalidArgument(_))
            ));
        }
        for bad_col in ["patients.ssn", r#""patients"."ssn""#, r#""ssn"#, "ssn]"] {
            assert!(matches!(
                engine.try_add_mask_rule(ColumnMaskRule::new(
                    "prod.pii.patients",
                    bad_col,
                    MaskKind::Redact,
                )),
                Err(BoltError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn outer_projection_or_aggregate_cannot_launder_rls_injected_wildcards() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_rls_rule(RlsRule::new(
                "prod.pii.orders",
                Expr::Binary {
                    left: Box::new(Expr::Column("tenant_id".into())),
                    op: BinaryOp::Eq,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(1))),
                },
            ))
            .unwrap();
        let session = analyst_session();
        let scan = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "orders"),
            projection: Some(vec!["id".into()]),
            snapshot: None,
            branch: None,
        };

        // Qualified `orders.*` wrapped by outer explicit Projection must fail immediately.
        let qualified_star = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(LogicalPlan::Projection {
                exprs: vec![Expr::Column("orders.*".into())],
                input: Box::new(scan()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, qualified_star),
            Err(BoltError::PermissionDenied(_))
        ));

        // `GROUP BY *` / `MIN(*)` wrapped by outer explicit Projection must fail immediately.
        let grp_star = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(LogicalPlan::Aggregate {
                group_by: vec![Expr::Column("*".into())],
                aggr_exprs: vec![],
                input: Box::new(scan()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, grp_star),
            Err(BoltError::PermissionDenied(_))
        ));

        let min_star = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(LogicalPlan::Aggregate {
                group_by: vec![],
                aggr_exprs: vec![Expr::AggCall {
                    func: "MIN".into(),
                    arg: Box::new(Expr::Column("*".into())),
                }],
                input: Box::new(scan()),
            }),
        };
        assert!(matches!(
            engine.authorize_and_rewrite(&session, min_star),
            Err(BoltError::PermissionDenied(_))
        ));
    }

    #[test]
    fn join_with_unnamed_masked_output_blocks_outer_sort_and_join_on_opposite_column() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Sha256Salted,
            ))
            .unwrap();
        let session = analyst_session();
        let unnamed_left = || LogicalPlan::Projection {
            exprs: vec![
                Expr::Column("id".into()),
                Expr::Binary {
                    left: Box::new(Expr::Column("ssn".into())),
                    op: BinaryOp::Add,
                    right: Box::new(Expr::Literal(LiteralValue::Int64(0))),
                },
            ],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: Some(vec!["id".into(), "ssn".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let other_right = || LogicalPlan::TableScan {
            table: TableIdent::qualified("prod", "pii", "other"),
            projection: Some(vec!["k".into(), "expr_0".into()]),
            snapshot: None,
            branch: None,
        };
        let joined = || LogicalPlan::Join {
            left: Box::new(unnamed_left()),
            right: Box::new(other_right()),
            on_left: "id".into(),
            on_right: "k".into(),
        };

        // The join itself on explicitly unmasked `id` = `k` stays allowed.
        assert!(engine.authorize_and_rewrite(&session, joined()).is_ok());

        // Outer Sort on opposite-side column `expr_0` must fail closed because it can collide
        // with the left side's unnamed masked expression output name.
        let sort_err = engine
            .authorize_and_rewrite(
                &session,
                LogicalPlan::Sort {
                    by: vec!["expr_0".into()],
                    input: Box::new(joined()),
                },
            )
            .expect_err("outer Sort on potential collision name must be denied");
        assert!(matches!(sort_err, BoltError::PermissionDenied(_)));

        // Outer Join on opposite-side column `expr_0` must also fail closed.
        let outer_join = LogicalPlan::Projection {
            exprs: vec![Expr::Column("id".into())],
            input: Box::new(LogicalPlan::Join {
                left: Box::new(joined()),
                right: Box::new(LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "pii", "third"),
                    projection: Some(vec!["m".into()]),
                    snapshot: None,
                    branch: None,
                }),
                on_left: "expr_0".into(),
                on_right: "m".into(),
            }),
        };
        let join_err = engine
            .authorize_and_rewrite(&session, outer_join)
            .expect_err("outer Join on potential collision name must be denied");
        assert!(matches!(join_err, BoltError::PermissionDenied(_)));
    }

    #[test]
    fn qualified_wildcard_under_masks_matches_scan_table_only() {
        use bolt_core_spi::TableIdent;

        let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "prod.pii.*").with_role("analyst"))
            .unwrap();
        engine
            .try_add_mask_rule(ColumnMaskRule::new(
                "prod.pii.patients",
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();
        engine.register_table_schema(
            TableIdent::qualified("prod", "pii", "patients"),
            vec!["id".into(), "ssn".into()],
        );
        let session = analyst_session();
        let make_plan = |wildcards: Vec<&str>| LogicalPlan::Projection {
            exprs: wildcards
                .into_iter()
                .map(|w| Expr::Column(w.into()))
                .collect(),
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::qualified("prod", "pii", "patients"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };

        for ok_wild in [
            "patients.*",
            "PATIENTS.*",
            "pii.patients.*",
            "prod.pii.patients.*",
            "\"prod\".\"pii\".\"patients\". *",
        ] {
            let plan = engine
                .authorize_and_rewrite(&session, make_plan(vec![ok_wild]))
                .unwrap_or_else(|e| panic!("{ok_wild} should succeed and mask, got {e:?}"));
            match &plan {
                LogicalPlan::Projection { exprs, .. } => {
                    assert_eq!(exprs.len(), 2, "{ok_wild} should expand to 2 cols");
                    assert!(
                        matches!(exprs[1], Expr::MaskCall { .. }),
                        "{ok_wild} must mask ssn, got {exprs:?}"
                    );
                }
                other => panic!("expected Projection for {ok_wild}, got {other:?}"),
            }
        }

        for bad_wild in [
            "wrong_table.*",
            "other.patients.*",
            "wrong.pii.patients.*",
            "prod.patients.*",
            "extra.prod.pii.patients.*",
        ] {
            let err = engine
                .authorize_and_rewrite(&session, make_plan(vec![bad_wild]))
                .unwrap_err();
            assert!(
                matches!(err, BoltError::PermissionDenied(_)),
                "expected PermissionDenied for {bad_wild}, got {err:?}"
            );
        }

        // Mixed valid + mismatched wildcard must fail closed without partial expansion.
        let mixed_err = engine
            .authorize_and_rewrite(&session, make_plan(vec!["patients.*", "wrong_table.*"]))
            .expect_err("mixed valid and mismatched wildcards must fail closed");
        assert!(matches!(mixed_err, BoltError::PermissionDenied(_)));
    }

    #[test]
    fn dotted_name_with_quoted_dot_segment_cannot_bypass_deny_rls_or_mask() {
        use bolt_core_spi::TableIdent;

        let session = analyst_session();
        let crafted_idents = [
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#"prod.pii."sec.rets""#.to_string(),
            },
            TableIdent {
                catalog: Some("prod".to_string()),
                namespace: vec![],
                name: r#"pii."sec.rets""#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec!["prod".to_string()],
                name: r#"pii."sec.rets""#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#"pii."sec.rets""#.to_string(),
            },
            TableIdent {
                catalog: None,
                namespace: vec![],
                name: r#""prod.pii"."sec.rets""#.to_string(),
            },
            TableIdent {
                catalog: Some("prod.pii".to_string()),
                namespace: vec![],
                name: r#""sec.rets""#.to_string(),
            },
        ];

        // DENY rule on prod.pii."sec.rets".
        let deny_engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        deny_engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .unwrap();
        deny_engine
            .try_add_abac_policy(AbacPolicy::deny("deny-dotted", r#"prod.pii."sec.rets""#))
            .unwrap();

        // RLS rule on prod.pii."sec.rets".
        let rls_engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        rls_engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .unwrap();
        rls_engine
            .try_add_rls_rule(RlsRule::new(
                r#"prod.pii."sec.rets""#,
                Expr::Literal(LiteralValue::Bool(false)),
            ))
            .unwrap();

        // MASK rule on prod.pii."sec.rets".
        let mask_engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
        mask_engine
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .unwrap();
        mask_engine
            .try_add_mask_rule(ColumnMaskRule::new(
                r#"prod.pii."sec.rets""#,
                "ssn",
                MaskKind::Redact,
            ))
            .unwrap();

        for ident in crafted_idents {
            for (label, engine) in [
                ("DENY", &deny_engine),
                ("RLS", &rls_engine),
                ("MASK", &mask_engine),
            ] {
                let plan = LogicalPlan::TableScan {
                    table: ident.clone(),
                    projection: Some(vec!["ssn".into()]),
                    snapshot: None,
                    branch: None,
                };
                assert!(
                    matches!(
                        engine.authorize_and_rewrite(&session, plan),
                        Err(BoltError::PermissionDenied(_))
                    ),
                    "{label} must block crafted quoted-dot ident {ident:?}"
                );
            }
        }
    }

    #[test]
    fn three_segment_scan_cannot_omit_intermediate_namespace_in_four_segment_rule() {
        use bolt_core_spi::TableIdent;

        let session = analyst_session();
        for rule_pat in ["prod.us.pii.patients", "prod.us.pii.*"] {
            let engine = UnifiedPolicyEngine::with_ephemeral_audit().expect("engine");
            engine
                .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
                .unwrap();
            engine
                .try_add_abac_policy(AbacPolicy::deny("deny-4seg", rule_pat))
                .unwrap();

            for scan in [
                TableIdent::qualified("prod", "pii", "patients"),
                TableIdent::qualified("prod", "us", "patients"),
                TableIdent {
                    catalog: None,
                    namespace: vec![],
                    name: "prod.pii.patients".to_string(),
                },
            ] {
                let err = engine
                    .authorize_and_rewrite(
                        &session,
                        LogicalPlan::TableScan {
                            table: scan.clone(),
                            projection: None,
                            snapshot: None,
                            branch: None,
                        },
                    )
                    .expect_err("omitted intermediate namespace must fail closed");
                assert!(
                    matches!(err, BoltError::PermissionDenied(_)),
                    "rule {rule_pat} must block {scan:?}, got {err:?}"
                );
            }

            // Disjoint intermediate namespace is not a subsequence and stays allowed.
            let ok = engine.authorize_and_rewrite(
                &session,
                LogicalPlan::TableScan {
                    table: TableIdent::qualified("prod", "hr", "patients"),
                    projection: None,
                    snapshot: None,
                    branch: None,
                },
            );
            assert!(
                ok.is_ok(),
                "rule {rule_pat} should not block disjoint prod.hr.patients: {ok:?}"
            );
        }
    }
}
