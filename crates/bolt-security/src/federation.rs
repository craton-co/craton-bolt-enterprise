// SPDX-License-Identifier: BUSL-1.1

//! Enterprise identity federation: OIDC JWT verification, SAML 2.0 assertions, and LDAP TTL cache.

use std::borrow::{Borrow, Cow};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use base64::Engine as _;
use bolt_core_spi::{BoltError, BoltResult, QueryId, SessionContext, TenantId};
use ed25519_dalek::{Signature, VerifyingKey};
use hmac::{Hmac, Mac};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

type HmacSha256 = Hmac<Sha256>;

/// Maximum accepted wire size for compact OIDC JWTs before base64 decoding (DoS guard).
const MAX_JWT_LEN: usize = 16_384;
/// Maximum accepted canonical signing byte length for SAML 2.0 assertions (DoS guard).
const MAX_SAML_PAYLOAD_BYTES: usize = 1024 * 1024;
/// Maximum accepted base64/base64url length for JWT/SAML signatures before decoding.
const MAX_SIG_B64_LEN: usize = 256;

fn contains_control_char(s: &str) -> bool {
    s.chars().any(char::is_control)
}

fn validate_groups_and_attributes(
    protocol: &str,
    groups: &[String],
    attributes: &BTreeMap<String, String>,
) -> BoltResult<()> {
    if groups.iter().any(|g| contains_control_char(g)) {
        return Err(BoltError::SecurityViolation(format!(
            "{protocol} groups contain disallowed control characters"
        )));
    }
    if attributes
        .iter()
        .any(|(k, v)| contains_control_char(k) || contains_control_char(v))
    {
        return Err(BoltError::SecurityViolation(format!(
            "{protocol} attributes contain disallowed control characters"
        )));
    }
    Ok(())
}
/// Default maximum accepted remaining lifetime for OIDC JWTs and SAML assertions (30 days)
/// so `exp` / `not_on_or_after == u64::MAX` cannot permanently pin a `ReplayCache` slot.
pub const DEFAULT_MAX_TOKEN_LIFETIME_SECS: u64 = 2_592_000;

/// Validated OIDC / OAuth 2.0 JWT claims.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OidcClaims {
    pub iss: String,
    pub sub: String,
    #[serde(deserialize_with = "deserialize_single_audience")]
    pub aud: String,
    pub exp: u64,
    pub nbf: Option<u64>,
    pub iat: u64,
    #[serde(default)]
    pub groups: Vec<String>,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
    /// Optional per-token tenant override; falls back to `FederationConfig::default_tenant_id`.
    #[serde(default)]
    pub tenant_id: Option<TenantId>,
    /// Optional unique JWT ID (`jti`) checked against the bounded replay cache when non-empty.
    #[serde(default)]
    pub jti: Option<String>,
}

fn deserialize_single_audience<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct AudVisitor;
    impl<'de> serde::de::Visitor<'de> for AudVisitor {
        type Value = String;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a string or single-element string array for aud")
        }
        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<String, E> {
            Ok(v.to_owned())
        }
        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<String, E> {
            Ok(v)
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<String, A::Error> {
            let first: String = seq
                .next_element()?
                .ok_or_else(|| serde::de::Error::custom("OIDC aud array must not be empty"))?;
            if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                return Err(serde::de::Error::custom(
                    "OIDC aud array must contain exactly one audience",
                ));
            }
            Ok(first)
        }
    }
    deserializer.deserialize_any(AudVisitor)
}

fn reject_present_crit<'de, D>(_: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Err(serde::de::Error::custom(
        "unsupported critical JWT header extension (crit)",
    ))
}

fn reject_null_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    String::deserialize(deserializer).map(Some)
}

#[derive(Debug, Serialize, Deserialize)]
struct JwtHeader {
    alg: String,
    #[serde(
        default,
        deserialize_with = "reject_null_string",
        skip_serializing_if = "Option::is_none"
    )]
    typ: Option<String>,
    #[serde(
        default,
        deserialize_with = "reject_null_string",
        skip_serializing_if = "Option::is_none"
    )]
    kid: Option<String>,
    #[serde(
        default,
        deserialize_with = "reject_present_crit",
        skip_serializing_if = "Option::is_none"
    )]
    crit: Option<Vec<String>>,
}

/// SAML 2.0 assertion with canonical HMAC-SHA256 signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamlAssertion {
    pub issuer: String,
    pub subject: String,
    pub audience: String,
    pub not_before: u64,
    pub not_on_or_after: u64,
    pub attributes: BTreeMap<String, String>,
    pub groups: Vec<String>,
    pub signature_b64: String,
    /// Optional per-assertion tenant override; falls back to `FederationConfig::default_tenant_id`.
    #[serde(default)]
    pub tenant_id: Option<TenantId>,
    /// Optional unique SAML `AssertionID` checked against the bounded replay cache when non-empty.
    #[serde(default)]
    pub assertion_id: Option<String>,
}

#[derive(Serialize)]
struct CanonicalSamlPayload<'a> {
    issuer: &'a str,
    subject: &'a str,
    audience: &'a str,
    not_before: u64,
    not_on_or_after: u64,
    attributes: &'a BTreeMap<String, String>,
    groups: &'a [String],
    tenant_id: Option<TenantId>,
    assertion_id: Option<&'a str>,
}

impl SamlAssertion {
    /// Deterministic byte encoding covered by the assertion signature.
    pub fn canonical_signing_bytes(&self) -> BoltResult<Vec<u8>> {
        struct BoundedWriter {
            buf: Vec<u8>,
            limit: usize,
            exceeded: bool,
        }
        impl std::io::Write for BoundedWriter {
            fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                if self.buf.len().saturating_add(data.len()) > self.limit {
                    self.exceeded = true;
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "SAML canonical payload exceeds maximum permitted length",
                    ));
                }
                self.buf.extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let payload = CanonicalSamlPayload {
            issuer: &self.issuer,
            subject: &self.subject,
            audience: &self.audience,
            not_before: self.not_before,
            not_on_or_after: self.not_on_or_after,
            attributes: &self.attributes,
            groups: &self.groups,
            tenant_id: self.tenant_id,
            assertion_id: self.assertion_id.as_deref(),
        };
        let mut writer = BoundedWriter {
            buf: Vec::new(),
            limit: MAX_SAML_PAYLOAD_BYTES,
            exceeded: false,
        };
        serde_json::to_writer(&mut writer, &payload).map_err(|e| {
            if writer.exceeded {
                BoltError::SecurityViolation(
                    "SAML assertion exceeds maximum permitted canonical payload size".to_string(),
                )
            } else {
                BoltError::Serialization(e.to_string())
            }
        })?;
        Ok(writer.buf)
    }
}

struct CachedEntry<V> {
    value: V,
    expires_at_secs: u64,
    generation: u64,
}

/// Shared bounded TTL+FIFO cache used by both [`LdapGroupCache`] and [`JwksCache`].
/// Always prunes expired entries before evicting live ones.
struct TtlFifoCache<K, V> {
    ttl_secs: u64,
    max_entries: usize,
    next_generation: u64,
    entries: HashMap<K, CachedEntry<V>>,
    order: VecDeque<(K, u64)>,
}

impl<K: Eq + Hash + Clone, V> TtlFifoCache<K, V> {
    fn new(ttl_secs: u64, max_entries: usize) -> Self {
        Self {
            ttl_secs,
            max_entries,
            next_generation: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn get<Q>(&self, key: &Q, now_secs: u64) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        let entry = self.entries.get(key)?;
        (now_secs < entry.expires_at_secs).then_some(&entry.value)
    }

    fn insert(&mut self, key: K, value: V, now_secs: u64) {
        if self.ttl_secs == 0 || self.max_entries == 0 {
            return;
        }
        if !self.entries.contains_key(&key) && self.entries.len() >= self.max_entries {
            self.prune_expired(now_secs);
            while self.entries.len() >= self.max_entries {
                let Some((old_key, old_gen)) = self.order.pop_front() else {
                    break;
                };
                if self
                    .entries
                    .get(&old_key)
                    .is_some_and(|e| e.generation == old_gen)
                {
                    self.entries.remove(&old_key);
                }
            }
        }
        self.next_generation = self.next_generation.wrapping_add(1);
        let generation = self.next_generation;
        self.entries.insert(
            key.clone(),
            CachedEntry {
                value,
                expires_at_secs: now_secs.saturating_add(self.ttl_secs),
                generation,
            },
        );
        self.order.push_back((key, generation));
        if self.order.len() > self.max_entries.saturating_mul(2) {
            self.compact_order();
        }
    }

    fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Eq + Hash + ?Sized,
    {
        self.entries.remove(key).map(|e| e.value)
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }

    fn prune_expired(&mut self, now_secs: u64) -> usize {
        let before = self.entries.len();
        self.entries.retain(|_, e| now_secs < e.expires_at_secs);
        self.compact_order();
        before - self.entries.len()
    }

    fn compact_order(&mut self) {
        self.order
            .retain(|(k, g)| self.entries.get(k).is_some_and(|e| e.generation == *g));
    }
}

/// Maximum cached LDAP user entries before FIFO eviction.
const MAX_LDAP_CACHE_ENTRIES: usize = 10_000;
/// Default TTL for the gateway's rollover [`JwksCache`] (1 hour).
const DEFAULT_JWKS_CACHE_TTL_SECS: u64 = 3_600;
/// Default capacity for the gateway's rollover [`JwksCache`].
const MAX_JWKS_CACHE_ENTRIES: usize = 256;

/// LDAP / Active Directory nested-group resolver with cycle detection and bounded TTL caching.
pub struct LdapGroupCache {
    user_direct_groups: HashMap<String, Vec<String>>,
    nested_parents: HashMap<String, Vec<String>>,
    role_map: BTreeMap<String, String>,
    cache: TtlFifoCache<String, Vec<String>>,
}

impl LdapGroupCache {
    pub fn new(ttl_secs: u64) -> Self {
        Self::with_capacity(ttl_secs, MAX_LDAP_CACHE_ENTRIES)
    }

    /// Creates an LDAP group cache with an explicit entry capacity bound.
    pub fn with_capacity(ttl_secs: u64, max_entries: usize) -> Self {
        Self {
            user_direct_groups: HashMap::new(),
            nested_parents: HashMap::new(),
            role_map: BTreeMap::new(),
            cache: TtlFifoCache::new(ttl_secs, max_entries),
        }
    }

    /// Returns the number of entries currently stored in the cache.
    pub fn cached_len(&self) -> usize {
        self.cache.len()
    }

    /// Sets the direct LDAP groups assigned to `user` and invalidates their cache entry.
    /// Removes the user when `groups` is empty.
    pub fn set_user_groups(&mut self, user: impl Into<String>, groups: Vec<String>) {
        let user = user.into();
        self.cache.remove(&user);
        if groups.is_empty() {
            self.user_direct_groups.remove(&user);
        } else {
            self.user_direct_groups.insert(user, groups);
        }
    }

    /// Declares parent groups that transitively contain `group` (e.g. `memberOf` edges).
    /// Removes the group entry when `parents` is empty.
    pub fn set_nested_groups(&mut self, group: impl Into<String>, parents: Vec<String>) {
        let group = group.into();
        if parents.is_empty() {
            self.nested_parents.remove(&group);
        } else {
            self.nested_parents.insert(group, parents);
        }
        self.cache.clear();
    }

    /// Maps an LDAP group DN/name to a Bolt RBAC role name.
    pub fn map_group_role(&mut self, group: impl Into<String>, role: impl Into<String>) {
        self.role_map.insert(group.into(), role.into());
    }

    /// Removes cached group memberships for `user`.
    pub fn invalidate_user(&mut self, user: &str) {
        self.cache.remove(user);
    }

    /// Returns `true` if `user` currently has a non-expired cache entry at `now_secs`.
    pub fn is_cached(&self, user: &str, now_secs: u64) -> bool {
        self.cache.get(user, now_secs).is_some()
    }

    /// Resolves transitive nested groups for `user` using cycle-safe BFS with TTL caching.
    /// Unknown users return an empty list without polluting the cache.
    pub fn resolve_groups(&mut self, user: &str, now_secs: u64) -> Vec<String> {
        let Some(direct) = self.user_direct_groups.get(user) else {
            return Vec::new();
        };
        if let Some(cached) = self.cache.get(user, now_secs) {
            return cached.clone();
        }

        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();

        for group in direct {
            if visited.insert(group.clone()) {
                queue.push_back(group.clone());
            }
        }

        while let Some(group) = queue.pop_front() {
            if let Some(parents) = self.nested_parents.get(&group) {
                for parent in parents {
                    if visited.insert(parent.clone()) {
                        queue.push_back(parent.clone());
                    }
                }
            }
        }

        let resolved: Vec<String> = visited.into_iter().collect();
        self.cache
            .insert(user.to_string(), resolved.clone(), now_secs);
        resolved
    }

    /// Read-only fast path returning mapped roles when `user` has a fresh cache entry.
    pub fn get_cached_roles(&self, user: &str, now_secs: u64) -> Option<Vec<String>> {
        let cached = self.cache.get(user, now_secs)?;
        Some(self.map_groups_to_roles(cached))
    }

    fn has_user(&self, user: &str) -> bool {
        self.user_direct_groups.contains_key(user)
    }

    fn map_groups_to_roles(&self, groups: &[String]) -> Vec<String> {
        // Only emit explicitly mapped RBAC roles; never promote arbitrary unmapped AD group names.
        let mut roles = BTreeSet::new();
        for group in groups {
            if let Some(role) = self.role_map.get(group) {
                roles.insert(role.clone());
            }
        }
        roles.into_iter().collect()
    }

    /// Resolves transitive LDAP groups and maps them to deduplicated Bolt RBAC roles.
    pub fn resolve_roles(&mut self, user: &str, now_secs: u64) -> Vec<String> {
        let groups = self.resolve_groups(user, now_secs);
        self.map_groups_to_roles(&groups)
    }
}

/// Cryptographic key material stored in a [`JwksCache`].
#[derive(Clone)]
pub enum JwkKey {
    /// Ed25519 verifying key bytes for `EdDSA` JWT verification.
    EdDsa([u8; 32]),
    /// Shared HMAC-SHA256 secret (zeroized on drop) for `HS256` JWT verification.
    ///
    /// Only ever used for `HS256` tokens naming its `kid`; a `kid` registered for another
    /// algorithm is rejected, which prevents key-confusion attacks.
    HmacSha256(Zeroizing<Vec<u8>>),
}

impl std::fmt::Debug for JwkKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EdDsa(bytes) => f.debug_tuple("EdDsa").field(bytes).finish(),
            Self::HmacSha256(_) => f.write_str("HmacSha256([REDACTED])"),
        }
    }
}

#[derive(Clone)]
enum CachedJwk {
    EdDsa {
        key: JwkKey,
        verifying_key: Option<VerifyingKey>,
    },
    Hmac(JwkKey),
}

impl CachedJwk {
    fn from_jwk(key: JwkKey) -> Self {
        match &key {
            JwkKey::EdDsa(bytes) => {
                let verifying_key = VerifyingKey::from_bytes(bytes).ok();
                Self::EdDsa { key, verifying_key }
            }
            JwkKey::HmacSha256(_) => Self::Hmac(key),
        }
    }

    fn as_jwk(&self) -> &JwkKey {
        match self {
            Self::EdDsa { key, .. } | Self::Hmac(key) => key,
        }
    }

    fn into_jwk(self) -> JwkKey {
        match self {
            Self::EdDsa { key, .. } | Self::Hmac(key) => key,
        }
    }
}

/// Bounded, TTL-expiring cache of federated JWK entries supporting key-ID lookup and rollover.
pub struct JwksCache {
    inner: TtlFifoCache<String, CachedJwk>,
}

impl JwksCache {
    pub fn new(ttl_secs: u64, max_entries: usize) -> Self {
        Self {
            inner: TtlFifoCache::new(ttl_secs, max_entries),
        }
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Inserts or refreshes a JWK entry under `kid` with TTL measured from `now_secs`.
    pub fn insert(&mut self, kid: impl Into<String>, key: JwkKey, now_secs: u64) {
        self.inner
            .insert(kid.into(), CachedJwk::from_jwk(key), now_secs);
    }

    /// Returns the cached key for `kid` if present and unexpired at `now_secs`.
    pub fn get(&self, kid: &str, now_secs: u64) -> Option<&JwkKey> {
        self.inner.get(kid, now_secs).map(CachedJwk::as_jwk)
    }

    fn get_cached(&self, kid: &str, now_secs: u64) -> Option<&CachedJwk> {
        self.inner.get(kid, now_secs)
    }

    /// Removes and returns the key entry for `kid`, if present.
    pub fn remove(&mut self, kid: &str) -> Option<JwkKey> {
        self.inner.remove(kid).map(CachedJwk::into_jwk)
    }

    /// Evicts all entries expired at `now_secs` and returns how many were removed.
    pub fn prune_expired(&mut self, now_secs: u64) -> usize {
        self.inner.prune_expired(now_secs)
    }
}

/// Configuration for [`FederationGateway`].
#[derive(Clone)]
pub struct FederationConfig {
    pub oidc_secret: Zeroizing<Vec<u8>>,
    pub expected_oidc_issuer: String,
    pub expected_oidc_audience: String,
    pub saml_secret: Zeroizing<Vec<u8>>,
    pub expected_saml_issuer: String,
    pub expected_saml_audience: String,
    pub ldap_ttl_secs: u64,
    pub default_tenant_id: TenantId,
    /// Optional explicit IdP group -> Bolt RBAC role mapping for OIDC and SAML tokens.
    /// When `Some`, only mapped groups are granted as roles (unmapped groups are dropped).
    /// When `None`, fails closed and grants no roles.
    pub group_role_map: Option<BTreeMap<String, String>>,
    /// Allowed clock skew in seconds applied to OIDC (`iat`/`nbf`/`exp`) and SAML validity windows.
    pub clock_skew_secs: u64,
    /// When `true`, rejects OIDC JWTs that omit the header `typ` field (defaults to `false`).
    pub require_explicit_jwt_typ: bool,
}

impl FederationConfig {
    /// Sets whether OIDC JWT verification requires an explicit `typ: "JWT"` header.
    pub fn with_require_explicit_jwt_typ(mut self, require: bool) -> Self {
        self.require_explicit_jwt_typ = require;
        self
    }
}

impl std::fmt::Debug for FederationConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FederationConfig")
            .field("oidc_secret", &"[REDACTED]")
            .field("expected_oidc_issuer", &self.expected_oidc_issuer)
            .field("expected_oidc_audience", &self.expected_oidc_audience)
            .field("saml_secret", &"[REDACTED]")
            .field("expected_saml_issuer", &self.expected_saml_issuer)
            .field("expected_saml_audience", &self.expected_saml_audience)
            .field("ldap_ttl_secs", &self.ldap_ttl_secs)
            .field("default_tenant_id", &self.default_tenant_id)
            .field("group_role_map", &self.group_role_map)
            .field("clock_skew_secs", &self.clock_skew_secs)
            .field("require_explicit_jwt_typ", &self.require_explicit_jwt_typ)
            .finish()
    }
}

/// Maximum allowed clock skew in seconds for OIDC and SAML validation and replay retention.
pub const MAX_CLOCK_SKEW_SECS: u64 = 300;

/// Default number of active token IDs retained in the replay-protection cache.
///
/// Must exceed logins per second times token lifetime (18/s with 1 hour tokens); see
/// [`FederationGateway::with_replay_cache_limits`].
pub const DEFAULT_REPLAY_CACHE_ENTRIES: usize = 65_536;

/// Default number of active token IDs one subject may hold in the replay-protection cache.
pub const DEFAULT_REPLAY_CACHE_ENTRIES_PER_SUBJECT: usize = 4_096;

/// Maximum number of per-subject revocation watermarks retained in [`FederationGateway`].
pub const MAX_REVOKED_SUBJECTS: usize = 65_536;

fn replay_cache_key(protocol: &str, issuer: &str, id: &str) -> String {
    format!("{protocol}:{}:{issuer}:{id}", issuer.len())
}

fn issuer_subject_key(issuer: &str, subject: &str) -> String {
    format!("{}:{issuer}:{subject}", issuer.len())
}

fn hash_replay_key(key: &str) -> [u8; 32] {
    Sha256::digest(key.as_bytes()).into()
}

/// Shared replay-protection store for OIDC `jti` and SAML `assertion_id` values.
///
/// Implementations must atomically check whether `key` is active (unexpired) at
/// `now_unix_secs` and, if not, record it until `expires_at_unix_secs`.
///
/// Return semantics:
/// - `Ok(true)`: `key` was not active and has been recorded (caller may accept the token).
/// - `Ok(false)`: `key` is already active and unexpired (caller must reject as a replay).
/// - `Err(_)`: store unavailable or capacity exhausted (caller must fail closed).
pub trait ReplayStore: Send + Sync + std::fmt::Debug {
    fn check_and_record(
        &self,
        key: &str,
        expires_at_unix_secs: u64,
        now_unix_secs: u64,
    ) -> BoltResult<bool>;

    /// Same as [`Self::check_and_record`], also naming the token's subject so a store can bound
    /// how many entries one subject holds. The default ignores `subject`.
    fn check_and_record_for_subject(
        &self,
        _subject: &str,
        key: &str,
        expires_at_unix_secs: u64,
        now_unix_secs: u64,
    ) -> BoltResult<bool> {
        self.check_and_record(key, expires_at_unix_secs, now_unix_secs)
    }
}

#[derive(Default)]
struct ReplayCacheInner {
    seen: HashSet<[u8; 32]>,
    /// `(expiry, key_hash) -> subject_hash`, so expired entries are always at the front.
    by_expiry: BTreeMap<(u64, [u8; 32]), [u8; 32]>,
    /// Number of entries in `seen` per subject hash; never zero.
    per_subject: HashMap<[u8; 32], usize>,
}

impl ReplayCacheInner {
    fn remove_expired(&mut self, now_secs: u64) {
        while let Some(front) = self.by_expiry.first_entry() {
            if now_secs < front.key().0 {
                break;
            }
            let ((_, key_hash), subject_hash) = front.remove_entry();
            self.seen.remove(&key_hash);
            if let Some(count) = self.per_subject.get_mut(&subject_hash) {
                *count -= 1;
                if *count == 0 {
                    self.per_subject.remove(&subject_hash);
                }
            }
        }
    }

    fn insert(&mut self, subject_hash: [u8; 32], key_hash: [u8; 32], expires_at_secs: u64) {
        *self.per_subject.entry(subject_hash).or_default() += 1;
        self.seen.insert(key_hash);
        self.by_expiry
            .insert((expires_at_secs, key_hash), subject_hash);
    }
}

struct ReplayCache {
    max_entries: usize,
    max_per_subject: usize,
    inner: Mutex<ReplayCacheInner>,
}

impl std::fmt::Debug for ReplayCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.lock();
        f.debug_struct("ReplayCache")
            .field("active_entries", &inner.seen.len())
            .field("max_entries", &self.max_entries)
            .field("max_per_subject", &self.max_per_subject)
            .finish()
    }
}

impl ReplayCache {
    fn new(max_entries: usize, max_per_subject: usize) -> Self {
        Self {
            max_entries,
            max_per_subject,
            inner: Mutex::new(ReplayCacheInner::default()),
        }
    }
}

impl ReplayStore for ReplayCache {
    fn check_and_record(
        &self,
        key: &str,
        expires_at_unix_secs: u64,
        now_unix_secs: u64,
    ) -> BoltResult<bool> {
        // No subject known: count each key as its own.
        self.check_and_record_for_subject(key, key, expires_at_unix_secs, now_unix_secs)
    }

    fn check_and_record_for_subject(
        &self,
        subject: &str,
        key: &str,
        expires_at_unix_secs: u64,
        now_unix_secs: u64,
    ) -> BoltResult<bool> {
        if expires_at_unix_secs <= now_unix_secs {
            return Ok(true);
        }
        let key_hash = hash_replay_key(key);
        let subject_hash = if subject == key {
            key_hash
        } else {
            hash_replay_key(subject)
        };
        let mut inner = self.inner.lock();
        inner.remove_expired(now_unix_secs);
        if inner.seen.contains(&key_hash) {
            return Ok(false);
        }
        if inner.seen.len() >= self.max_entries {
            return Err(BoltError::SecurityViolation(
                "replay cache capacity exhausted with active unexpired tokens; failing closed"
                    .to_string(),
            ));
        }
        if inner.per_subject.get(&subject_hash).copied().unwrap_or(0) >= self.max_per_subject {
            return Err(BoltError::SecurityViolation(
                "subject holds too many active unexpired tokens; failing closed".to_string(),
            ));
        }
        inner.insert(subject_hash, key_hash, expires_at_unix_secs);
        Ok(true)
    }
}

/// SSO authentication gateway covering OIDC JWTs (`HS256` / `EdDSA`), SAML 2.0 assertions,
/// and LDAP group cache.
///
/// shortcut: verifies tokens with pure-Rust HS256 / Ed25519 / HMAC-SHA256; swap to async JWKS
/// RS256/ES256/EdDSA, XMLDSig, and LDAPS (`TLS 1.3`) binds for external IdP deployments.
///
/// # Example
/// ```
/// use std::collections::BTreeMap;
/// use bolt_core_spi::{QueryId, TenantId};
/// use bolt_security::{FederationConfig, FederationGateway, OidcClaims};
/// use zeroize::Zeroizing;
///
/// let gw = FederationGateway::new(FederationConfig {
///     oidc_secret: Zeroizing::new(vec![0x11; 32]),
///     expected_oidc_issuer: "https://idp.example.com".into(),
///     expected_oidc_audience: "bolt-enterprise".into(),
///     saml_secret: Zeroizing::new(vec![0x22; 32]),
///     expected_saml_issuer: "https://saml.example.com".into(),
///     expected_saml_audience: "bolt-enterprise".into(),
///     ldap_ttl_secs: 60,
///     default_tenant_id: TenantId(1),
///     group_role_map: Some(BTreeMap::from([("analysts".into(), "analyst".into())])),
///     clock_skew_secs: 5,
///     require_explicit_jwt_typ: false,
/// });
/// let claims = OidcClaims {
///     iss: "https://idp.example.com".into(),
///     sub: "alice".into(),
///     aud: "bolt-enterprise".into(),
///     exp: 2_000,
///     nbf: Some(1_000),
///     iat: 1_000,
///     groups: vec!["analysts".into()],
///     attributes: BTreeMap::new(),
///     tenant_id: None,
///     jti: Some("jti-doc-1".into()),
/// };
/// let jwt = gw.sign_oidc_jwt(&claims).unwrap();
/// let session = gw.exchange_oidc_token(&jwt, QueryId(1), 1_500).unwrap();
/// assert_eq!(session.user, "alice");
/// assert_eq!(session.roles, vec!["analyst".to_string()]);
/// ```
pub struct FederationGateway {
    config: FederationConfig,
    oidc_eddsa_jwks: BTreeMap<String, Option<VerifyingKey>>,
    jwks_cache: RwLock<JwksCache>,
    max_token_lifetime_secs: u64,
    ldap_cache: RwLock<LdapGroupCache>,
    replay_store: Arc<dyn ReplayStore>,
    revoked_subjects: RwLock<HashMap<String, u64>>,
    revoked_issuer_subjects: RwLock<HashMap<String, u64>>,
    revoked_subjects_now_secs: AtomicU64,
}

impl std::fmt::Debug for FederationGateway {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FederationGateway")
            .field("config", &self.config)
            .field(
                "oidc_eddsa_jwk_kids",
                &self.oidc_eddsa_jwks.keys().collect::<Vec<_>>(),
            )
            .field("jwks_cache_len", &self.jwks_cache.read().len())
            .finish()
    }
}

impl FederationGateway {
    pub fn new(config: FederationConfig) -> Self {
        let ttl = config.ldap_ttl_secs;
        Self {
            config,
            oidc_eddsa_jwks: BTreeMap::new(),
            jwks_cache: RwLock::new(JwksCache::new(
                DEFAULT_JWKS_CACHE_TTL_SECS,
                MAX_JWKS_CACHE_ENTRIES,
            )),
            max_token_lifetime_secs: DEFAULT_MAX_TOKEN_LIFETIME_SECS,
            ldap_cache: RwLock::new(LdapGroupCache::new(ttl)),
            replay_store: Arc::new(ReplayCache::new(
                DEFAULT_REPLAY_CACHE_ENTRIES,
                DEFAULT_REPLAY_CACHE_ENTRIES_PER_SUBJECT,
            )),
            revoked_subjects: RwLock::new(HashMap::new()),
            revoked_issuer_subjects: RwLock::new(HashMap::new()),
            revoked_subjects_now_secs: AtomicU64::new(0),
        }
    }

    fn revocation_cutoff(&self, now_secs: u64) -> u64 {
        let skew = self.validated_clock_skew().unwrap_or(MAX_CLOCK_SKEW_SECS);
        now_secs.saturating_sub(self.max_token_lifetime_secs.saturating_add(skew))
    }

    /// Prunes subject and issuer-scoped revocation watermarks that can no longer match any
    /// unexpired token at `now_secs` (given `max_token_lifetime_secs` + clock skew) and returns
    /// the count removed.
    pub fn prune_revoked_subjects(&self, now_secs: u64) -> usize {
        let cutoff = self.revocation_cutoff(now_secs);
        let mut revoked = self.revoked_subjects.write();
        let before = revoked.len();
        revoked.retain(|_, &mut watermark| watermark > cutoff);
        let removed = before - revoked.len();
        drop(revoked);
        let mut revoked_iss = self.revoked_issuer_subjects.write();
        let before_iss = revoked_iss.len();
        revoked_iss.retain(|_, &mut watermark| watermark > cutoff);
        removed + (before_iss - revoked_iss.len())
    }

    fn record_revocation(&self, map: &RwLock<HashMap<String, u64>>, key: &str, unix_secs: u64) {
        let mut revoked = map.write();
        if let Some(existing) = revoked.get_mut(key) {
            *existing = (*existing).max(unix_secs);
            return;
        }
        if revoked.len() >= MAX_REVOKED_SUBJECTS {
            let cutoff =
                self.revocation_cutoff(self.revoked_subjects_now_secs.load(Ordering::Relaxed));
            revoked.retain(|_, &mut watermark| watermark > cutoff);
        }
        if revoked.len() >= MAX_REVOKED_SUBJECTS {
            if let Some((oldest_key, oldest_wm)) = revoked
                .iter()
                .min_by_key(|(_, &watermark)| watermark)
                .map(|(k, &wm)| (k.clone(), wm))
            {
                if oldest_wm > unix_secs {
                    return;
                }
                revoked.remove(&oldest_key);
            }
        }
        revoked.insert(key.to_string(), unix_secs);
    }

    /// Revokes all tokens/assertions for `subject` issued (OIDC `iat`) or valid from
    /// (SAML `not_before`) strictly before `unix_secs`.
    ///
    /// Monotonic: calling with an earlier timestamp than already recorded preserves the newer
    /// watermark. Bounded at [`MAX_REVOKED_SUBJECTS`]: when full, expired entries are pruned
    /// first using the latest observed verification time, then the oldest watermark is evicted
    /// if it is not newer than `unix_secs`.
    pub fn revoke_subject_before(&self, subject: &str, unix_secs: u64) {
        let key = subject.trim();
        if key.is_empty() {
            return;
        }
        self.record_revocation(&self.revoked_subjects, key, unix_secs);
    }

    /// Revokes tokens/assertions for `(issuer, subject)` issued (OIDC `iat`) or valid from
    /// (SAML `not_before`) strictly before `before_unix_secs`, without affecting the same
    /// subject on other issuers.
    ///
    /// Uses a length-prefixed `(issuer, subject)` key, monotonic watermarks, and the same
    /// [`MAX_REVOKED_SUBJECTS`] bound and pruning rules as [`Self::revoke_subject_before`].
    pub fn revoke_issuer_subject_before(&self, issuer: &str, subject: &str, before_unix_secs: u64) {
        let issuer = issuer.trim();
        let subject = subject.trim();
        if issuer.is_empty() || subject.is_empty() {
            return;
        }
        let key = issuer_subject_key(issuer, subject);
        self.record_revocation(&self.revoked_issuer_subjects, &key, before_unix_secs);
    }

    fn check_subject_revocation(
        &self,
        issuer: &str,
        subject: &str,
        issued_at_secs: u64,
        now_secs: u64,
    ) -> BoltResult<()> {
        self.revoked_subjects_now_secs
            .fetch_max(now_secs, Ordering::Relaxed);
        let cutoff = self.revocation_cutoff(now_secs);
        let (hit_expired, is_revoked) = {
            let revoked = self.revoked_subjects.read();
            match revoked.get(subject) {
                Some(&revoked_before) if revoked_before <= cutoff => (true, false),
                Some(&revoked_before) => (false, issued_at_secs < revoked_before),
                None => (false, false),
            }
        };
        let (hit_expired_iss, is_revoked_iss) = {
            let revoked_iss = self.revoked_issuer_subjects.read();
            if revoked_iss.is_empty() {
                (false, false)
            } else {
                let key = issuer_subject_key(issuer, subject);
                match revoked_iss.get(&key) {
                    Some(&revoked_before) if revoked_before <= cutoff => (true, false),
                    Some(&revoked_before) => (false, issued_at_secs < revoked_before),
                    None => (false, false),
                }
            }
        };
        if hit_expired || hit_expired_iss {
            self.prune_revoked_subjects(now_secs);
        }
        if is_revoked || is_revoked_iss {
            return Err(BoltError::SecurityViolation(
                "token or assertion rejected: subject credentials revoked".to_string(),
            ));
        }
        Ok(())
    }

    /// Replaces the replay-protection store (defaults to a bounded in-memory `ReplayCache`).
    /// Share a single store across gateways to block cross-node JWT and SAML replays.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Resizes the in-memory replay cache: total active token IDs, and how many of them one subject
    /// may hold. Logins carrying a token ID fail once either limit is reached, so `max_entries`
    /// must exceed logins per second times token lifetime. Replaces any store set earlier.
    pub fn with_replay_cache_limits(mut self, max_entries: usize, max_per_subject: usize) -> Self {
        self.replay_store = Arc::new(ReplayCache::new(max_entries, max_per_subject));
        self
    }

    /// Registers a static Ed25519 verifying key under `kid` for OIDC `EdDSA` JWT verification.
    pub fn with_eddsa_jwk(mut self, kid: impl Into<String>, verifying_key_bytes: [u8; 32]) -> Self {
        let verifying_key = VerifyingKey::from_bytes(&verifying_key_bytes).ok();
        self.oidc_eddsa_jwks.insert(kid.into(), verifying_key);
        self
    }

    /// Replaces the TTL-bounded [`JwksCache`] used for dynamic EdDSA and HS256 key rollover.
    pub fn with_jwks_cache(mut self, cache: JwksCache) -> Self {
        self.jwks_cache = RwLock::new(cache);
        self
    }

    /// Provides mutable access to the gateway's TTL-bounded [`JwksCache`] for key rollover.
    pub fn with_jwks_cache_mut<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut JwksCache) -> R,
    {
        f(&mut self.jwks_cache.write())
    }

    /// Overrides the maximum accepted remaining lifetime (seconds) for OIDC JWTs and SAML assertions.
    pub fn with_max_token_lifetime_secs(mut self, secs: u64) -> Self {
        self.max_token_lifetime_secs = secs;
        self
    }

    /// Signs `claims` as a compact HS256 JWT (`header.payload.signature`).
    pub fn sign_oidc_jwt(&self, claims: &OidcClaims) -> BoltResult<String> {
        let header = JwtHeader {
            alg: "HS256".to_string(),
            typ: Some("JWT".to_string()),
            kid: None,
            crit: None,
        };
        let header_json =
            serde_json::to_vec(&header).map_err(|e| BoltError::Serialization(e.to_string()))?;
        let claims_json =
            serde_json::to_vec(claims).map_err(|e| BoltError::Serialization(e.to_string()))?;

        let signing_input = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header_json),
            URL_SAFE_NO_PAD.encode(claims_json)
        );
        let sig = hmac_sha256(&self.config.oidc_secret, signing_input.as_bytes())?;
        Ok(format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(sig)))
    }

    /// Key material registered under `kid`; static EdDSA keys take precedence over the cache.
    fn jwk_for(&self, kid: &str, now_secs: u64) -> Option<CachedJwk> {
        match self.oidc_eddsa_jwks.get(kid) {
            Some(verifying_key) => Some(CachedJwk::EdDsa {
                key: JwkKey::EdDsa(verifying_key.map(|k| k.to_bytes()).unwrap_or([0u8; 32])),
                verifying_key: *verifying_key,
            }),
            None => self.jwks_cache.read().get_cached(kid, now_secs).cloned(),
        }
    }

    /// Verifies JWT structure, `alg` (`"HS256"` or `"EdDSA"` with registered `kid`), signature,
    /// issuer, audience, `iat`/`nbf`/`exp` validity window (with configured clock skew), maximum
    /// remaining lifetime, and `jti` replay.
    ///
    /// `HS256` tokens with a `kid` are checked strictly against the [`JwkKey::HmacSha256`]
    /// registered under that `kid` (failing closed if unknown or expired). Tokens without a
    /// `kid` are verified with [`FederationConfig::oidc_secret`].
    pub fn verify_oidc_jwt(&self, token: &str, now_secs: u64) -> BoltResult<OidcClaims> {
        if token.len() > MAX_JWT_LEN {
            return Err(BoltError::SecurityViolation(
                "JWT exceeds maximum permitted length".to_string(),
            ));
        }
        let mut parts = token.split('.');
        let (Some(header_b64), Some(payload_b64), Some(sig_b64), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(BoltError::SecurityViolation(
                "malformed JWT: expected exactly 3 dot-separated segments".to_string(),
            ));
        };
        if sig_b64.len() > MAX_SIG_B64_LEN {
            return Err(BoltError::SecurityViolation(
                "JWT signature exceeds maximum permitted length".to_string(),
            ));
        }

        let header_bytes = URL_SAFE_NO_PAD.decode(header_b64).map_err(|e| {
            BoltError::SecurityViolation(format!("invalid JWT header encoding: {e}"))
        })?;
        let header: JwtHeader = from_slice_no_dup(&header_bytes)
            .map_err(|e| BoltError::SecurityViolation(format!("invalid JWT header JSON: {e}")))?;
        if contains_control_char(&header.alg)
            || header.typ.as_deref().is_some_and(contains_control_char)
        {
            return Err(BoltError::SecurityViolation(
                "JWT header alg/typ contains disallowed control characters".to_string(),
            ));
        }
        if header.kid.as_deref().is_some_and(contains_control_char) {
            return Err(BoltError::SecurityViolation(
                "JWT header kid contains disallowed control characters".to_string(),
            ));
        }
        let typ_ok = match header.typ.as_deref() {
            Some(t) => t.eq_ignore_ascii_case("JWT"),
            None => !self.config.require_explicit_jwt_typ,
        };
        if !typ_ok {
            return Err(BoltError::SecurityViolation(format!(
                "unsupported JWT header alg='{}' typ='{}'",
                header.alg,
                header.typ.as_deref().unwrap_or("<none>")
            )));
        }

        let actual_sig = URL_SAFE_NO_PAD.decode(sig_b64).map_err(|e| {
            BoltError::SecurityViolation(format!("invalid JWT signature encoding: {e}"))
        })?;

        if header.kid.as_deref().is_some_and(|k| k.trim().is_empty()) {
            return Err(BoltError::SecurityViolation(
                "JWT header 'kid' must not be empty or whitespace".to_string(),
            ));
        }
        let kid = header.kid.as_deref();
        let jwk = kid.and_then(|k| self.jwk_for(k, now_secs));
        match header.alg.as_str() {
            "HS256" => {
                let secret = match (kid, &jwk) {
                    (_, Some(CachedJwk::Hmac(JwkKey::HmacSha256(secret)))) => secret,
                    (None, None) => &self.config.oidc_secret,
                    (Some(kid), None) => {
                        return Err(BoltError::SecurityViolation(format!(
                            "unknown or expired HS256 JWK kid '{kid}'"
                        )));
                    }
                    (_, Some(_)) => {
                        return Err(BoltError::SecurityViolation(
                            "HS256 JWT names a kid registered for EdDSA".to_string(),
                        ));
                    }
                };
                let expected_sig = hmac_sha256_parts(
                    secret,
                    &[header_b64.as_bytes(), b".", payload_b64.as_bytes()],
                )?;
                if expected_sig.as_slice().ct_eq(&actual_sig).unwrap_u8() != 1 {
                    return Err(BoltError::SecurityViolation(
                        "JWT signature verification failed".to_string(),
                    ));
                }
            }
            "EdDSA" => {
                let kid = kid.ok_or_else(|| {
                    BoltError::SecurityViolation(
                        "EdDSA JWT missing required header kid".to_string(),
                    )
                })?;
                let Some(CachedJwk::EdDsa { verifying_key, .. }) = jwk else {
                    return Err(BoltError::SecurityViolation(format!(
                        "unknown EdDSA JWK kid '{kid}'"
                    )));
                };
                let verifying_key = verifying_key.ok_or_else(|| {
                    BoltError::SecurityViolation(format!("invalid EdDSA JWK key '{kid}'"))
                })?;
                let signature = Signature::from_slice(&actual_sig).map_err(|e| {
                    BoltError::SecurityViolation(format!("invalid EdDSA signature length: {e}"))
                })?;
                let signing_input = &token.as_bytes()[..header_b64.len() + 1 + payload_b64.len()];
                verifying_key
                    .verify_strict(signing_input, &signature)
                    .map_err(|_| {
                        BoltError::SecurityViolation(
                            "EdDSA JWT signature verification failed".to_string(),
                        )
                    })?;
            }
            _ => {
                return Err(BoltError::SecurityViolation(format!(
                    "unsupported JWT header alg='{}' typ='{}'",
                    header.alg,
                    header.typ.as_deref().unwrap_or("<none>")
                )));
            }
        }

        let payload_bytes = URL_SAFE_NO_PAD.decode(payload_b64).map_err(|e| {
            BoltError::SecurityViolation(format!("invalid JWT payload encoding: {e}"))
        })?;
        let mut claims: OidcClaims = from_slice_no_dup(&payload_bytes)
            .map_err(|e| BoltError::SecurityViolation(format!("invalid JWT claims JSON: {e}")))?;

        if self.config.expected_oidc_issuer.is_empty()
            || claims.iss != self.config.expected_oidc_issuer
        {
            return Err(BoltError::SecurityViolation(
                "OIDC issuer mismatch".to_string(),
            ));
        }
        if self.config.expected_oidc_audience.is_empty()
            || claims.aud != self.config.expected_oidc_audience
        {
            return Err(BoltError::SecurityViolation(
                "OIDC audience mismatch".to_string(),
            ));
        }
        let skew = self.validated_clock_skew()?;
        if claims.iat > now_secs.saturating_add(skew) {
            return Err(BoltError::SecurityViolation(
                "OIDC token issued in the future (iat)".to_string(),
            ));
        }
        if claims.iat >= claims.exp {
            return Err(BoltError::SecurityViolation(
                "OIDC token has invalid iat/exp window".to_string(),
            ));
        }
        if let Some(nbf) = claims.nbf {
            if nbf >= claims.exp {
                return Err(BoltError::SecurityViolation(
                    "OIDC token has invalid nbf/exp window".to_string(),
                ));
            }
            if now_secs.saturating_add(skew) < nbf {
                return Err(BoltError::SecurityViolation(
                    "OIDC token not yet valid (nbf)".to_string(),
                ));
            }
        }
        let exp_with_skew = claims.exp.saturating_add(skew);
        if now_secs >= exp_with_skew {
            return Err(BoltError::SecurityViolation(
                "OIDC token expired (exp)".to_string(),
            ));
        }
        if exp_with_skew == u64::MAX
            || claims.exp.saturating_sub(now_secs) > self.max_token_lifetime_secs
        {
            return Err(BoltError::SecurityViolation(
                "OIDC token lifetime exceeds maximum permitted duration".to_string(),
            ));
        }

        if claims.sub.trim().is_empty() {
            return Err(BoltError::SecurityViolation(
                "OIDC token missing required subject (sub)".to_string(),
            ));
        }
        if contains_control_char(&claims.sub) {
            return Err(BoltError::SecurityViolation(
                "OIDC token subject (sub) contains disallowed control characters".to_string(),
            ));
        }
        claims.sub = claims.sub.trim().to_string();
        validate_groups_and_attributes("OIDC token", &claims.groups, &claims.attributes)?;
        self.check_subject_revocation(&claims.iss, &claims.sub, claims.iat, now_secs)?;

        if let Some(raw_jti) = claims.jti.as_deref() {
            if contains_control_char(raw_jti) {
                return Err(BoltError::SecurityViolation(
                    "OIDC token ID (jti) contains disallowed control characters".to_string(),
                ));
            }
            let jti = raw_jti.trim();
            if jti.is_empty() {
                return Err(BoltError::SecurityViolation(
                    "OIDC token ID (jti) must not be empty or whitespace".to_string(),
                ));
            }
            let jti_owned = jti.to_string();
            self.check_replay(
                &replay_cache_key("oidc", &claims.iss, &claims.sub),
                &replay_cache_key("oidc", &claims.iss, &jti_owned),
                exp_with_skew,
                now_secs,
            )?;
            claims.jti = Some(jti_owned);
        }

        Ok(claims)
    }

    /// Verifies an OIDC JWT and converts it into a [`SessionContext`] (RFC 8693-style exchange).
    pub fn exchange_oidc_token(
        &self,
        token: &str,
        query_id: QueryId,
        now_secs: u64,
    ) -> BoltResult<SessionContext> {
        let claims = self.verify_oidc_jwt(token, now_secs)?;
        let roles = self.map_federated_groups(&claims.groups);
        Ok(SessionContext {
            query_id,
            tenant_id: claims.tenant_id.unwrap_or(self.config.default_tenant_id),
            user: claims.sub,
            roles,
            attributes: claims.attributes,
            source_ip: None,
        })
    }

    /// Populates `assertion.signature_b64` with a canonical HMAC-SHA256 signature.
    pub fn sign_saml_assertion(&self, assertion: &mut SamlAssertion) -> BoltResult<()> {
        let bytes = assertion.canonical_signing_bytes()?;
        let sig = hmac_sha256(&self.config.saml_secret, &bytes)?;
        assertion.signature_b64 = STANDARD.encode(sig);
        Ok(())
    }

    /// Verifies SAML 2.0 constant-time signature first, then issuer, audience, validity window
    /// (with configured clock skew), subject, and `assertion_id` replay protection.
    pub fn verify_saml_assertion(
        &self,
        assertion: &SamlAssertion,
        query_id: QueryId,
        now_secs: u64,
    ) -> BoltResult<SessionContext> {
        if assertion.signature_b64.len() > MAX_SIG_B64_LEN {
            return Err(BoltError::SecurityViolation(
                "SAML signature exceeds maximum permitted length".to_string(),
            ));
        }
        let actual_sig = STANDARD.decode(&assertion.signature_b64).map_err(|e| {
            BoltError::SecurityViolation(format!("invalid SAML signature encoding: {e}"))
        })?;
        if actual_sig.len() != 32 {
            return Err(BoltError::SecurityViolation(
                "SAML signature verification failed".to_string(),
            ));
        }
        let canonical = assertion.canonical_signing_bytes()?;
        let expected_sig = hmac_sha256(&self.config.saml_secret, &canonical)?;
        if expected_sig.as_slice().ct_eq(&actual_sig).unwrap_u8() != 1 {
            return Err(BoltError::SecurityViolation(
                "SAML signature verification failed".to_string(),
            ));
        }

        if self.config.expected_saml_issuer.is_empty()
            || assertion.issuer != self.config.expected_saml_issuer
        {
            return Err(BoltError::SecurityViolation(
                "SAML issuer mismatch".to_string(),
            ));
        }
        if self.config.expected_saml_audience.is_empty()
            || assertion.audience != self.config.expected_saml_audience
        {
            return Err(BoltError::SecurityViolation(
                "SAML audience mismatch".to_string(),
            ));
        }
        let skew = self.validated_clock_skew()?;
        let not_on_or_after_with_skew = assertion.not_on_or_after.saturating_add(skew);
        if assertion.not_before >= assertion.not_on_or_after
            || now_secs.saturating_add(skew) < assertion.not_before
            || now_secs >= not_on_or_after_with_skew
        {
            return Err(BoltError::SecurityViolation(
                "SAML assertion outside validity window".to_string(),
            ));
        }
        if not_on_or_after_with_skew == u64::MAX
            || assertion.not_on_or_after.saturating_sub(now_secs) > self.max_token_lifetime_secs
        {
            return Err(BoltError::SecurityViolation(
                "SAML assertion lifetime exceeds maximum permitted duration".to_string(),
            ));
        }

        if assertion.subject.trim().is_empty() {
            return Err(BoltError::SecurityViolation(
                "SAML assertion missing required subject".to_string(),
            ));
        }
        if contains_control_char(&assertion.subject) {
            return Err(BoltError::SecurityViolation(
                "SAML assertion subject contains disallowed control characters".to_string(),
            ));
        }
        let subject = assertion.subject.trim();
        validate_groups_and_attributes("SAML assertion", &assertion.groups, &assertion.attributes)?;
        self.check_subject_revocation(&assertion.issuer, subject, assertion.not_before, now_secs)?;

        if let Some(raw_aid) = assertion.assertion_id.as_deref() {
            if contains_control_char(raw_aid) {
                return Err(BoltError::SecurityViolation(
                    "SAML assertion ID (assertion_id) contains disallowed control characters"
                        .to_string(),
                ));
            }
            let aid = raw_aid.trim();
            if aid.is_empty() {
                return Err(BoltError::SecurityViolation(
                    "SAML assertion ID (assertion_id) must not be empty or whitespace".to_string(),
                ));
            }
            self.check_replay(
                &replay_cache_key("saml", &assertion.issuer, subject),
                &replay_cache_key("saml", &assertion.issuer, aid),
                not_on_or_after_with_skew,
                now_secs,
            )?;
        }

        let roles = self.map_federated_groups(&assertion.groups);
        Ok(SessionContext {
            query_id,
            tenant_id: assertion.tenant_id.unwrap_or(self.config.default_tenant_id),
            user: subject.to_string(),
            roles,
            attributes: assertion.attributes.clone(),
            source_ip: None,
        })
    }

    fn check_replay(
        &self,
        subject: &str,
        key: &str,
        expires_at_secs: u64,
        now_secs: u64,
    ) -> BoltResult<()> {
        if self.replay_store.check_and_record_for_subject(
            subject,
            key,
            expires_at_secs,
            now_secs,
        )? {
            Ok(())
        } else {
            Err(BoltError::SecurityViolation(
                "replayed token or assertion ID rejected".to_string(),
            ))
        }
    }

    fn validated_clock_skew(&self) -> BoltResult<u64> {
        if self.config.clock_skew_secs > MAX_CLOCK_SKEW_SECS {
            return Err(BoltError::SecurityViolation(format!(
                "clock_skew_secs ({}) exceeds maximum permitted value ({MAX_CLOCK_SKEW_SECS})",
                self.config.clock_skew_secs
            )));
        }
        Ok(self.config.clock_skew_secs)
    }

    fn map_federated_groups(&self, groups: &[String]) -> Vec<String> {
        match &self.config.group_role_map {
            Some(map) => {
                let mut roles = BTreeSet::new();
                for group in groups {
                    if let Some(role) = map.get(group) {
                        roles.insert(role.clone());
                    }
                }
                roles.into_iter().collect()
            }
            None => Vec::new(),
        }
    }

    /// Resolves nested LDAP/AD groups to Bolt RBAC roles using a read-lock fast path on cache hits.
    pub fn resolve_ldap_roles(&self, user: &str, now_secs: u64) -> Vec<String> {
        {
            let cache = self.ldap_cache.read();
            if !cache.has_user(user) {
                return Vec::new();
            }
            if let Some(roles) = cache.get_cached_roles(user, now_secs) {
                return roles;
            }
        }
        self.ldap_cache.write().resolve_roles(user, now_secs)
    }

    /// Provides mutable access to the LDAP group cache for directory sync or role mapping.
    pub fn with_ldap_cache_mut<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut LdapGroupCache) -> R,
    {
        f(&mut self.ldap_cache.write())
    }
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
    hmac_sha256_parts(key, &[data])
}

fn hmac_sha256_parts(key: &[u8], parts: &[&[u8]]) -> BoltResult<[u8; 32]> {
    if key.len() < 32 {
        return Err(BoltError::SecurityViolation(
            "federation HMAC secret must be at least 32 bytes (RFC 7518)".to_string(),
        ));
    }
    let mut mac = HmacSha256::new_from_slice(key)
        .map_err(|e| BoltError::Internal(format!("HMAC init failed: {e}")))?;
    for part in parts {
        mac.update(part);
    }
    Ok(mac.finalize().into_bytes().into())
}

/// Single-pass `serde::Deserializer` wrapper that rejects duplicate object keys at any nesting
/// depth (including inside arrays of maps, ignored/unknown fields, and unicode-escaped keys).
struct NoDupDeserializer<D>(D);

impl<'de, D: serde::Deserializer<'de>> serde::Deserializer<'de> for NoDupDeserializer<D> {
    type Error = D::Error;

    fn deserialize_any<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_any(NoDupVisitor(visitor))
    }
    fn deserialize_bool<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_bool(visitor)
    }
    fn deserialize_i8<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_i8(visitor)
    }
    fn deserialize_i16<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_i16(visitor)
    }
    fn deserialize_i32<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_i32(visitor)
    }
    fn deserialize_i64<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_i64(visitor)
    }
    fn deserialize_i128<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_i128(visitor)
    }
    fn deserialize_u8<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_u8(visitor)
    }
    fn deserialize_u16<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_u16(visitor)
    }
    fn deserialize_u32<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_u32(visitor)
    }
    fn deserialize_u64<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_u64(visitor)
    }
    fn deserialize_u128<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_u128(visitor)
    }
    fn deserialize_f32<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_f32(visitor)
    }
    fn deserialize_f64<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_f64(visitor)
    }
    fn deserialize_char<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_char(visitor)
    }
    fn deserialize_str<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_str(visitor)
    }
    fn deserialize_string<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_string(visitor)
    }
    fn deserialize_bytes<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_bytes(visitor)
    }
    fn deserialize_byte_buf<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_byte_buf(visitor)
    }
    fn deserialize_option<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_option(NoDupVisitor(visitor))
    }
    fn deserialize_unit<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_unit(visitor)
    }
    fn deserialize_unit_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_unit_struct(name, visitor)
    }
    fn deserialize_newtype_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_newtype_struct(name, NoDupVisitor(visitor))
    }
    fn deserialize_seq<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_seq(NoDupVisitor(visitor))
    }
    fn deserialize_tuple<V: serde::de::Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_tuple(len, NoDupVisitor(visitor))
    }
    fn deserialize_tuple_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_tuple_struct(name, len, NoDupVisitor(visitor))
    }
    fn deserialize_map<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_map(NoDupVisitor(visitor))
    }
    fn deserialize_struct<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_struct(name, fields, NoDupVisitor(visitor))
    }
    fn deserialize_enum<V: serde::de::Visitor<'de>>(
        self,
        name: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0
            .deserialize_enum(name, variants, NoDupVisitor(visitor))
    }
    fn deserialize_identifier<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        self.0.deserialize_identifier(visitor)
    }
    fn deserialize_ignored_any<V: serde::de::Visitor<'de>>(
        self,
        visitor: V,
    ) -> Result<V::Value, D::Error> {
        // Scan unknown/ignored fields through `deserialize_any` so duplicate keys inside them
        // cannot slip past serde_json's fast-skip path.
        self.0.deserialize_any(NoDupVisitor(visitor))
    }
    fn is_human_readable(&self) -> bool {
        self.0.is_human_readable()
    }
}

struct NoDupSeed<S>(S);

impl<'de, S: serde::de::DeserializeSeed<'de>> serde::de::DeserializeSeed<'de> for NoDupSeed<S> {
    type Value = S::Value;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.deserialize(NoDupDeserializer(deserializer))
    }
}

struct NoDupVisitor<V>(V);

impl<'de, V: serde::de::Visitor<'de>> serde::de::Visitor<'de> for NoDupVisitor<V> {
    type Value = V::Value;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.expecting(f)
    }
    fn visit_bool<E: serde::de::Error>(self, v: bool) -> Result<Self::Value, E> {
        self.0.visit_bool(v)
    }
    fn visit_i8<E: serde::de::Error>(self, v: i8) -> Result<Self::Value, E> {
        self.0.visit_i8(v)
    }
    fn visit_i16<E: serde::de::Error>(self, v: i16) -> Result<Self::Value, E> {
        self.0.visit_i16(v)
    }
    fn visit_i32<E: serde::de::Error>(self, v: i32) -> Result<Self::Value, E> {
        self.0.visit_i32(v)
    }
    fn visit_i64<E: serde::de::Error>(self, v: i64) -> Result<Self::Value, E> {
        self.0.visit_i64(v)
    }
    fn visit_i128<E: serde::de::Error>(self, v: i128) -> Result<Self::Value, E> {
        self.0.visit_i128(v)
    }
    fn visit_u8<E: serde::de::Error>(self, v: u8) -> Result<Self::Value, E> {
        self.0.visit_u8(v)
    }
    fn visit_u16<E: serde::de::Error>(self, v: u16) -> Result<Self::Value, E> {
        self.0.visit_u16(v)
    }
    fn visit_u32<E: serde::de::Error>(self, v: u32) -> Result<Self::Value, E> {
        self.0.visit_u32(v)
    }
    fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
        self.0.visit_u64(v)
    }
    fn visit_u128<E: serde::de::Error>(self, v: u128) -> Result<Self::Value, E> {
        self.0.visit_u128(v)
    }
    fn visit_f32<E: serde::de::Error>(self, v: f32) -> Result<Self::Value, E> {
        self.0.visit_f32(v)
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> Result<Self::Value, E> {
        self.0.visit_f64(v)
    }
    fn visit_char<E: serde::de::Error>(self, v: char) -> Result<Self::Value, E> {
        self.0.visit_char(v)
    }
    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        self.0.visit_str(v)
    }
    fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        self.0.visit_borrowed_str(v)
    }
    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        self.0.visit_string(v)
    }
    fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
        self.0.visit_bytes(v)
    }
    fn visit_borrowed_bytes<E: serde::de::Error>(self, v: &'de [u8]) -> Result<Self::Value, E> {
        self.0.visit_borrowed_bytes(v)
    }
    fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
        self.0.visit_byte_buf(v)
    }
    fn visit_none<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        self.0.visit_none()
    }
    fn visit_some<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.visit_some(NoDupDeserializer(deserializer))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        self.0.visit_unit()
    }
    fn visit_newtype_struct<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.0.visit_newtype_struct(NoDupDeserializer(deserializer))
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
        self.0.visit_seq(NoDupSeqAccess(seq))
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
        self.0.visit_map(NoDupMapAccess {
            inner: map,
            seen: HashSet::new(),
        })
    }
    fn visit_enum<A: serde::de::EnumAccess<'de>>(self, data: A) -> Result<Self::Value, A::Error> {
        self.0.visit_enum(NoDupEnumAccess(data))
    }
}

struct NoDupSeqAccess<A>(A);

impl<'de, A: serde::de::SeqAccess<'de>> serde::de::SeqAccess<'de> for NoDupSeqAccess<A> {
    type Error = A::Error;
    fn next_element_seed<T: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, A::Error> {
        self.0.next_element_seed(NoDupSeed(seed))
    }
    fn size_hint(&self) -> Option<usize> {
        self.0.size_hint()
    }
}

struct NoDupMapAccess<'de, A> {
    inner: A,
    seen: HashSet<Cow<'de, str>>,
}

impl<'de, A: serde::de::MapAccess<'de>> serde::de::MapAccess<'de> for NoDupMapAccess<'de, A> {
    type Error = A::Error;
    fn next_key_seed<K: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, A::Error> {
        self.inner.next_key_seed(CaptureKeySeed {
            inner: seed,
            seen: &mut self.seen,
        })
    }
    fn next_value_seed<V: serde::de::DeserializeSeed<'de>>(
        &mut self,
        seed: V,
    ) -> Result<V::Value, A::Error> {
        self.inner.next_value_seed(NoDupSeed(seed))
    }
    fn size_hint(&self) -> Option<usize> {
        self.inner.size_hint()
    }
}

struct NoDupEnumAccess<A>(A);

impl<'de, A: serde::de::EnumAccess<'de>> serde::de::EnumAccess<'de> for NoDupEnumAccess<A> {
    type Error = A::Error;
    type Variant = NoDupVariantAccess<A::Variant>;
    fn variant_seed<V: serde::de::DeserializeSeed<'de>>(
        self,
        seed: V,
    ) -> Result<(V::Value, Self::Variant), A::Error> {
        let (val, variant) = self.0.variant_seed(NoDupSeed(seed))?;
        Ok((val, NoDupVariantAccess(variant)))
    }
}

struct NoDupVariantAccess<A>(A);

impl<'de, A: serde::de::VariantAccess<'de>> serde::de::VariantAccess<'de>
    for NoDupVariantAccess<A>
{
    type Error = A::Error;
    fn unit_variant(self) -> Result<(), A::Error> {
        self.0.unit_variant()
    }
    fn newtype_variant_seed<T: serde::de::DeserializeSeed<'de>>(
        self,
        seed: T,
    ) -> Result<T::Value, A::Error> {
        self.0.newtype_variant_seed(NoDupSeed(seed))
    }
    fn tuple_variant<V: serde::de::Visitor<'de>>(
        self,
        len: usize,
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        self.0.tuple_variant(len, NoDupVisitor(visitor))
    }
    fn struct_variant<V: serde::de::Visitor<'de>>(
        self,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, A::Error> {
        self.0.struct_variant(fields, NoDupVisitor(visitor))
    }
}

struct CaptureKeySeed<'a, 'de, S> {
    inner: S,
    seen: &'a mut HashSet<Cow<'de, str>>,
}

impl<'de, S: serde::de::DeserializeSeed<'de>> serde::de::DeserializeSeed<'de>
    for CaptureKeySeed<'_, 'de, S>
{
    type Value = S::Value;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        self.inner.deserialize(CaptureKeyDeserializer {
            inner: deserializer,
            seen: self.seen,
        })
    }
}

struct CaptureKeyDeserializer<'a, 'de, D> {
    inner: D,
    seen: &'a mut HashSet<Cow<'de, str>>,
}

impl<'de, D: serde::Deserializer<'de>> serde::Deserializer<'de>
    for CaptureKeyDeserializer<'_, 'de, D>
{
    type Error = D::Error;
    fn deserialize_any<V: serde::de::Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.inner.deserialize_any(CaptureKeyVisitor {
            inner: visitor,
            seen: self.seen,
        })
    }
    fn is_human_readable(&self) -> bool {
        self.inner.is_human_readable()
    }
    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf
        option unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier
        ignored_any
    }
}

struct CaptureKeyVisitor<'a, 'de, V> {
    inner: V,
    seen: &'a mut HashSet<Cow<'de, str>>,
}

impl<'de, V: serde::de::Visitor<'de>> serde::de::Visitor<'de> for CaptureKeyVisitor<'_, 'de, V> {
    type Value = V::Value;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.expecting(f)
    }
    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
        if self.seen.contains(v) {
            return Err(E::custom("duplicate JSON key"));
        }
        self.seen.insert(Cow::Owned(v.to_owned()));
        self.inner.visit_str(v)
    }
    fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
        if !self.seen.insert(Cow::Borrowed(v)) {
            return Err(E::custom("duplicate JSON key"));
        }
        self.inner.visit_borrowed_str(v)
    }
    fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
        if self.seen.contains(v.as_str()) {
            return Err(E::custom("duplicate JSON key"));
        }
        self.seen.insert(Cow::Owned(v.clone()));
        self.inner.visit_string(v)
    }
}

fn from_slice_no_dup<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    let value = T::deserialize(NoDupDeserializer(&mut de))?;
    de.end()?;
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_cache_fails_closed_when_full_with_unexpired_tokens() {
        let cache = ReplayCache::new(2, 2);
        assert!(cache.check_and_record("oidc:t1", 200, 100).unwrap());
        assert!(cache.check_and_record("oidc:t2", 200, 100).unwrap());
        // Full with unexpired tokens -> must fail closed instead of evicting t1!
        let err = cache
            .check_and_record("oidc:t3", 200, 100)
            .expect_err("must fail closed when full with unexpired tokens");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        // t1 must still be rejected as a replay.
        assert!(!cache.check_and_record("oidc:t1", 200, 150).unwrap());
        // Once expired at t=200, new tokens are accepted again.
        assert!(cache.check_and_record("oidc:t3", 300, 200).unwrap());
    }

    #[test]
    fn replay_cache_subject_limit_counts_what_is_left_after_expiry() {
        let cache = ReplayCache::new(10, 2);
        let record = |key: &str, expires_at, now| {
            cache.check_and_record_for_subject("mallory", key, expires_at, now)
        };
        assert!(record("a", 100, 0).unwrap());
        assert!(record("b", 200, 0).unwrap());
        // "a" has expired, "b" has not.
        assert!(record("c", 200, 150).unwrap());
        assert!(record("d", 200, 150).is_err());
    }

    #[test]
    fn replay_cache_drops_expired_entries_behind_long_lived_token() {
        let cache = ReplayCache::new(4, 4);
        assert!(cache.check_and_record("oidc:long", 1_000_000, 100).unwrap());
        // Reusing an expired short-lived ID must not accumulate state behind the long-lived token.
        for i in 0..50u64 {
            let now = 100 + i * 10;
            assert!(cache.check_and_record("oidc:short", now + 5, now).unwrap());
        }
        let inner = cache.inner.lock();
        assert_eq!(inner.seen.len(), 2);
        assert_eq!(inner.by_expiry.len(), 2);
        assert_eq!(inner.per_subject.len(), 2);
    }

    fn test_gateway() -> FederationGateway {
        let mut group_map = BTreeMap::new();
        group_map.insert("eng-analysts".to_string(), "analyst".to_string());
        FederationGateway::new(FederationConfig {
            oidc_secret: Zeroizing::new(vec![0x11; 32]),
            expected_oidc_issuer: "https://idp.example.com".to_string(),
            expected_oidc_audience: "bolt-enterprise".to_string(),
            saml_secret: Zeroizing::new(vec![0x22; 32]),
            expected_saml_issuer: "https://saml.example.com".to_string(),
            expected_saml_audience: "bolt-enterprise".to_string(),
            ldap_ttl_secs: 60,
            default_tenant_id: TenantId(7),
            group_role_map: Some(group_map),
            clock_skew_secs: 5,
            require_explicit_jwt_typ: false,
        })
    }

    fn sign_eddsa_jwt(
        signing_key: &ed25519_dalek::SigningKey,
        kid: Option<&str>,
        claims: &OidcClaims,
    ) -> String {
        use ed25519_dalek::Signer as _;
        let header = JwtHeader {
            alg: "EdDSA".to_string(),
            typ: Some("JWT".to_string()),
            kid: kid.map(str::to_string),
            crit: None,
        };
        let signing_input = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&header).unwrap()),
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(claims).unwrap()),
        );
        let sig = signing_key.sign(signing_input.as_bytes());
        format!("{signing_input}.{}", URL_SAFE_NO_PAD.encode(sig.to_bytes()))
    }

    fn sample_claims(jti: &str) -> OidcClaims {
        OidcClaims {
            iss: "https://idp.example.com".to_string(),
            sub: "alice".to_string(),
            aud: "bolt-enterprise".to_string(),
            exp: 2_000,
            nbf: Some(1_000),
            iat: 1_000,
            groups: vec!["eng-analysts".to_string(), "unmapped".to_string()],
            attributes: BTreeMap::new(),
            tenant_id: None,
            jti: Some(jti.to_string()),
        }
    }

    #[test]
    fn eddsa_oidc_jwt_verifies_rotates_kids_and_rejects_unknown_or_tampered() {
        let sk1 = ed25519_dalek::SigningKey::from_bytes(&[0x31u8; 32]);
        let sk2 = ed25519_dalek::SigningKey::from_bytes(&[0x42u8; 32]);
        let sk_unknown = ed25519_dalek::SigningKey::from_bytes(&[0x53u8; 32]);

        let gw = test_gateway()
            .with_eddsa_jwk("kid-v1", sk1.verifying_key().to_bytes())
            .with_eddsa_jwk("kid-v2", sk2.verifying_key().to_bytes());

        // Valid EdDSA JWT with kid-v1 and group->role exchange.
        let tok1 = sign_eddsa_jwt(&sk1, Some("kid-v1"), &sample_claims("jti-1"));
        let session = gw
            .exchange_oidc_token(&tok1, QueryId(1), 1_500)
            .expect("valid EdDSA token with kid-v1");
        assert_eq!(session.user, "alice");
        assert_eq!(session.roles, vec!["analyst".to_string()]);
        assert_eq!(session.tenant_id, TenantId(7));

        // Replay of jti-1 is rejected.
        assert!(matches!(
            gw.verify_oidc_jwt(&tok1, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Key rotation: kid-v2 verifies cleanly on the same gateway.
        let tok2 = sign_eddsa_jwt(&sk2, Some("kid-v2"), &sample_claims("jti-2"));
        let claims2 = gw
            .verify_oidc_jwt(&tok2, 1_500)
            .expect("valid EdDSA token with kid-v2");
        assert_eq!(claims2.sub, "alice");

        // Unknown kid is rejected.
        let tok_unknown = sign_eddsa_jwt(&sk_unknown, Some("kid-v3"), &sample_claims("jti-3"));
        assert!(matches!(
            gw.verify_oidc_jwt(&tok_unknown, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Missing kid is rejected.
        let tok_no_kid = sign_eddsa_jwt(&sk1, None, &sample_claims("jti-4"));
        assert!(matches!(
            gw.verify_oidc_jwt(&tok_no_kid, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Tampered signature is rejected.
        let mut parts: Vec<&str> = tok2.split('.').collect();
        let mut sig_bytes = URL_SAFE_NO_PAD.decode(parts[2]).unwrap();
        sig_bytes[0] ^= 0xff;
        let bad_sig = URL_SAFE_NO_PAD.encode(sig_bytes);
        parts[2] = &bad_sig;
        let tampered = parts.join(".");
        assert!(matches!(
            gw.verify_oidc_jwt(&tampered, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn jwt_and_saml_reject_oversized_inputs_and_crit_header() {
        let gw = test_gateway();

        let huge_jwt = format!("a.b.{}", "c".repeat(MAX_JWT_LEN));
        assert!(matches!(
            gw.verify_oidc_jwt(&huge_jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let claims = sample_claims("jti-crit");
        let payload_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).unwrap());
        let huge_sig = format!(
            "{}.{}.{}",
            URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#),
            payload_b64,
            "A".repeat(MAX_SIG_B64_LEN + 1)
        );
        assert!(matches!(
            gw.verify_oidc_jwt(&huge_sig, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        for crit_hdr in [
            r#"{"alg":"HS256","typ":"JWT","crit":["custom"]}"#,
            r#"{"alg":"HS256","typ":"JWT","crit":[]}"#,
        ] {
            let hdr_b64 = URL_SAFE_NO_PAD.encode(crit_hdr.as_bytes());
            let input = format!("{hdr_b64}.{payload_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            let tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
            assert!(matches!(
                gw.verify_oidc_jwt(&tok, 1_500),
                Err(BoltError::SecurityViolation(_))
            ));
        }

        let saml = SamlAssertion {
            issuer: "https://saml.example.com".to_string(),
            subject: "alice".to_string(),
            audience: "bolt-enterprise".to_string(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec![],
            signature_b64: "A".repeat(MAX_SIG_B64_LEN + 1),
            tenant_id: None,
            assertion_id: None,
        };
        assert!(matches!(
            gw.verify_saml_assertion(&saml, QueryId(1), 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn oidc_jwt_rejects_excessive_lifetime_and_u64_max_exp() {
        let gw = test_gateway();
        let now = 1_500u64;

        let make_tok = |exp: u64, jti: &str| {
            let claims = OidcClaims {
                exp,
                ..sample_claims(jti)
            };
            gw.sign_oidc_jwt(&claims).expect("sign jwt")
        };

        // exp == u64::MAX must be rejected so a ReplayCache slot can never be pinned forever.
        let forever_tok = make_tok(u64::MAX, "jti-forever");
        let err = gw
            .verify_oidc_jwt(&forever_tok, now)
            .expect_err("u64::MAX exp must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("lifetime"));

        // One second over DEFAULT_MAX_TOKEN_LIFETIME_SECS is rejected.
        let over_cap = make_tok(now + DEFAULT_MAX_TOKEN_LIFETIME_SECS + 1, "jti-over");
        assert!(matches!(
            gw.verify_oidc_jwt(&over_cap, now),
            Err(BoltError::SecurityViolation(_))
        ));

        // Exactly at DEFAULT_MAX_TOKEN_LIFETIME_SECS is accepted.
        let at_cap = make_tok(now + DEFAULT_MAX_TOKEN_LIFETIME_SECS, "jti-exact");
        assert!(gw.verify_oidc_jwt(&at_cap, now).is_ok());

        // Custom cap via builder overrides the default.
        let strict_gw = test_gateway().with_max_token_lifetime_secs(600);
        assert!(matches!(
            strict_gw.verify_oidc_jwt(&make_tok(now + 601, "jti-s1"), now),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(strict_gw
            .verify_oidc_jwt(&make_tok(now + 600, "jti-s2"), now)
            .is_ok());
    }

    #[test]
    fn saml_assertion_rejects_excessive_lifetime_and_u64_max_expiry() {
        let gw = test_gateway();
        let now = 1_500u64;

        let make_saml = |not_on_or_after: u64, aid: &str| {
            let mut a = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: "alice".to_string(),
                audience: "bolt-enterprise".to_string(),
                not_before: 1_000,
                not_on_or_after,
                attributes: BTreeMap::new(),
                groups: vec!["eng-analysts".to_string()],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: Some(aid.to_string()),
            };
            gw.sign_saml_assertion(&mut a).expect("sign saml");
            a
        };

        let forever = make_saml(u64::MAX, "aid-forever");
        let err = gw
            .verify_saml_assertion(&forever, QueryId(1), now)
            .expect_err("u64::MAX not_on_or_after must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("lifetime"));

        let over_cap = make_saml(now + DEFAULT_MAX_TOKEN_LIFETIME_SECS + 1, "aid-over");
        assert!(matches!(
            gw.verify_saml_assertion(&over_cap, QueryId(2), now),
            Err(BoltError::SecurityViolation(_))
        ));

        let at_cap = make_saml(now + DEFAULT_MAX_TOKEN_LIFETIME_SECS, "aid-exact");
        assert!(gw.verify_saml_assertion(&at_cap, QueryId(3), now).is_ok());
    }

    #[test]
    fn jwks_cache_handles_eddsa_hmac_rollover_ttl_expiry_and_capacity_bound() {
        let mut cache = JwksCache::new(60, 2);
        assert!(cache.is_empty());

        cache.insert("k1", JwkKey::EdDsa([0x01; 32]), 100);
        cache.insert(
            "k2",
            JwkKey::HmacSha256(Zeroizing::new(b"top-secret-hmac-key-bytes-32!!!!".to_vec())),
            110,
        );
        assert_eq!(cache.len(), 2);

        // Debug must redact HMAC secrets.
        let dbg = format!("{:?}", cache.get("k2", 110).expect("k2 present"));
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("top-secret-hmac"));

        // Rollover refreshes k1 without evicting k2.
        cache.insert("k1", JwkKey::EdDsa([0xAA; 32]), 120);
        assert_eq!(cache.len(), 2);
        assert!(matches!(cache.get("k1", 179), Some(JwkKey::EdDsa(b)) if *b == [0xAA; 32]));
        assert!(cache.get("k1", 180).is_none());
        assert!(cache.get("k2", 169).is_some());
        assert!(cache.get("k2", 170).is_none());

        // Inserting k3 at t=125 when full with live entries evicts the oldest live entry (k2,
        // since k1 was refreshed at t=120).
        cache.insert("k3", JwkKey::EdDsa([0x03; 32]), 125);
        assert_eq!(cache.len(), 2);
        assert!(cache.get("k2", 125).is_none());
        assert!(cache.get("k1", 125).is_some());
        assert!(cache.get("k3", 125).is_some());

        // Expired entries are pruned before evicting live entries.
        cache.insert("k4", JwkKey::EdDsa([0x04; 32]), 182);
        assert_eq!(cache.len(), 2);
        assert!(cache.get("k1", 182).is_none());
        assert!(cache.get("k3", 182).is_some());
        assert!(cache.get("k4", 182).is_some());

        assert_eq!(cache.prune_expired(186), 1); // k3 expired at 185, k4 expires at 242
        assert_eq!(cache.len(), 1);
        assert!(cache.remove("k4").is_some());
        assert!(cache.is_empty());

        // Zero TTL / zero capacity do not retain entries.
        let mut zero_ttl = JwksCache::new(0, 4);
        zero_ttl.insert("k", JwkKey::EdDsa([0; 32]), 10);
        assert!(zero_ttl.is_empty());
        let mut zero_cap = JwksCache::new(60, 0);
        zero_cap.insert("k", JwkKey::EdDsa([0; 32]), 10);
        assert!(zero_cap.is_empty());
    }

    #[test]
    fn jwt_rejects_duplicate_json_keys_in_header_and_claims() {
        let gw = test_gateway();
        let claims = sample_claims("jti-dup-hdr");
        let payload_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&claims).unwrap());

        let sign_raw = |h_json: &str, p_b64: &str| {
            let h_b64 = URL_SAFE_NO_PAD.encode(h_json.as_bytes());
            let input = format!("{h_b64}.{p_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig))
        };

        // Duplicate `alg` header (including unicode-escaped key collision) must fail closed.
        for bad_hdr in [
            r#"{"alg":"RS256","alg":"HS256"}"#,
            r#"{"alg":"RS256","\u0061lg":"HS256"}"#,
        ] {
            let err = gw
                .verify_oidc_jwt(&sign_raw(bad_hdr, &payload_b64), 1_500)
                .expect_err("duplicate header key must be rejected");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("duplicate JSON key"));
        }

        // Duplicate top-level claim key and nested attribute key must fail closed.
        let valid_hdr_b64 = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
        let sign_raw_claims = |p_json: &str| {
            let p_b64 = URL_SAFE_NO_PAD.encode(p_json.as_bytes());
            let input = format!("{valid_hdr_b64}.{p_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig))
        };
        for bad_claims in [
            r#"{"iss":"https://idp.example.com","sub":"bob","sub":"alice","aud":"bolt-enterprise","exp":2000,"nbf":1000,"iat":1000,"groups":[],"attributes":{}}"#,
            r#"{"iss":"https://idp.example.com","sub":"alice","aud":"bolt-enterprise","exp":2000,"nbf":1000,"iat":1000,"groups":[],"attributes":{"role":"viewer","role":"admin"}}"#,
            r#"{"iss":"https://idp.example.com","sub":"alice","aud":"bolt-enterprise","exp":2000,"nbf":1000,"iat":1000,"groups":[],"attributes":{"role":"viewer","\u0072ole":"admin"}}"#,
            r#"{"iss":"https://idp.example.com","sub":"alice","aud":"bolt-enterprise","exp":2000,"nbf":1000,"iat":1000,"groups":[],"attributes":{},"extra":[{"k":1,"\u006b":2}]}"#,
        ] {
            let err = gw
                .verify_oidc_jwt(&sign_raw_claims(bad_claims), 1_500)
                .expect_err("duplicate claims key must be rejected");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("duplicate JSON key"));
        }

        // Single-pass helper also checks nested maps, arrays of maps, and accepts distinct escaped keys.
        let ok: BTreeMap<String, Vec<BTreeMap<String, u64>>> =
            from_slice_no_dup(br#"{"items":[{"\u0061":1,"b":2},{"a":3,"b":4}]}"#)
                .expect("distinct keys across sibling maps must succeed");
        assert_eq!(ok["items"].len(), 2);
        assert_eq!(ok["items"][0]["a"], 1);
        let dup_nested: Result<BTreeMap<String, Vec<BTreeMap<String, u64>>>, _> =
            from_slice_no_dup(br#"{"items":[{"a":1},{"x":1,"\u0078":2}]}"#);
        assert!(dup_nested
            .unwrap_err()
            .to_string()
            .contains("duplicate JSON key"));
        let trailing: Result<BTreeMap<String, u64>, _> = from_slice_no_dup(br#"{"a":1} junk"#);
        assert!(trailing.is_err());
    }

    #[test]
    fn gateway_uses_ttl_bounded_jwks_cache_for_eddsa_rollover() {
        let sk_roll = ed25519_dalek::SigningKey::from_bytes(&[0x71u8; 32]);
        let gw = test_gateway().with_jwks_cache(JwksCache::new(60, 4));
        gw.with_jwks_cache_mut(|c| {
            c.insert(
                "kid-roll",
                JwkKey::EdDsa(sk_roll.verifying_key().to_bytes()),
                1_490,
            );
        });

        let tok_ok = sign_eddsa_jwt(&sk_roll, Some("kid-roll"), &sample_claims("jti-roll-1"));
        assert!(gw.verify_oidc_jwt(&tok_ok, 1_549).is_ok());

        // Expired at t = 1_490 + 60 = 1_550 -> rejected fail-closed.
        let tok_exp = sign_eddsa_jwt(&sk_roll, Some("kid-roll"), &sample_claims("jti-roll-2"));
        assert!(matches!(
            gw.verify_oidc_jwt(&tok_exp, 1_550),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn ldap_cache_prunes_expired_entries_before_evicting_live_entries() {
        let mut cache = LdapGroupCache::with_capacity(60, 2);
        cache.set_user_groups("old", vec!["g1".into()]);
        cache.set_user_groups("live", vec!["g2".into()]);
        cache.set_user_groups("new", vec!["g3".into()]);

        // "old" cached at t=100 (expires 160), "live" cached at t=140 (expires 200).
        cache.resolve_groups("old", 100);
        cache.resolve_groups("live", 140);
        // Inserting "new" at t=165 must prune expired "old", NOT evict "live".
        cache.resolve_groups("new", 165);
        assert_eq!(cache.cached_len(), 2);
        assert!(!cache.is_cached("old", 165));
        assert!(cache.is_cached("live", 165));
        assert!(cache.is_cached("new", 165));
    }

    #[test]
    fn empty_expected_issuer_or_audience_fails_closed() {
        let gw = FederationGateway::new(FederationConfig {
            oidc_secret: Zeroizing::new(vec![0x11; 32]),
            expected_oidc_issuer: String::new(),
            expected_oidc_audience: String::new(),
            saml_secret: Zeroizing::new(vec![0x22; 32]),
            expected_saml_issuer: String::new(),
            expected_saml_audience: String::new(),
            ldap_ttl_secs: 60,
            default_tenant_id: TenantId(1),
            group_role_map: None,
            clock_skew_secs: 0,
            require_explicit_jwt_typ: false,
        });

        let claims = OidcClaims {
            iss: String::new(),
            sub: "alice".to_string(),
            aud: String::new(),
            exp: 2_000,
            nbf: Some(1_000),
            iat: 1_000,
            groups: vec![],
            attributes: BTreeMap::new(),
            tenant_id: None,
            jti: None,
        };
        let jwt = gw.sign_oidc_jwt(&claims).unwrap();
        assert!(matches!(
            gw.verify_oidc_jwt(&jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let mut saml = SamlAssertion {
            issuer: String::new(),
            subject: "alice".to_string(),
            audience: String::new(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec![],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: None,
        };
        gw.sign_saml_assertion(&mut saml).unwrap();
        assert!(matches!(
            gw.verify_saml_assertion(&saml, QueryId(1), 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn clock_skew_above_max_rejected_without_pinning_replay_cache() {
        let bad_store = Arc::new(ReplayCache::new(64, 64));
        let gw = FederationGateway::new(FederationConfig {
            oidc_secret: Zeroizing::new(vec![0x11; 32]),
            expected_oidc_issuer: "https://idp.example.com".into(),
            expected_oidc_audience: "bolt".into(),
            saml_secret: Zeroizing::new(vec![0x22; 32]),
            expected_saml_issuer: "https://saml.example.com".into(),
            expected_saml_audience: "bolt".into(),
            ldap_ttl_secs: 60,
            default_tenant_id: TenantId(1),
            group_role_map: None,
            clock_skew_secs: u64::MAX,
            require_explicit_jwt_typ: false,
        })
        .with_replay_store(Arc::clone(&bad_store) as Arc<dyn ReplayStore>);

        let claims = OidcClaims {
            iss: "https://idp.example.com".into(),
            sub: "alice".into(),
            aud: "bolt".into(),
            exp: 2_000,
            nbf: Some(1_000),
            iat: 1_000,
            groups: vec![],
            attributes: BTreeMap::new(),
            tenant_id: None,
            jti: Some("jti-pin".into()),
        };
        let jwt = gw.sign_oidc_jwt(&claims).unwrap();
        assert!(matches!(
            gw.verify_oidc_jwt(&jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let mut saml = SamlAssertion {
            issuer: "https://saml.example.com".into(),
            subject: "alice".into(),
            audience: "bolt".into(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec![],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: Some("aid-pin".into()),
        };
        gw.sign_saml_assertion(&mut saml).unwrap();
        assert!(matches!(
            gw.verify_saml_assertion(&saml, QueryId(1), 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(bad_store.inner.lock().seen.is_empty());

        // At MAX_CLOCK_SKEW_SECS, tokens succeed and expire cleanly from ReplayCache.
        let ok_store = Arc::new(ReplayCache::new(64, 64));
        let ok_gw = FederationGateway::new(FederationConfig {
            clock_skew_secs: MAX_CLOCK_SKEW_SECS,
            ..gw.config.clone()
        })
        .with_replay_store(Arc::clone(&ok_store) as Arc<dyn ReplayStore>);
        ok_gw
            .verify_oidc_jwt(&jwt, 1_500)
            .expect("valid at max skew");
        assert!(matches!(
            ok_gw.verify_oidc_jwt(&jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(ok_store
            .check_and_record(
                &replay_cache_key("oidc", &claims.iss, "jti-pin"),
                2_000 + MAX_CLOCK_SKEW_SECS,
                2_000 + MAX_CLOCK_SKEW_SECS,
            )
            .expect("slot expires after exp + MAX_CLOCK_SKEW_SECS"));
    }

    #[test]
    fn replay_cache_keys_length_prefix_issuer_without_collision() {
        let k1 = replay_cache_key("oidc", "a:b", "c");
        let k2 = replay_cache_key("oidc", "a", "b:c");
        assert_eq!(k1, "oidc:3:a:b:c");
        assert_eq!(k2, "oidc:1:a:b:c");
        assert_ne!(k1, k2);

        let s1 = replay_cache_key("saml", "https://idp1:8443", "id-1");
        let s2 = replay_cache_key("saml", "https://idp1", "8443:id-1");
        assert_ne!(s1, s2);

        let cache = ReplayCache::new(4, 4);
        assert!(cache.check_and_record(&k1, 2_000, 1_000).unwrap());
        assert!(cache
            .check_and_record(&k2, 2_000, 1_000)
            .expect("distinct issuer with same concatenated string must not collide"));
    }

    #[test]
    fn jwt_rejects_crit_null_header() {
        let gw = test_gateway();
        let payload_b64 =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-crit-null")).unwrap());
        let hdr_b64 = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT","crit":null}"#);
        let input = format!("{hdr_b64}.{payload_b64}");
        let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
        let tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
        let err = gw
            .verify_oidc_jwt(&tok, 1_500)
            .expect_err("crit: null must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("crit"));
    }

    #[test]
    fn jwt_and_saml_reject_ascii_control_chars_in_kid_and_subject() {
        let sk = ed25519_dalek::SigningKey::from_bytes(&[0x31u8; 32]);
        let gw = test_gateway().with_eddsa_jwk("kid\nbad", sk.verifying_key().to_bytes());

        for bad in ["alice\r\nbob", "alice\0", "alice\x1f", "alice\x7f", "a\tb"] {
            let mut claims = sample_claims("jti-ctrl");
            claims.sub = bad.to_string();
            let jwt = gw.sign_oidc_jwt(&claims).unwrap();
            assert!(
                matches!(
                    gw.verify_oidc_jwt(&jwt, 1_500),
                    Err(BoltError::SecurityViolation(_))
                ),
                "expected JWT sub rejection for {bad:?}"
            );

            let mut saml = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: bad.to_string(),
                audience: "bolt-enterprise".to_string(),
                not_before: 1_000,
                not_on_or_after: 2_000,
                attributes: BTreeMap::new(),
                groups: vec![],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: None,
            };
            gw.sign_saml_assertion(&mut saml).unwrap();
            assert!(
                matches!(
                    gw.verify_saml_assertion(&saml, QueryId(1), 1_500),
                    Err(BoltError::SecurityViolation(_))
                ),
                "expected SAML subject rejection for {bad:?}"
            );
        }

        let bad_kid_jwt = sign_eddsa_jwt(&sk, Some("kid\nbad"), &sample_claims("jti-bad-kid"));
        let err = gw
            .verify_oidc_jwt(&bad_kid_jwt, 1_500)
            .expect_err("control char in kid must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("kid"));
    }

    #[test]
    fn saml_canonical_signing_bytes_enforces_size_cap() {
        let mut attrs = BTreeMap::new();
        attrs.insert("blob".to_string(), "x".repeat(MAX_SAML_PAYLOAD_BYTES + 1));
        let saml = SamlAssertion {
            issuer: "https://saml.example.com".to_string(),
            subject: "alice".to_string(),
            audience: "bolt-enterprise".to_string(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: attrs,
            groups: vec![],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: None,
        };
        let err = saml
            .canonical_signing_bytes()
            .expect_err("oversized SAML payload must fail");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
    }

    #[test]
    fn shared_replay_store_blocks_cross_node_jwt_and_saml_replay() {
        let shared: Arc<dyn ReplayStore> = Arc::new(ReplayCache::new(64, 64));
        let node_a = test_gateway().with_replay_store(Arc::clone(&shared));
        let node_b = test_gateway().with_replay_store(Arc::clone(&shared));

        let jwt = node_a
            .sign_oidc_jwt(&sample_claims("jti-cross-node"))
            .unwrap();
        node_a
            .verify_oidc_jwt(&jwt, 1_500)
            .expect("first node accepts JWT");
        assert!(matches!(
            node_b.verify_oidc_jwt(&jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let mut saml = SamlAssertion {
            issuer: "https://saml.example.com".to_string(),
            subject: "alice".to_string(),
            audience: "bolt-enterprise".to_string(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec!["eng-analysts".to_string()],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: Some("aid-cross-node".to_string()),
        };
        node_a.sign_saml_assertion(&mut saml).unwrap();
        node_a
            .verify_saml_assertion(&saml, QueryId(1), 1_500)
            .expect("first node accepts SAML");
        assert!(matches!(
            node_b.verify_saml_assertion(&saml, QueryId(2), 1_500),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn require_explicit_jwt_typ_controls_missing_typ_header() {
        let base_cfg = test_gateway().config;
        let permissive_gw =
            FederationGateway::new(base_cfg.clone().with_require_explicit_jwt_typ(false));
        let strict_gw = FederationGateway::new(base_cfg.with_require_explicit_jwt_typ(true));

        let payload_b64 =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-no-typ")).unwrap());
        let hdr_b64 = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256"}"#);
        let input = format!("{hdr_b64}.{payload_b64}");
        let sig = hmac_sha256(&permissive_gw.config.oidc_secret, input.as_bytes()).unwrap();
        let tok_without_typ = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));

        permissive_gw
            .verify_oidc_jwt(&tok_without_typ, 1_500)
            .expect("default allows omitted typ");
        assert!(matches!(
            strict_gw.verify_oidc_jwt(&tok_without_typ, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let tok_with_typ = strict_gw
            .sign_oidc_jwt(&sample_claims("jti-with-typ"))
            .unwrap();
        strict_gw
            .verify_oidc_jwt(&tok_with_typ, 1_500)
            .expect("strict mode accepts explicit typ: JWT");
    }

    #[test]
    fn federation_rejects_unicode_c1_control_characters_in_kid_and_subject() {
        let gw = test_gateway();
        // U+0085 (NEXT LINE) and U+009B (CSI) are C1 controls outside 0x00..=0x1F / 0x7F.
        for ctrl in ["\u{0085}", "\u{009b}"] {
            let sub_claims = OidcClaims {
                sub: format!("alice{ctrl}admin"),
                ..sample_claims("jti-c1-sub")
            };
            let sub_tok = gw.sign_oidc_jwt(&sub_claims).unwrap();
            assert!(matches!(
                gw.verify_oidc_jwt(&sub_tok, 1_500),
                Err(BoltError::SecurityViolation(_))
            ));

            let payload_b64 =
                URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-c1-kid")).unwrap());
            let hdr_json = serde_json::json!({
                "alg": "HS256",
                "typ": "JWT",
                "kid": format!("k{ctrl}1")
            });
            let hdr_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&hdr_json).unwrap());
            let input = format!("{hdr_b64}.{payload_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            let kid_tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
            assert!(matches!(
                gw.verify_oidc_jwt(&kid_tok, 1_500),
                Err(BoltError::SecurityViolation(_))
            ));

            let mut saml = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: format!("alice{ctrl}admin"),
                audience: "bolt-enterprise".to_string(),
                not_before: 1_000,
                not_on_or_after: 2_000,
                attributes: BTreeMap::new(),
                groups: vec!["eng-analysts".to_string()],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: Some("aid-c1-sub".to_string()),
            };
            gw.sign_saml_assertion(&mut saml).unwrap();
            assert!(matches!(
                gw.verify_saml_assertion(&saml, QueryId(1), 1_500),
                Err(BoltError::SecurityViolation(_))
            ));
        }
    }

    #[test]
    fn max_token_lifetime_override_cannot_pin_replay_cache_at_u64_max() {
        let mut cfg = test_gateway().config;
        cfg.clock_skew_secs = 60;
        let gw = FederationGateway::new(cfg).with_max_token_lifetime_secs(u64::MAX);
        let now = 1_500u64;

        for exp in [u64::MAX, u64::MAX - 60, u64::MAX - 30] {
            let claims = OidcClaims {
                exp,
                ..sample_claims("jti-pin")
            };
            let tok = gw.sign_oidc_jwt(&claims).unwrap();
            let err = gw
                .verify_oidc_jwt(&tok, now)
                .expect_err("exp + skew saturating to u64::MAX must be rejected");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("lifetime"));

            let mut saml = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: "alice".to_string(),
                audience: "bolt-enterprise".to_string(),
                not_before: 1_000,
                not_on_or_after: exp,
                attributes: BTreeMap::new(),
                groups: vec!["eng-analysts".to_string()],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: Some("aid-pin".to_string()),
            };
            gw.sign_saml_assertion(&mut saml).unwrap();
            let err = gw
                .verify_saml_assertion(&saml, QueryId(1), now)
                .expect_err("SAML not_on_or_after + skew saturating to u64::MAX must be rejected");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("lifetime"));
        }
    }

    #[test]
    fn full_replay_cache_frees_entries_expiring_out_of_insertion_order() {
        let cache = ReplayCache::new(2, 2);
        assert!(cache.check_and_record("k1", 300, 50).unwrap());
        assert!(cache.check_and_record("k2", 100, 50).unwrap());
        assert!(cache.check_and_record("k3", 400, 99).is_err());
        // k2 was inserted last but expires first; only its slot is freed.
        assert!(cache.check_and_record("k3", 400, 100).unwrap());
        assert!(cache.check_and_record("k4", 400, 150).is_err());
        assert!(!cache.check_and_record("k1", 300, 150).unwrap());
    }

    #[test]
    fn oidc_and_saml_reject_control_chars_in_jti_and_assertion_id() {
        let gw = test_gateway();
        let claims = sample_claims("jti\nforged");
        let tok = gw.sign_oidc_jwt(&claims).unwrap();
        let err = gw
            .verify_oidc_jwt(&tok, 1_500)
            .expect_err("OIDC jti with control char must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("jti"));

        let mut saml = SamlAssertion {
            issuer: "https://saml.example.com".to_string(),
            subject: "alice".to_string(),
            audience: "bolt-enterprise".to_string(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::new(),
            groups: vec!["eng-analysts".to_string()],
            signature_b64: String::new(),
            tenant_id: None,
            assertion_id: Some("aid\r\nforged".to_string()),
        };
        gw.sign_saml_assertion(&mut saml).unwrap();
        let err = gw
            .verify_saml_assertion(&saml, QueryId(1), 1_500)
            .expect_err("SAML assertion_id with control char must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("assertion_id"));
    }

    #[test]
    fn jwt_header_rejects_explicit_null_typ() {
        let header_json = r#"{"alg":"EdDSA","typ":null}"#;
        let err = serde_json::from_str::<JwtHeader>(header_json)
            .expect_err("explicit null typ in JwtHeader must be rejected");
        assert!(err.to_string().contains("invalid type"));

        let absent: JwtHeader =
            serde_json::from_str(r#"{"alg":"EdDSA"}"#).expect("absent typ allowed");
        assert_eq!(absent.typ, None);

        let present: JwtHeader =
            serde_json::from_str(r#"{"alg":"EdDSA","typ":"JWT"}"#).expect("string typ allowed");
        assert_eq!(present.typ.as_deref(), Some("JWT"));
    }

    #[test]
    fn eddsa_and_jwt_validation_edge_cases_and_debug_redaction() {
        // Debug impls cover JwkKey::EdDsa, ReplayCache, and FederationGateway.
        let ed_dbg = format!("{:?}", JwkKey::EdDsa([0x42; 32]));
        assert!(ed_dbg.contains("EdDsa"));
        let rc_dbg = format!("{:?}", ReplayCache::new(8, 4));
        assert!(rc_dbg.contains("ReplayCache"));

        // Invalid Ed25519 verifying key bytes (non-canonical / off-curve) and bad signature length.
        let bad_point = [0xffu8; 32];
        let sk = ed25519_dalek::SigningKey::from_bytes(&[0x31u8; 32]);
        let gw = test_gateway()
            .with_eddsa_jwk("bad-key", bad_point)
            .with_eddsa_jwk("good-key", sk.verifying_key().to_bytes());
        let gw_dbg = format!("{gw:?}");
        assert!(gw_dbg.contains("FederationGateway"));
        assert!(!gw_dbg.contains(&format!("{:?}", gw.config.oidc_secret)));

        let tok_bad_key = sign_eddsa_jwt(&sk, Some("bad-key"), &sample_claims("jti-bk"));
        assert!(matches!(
            gw.verify_oidc_jwt(&tok_bad_key, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let hdr_b64 = URL_SAFE_NO_PAD.encode(br#"{"alg":"EdDSA","typ":"JWT","kid":"good-key"}"#);
        let payload_b64 =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-sl")).unwrap());
        let short_sig_tok = format!(
            "{hdr_b64}.{payload_b64}.{}",
            URL_SAFE_NO_PAD.encode([1, 2, 3])
        );
        assert!(matches!(
            gw.verify_oidc_jwt(&short_sig_tok, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Invalid base64 payload after valid HS256 signature.
        let hs_hdr = URL_SAFE_NO_PAD.encode(br#"{"alg":"HS256","typ":"JWT"}"#);
        let bad_payload = "!!!";
        let input = format!("{hs_hdr}.{bad_payload}");
        let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
        let bad_payload_tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
        assert!(matches!(
            gw.verify_oidc_jwt(&bad_payload_tok, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // iat >= exp and not-yet-valid nbf.
        let mut inverted = sample_claims("jti-inv");
        inverted.iat = 2_000;
        inverted.exp = 2_000;
        let inv_tok = gw.sign_oidc_jwt(&inverted).unwrap();
        assert!(matches!(
            gw.verify_oidc_jwt(&inv_tok, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        let mut future_nbf = sample_claims("jti-nbf");
        future_nbf.nbf = Some(1_600);
        let nbf_tok = gw.sign_oidc_jwt(&future_nbf).unwrap();
        assert!(matches!(
            gw.verify_oidc_jwt(&nbf_tok, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Custom ReplayStore exercises default check_and_record_for_subject delegation.
        #[derive(Debug)]
        struct AlwaysOkStore;
        impl ReplayStore for AlwaysOkStore {
            fn check_and_record(&self, _key: &str, _exp: u64, _now: u64) -> BoltResult<bool> {
                Ok(true)
            }
        }
        let custom_gw = test_gateway().with_replay_store(Arc::new(AlwaysOkStore));
        let tok = custom_gw
            .sign_oidc_jwt(&sample_claims("jti-custom"))
            .unwrap();
        custom_gw.verify_oidc_jwt(&tok, 1_500).expect("first");
        custom_gw.verify_oidc_jwt(&tok, 1_500).expect("delegates");
    }

    #[test]
    fn no_dup_deserializer_handles_composite_types_and_enums() {
        #[derive(Debug, PartialEq, Deserialize)]
        struct Wrapper(u16);

        #[derive(Debug, PartialEq, Deserialize)]
        enum Variant {
            Unit,
            Newtype(i32),
            Tuple(bool, u8),
            Struct { flag: bool, count: i64 },
        }

        #[derive(Debug, PartialEq, Deserialize)]
        struct Sample {
            b: bool,
            i: i64,
            u: u32,
            f: f64,
            unit: (),
            wrap: Wrapper,
            tup: (i8, i16),
            opt: Option<u64>,
            list: Vec<Variant>,
        }

        let json = br#"{
            "b": true, "i": -42, "u": 7, "f": 1.5,
            "unit": null, "wrap": 12, "tup": [-1, 20], "opt": 99,
            "list": [
                "Unit",
                {"Newtype": -5},
                {"Tuple": [false, 3]},
                {"Struct": {"flag": true, "count": 100}}
            ]
        }"#;
        let parsed: Sample = from_slice_no_dup(json).expect("valid composite json");
        assert!(parsed.b);
        assert_eq!(parsed.i, -42);
        assert_eq!(parsed.wrap, Wrapper(12));
        assert_eq!(parsed.list.len(), 4);

        let dup_enum = br#"{"Struct": {"flag": true, "flag": false, "count": 1}}"#;
        let err = from_slice_no_dup::<Variant>(dup_enum).expect_err("dup key in struct variant");
        assert!(err.to_string().contains("duplicate JSON key"));

        let val: serde_json::Value =
            from_slice_no_dup(br#"{"a": 1, "b": [true, null, 2.5, "x"]}"#).expect("dynamic value");
        assert_eq!(val["a"], 1);
        assert!(from_slice_no_dup::<serde_json::Value>(br#"{"a": 1, "a": 2}"#).is_err());
    }

    #[test]
    fn hs256_jwt_rejects_blank_kid_and_allows_absent_kid() {
        let gw = test_gateway();

        // Omitted kid still verifies against oidc_secret.
        let tok_absent = gw
            .sign_oidc_jwt(&sample_claims("jti-kid-absent"))
            .expect("sign hs256 without kid");
        assert_eq!(
            gw.verify_oidc_jwt(&tok_absent, 1_500)
                .expect("absent kid should succeed")
                .sub,
            "alice"
        );

        // Present-but-blank kid must fail closed instead of falling back to oidc_secret.
        for (idx, blank_kid) in ["", "   "].iter().enumerate() {
            let hdr_json = serde_json::json!({
                "alg": "HS256",
                "typ": "JWT",
                "kid": blank_kid,
            });
            let hdr_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&hdr_json).unwrap());
            let payload_b64 = URL_SAFE_NO_PAD.encode(
                serde_json::to_vec(&sample_claims(&format!("jti-kid-blank-{idx}"))).unwrap(),
            );
            let input = format!("{hdr_b64}.{payload_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            let tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
            let err = gw
                .verify_oidc_jwt(&tok, 1_500)
                .expect_err("blank kid must be rejected");
            assert!(
                matches!(err, BoltError::SecurityViolation(_)),
                "expected SecurityViolation for kid={blank_kid:?}, got {err:?}"
            );
        }
    }

    #[test]
    fn replay_cache_skips_already_expired_entries() {
        let cache = ReplayCache::new(1, 1);
        assert!(cache.check_and_record("expired-eq", 100, 100).unwrap());
        assert!(cache.inner.lock().seen.is_empty());
        assert!(cache.check_and_record("expired-lt", 99, 100).unwrap());
        assert!(cache.inner.lock().seen.is_empty());
        // Even if the next call observes a slightly earlier clock, capacity stays free.
        assert!(cache.check_and_record("live", 200, 99).unwrap());
        assert!(!cache.check_and_record("live", 200, 99).unwrap());
    }

    #[test]
    fn hs256_jwt_kid_lookup_matches_registered_whitespace_exactly() {
        let padded_secret = b"padded-kid-secret-0123456789abcdef".to_vec();
        let trimmed_secret = b"trimmed-kid-secret-0123456789abcde".to_vec();
        let gw = test_gateway();
        gw.with_jwks_cache_mut(|cache| {
            cache.insert(
                " k1 ",
                JwkKey::HmacSha256(padded_secret.clone().into()),
                1_000,
            );
            cache.insert("k1", JwkKey::HmacSha256(trimmed_secret.into()), 1_000);
        });
        let hdr_json = serde_json::json!({
            "alg": "HS256",
            "typ": "JWT",
            "kid": " k1 ",
        });
        let hdr_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&hdr_json).unwrap());
        let payload_b64 =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-kid-pad")).unwrap());
        let input = format!("{hdr_b64}.{payload_b64}");
        let sig = hmac_sha256(&padded_secret, input.as_bytes()).unwrap();
        let tok = format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig));
        assert_eq!(
            gw.verify_oidc_jwt(&tok, 1_500)
                .expect("exact padded kid must verify against its registered key")
                .sub,
            "alice"
        );
    }

    #[test]
    fn jwt_and_saml_reject_control_char_and_blank_replay_ids() {
        let gw = test_gateway();
        for bad_jti in ["", "   ", "\rjti-1", "jti-1\n", "jti\x00x"] {
            let mut c = sample_claims(bad_jti);
            c.jti = Some(bad_jti.to_string());
            let tok = gw.sign_oidc_jwt(&c).unwrap();
            assert!(
                matches!(
                    gw.verify_oidc_jwt(&tok, 1_500),
                    Err(BoltError::SecurityViolation(_))
                ),
                "expected reject for jti={bad_jti:?}"
            );
        }

        // Valid padded jti is trimmed and normalized in returned claims.
        let mut padded = sample_claims(" jti-trim ");
        padded.jti = Some(" jti-trim ".to_string());
        let tok = gw.sign_oidc_jwt(&padded).unwrap();
        let verified = gw.verify_oidc_jwt(&tok, 1_500).expect("padded jti ok");
        assert_eq!(verified.jti.as_deref(), Some("jti-trim"));

        for bad_aid in ["", "   ", "\raid-1", "aid-1\n", "aid\x00x"] {
            let mut a = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: "alice".to_string(),
                audience: "bolt-enterprise".to_string(),
                not_before: 1_000,
                not_on_or_after: 2_000,
                attributes: BTreeMap::new(),
                groups: vec![],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: Some(bad_aid.to_string()),
            };
            gw.sign_saml_assertion(&mut a).unwrap();
            assert!(
                matches!(
                    gw.verify_saml_assertion(&a, QueryId(1), 1_500),
                    Err(BoltError::SecurityViolation(_))
                ),
                "expected reject for assertion_id={bad_aid:?}"
            );
        }
    }

    #[test]
    fn jwt_header_rejects_null_kid_and_control_chars_in_alg_typ() {
        let gw = test_gateway();
        let payload_b64 =
            URL_SAFE_NO_PAD.encode(serde_json::to_vec(&sample_claims("jti-hdr")).unwrap());
        let sign_raw = |hdr: serde_json::Value| {
            let hdr_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&hdr).unwrap());
            let input = format!("{hdr_b64}.{payload_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig))
        };

        let null_kid = sign_raw(serde_json::json!({"alg": "HS256", "typ": "JWT", "kid": null}));
        assert!(matches!(
            gw.verify_oidc_jwt(&null_kid, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        for hdr in [
            serde_json::json!({"alg": "HS256\r\nX: y", "typ": "JWT"}),
            serde_json::json!({"alg": "HS256", "typ": "JWT\r\nX: y"}),
        ] {
            let tok = sign_raw(hdr.clone());
            let err = gw
                .verify_oidc_jwt(&tok, 1_500)
                .expect_err("control char in alg/typ must fail");
            assert!(
                err.to_string().contains("control characters"),
                "unexpected error for {hdr}: {err}"
            );
        }
    }

    #[test]
    fn oidc_claims_accept_single_element_aud_array_and_default_groups_attributes() {
        let gw = test_gateway();
        let hdr_b64 = URL_SAFE_NO_PAD.encode(
            serde_json::to_vec(&serde_json::json!({"alg": "HS256", "typ": "JWT"})).unwrap(),
        );
        let sign_claims = |val: serde_json::Value| {
            let p_b64 = URL_SAFE_NO_PAD.encode(serde_json::to_vec(&val).unwrap());
            let input = format!("{hdr_b64}.{p_b64}");
            let sig = hmac_sha256(&gw.config.oidc_secret, input.as_bytes()).unwrap();
            format!("{input}.{}", URL_SAFE_NO_PAD.encode(sig))
        };

        let single_aud = sign_claims(serde_json::json!({
            "iss": "https://idp.example.com",
            "sub": "alice",
            "aud": ["bolt-enterprise"],
            "iat": 1400,
            "exp": 2000
        }));
        let verified = gw
            .verify_oidc_jwt(&single_aud, 1_500)
            .expect("single-elem aud");
        assert_eq!(verified.aud, "bolt-enterprise");
        assert!(verified.groups.is_empty());
        assert!(verified.attributes.is_empty());

        for bad_aud in [
            serde_json::json!([]),
            serde_json::json!(["bolt-enterprise", "other"]),
        ] {
            let tok = sign_claims(serde_json::json!({
                "iss": "https://idp.example.com",
                "sub": "alice",
                "aud": bad_aud,
                "iat": 1400,
                "exp": 2000
            }));
            assert!(matches!(
                gw.verify_oidc_jwt(&tok, 1_500),
                Err(BoltError::SecurityViolation(_))
            ));
        }
    }

    #[test]
    fn ldap_unknown_user_does_not_pollute_cache_and_empty_updates_remove_keys() {
        let gw = test_gateway();
        gw.with_ldap_cache_mut(|c| {
            c.map_group_role("eng", "engineer");
            c.set_user_groups("alice", vec!["eng".into()]);
            c.set_nested_groups("eng", vec!["staff".into()]);
        });

        assert_eq!(gw.resolve_ldap_roles("alice", 1_000), vec!["engineer"]);
        assert_eq!(gw.with_ldap_cache_mut(|c| c.cached_len()), 1);

        // Unknown users return empty without polluting the cache.
        for i in 0..32 {
            assert!(gw
                .resolve_ldap_roles(&format!("unknown-{i}"), 1_000)
                .is_empty());
        }
        assert_eq!(gw.with_ldap_cache_mut(|c| c.cached_len()), 1);

        // Empty Vec removes the key from user_direct_groups / nested_parents.
        gw.with_ldap_cache_mut(|c| {
            c.set_user_groups("alice", vec![]);
            c.set_nested_groups("eng", vec![]);
            assert!(!c.user_direct_groups.contains_key("alice"));
            assert!(!c.nested_parents.contains_key("eng"));
        });
        assert!(gw.resolve_ldap_roles("alice", 1_000).is_empty());
        assert_eq!(gw.with_ldap_cache_mut(|c| c.cached_len()), 0);
    }

    #[test]
    fn saml_rejects_wrong_length_signature_before_hashing_oversized_payload() {
        let gw = test_gateway();
        let assertion = SamlAssertion {
            issuer: "https://saml.example.com".to_string(),
            subject: "alice".to_string(),
            audience: "bolt-enterprise".to_string(),
            not_before: 1_000,
            not_on_or_after: 2_000,
            attributes: BTreeMap::from([("blob".into(), "x".repeat(MAX_SAML_PAYLOAD_BYTES + 16))]),
            groups: vec![],
            signature_b64: STANDARD.encode([0xAAu8; 16]),
            tenant_id: None,
            assertion_id: None,
        };
        let err = gw
            .verify_saml_assertion(&assertion, QueryId(1), 1_500)
            .expect_err("wrong-length SAML signature must fail before payload serialization");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err
            .to_string()
            .contains("SAML signature verification failed"));
    }

    #[test]
    fn subject_revocation_watermark_blocks_older_oidc_and_saml_tokens_only() {
        let gw = test_gateway();
        gw.revoke_subject_before("alice", 1_200);
        // Monotonic: lower watermark must not downgrade the existing 1_200 watermark.
        gw.revoke_subject_before("alice", 900);

        // OIDC with iat < 1_200 is rejected; iat >= 1_200 and other subjects are accepted.
        let mut old_oidc = sample_claims("jti-old");
        old_oidc.iat = 1_199;
        let old_tok = gw.sign_oidc_jwt(&old_oidc).unwrap();
        let err = gw
            .verify_oidc_jwt(&old_tok, 1_500)
            .expect_err("revoked OIDC token must fail");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("revoked"));

        let mut fresh_oidc = sample_claims("jti-fresh");
        fresh_oidc.iat = 1_200;
        let fresh_tok = gw.sign_oidc_jwt(&fresh_oidc).unwrap();
        assert_eq!(gw.verify_oidc_jwt(&fresh_tok, 1_500).unwrap().sub, "alice");

        let mut bob_oidc = sample_claims("jti-bob");
        bob_oidc.sub = "bob".to_string();
        bob_oidc.iat = 1_000;
        let bob_tok = gw.sign_oidc_jwt(&bob_oidc).unwrap();
        assert_eq!(gw.verify_oidc_jwt(&bob_tok, 1_500).unwrap().sub, "bob");

        // SAML with not_before < 1_200 is rejected; not_before >= 1_200 is accepted.
        let make_saml = |subject: &str, not_before: u64, aid: &str| {
            let mut a = SamlAssertion {
                issuer: "https://saml.example.com".to_string(),
                subject: subject.to_string(),
                audience: "bolt-enterprise".to_string(),
                not_before,
                not_on_or_after: 2_000,
                attributes: BTreeMap::new(),
                groups: vec!["analysts".to_string()],
                signature_b64: String::new(),
                tenant_id: None,
                assertion_id: Some(aid.to_string()),
            };
            gw.sign_saml_assertion(&mut a).unwrap();
            a
        };

        let old_saml = make_saml("alice", 1_199, "aid-old");
        let err_saml = gw
            .verify_saml_assertion(&old_saml, QueryId(1), 1_500)
            .expect_err("revoked SAML assertion must fail");
        assert!(matches!(err_saml, BoltError::SecurityViolation(_)));
        assert!(err_saml.to_string().contains("revoked"));

        let fresh_saml = make_saml("alice", 1_200, "aid-fresh");
        assert_eq!(
            gw.verify_saml_assertion(&fresh_saml, QueryId(2), 1_500)
                .unwrap()
                .user,
            "alice"
        );
    }

    #[test]
    fn revoked_subjects_prunes_expired_watermarks_at_cutoff() {
        let gw = test_gateway().with_max_token_lifetime_secs(600);
        // test_gateway() uses clock_skew_secs = 5, so max_age = 605.
        gw.revoke_subject_before("expired", 1_000);
        gw.revoke_subject_before("boundary", 1_001);
        gw.revoke_subject_before("active", 1_500);

        // At now = 1_605, cutoff = 1_000: "expired" (<= 1_000) is pruned; "boundary" and "active" remain.
        assert_eq!(gw.prune_revoked_subjects(1_605), 1);
        {
            let map = gw.revoked_subjects.read();
            assert!(!map.contains_key("expired"));
            assert_eq!(map.get("boundary"), Some(&1_001));
            assert_eq!(map.get("active"), Some(&1_500));
        }

        // Lazy pruning on verification hit also clears expired entries.
        let mut claims = sample_claims("jti-lazy-prune");
        claims.sub = "boundary".to_string();
        claims.iat = 1_600;
        claims.nbf = Some(1_600);
        claims.exp = 2_000;
        let tok = gw.sign_oidc_jwt(&claims).unwrap();
        assert!(gw.verify_oidc_jwt(&tok, 1_606).is_ok());
        assert!(!gw.revoked_subjects.read().contains_key("boundary"));
        assert!(gw.revoked_subjects.read().contains_key("active"));
    }

    #[test]
    fn revoked_subjects_enforces_capacity_cap_and_evicts_oldest() {
        let gw = test_gateway().with_max_token_lifetime_secs(600);
        for i in 0..MAX_REVOKED_SUBJECTS {
            gw.revoke_subject_before(&format!("u-{i}"), 10_000 + i as u64);
        }
        assert_eq!(gw.revoked_subjects.read().len(), MAX_REVOKED_SUBJECTS);

        // An older incoming watermark must not evict newer active entries.
        gw.revoke_subject_before("stale-attacker", 9_999);
        {
            let map = gw.revoked_subjects.read();
            assert_eq!(map.len(), MAX_REVOKED_SUBJECTS);
            assert!(!map.contains_key("stale-attacker"));
            assert!(map.contains_key("u-0"));
        }

        // A newer watermark evicts the oldest watermark ("u-0") and preserves the cap.
        gw.revoke_subject_before("newest", 10_000 + MAX_REVOKED_SUBJECTS as u64);
        {
            let map = gw.revoked_subjects.read();
            assert_eq!(map.len(), MAX_REVOKED_SUBJECTS);
            assert!(!map.contains_key("u-0"));
            assert!(map.contains_key("u-1"));
            assert_eq!(
                map.get("newest"),
                Some(&(10_000 + MAX_REVOKED_SUBJECTS as u64))
            );
        }

        // Once clock advances past expiry, inserting prunes expired entries before evicting.
        gw.revoked_subjects_now_secs
            .store(10_000 + 605 + 10, Ordering::Relaxed);
        gw.revoke_subject_before("after-expiry", 11_000);
        let map = gw.revoked_subjects.read();
        assert!(map.len() < MAX_REVOKED_SUBJECTS);
        assert!(map.contains_key("after-expiry"));
        assert!(!map.contains_key("u-1"));
    }

    #[test]
    fn revoke_issuer_subject_before_scopes_oidc_and_saml_and_prunes_with_cap() {
        let gw = test_gateway().with_max_token_lifetime_secs(600);

        // Revoke alice only under the SAML issuer; OIDC alice stays valid.
        let saml_iss = gw.config.expected_saml_issuer.clone();
        let oidc_iss = gw.config.expected_oidc_issuer.clone();
        gw.revoke_issuer_subject_before(&saml_iss, "alice", 1_500);

        // Empty issuer or subject is ignored.
        gw.revoke_issuer_subject_before("   ", "alice", 9_999);
        gw.revoke_issuer_subject_before(&saml_iss, "   ", 9_999);
        assert_eq!(gw.revoked_issuer_subjects.read().len(), 1);

        // OIDC token for alice issued at 1_400 succeeds (different issuer).
        let mut oidc_claims = sample_claims("jti-iss-scope-1");
        oidc_claims.sub = "alice".to_string();
        oidc_claims.iat = 1_400;
        oidc_claims.nbf = Some(1_400);
        oidc_claims.exp = 2_000;
        let oidc_jwt = gw.sign_oidc_jwt(&oidc_claims).unwrap();
        assert!(gw.verify_oidc_jwt(&oidc_jwt, 1_500).is_ok());

        // SAML assertion for alice valid from 1_400 is rejected.
        let mut old_saml = SamlAssertion {
            issuer: saml_iss.clone(),
            audience: gw.config.expected_saml_audience.clone(),
            subject: "alice".to_string(),
            not_before: 1_400,
            not_on_or_after: 2_000,
            groups: vec!["analysts".to_string()],
            attributes: BTreeMap::new(),
            tenant_id: None,
            assertion_id: Some("saml-iss-old".to_string()),
            signature_b64: String::new(),
        };
        gw.sign_saml_assertion(&mut old_saml).unwrap();
        assert!(matches!(
            gw.verify_saml_assertion(&old_saml, QueryId(1), 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Fresh SAML assertion valid at the watermark (1_500) succeeds.
        let mut fresh_saml = old_saml.clone();
        fresh_saml.not_before = 1_500;
        fresh_saml.assertion_id = Some("saml-iss-fresh".to_string());
        gw.sign_saml_assertion(&mut fresh_saml).unwrap();
        assert!(gw
            .verify_saml_assertion(&fresh_saml, QueryId(2), 1_500)
            .is_ok());

        // Revoking alice under OIDC blocks OIDC alice issued before the watermark.
        gw.revoke_issuer_subject_before(&oidc_iss, "alice", 1_450);
        // Earlier watermark is ignored (monotonic).
        gw.revoke_issuer_subject_before(&oidc_iss, "alice", 1_200);
        let mut oidc_old = sample_claims("jti-iss-scope-2");
        oidc_old.sub = "alice".to_string();
        oidc_old.iat = 1_449;
        oidc_old.nbf = Some(1_449);
        oidc_old.exp = 2_000;
        let oidc_old_jwt = gw.sign_oidc_jwt(&oidc_old).unwrap();
        assert!(matches!(
            gw.verify_oidc_jwt(&oidc_old_jwt, 1_500),
            Err(BoltError::SecurityViolation(_))
        ));

        // Length-prefixed key avoids cross-boundary issuer/subject collisions.
        assert_ne!(
            issuer_subject_key("a:b", "c"),
            issuer_subject_key("a", "b:c")
        );

        // Pruning clears expired issuer-scoped watermarks too.
        assert_eq!(gw.prune_revoked_subjects(2_200), 2);
        assert!(gw.revoked_issuer_subjects.read().is_empty());

        // Capacity cap holds for revoked_issuer_subjects as well.
        for i in 0..=MAX_REVOKED_SUBJECTS {
            gw.revoke_issuer_subject_before(&oidc_iss, &format!("u-{i}"), 10_000 + i as u64);
        }
        assert_eq!(
            gw.revoked_issuer_subjects.read().len(),
            MAX_REVOKED_SUBJECTS
        );
    }

    #[test]
    fn replay_cache_hashes_large_16kib_jtis_to_fixed_keys() {
        let cache = ReplayCache::new(4, 2);
        let large_a = "A".repeat(16_384);
        let mut large_b = "A".repeat(16_383);
        large_b.push('B');
        let key_a = replay_cache_key("oidc", "https://idp.example.com", &large_a);
        let key_b = replay_cache_key("oidc", "https://idp.example.com", &large_b);

        assert!(cache
            .check_and_record_for_subject("alice", &key_a, 2_000, 1_000)
            .unwrap());
        assert!(!cache
            .check_and_record_for_subject("alice", &key_a, 2_000, 1_000)
            .unwrap());
        assert!(cache
            .check_and_record_for_subject("alice", &key_b, 2_000, 1_000)
            .unwrap());

        {
            let inner = cache.inner.lock();
            assert_eq!(inner.seen.len(), 2);
            assert!(inner.seen.contains(&hash_replay_key(&key_a)));
            assert!(inner.seen.contains(&hash_replay_key(&key_b)));
            assert_eq!(std::mem::size_of_val(&hash_replay_key(&key_a)), 32);
        }

        // Default check_and_record path also handles distinct 16 KiB keys cleanly.
        let large_c = "C".repeat(16_384);
        assert!(cache.check_and_record(&large_c, 2_000, 1_000).unwrap());
        assert!(!cache.check_and_record(&large_c, 2_000, 1_000).unwrap());
    }
}
