// SPDX-License-Identifier: BUSL-1.1

//! BYOC anonymized heartbeat telemetry and air-gapped offline license
//! verification using asymmetric Ed25519 signatures.

#[cfg(test)]
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use bolt_core_spi::{BoltError, BoltResult};
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const LICENSE_DOMAIN: &[u8] = b"craton-bolt-offline-license-ed25519-v1\0";
const CRL_DOMAIN: &[u8] = b"craton-bolt-crl-v1";
const ED25519_KEY_BYTES: usize = 32;
const MS_PER_DAY: u64 = 86_400_000;
const MAX_HEARTBEAT_JSON_BYTES: usize = 4096;
const MAX_CRL_HIGH_WATER_BYTES: u64 = 4096;
const MAX_RETIRED_CRL_KEYS: usize = 16;
const MAX_CRL_ENTRIES: usize = 65_536;
const MAX_CRL_ENTRY_BYTES: usize = 256;
const MAX_CRL_TOTAL_BYTES: usize = 4 * 1024 * 1024;
const MAX_CRL_PREALLOC_BYTES: usize = 64 * 1024;

/// Enterprise licensing mode enforced by the BYOC operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LicenseEntitlement {
    NonProductionBsl,
    CommercialSigned,
    AirGappedOffline,
}

impl LicenseEntitlement {
    fn tag(self) -> &'static [u8] {
        match self {
            Self::NonProductionBsl => b"NonProductionBsl",
            Self::CommercialSigned => b"CommercialSigned",
            Self::AirGappedOffline => b"AirGappedOffline",
        }
    }
}

/// Anonymized operator health status emitted in BYOC heartbeats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HealthStatus {
    Healthy,
    Degraded,
    Unhealthy,
}

/// Strict zero-PII outbound heartbeat payload for the BYOC control plane split.
///
/// `#[serde(deny_unknown_fields)]` guarantees that customer query text,
/// credentials, audit payloads, or any undeclared field is rejected on decode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ByocHeartbeatPayload {
    pub cluster_id_hash: String,
    pub operator_version: String,
    pub health_status: HealthStatus,
    pub active_gpu_workers: u32,
    pub gpu_hours_used_epoch: f64,
    pub entitlement: LicenseEntitlement,
    pub timestamp_ms: u64,
}

impl ByocHeartbeatPayload {
    /// Validates semantic constraints on top of the strict serde schema.
    pub fn validate(&self) -> BoltResult<()> {
        if !is_sha256_hex(&self.cluster_id_hash) {
            return Err(BoltError::InvalidArgument(
                "cluster_id_hash must be a 64-character lowercase SHA-256 hex digest".to_string(),
            ));
        }
        if self.operator_version.is_empty()
            || self.operator_version.len() > 32
            || !self
                .operator_version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'+' | b'-'))
        {
            return Err(BoltError::InvalidArgument(
                "operator_version must be 1..=32 ASCII semver characters ([0-9A-Za-z.+-])"
                    .to_string(),
            ));
        }
        if !self.gpu_hours_used_epoch.is_finite() || self.gpu_hours_used_epoch.is_sign_negative() {
            return Err(BoltError::InvalidArgument(
                "gpu_hours_used_epoch must be finite and non-negative".to_string(),
            ));
        }
        Ok(())
    }
}

/// Deserializes and strictly validates a JSON heartbeat payload, rejecting any
/// undeclared PII, credential, query-data, or audit field.
pub fn validate_heartbeat_json(raw_json: &str) -> BoltResult<ByocHeartbeatPayload> {
    if raw_json.len() > MAX_HEARTBEAT_JSON_BYTES {
        return Err(BoltError::SecurityViolation(format!(
            "BYOC heartbeat payload exceeds maximum size of {MAX_HEARTBEAT_JSON_BYTES} bytes (got {})",
            raw_json.len()
        )));
    }
    let mut payload: ByocHeartbeatPayload = serde_json::from_str(raw_json).map_err(|e| {
        BoltError::SecurityViolation(format!("invalid BYOC heartbeat payload: {e}"))
    })?;
    if payload.gpu_hours_used_epoch == 0.0 {
        // Canonicalize -0.0 from JSON float parsing to +0.0.
        payload.gpu_hours_used_epoch = 0.0;
    }
    payload.validate()?;
    Ok(payload)
}

/// Computes an anonymized SHA-256 hex digest for cluster or customer identifiers.
pub fn anonymize_identifier(raw: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"craton-byoc-anon-v1\0");
    hasher.update(raw.as_bytes());
    hex::encode(hasher.finalize())
}

/// Air-gapped offline license certificate signed with Ed25519.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OfflineLicenseCert {
    pub license_id: String,
    pub entitlement: LicenseEntitlement,
    pub customer_id_hash: String,
    pub max_gpus: u32,
    pub issued_at_ms: u64,
    pub expires_at_ms: u64,
    pub signature_hex: String,
}

impl OfflineLicenseCert {
    /// Returns `Some(days_remaining)` when `now_unix_ms < self.expires_at_ms`
    /// and the remaining whole days are at or below `warn_threshold_days`.
    pub fn expiry_warning_days(&self, now_unix_ms: u64, warn_threshold_days: u64) -> Option<u64> {
        if now_unix_ms >= self.expires_at_ms {
            return None;
        }
        let days_remaining = (self.expires_at_ms - now_unix_ms) / MS_PER_DAY;
        (days_remaining <= warn_threshold_days).then_some(days_remaining)
    }
}

/// Signed offline License Revocation List (CRL) for air-gapped deployments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseRevocationList {
    pub issuer: String,
    pub issued_at_unix_ms: u64,
    pub revoked_license_ids: Vec<String>,
    pub signature_hex: String,
}

/// Stateful verifier holding a validated Ed25519 public key for offline
/// license certificates and revocation lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OfflineLicenseVerifier {
    verifying_key: VerifyingKey,
}

impl OfflineLicenseVerifier {
    pub fn new(verifying_key_bytes: &[u8]) -> BoltResult<Self> {
        let verifying_key = parse_verifying_key(verifying_key_bytes)?;
        Ok(Self { verifying_key })
    }

    /// Verifies `cert` against the embedded Ed25519 public key at `now_unix_ms`.
    pub fn verify(
        &self,
        cert: &OfflineLicenseCert,
        now_unix_ms: u64,
    ) -> BoltResult<LicenseEntitlement> {
        verify_offline_license_with_key(cert, &self.verifying_key, now_unix_ms)
    }

    /// Verifies both `cert` and `crl` signatures and rejects revoked `license_id`s.
    pub fn verify_with_crl(
        &self,
        cert: &OfflineLicenseCert,
        crl: &LicenseRevocationList,
        now_unix_ms: u64,
    ) -> BoltResult<()> {
        verify_offline_license_with_key(cert, &self.verifying_key, now_unix_ms)?;
        verify_crl_signature_with_key(crl, &self.verifying_key, Some(&cert.license_id)).map(|_| ())
    }

    /// Verifies `cert` and `crl` signatures, rejects future-dated or stale CRLs
    /// older than `max_crl_age_ms` at `now_unix_ms`, and then rejects revoked `license_id`s.
    pub fn verify_with_crl_max_age(
        &self,
        cert: &OfflineLicenseCert,
        crl: &LicenseRevocationList,
        now_unix_ms: u64,
        max_crl_age_ms: u64,
    ) -> BoltResult<()> {
        verify_offline_license_with_key(cert, &self.verifying_key, now_unix_ms)?;
        verify_crl_signature_with_key(crl, &self.verifying_key, None)?;
        check_crl_freshness(crl, now_unix_ms, max_crl_age_ms)?;
        ensure_license_not_revoked(crl, &cert.license_id)
    }
}

fn check_crl_freshness(
    crl: &LicenseRevocationList,
    now_unix_ms: u64,
    max_crl_age_ms: u64,
) -> BoltResult<()> {
    if crl.issued_at_unix_ms > now_unix_ms {
        return Err(BoltError::LicenseError(format!(
            "CRL issued_at_unix_ms ({}) is in the future relative to now_unix_ms ({now_unix_ms})",
            crl.issued_at_unix_ms
        )));
    }
    let age_ms = now_unix_ms - crl.issued_at_unix_ms;
    if age_ms > max_crl_age_ms {
        return Err(BoltError::LicenseError(format!(
            "CRL is stale: age {age_ms}ms exceeds max_crl_age_ms {max_crl_age_ms}ms"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CrlHighWaterState {
    high_water_issued_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    high_water_digest_hex: Option<String>,
    /// SHA-256 of the verifying key that accepted the CRL; `None` in files written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    high_water_key_sha256_hex: Option<String>,
    /// SHA-256 fingerprints of keys superseded at `high_water_issued_at_ms` so stale peers cannot roll back.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    retired_key_sha256_hex: Vec<String>,
}

impl CrlHighWaterState {
    /// A different CRL at the same timestamp, unless both signing keys are known and differ
    /// (key rotation).
    fn conflicts_with(&self, other: &Self) -> bool {
        fn differ(a: &Option<String>, b: &Option<String>) -> bool {
            a.is_some() && b.is_some() && a != b
        }
        self.high_water_issued_at_ms == other.high_water_issued_at_ms
            && differ(&self.high_water_digest_hex, &other.high_water_digest_hex)
            && !differ(
                &self.high_water_key_sha256_hex,
                &other.high_water_key_sha256_hex,
            )
    }
}

/// Stateful CRL verifier that enforces freshness and prevents rollback to an
/// older `issued_at_unix_ms` (optionally persisted across restarts).
#[derive(Debug, Clone)]
pub struct StatefulCrlTracker {
    verifier: OfflineLicenseVerifier,
    high_water: CrlHighWaterState,
    state_path: Option<PathBuf>,
}

impl StatefulCrlTracker {
    pub fn new(verifier: OfflineLicenseVerifier) -> Self {
        Self {
            verifier,
            high_water: CrlHighWaterState::default(),
            state_path: None,
        }
    }

    /// Construct a tracker backed by a persisted high-water mark file at `path`.
    pub fn with_persistence(
        verifier: OfflineLicenseVerifier,
        path: impl AsRef<Path>,
    ) -> BoltResult<Self> {
        let path = path.as_ref().to_path_buf();
        let _lock = if path
            .parent()
            .is_none_or(|p| p.as_os_str().is_empty() || p.is_dir())
        {
            Some(crate::StateFileLock::acquire(
                &path,
                "CRL state",
                "state directory",
                BoltError::LicenseError,
            )?)
        } else {
            None
        };
        let high_water = load_crl_high_water(&path)?;
        Ok(Self {
            verifier,
            high_water,
            state_path: Some(path),
        })
    }

    pub fn high_water_issued_at_ms(&self) -> u64 {
        self.high_water.high_water_issued_at_ms
    }

    /// Returns `true` if at least one CRL has been recorded (including a valid
    /// CRL whose `issued_at_unix_ms == 0`).
    pub fn has_recorded_crl(&self) -> bool {
        self.high_water != CrlHighWaterState::default()
    }

    /// Verifies and ingests `crl`, enforcing signature, freshness, and monotonic
    /// non-rollback of `crl.issued_at_unix_ms` (persisting the new high-water mark
    /// when configured).
    ///
    /// When `state_path` is set, serializes cross-process updates via an exclusive
    /// OS file lock, reloads on-disk state under lock, and validates against the
    /// merged in-memory/on-disk high-water mark before writing atomically.
    ///
    /// Rejects a different CRL with equal `issued_at_unix_ms` signed by the same key, while
    /// allowing idempotent re-verification of the identical CRL and a CRL re-issued under a
    /// rotated key. A state file that does not name its key counts as the same key.
    pub fn record_crl(
        &mut self,
        crl: &LicenseRevocationList,
        now_unix_ms: u64,
        max_crl_age_ms: u64,
    ) -> BoltResult<()> {
        let digest = verify_crl_returning_digest_with_key(crl, &self.verifier.verifying_key)?;
        check_crl_freshness(crl, now_unix_ms, max_crl_age_ms)?;
        let _lock = match self.state_path {
            Some(ref path) => Some(crate::StateFileLock::acquire(
                path,
                "CRL state",
                "state directory",
                BoltError::LicenseError,
            )?),
            None => None,
        };
        let disk = match self.state_path {
            Some(ref path) => load_crl_high_water(path)?,
            None => CrlHighWaterState::default(),
        };
        let merged = merge_crl_high_water(&self.high_water, &disk)?;
        let merged_ts = merged.high_water_issued_at_ms;
        let incoming_key_hex = hex::encode(Sha256::digest(self.verifier.verifying_key.as_bytes()));
        let incoming = CrlHighWaterState {
            high_water_issued_at_ms: crl.issued_at_unix_ms,
            high_water_digest_hex: Some(digest),
            high_water_key_sha256_hex: Some(incoming_key_hex.clone()),
            retired_key_sha256_hex: Vec::new(),
        };
        if crl.issued_at_unix_ms < merged_ts {
            self.high_water = merged;
            return Err(BoltError::LicenseError(format!(
                "CRL rollback rejected: issued_at_unix_ms ({}) < high-water mark ({merged_ts})",
                crl.issued_at_unix_ms
            )));
        }
        if crl.issued_at_unix_ms == merged_ts
            && merged.retired_key_sha256_hex.contains(&incoming_key_hex)
        {
            let already_accepted_by_self = self.high_water.high_water_issued_at_ms
                == incoming.high_water_issued_at_ms
                && self.high_water.high_water_key_sha256_hex == incoming.high_water_key_sha256_hex
                && self.high_water.high_water_digest_hex == incoming.high_water_digest_hex;
            if already_accepted_by_self {
                // Keep a pre-rotation peer un-wedged without rolling back the rotated state on disk.
                return Ok(());
            }
            self.high_water = merged;
            return Err(BoltError::LicenseError(format!(
                "CRL rollback rejected: retired signing key at issued_at_unix_ms ({})",
                crl.issued_at_unix_ms
            )));
        }
        if incoming.conflicts_with(&merged) {
            self.high_water = merged;
            return Err(BoltError::LicenseError(format!(
                "CRL same-timestamp conflict rejected: different CRL at issued_at_unix_ms ({})",
                crl.issued_at_unix_ms
            )));
        }
        let mut next_state = incoming;
        if crl.issued_at_unix_ms == merged_ts {
            next_state.retired_key_sha256_hex = merged.retired_key_sha256_hex.clone();
            if let Some(ref prev_key) = merged.high_water_key_sha256_hex {
                if prev_key != &incoming_key_hex
                    && !next_state.retired_key_sha256_hex.contains(prev_key)
                {
                    if next_state.retired_key_sha256_hex.len() >= MAX_RETIRED_CRL_KEYS {
                        self.high_water = merged;
                        return Err(BoltError::LicenseError(format!(
                            "CRL same-timestamp key rotation limit ({MAX_RETIRED_CRL_KEYS}) exceeded at issued_at_unix_ms ({})",
                            crl.issued_at_unix_ms
                        )));
                    }
                    next_state.retired_key_sha256_hex.push(prev_key.clone());
                }
            }
        }
        if let Some(ref path) = self.state_path {
            if disk != next_state {
                persist_crl_high_water(path, &next_state)?;
            }
        }
        self.high_water = next_state;
        Ok(())
    }

    /// Verify `cert` against `crl` enforcing signature, freshness, monotonic
    /// non-rollback of `crl.issued_at_unix_ms`, and revocation status.
    ///
    /// Persists a newer valid CRL's high-water mark before rejecting a revoked
    /// certificate so replaying an older unrevoked CRL is blocked afterward.
    pub fn verify_with_crl(
        &mut self,
        cert: &OfflineLicenseCert,
        crl: &LicenseRevocationList,
        now_unix_ms: u64,
        max_crl_age_ms: u64,
    ) -> BoltResult<()> {
        self.record_crl(crl, now_unix_ms, max_crl_age_ms)?;
        self.verifier.verify(cert, now_unix_ms)?;
        ensure_license_not_revoked(crl, &cert.license_id)
    }
}

fn ensure_license_not_revoked(crl: &LicenseRevocationList, license_id: &str) -> BoltResult<()> {
    if crl.revoked_license_ids.iter().any(|id| id == license_id) {
        return Err(BoltError::LicenseError(format!(
            "license '{license_id}' has been revoked by CRL issued by '{}'",
            crl.issuer
        )));
    }
    Ok(())
}

fn load_crl_high_water(path: &Path) -> BoltResult<CrlHighWaterState> {
    match crate::open_regular_file_no_follow(path) {
        Ok(file) => {
            let mut bytes = Vec::new();
            file.take(MAX_CRL_HIGH_WATER_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|err| {
                    BoltError::LicenseError(format!(
                        "read CRL high-water state {}: {err}",
                        path.display()
                    ))
                })?;
            if bytes.len() as u64 > MAX_CRL_HIGH_WATER_BYTES {
                return Err(BoltError::LicenseError(format!(
                    "CRL high-water state {} exceeds maximum size of {MAX_CRL_HIGH_WATER_BYTES} bytes",
                    path.display()
                )));
            }
            let state: CrlHighWaterState = serde_json::from_slice(&bytes).map_err(|e| {
                BoltError::LicenseError(format!(
                    "corrupt CRL high-water state {}: {e}",
                    path.display()
                ))
            })?;
            for (field, value) in [
                ("high_water_digest_hex", &state.high_water_digest_hex),
                (
                    "high_water_key_sha256_hex",
                    &state.high_water_key_sha256_hex,
                ),
            ] {
                if value.as_deref().is_some_and(|v| !is_sha256_hex(v)) {
                    return Err(BoltError::LicenseError(format!(
                        "corrupt CRL high-water state {}: invalid {field}",
                        path.display()
                    )));
                }
            }
            if state.retired_key_sha256_hex.len() > MAX_RETIRED_CRL_KEYS
                || state
                    .retired_key_sha256_hex
                    .iter()
                    .any(|v| !is_sha256_hex(v))
            {
                return Err(BoltError::LicenseError(format!(
                    "corrupt CRL high-water state {}: invalid retired_key_sha256_hex",
                    path.display()
                )));
            }
            if state.high_water_digest_hex.is_none()
                && (state.high_water_key_sha256_hex.is_some()
                    || !state.retired_key_sha256_hex.is_empty())
            {
                return Err(BoltError::LicenseError(format!(
                    "corrupt CRL high-water state {}: key metadata present without high_water_digest_hex",
                    path.display()
                )));
            }
            if state
                .high_water_key_sha256_hex
                .as_ref()
                .is_some_and(|k| state.retired_key_sha256_hex.contains(k))
            {
                return Err(BoltError::LicenseError(format!(
                    "corrupt CRL high-water state {}: high_water_key_sha256_hex is also retired",
                    path.display()
                )));
            }
            Ok(state)
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(CrlHighWaterState::default()),
        Err(err) => Err(BoltError::LicenseError(format!(
            "read CRL high-water state {}: {err}",
            path.display()
        ))),
    }
}

fn merge_crl_high_water(
    mem: &CrlHighWaterState,
    disk: &CrlHighWaterState,
) -> BoltResult<CrlHighWaterState> {
    if mem.conflicts_with(disk) {
        return Err(BoltError::LicenseError(format!(
            "CRL state conflict between disk and memory at issued_at_unix_ms ({})",
            disk.high_water_issued_at_ms
        )));
    }
    // At equal timestamps, a state that has retired the other's key wins; union retired keys.
    if mem.high_water_issued_at_ms == disk.high_water_issued_at_ms {
        let (mut winner, loser) = if mem
            .high_water_key_sha256_hex
            .as_ref()
            .is_some_and(|k| disk.retired_key_sha256_hex.contains(k))
        {
            (disk.clone(), mem)
        } else if disk
            .high_water_key_sha256_hex
            .as_ref()
            .is_some_and(|k| mem.retired_key_sha256_hex.contains(k))
        {
            (mem.clone(), disk)
        } else {
            // Disk wins unless only memory knows the digest.
            let rank = |s: &CrlHighWaterState| s.high_water_digest_hex.is_some();
            if rank(mem) && !rank(disk) {
                (mem.clone(), disk)
            } else {
                (disk.clone(), mem)
            }
        };
        for k in &loser.retired_key_sha256_hex {
            if winner.high_water_key_sha256_hex.as_ref() == Some(k) {
                continue;
            }
            if !winner.retired_key_sha256_hex.contains(k) {
                if winner.retired_key_sha256_hex.len() >= MAX_RETIRED_CRL_KEYS {
                    return Err(BoltError::LicenseError(format!(
                        "CRL same-timestamp key rotation limit ({MAX_RETIRED_CRL_KEYS}) exceeded at issued_at_unix_ms ({})",
                        winner.high_water_issued_at_ms
                    )));
                }
                winner.retired_key_sha256_hex.push(k.clone());
            }
        }
        return Ok(winner);
    }
    Ok(
        if mem.high_water_issued_at_ms > disk.high_water_issued_at_ms {
            mem
        } else {
            disk
        }
        .clone(),
    )
}

fn persist_crl_high_water(path: &Path, state: &CrlHighWaterState) -> BoltResult<()> {
    let bytes = serde_json::to_vec(state)
        .map_err(|e| BoltError::Serialization(format!("serialize CRL high-water state: {e}")))?;
    crate::write_file_atomic(path, &bytes)
}

fn validate_and_build_crl_message(
    crl: &LicenseRevocationList,
    check_revoked_id: Option<&str>,
) -> BoltResult<(Vec<u8>, bool)> {
    if crl.issuer.trim().is_empty()
        || crl.issuer != crl.issuer.trim()
        || crate::has_ascii_control(&crl.issuer)
        || crl.issuer.len() > MAX_CRL_ENTRY_BYTES
    {
        return Err(BoltError::LicenseError(format!(
            "CRL issuer must be non-empty, have no leading or trailing whitespace, be <= {MAX_CRL_ENTRY_BYTES} bytes, and contain no ASCII control characters"
        )));
    }
    if crl.revoked_license_ids.len() > MAX_CRL_ENTRIES {
        return Err(BoltError::LicenseError(format!(
            "CRL exceeds maximum entry count of {MAX_CRL_ENTRIES} (got {})",
            crl.revoked_license_ids.len()
        )));
    }
    let estimated = 96usize.saturating_add(crl.revoked_license_ids.len().saturating_mul(32));
    let mut buf = Vec::with_capacity(estimated.min(MAX_CRL_PREALLOC_BYTES));
    buf.extend_from_slice(CRL_DOMAIN);
    feed_len_prefixed(&mut buf, crl.issuer.as_bytes());
    buf.extend_from_slice(&crl.issued_at_unix_ms.to_be_bytes());
    buf.extend_from_slice(&(crl.revoked_license_ids.len() as u64).to_be_bytes());
    let mut total_bytes = 0usize;
    let mut revoked = false;
    for id in &crl.revoked_license_ids {
        if id.trim().is_empty() {
            return Err(BoltError::LicenseError(
                "CRL must not contain an empty revoked license_id".to_string(),
            ));
        }
        if id != id.trim() {
            return Err(BoltError::LicenseError(
                "CRL revoked license_id must not have leading or trailing whitespace".to_string(),
            ));
        }
        if crate::has_ascii_control(id) {
            return Err(BoltError::LicenseError(
                "CRL revoked license_id must not contain ASCII control characters".to_string(),
            ));
        }
        if id.len() > MAX_CRL_ENTRY_BYTES {
            return Err(BoltError::LicenseError(format!(
                "CRL revoked license_id exceeds maximum length of {MAX_CRL_ENTRY_BYTES} bytes (got {})",
                id.len()
            )));
        }
        total_bytes = total_bytes.saturating_add(id.len());
        if total_bytes > MAX_CRL_TOTAL_BYTES {
            return Err(BoltError::LicenseError(format!(
                "CRL revoked_license_ids exceeds maximum total size of {MAX_CRL_TOTAL_BYTES} bytes"
            )));
        }
        if check_revoked_id == Some(id.as_str()) {
            revoked = true;
        }
        feed_len_prefixed(&mut buf, id.as_bytes());
    }
    Ok((buf, revoked))
}

/// Signs a [`LicenseRevocationList`] with a 32-byte Ed25519 private signing seed
/// using domain separation `"craton-bolt-crl-v1"`.
pub fn sign_crl(
    mut crl: LicenseRevocationList,
    signing_seed: &[u8],
) -> BoltResult<LicenseRevocationList> {
    let signing_key = parse_signing_key(signing_seed)?;
    let (message, _) = validate_and_build_crl_message(&crl, None)?;
    let sig = signing_key.sign(&message);
    crl.signature_hex = hex::encode(sig.to_bytes());
    Ok(crl)
}

fn verify_crl_signature_with_key(
    crl: &LicenseRevocationList,
    verifying_key: &VerifyingKey,
    check_revoked_id: Option<&str>,
) -> BoltResult<(Vec<u8>, Signature)> {
    let (message, revoked) = validate_and_build_crl_message(crl, check_revoked_id)?;
    let sig = parse_signature(&crl.signature_hex)?;
    verifying_key
        .verify_strict(&message, &sig)
        .map_err(|_| BoltError::LicenseError("CRL signature verification failed".to_string()))?;
    // Only report revocation after signature verification succeeds.
    if revoked {
        if let Some(license_id) = check_revoked_id {
            return Err(BoltError::LicenseError(format!(
                "license '{license_id}' has been revoked by CRL issued by '{}'",
                crl.issuer
            )));
        }
    }
    Ok((message, sig))
}

fn verify_crl_returning_digest_with_key(
    crl: &LicenseRevocationList,
    verifying_key: &VerifyingKey,
) -> BoltResult<String> {
    let (message, sig) = verify_crl_signature_with_key(crl, verifying_key, None)?;
    let canonical_sig_hex = hex::encode(sig.to_bytes());
    let mut hasher = Sha256::new();
    hasher.update(&message);
    hasher.update(b"\0");
    hasher.update(canonical_sig_hex.as_bytes());
    Ok(hex::encode(hasher.finalize()))
}

/// Verifies a [`LicenseRevocationList`] using strict Ed25519 signature verification
/// and domain separation `"craton-bolt-crl-v1"`.
pub fn verify_crl(crl: &LicenseRevocationList, verifying_key_bytes: &[u8]) -> BoltResult<()> {
    let verifying_key = parse_verifying_key(verifying_key_bytes)?;
    verify_crl_signature_with_key(crl, &verifying_key, None).map(|_| ())
}

/// Derives the 32-byte Ed25519 public verifying key from a 32-byte signing seed.
pub fn derive_license_verifying_key(signing_seed: &[u8]) -> BoltResult<[u8; ED25519_KEY_BYTES]> {
    Ok(parse_signing_key(signing_seed)?.verifying_key().to_bytes())
}

fn validate_license_id(license_id: &str) -> BoltResult<()> {
    if license_id.trim().is_empty()
        || license_id != license_id.trim()
        || crate::has_ascii_control(license_id)
        || license_id.len() > MAX_CRL_ENTRY_BYTES
    {
        return Err(BoltError::LicenseError(format!(
            "license_id must be non-empty, have no leading or trailing whitespace, be <= {MAX_CRL_ENTRY_BYTES} bytes, and contain no ASCII control characters"
        )));
    }
    Ok(())
}

/// Signs an [`OfflineLicenseCert`] with a 32-byte Ed25519 private signing seed.
///
/// The private signing seed remains offline with Craton Software Company; deployed
/// runtimes only embed the corresponding 32-byte public verifying key.
pub fn sign_offline_license(
    mut cert: OfflineLicenseCert,
    signing_seed: &[u8],
) -> BoltResult<OfflineLicenseCert> {
    let signing_key = parse_signing_key(signing_seed)?;
    validate_license_id(&cert.license_id)?;
    if !is_sha256_hex(&cert.customer_id_hash) {
        return Err(BoltError::LicenseError(
            "cannot sign license with invalid customer_id_hash".to_string(),
        ));
    }
    if cert.max_gpus == 0 {
        return Err(BoltError::LicenseError(
            "cannot sign license with max_gpus == 0".to_string(),
        ));
    }
    if cert.expires_at_ms <= cert.issued_at_ms {
        return Err(BoltError::LicenseError(
            "cannot sign license with expires_at_ms <= issued_at_ms".to_string(),
        ));
    }
    let message = build_license_message(&cert);
    let sig = signing_key.sign(&message);
    cert.signature_hex = hex::encode(sig.to_bytes());
    Ok(cert)
}

/// Verifies an [`OfflineLicenseCert`] validity window (`[issued_at_ms, expires_at_ms)`),
/// anonymized customer hash, and strict Ed25519 signature against the 32-byte public key.
pub fn verify_offline_license(
    cert: &OfflineLicenseCert,
    verifying_key_bytes: &[u8],
    now_ms: u64,
) -> BoltResult<LicenseEntitlement> {
    let verifying_key = parse_verifying_key(verifying_key_bytes)?;
    verify_offline_license_with_key(cert, &verifying_key, now_ms)
}

fn verify_offline_license_with_key(
    cert: &OfflineLicenseCert,
    verifying_key: &VerifyingKey,
    now_ms: u64,
) -> BoltResult<LicenseEntitlement> {
    validate_license_id(&cert.license_id)?;
    if !is_sha256_hex(&cert.customer_id_hash) {
        return Err(BoltError::LicenseError(
            "customer_id_hash must be a 64-character lowercase SHA-256 hex digest".to_string(),
        ));
    }
    if cert.max_gpus == 0 {
        return Err(BoltError::LicenseError("max_gpus must be >= 1".to_string()));
    }
    if cert.expires_at_ms <= cert.issued_at_ms {
        return Err(BoltError::LicenseError(
            "license validity window is invalid".to_string(),
        ));
    }
    if now_ms < cert.issued_at_ms {
        return Err(BoltError::LicenseError(
            "license certificate is not yet valid".to_string(),
        ));
    }
    if now_ms >= cert.expires_at_ms {
        return Err(BoltError::LicenseError(
            "license certificate has expired".to_string(),
        ));
    }

    let sig = parse_signature(&cert.signature_hex)?;
    let message = build_license_message(cert);
    verifying_key.verify_strict(&message, &sig).map_err(|_| {
        BoltError::LicenseError("license signature verification failed".to_string())
    })?;

    Ok(cert.entitlement)
}

fn parse_signing_key(signing_seed: &[u8]) -> BoltResult<SigningKey> {
    let seed: [u8; ED25519_KEY_BYTES] = signing_seed.try_into().map_err(|_| {
        BoltError::LicenseError(format!(
            "Ed25519 license signing seed must be exactly {ED25519_KEY_BYTES} bytes"
        ))
    })?;
    Ok(SigningKey::from_bytes(&seed))
}

fn parse_verifying_key(verifying_key_bytes: &[u8]) -> BoltResult<VerifyingKey> {
    let pk_arr: [u8; ED25519_KEY_BYTES] = verifying_key_bytes.try_into().map_err(|_| {
        BoltError::LicenseError(format!(
            "Ed25519 license verifying key must be exactly {ED25519_KEY_BYTES} bytes"
        ))
    })?;
    VerifyingKey::from_bytes(&pk_arr)
        .map_err(|_| BoltError::LicenseError("invalid Ed25519 license verifying key".to_string()))
}

fn parse_signature(signature_hex: &str) -> BoltResult<Signature> {
    crate::decode_ed25519_signature(signature_hex)
        .map_err(|msg| BoltError::LicenseError(msg.to_string()))
}

#[cfg(test)]
fn build_crl_message(crl: &LicenseRevocationList) -> Vec<u8> {
    let estimated = 96usize.saturating_add(crl.revoked_license_ids.len().saturating_mul(32));
    let mut buf = Vec::with_capacity(estimated.min(MAX_CRL_PREALLOC_BYTES));
    buf.extend_from_slice(CRL_DOMAIN);
    feed_len_prefixed(&mut buf, crl.issuer.as_bytes());
    buf.extend_from_slice(&crl.issued_at_unix_ms.to_be_bytes());
    buf.extend_from_slice(&(crl.revoked_license_ids.len() as u64).to_be_bytes());
    for id in &crl.revoked_license_ids {
        feed_len_prefixed(&mut buf, id.as_bytes());
    }
    buf
}

fn build_license_message(cert: &OfflineLicenseCert) -> Vec<u8> {
    let mut buf = Vec::with_capacity(160);
    buf.extend_from_slice(LICENSE_DOMAIN);
    feed_len_prefixed(&mut buf, cert.license_id.as_bytes());
    feed_len_prefixed(&mut buf, cert.entitlement.tag());
    feed_len_prefixed(&mut buf, cert.customer_id_hash.as_bytes());
    buf.extend_from_slice(&cert.max_gpus.to_be_bytes());
    buf.extend_from_slice(&cert.issued_at_ms.to_be_bytes());
    buf.extend_from_slice(&cert.expires_at_ms.to_be_bytes());
    buf
}

fn feed_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len = bytes.len() as u64;
    buf.extend_from_slice(&len.to_be_bytes());
    buf.extend_from_slice(bytes);
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heartbeat_json_rejects_oversized_payload_before_parsing() {
        let oversized = " ".repeat(MAX_HEARTBEAT_JSON_BYTES + 1);
        let err = validate_heartbeat_json(&oversized)
            .expect_err("oversized heartbeat payload must be rejected");
        assert!(
            matches!(err, BoltError::SecurityViolation(ref msg) if msg.contains("maximum size")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn crl_rejects_excessive_entries_and_caps_preallocation() {
        let seed = [0x11u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let crl = LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["lic".to_string(); MAX_CRL_ENTRIES + 1],
            signature_hex: "00".repeat(crate::ED25519_SIG_BYTES),
        };
        assert!(matches!(
            sign_crl(crl.clone(), &seed),
            Err(BoltError::LicenseError(ref msg)) if msg.contains("maximum entry count")
        ));
        assert!(matches!(
            verify_crl(&crl, &vk),
            Err(BoltError::LicenseError(ref msg)) if msg.contains("maximum entry count")
        ));

        let msg = build_crl_message(&LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["a".to_string(); 4096],
            signature_hex: String::new(),
        });
        assert!(!msg.is_empty());
    }

    #[test]
    fn offline_license_verifier_new_rejects_invalid_key_length() {
        assert!(OfflineLicenseVerifier::new(b"too-short").is_err());
        assert!(OfflineLicenseVerifier::new(&[0u8; ED25519_KEY_BYTES + 1]).is_err());
        let vk = derive_license_verifying_key(&[0x22u8; 32]).expect("vk");
        assert!(OfflineLicenseVerifier::new(&vk).is_ok());
    }

    #[test]
    fn crl_high_water_persistence_rejects_oversized_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("crl_high_water.json");
        fs::write(&path, vec![b' '; MAX_CRL_HIGH_WATER_BYTES as usize + 1]).expect("write");
        let vk = derive_license_verifying_key(&[0x33u8; 32]).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let err = StatefulCrlTracker::with_persistence(verifier, &path)
            .expect_err("oversized high-water state must be rejected");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("maximum size")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn verify_crl_rejects_blank_revoked_license_id() {
        let seed = [0x44u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let signing_key = SigningKey::from_bytes(&seed);
        for blank in ["", "   ", "\t"] {
            let mut crl = LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 1_000,
                revoked_license_ids: vec![blank.to_string()],
                signature_hex: String::new(),
            };
            // Sign directly to bypass sign_crl's check and prove verify_crl enforces it too.
            let msg = build_crl_message(&crl);
            crl.signature_hex = hex::encode(signing_key.sign(&msg).to_bytes());
            let err = verify_crl(&crl, &vk).expect_err("blank revoked id must fail verify_crl");
            assert!(
                matches!(err, BoltError::LicenseError(ref msg) if msg.contains("empty revoked")),
                "unexpected error for {blank:?}: {err:?}"
            );
        }
    }

    #[test]
    fn stateful_crl_tracker_rejects_conflicting_crl_at_equal_timestamp() {
        let seed = [0x55u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("crl_eq_ts.json");

        let crl_a = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 5_000,
                revoked_license_ids: vec!["lic-a".to_string()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign a");
        let crl_b = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 5_000,
                revoked_license_ids: vec!["lic-b".to_string()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign b");

        let mut tracker =
            StatefulCrlTracker::with_persistence(verifier.clone(), &path).expect("tracker");
        tracker.record_crl(&crl_a, 6_000, 10_000).expect("accept a");
        tracker
            .record_crl(&crl_a, 6_000, 10_000)
            .expect("idempotent re-verify of a");
        let err = tracker
            .record_crl(&crl_b, 6_000, 10_000)
            .expect_err("different CRL at same ms must be rejected");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("same-timestamp conflict")),
            "unexpected error: {err:?}"
        );

        // Reloaded tracker preserves the digest and still rejects crl_b.
        let mut reloaded = StatefulCrlTracker::with_persistence(verifier.clone(), &path)
            .expect("reloaded tracker");
        reloaded
            .record_crl(&crl_a, 6_000, 10_000)
            .expect("reloaded idempotent a");
        assert!(reloaded.record_crl(&crl_b, 6_000, 10_000).is_err());

        // Legacy state file without digest still loads cleanly and locks in the first observed CRL.
        let legacy_path = dir.path().join("crl_legacy.json");
        fs::write(&legacy_path, br#"{"high_water_issued_at_ms":5000}"#).expect("write legacy");
        let mut legacy =
            StatefulCrlTracker::with_persistence(verifier, &legacy_path).expect("legacy tracker");
        legacy
            .record_crl(&crl_a, 6_000, 10_000)
            .expect("legacy accepts first CRL at equal ts");
        assert!(legacy.record_crl(&crl_b, 6_000, 10_000).is_err());
    }

    #[test]
    fn heartbeat_normalizes_neg_zero_json_and_rejects_neg_zero_validate() {
        let mut payload = ByocHeartbeatPayload {
            cluster_id_hash: anonymize_identifier("cluster-neg-zero"),
            operator_version: "1.0.0".to_string(),
            health_status: HealthStatus::Healthy,
            active_gpu_workers: 1,
            gpu_hours_used_epoch: -0.0,
            entitlement: LicenseEntitlement::CommercialSigned,
            timestamp_ms: 100,
        };
        assert!(
            payload.validate().is_err(),
            "-0.0 must fail direct validate"
        );

        payload.gpu_hours_used_epoch = 0.0;
        let json = serde_json::to_string(&payload)
            .expect("serialize")
            .replace("0.0", "-0.0");
        let decoded = validate_heartbeat_json(&json).expect("JSON -0.0 normalizes to +0.0");
        assert_eq!(decoded.gpu_hours_used_epoch.to_bits(), 0.0f64.to_bits());
    }

    #[test]
    fn stateful_crl_tracker_rejects_corrupt_state_and_canonicalizes_sig_hex_case() {
        let seed = [0x66u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");

        // Unknown field (e.g., typoed digest key) must fail on load instead of dropping digest.
        let typo_path = dir.path().join("crl_typo.json");
        fs::write(
            &typo_path,
            format!(
                r#"{{"high_water_issued_at_ms":5000,"high_water_digest":"{}"}}"#,
                "a".repeat(64)
            ),
        )
        .expect("write typo");
        assert!(StatefulCrlTracker::with_persistence(verifier.clone(), &typo_path).is_err());

        // Malformed high_water_digest_hex must fail fast on load.
        for bad_digest in ["", "not-hex", &"A".repeat(64)] {
            let bad_path = dir.path().join("crl_bad_digest.json");
            fs::write(
                &bad_path,
                format!(
                    r#"{{"high_water_issued_at_ms":5000,"high_water_digest_hex":"{bad_digest}"}}"#
                ),
            )
            .expect("write bad digest");
            assert!(
                StatefulCrlTracker::with_persistence(verifier.clone(), &bad_path).is_err(),
                "expected corrupt digest {bad_digest:?} rejected on load"
            );
        }

        // Uppercase signature_hex for the identical signed CRL must not trigger conflict.
        let crl_a = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 5_000,
                revoked_license_ids: vec!["lic-a".to_string()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign a");
        let mut crl_a_upper = crl_a.clone();
        crl_a_upper.signature_hex = crl_a.signature_hex.to_ascii_uppercase();

        let state_path = dir.path().join("crl_case.json");
        let mut tracker =
            StatefulCrlTracker::with_persistence(verifier, &state_path).expect("tracker");
        tracker.record_crl(&crl_a, 6_000, 10_000).expect("record a");
        tracker
            .record_crl(&crl_a_upper, 6_000, 10_000)
            .expect("uppercase signature hex of same CRL must be idempotent");
    }

    #[test]
    fn stateful_crl_tracker_rejects_stale_write_across_instances() {
        let seed = [0x77u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("crl_shared.json");

        let make_crl = |ts: u64, id: &str| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![id.to_string()],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        let crl_1000 = make_crl(1_000, "lic-1");
        let crl_2000 = make_crl(2_000, "lic-2");
        let crl_5000 = make_crl(5_000, "lic-5");

        let mut init =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("init");
        init.record_crl(&crl_1000, 6_000, 10_000)
            .expect("record 1000");

        let mut inst_a =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("inst_a");
        let mut inst_b =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("inst_b");
        assert_eq!(inst_a.high_water_issued_at_ms(), 1_000);
        assert_eq!(inst_b.high_water_issued_at_ms(), 1_000);

        inst_b
            .record_crl(&crl_5000, 6_000, 10_000)
            .expect("inst_b records 5000");

        let err = inst_a
            .record_crl(&crl_2000, 6_000, 10_000)
            .expect_err("inst_a recording stale 2000 must be rejected against on-disk 5000");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("rollback")),
            "unexpected error: {err:?}"
        );

        let reloaded = StatefulCrlTracker::with_persistence(verifier, &state_path).expect("reload");
        assert_eq!(reloaded.high_water_issued_at_ms(), 5_000);
    }

    #[test]
    fn stateful_crl_tracker_lock_filename_handles_240_byte_state_path() {
        let seed = [0x78u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join(format!("{}.json", "c".repeat(235)));
        let crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 1_000,
                revoked_license_ids: vec!["lic-long".to_string()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign");
        let mut tracker =
            StatefulCrlTracker::with_persistence(verifier, &state_path).expect("tracker");
        tracker
            .record_crl(&crl, 2_000, 10_000)
            .expect("record with 240-byte state filename");
        assert_eq!(tracker.high_water_issued_at_ms(), 1_000);
    }

    #[test]
    fn stateful_crl_tracker_has_recorded_crl_true_at_epoch_zero() {
        let seed = [0x79u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let mut tracker = StatefulCrlTracker::new(verifier);
        assert!(!tracker.has_recorded_crl());

        let crl_zero = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 0,
                revoked_license_ids: vec!["lic-zero".to_string()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl at epoch zero");
        tracker
            .record_crl(&crl_zero, 1_000, 10_000)
            .expect("record crl at epoch zero");
        assert_eq!(tracker.high_water_issued_at_ms(), 0);
        assert!(tracker.has_recorded_crl());
    }

    #[test]
    fn stateful_crl_tracker_syncs_in_memory_hwm_on_disk_rollback_err() {
        let seed = [0x80u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("crl_sync_on_err.json");

        let make_crl = |ts: u64, id: &str| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![id.to_string()],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        let crl_1000 = make_crl(1_000, "lic-1");
        let crl_2000 = make_crl(2_000, "lic-2");
        let crl_5000 = make_crl(5_000, "lic-5");
        let crl_5000_conflict = make_crl(5_000, "lic-5-alt");

        let mut inst_a =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("inst_a");
        inst_a
            .record_crl(&crl_1000, 6_000, 10_000)
            .expect("inst_a records 1000");

        let mut inst_b =
            StatefulCrlTracker::with_persistence(verifier, &state_path).expect("inst_b");
        inst_b
            .record_crl(&crl_5000, 6_000, 10_000)
            .expect("inst_b records 5000");

        let err = inst_a
            .record_crl(&crl_2000, 6_000, 10_000)
            .expect_err("stale 2000 must be rejected against on-disk 5000");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("rollback")),
            "unexpected error: {err:?}"
        );
        // In-memory state must advance to disk's newer (ts, digest) even on rollback Err.
        assert_eq!(inst_a.high_water_issued_at_ms(), 5_000);
        assert_eq!(inst_a.high_water, inst_b.high_water);

        // Even if the backing file is removed, inst_a retains the synced HWM and digest.
        fs::remove_file(&state_path).expect("remove state file");
        let conflict = inst_a
            .record_crl(&crl_5000_conflict, 6_000, 10_000)
            .expect_err("conflicting CRL at synced ts must be rejected");
        assert!(
            matches!(conflict, BoltError::LicenseError(ref msg) if msg.contains("same-timestamp conflict")),
            "unexpected conflict error: {conflict:?}"
        );
    }

    #[test]
    fn stateful_crl_tracker_syncs_in_memory_hwm_on_same_timestamp_conflict() {
        let seed = [0x81u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let dir = tempfile::tempdir().expect("tempdir");
        let state_path = dir.path().join("crl_sync_on_conflict.json");

        let make_crl = |ts: u64, id: &str| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![id.to_string()],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        let crl_1000 = make_crl(1_000, "lic-1");
        let crl_2000 = make_crl(2_000, "lic-2");
        let crl_5000 = make_crl(5_000, "lic-5");
        let crl_5000_conflict = make_crl(5_000, "lic-5-alt");

        let mut inst_a =
            StatefulCrlTracker::with_persistence(verifier.clone(), &state_path).expect("inst_a");
        inst_a
            .record_crl(&crl_1000, 6_000, 10_000)
            .expect("inst_a records 1000");

        let mut inst_b =
            StatefulCrlTracker::with_persistence(verifier, &state_path).expect("inst_b");
        inst_b
            .record_crl(&crl_5000, 6_000, 10_000)
            .expect("inst_b records 5000");

        let err = inst_a
            .record_crl(&crl_5000_conflict, 6_000, 10_000)
            .expect_err("conflicting CRL at on-disk 5000 must be rejected");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("same-timestamp conflict")),
            "unexpected error: {err:?}"
        );
        // In-memory state must advance to disk's newer (ts, digest) even on conflict Err.
        assert_eq!(inst_a.high_water_issued_at_ms(), 5_000);
        assert_eq!(inst_a.high_water, inst_b.high_water);

        // Even if the backing file is removed, inst_a rejects both older and conflicting CRLs.
        fs::remove_file(&state_path).expect("remove state file");
        assert!(matches!(
            inst_a.record_crl(&crl_2000, 6_000, 10_000),
            Err(BoltError::LicenseError(ref msg)) if msg.contains("rollback")
        ));
        assert!(matches!(
            inst_a.record_crl(&crl_5000_conflict, 6_000, 10_000),
            Err(BoltError::LicenseError(ref msg)) if msg.contains("same-timestamp conflict")
        ));
    }

    #[test]
    fn validate_crl_fields_rejects_control_chars_and_size_caps() {
        let seed = [0x82u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let signing_key = SigningKey::from_bytes(&seed);

        let sign_raw = |mut crl: LicenseRevocationList| {
            let msg = build_crl_message(&crl);
            crl.signature_hex = hex::encode(signing_key.sign(&msg).to_bytes());
            crl
        };

        // Control chars in issuer rejected by both sign_crl and verify_crl.
        for bad_issuer in ["craton\nca", "craton\0ca", "craton\x7fca", "craton\rca"] {
            let crl = sign_raw(LicenseRevocationList {
                issuer: bad_issuer.to_string(),
                issued_at_unix_ms: 1_000,
                revoked_license_ids: vec!["lic-1".to_string()],
                signature_hex: String::new(),
            });
            assert!(
                sign_crl(crl.clone(), &seed).is_err(),
                "sign_crl must reject issuer {bad_issuer:?}"
            );
            assert!(
                verify_crl(&crl, &vk).is_err(),
                "verify_crl must reject issuer {bad_issuer:?}"
            );
        }

        // Control chars in revoked_license_ids rejected by both sign_crl and verify_crl.
        for bad_id in ["lic\n1", "lic\x001", "lic\x7f1", "lic\t1"] {
            let crl = sign_raw(LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 1_000,
                revoked_license_ids: vec![bad_id.to_string()],
                signature_hex: String::new(),
            });
            assert!(
                sign_crl(crl.clone(), &seed).is_err(),
                "sign_crl must reject id {bad_id:?}"
            );
            assert!(
                verify_crl(&crl, &vk).is_err(),
                "verify_crl must reject id {bad_id:?}"
            );
        }

        // Per-entry byte cap (256 bytes) rejects 257-byte entry, accepts 256-byte entry.
        let ok_entry = LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["a".repeat(256)],
            signature_hex: String::new(),
        };
        let signed_ok = sign_crl(ok_entry, &seed).expect("256-byte entry succeeds");
        verify_crl(&signed_ok, &vk).expect("256-byte entry verifies");

        let too_long_entry = sign_raw(LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["a".repeat(257)],
            signature_hex: String::new(),
        });
        assert!(sign_crl(too_long_entry.clone(), &seed).is_err());
        assert!(verify_crl(&too_long_entry, &vk).is_err());

        // Total byte cap (4 MiB) rejects 16_385 entries * 256 bytes = 4 MiB + 256 bytes.
        let oversized_total = LicenseRevocationList {
            issuer: "craton-ca".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["b".repeat(256); (4 * 1024 * 1024 / 256) + 1],
            signature_hex: "00".repeat(crate::ED25519_SIG_BYTES),
        };
        assert!(sign_crl(oversized_total.clone(), &seed).is_err());
        assert!(verify_crl(&oversized_total, &vk).is_err());

        // Oversized CRL issuer (> MAX_CRL_ENTRY_BYTES) rejected by sign_crl and verify_crl.
        let oversized_issuer = sign_raw(LicenseRevocationList {
            issuer: "i".repeat(MAX_CRL_ENTRY_BYTES + 1),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["lic-1".to_string()],
            signature_hex: String::new(),
        });
        assert!(sign_crl(oversized_issuer.clone(), &seed).is_err());
        assert!(verify_crl(&oversized_issuer, &vk).is_err());
    }

    #[test]
    fn offline_license_rejects_oversized_and_control_char_license_id() {
        let seed = [0x83u8; 32];
        let signing_key = SigningKey::from_bytes(&seed);
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let base = OfflineLicenseCert {
            license_id: "lic-ok".to_string(),
            entitlement: LicenseEntitlement::AirGappedOffline,
            customer_id_hash: anonymize_identifier("cust-1"),
            max_gpus: 4,
            issued_at_ms: 1_000,
            expires_at_ms: 10_000,
            signature_hex: String::new(),
        };

        for bad_id in [
            "a".repeat(MAX_CRL_ENTRY_BYTES + 1),
            "lic\nbad".to_string(),
            "lic\0bad".to_string(),
            "lic\x7fbad".to_string(),
        ] {
            let mut cert = base.clone();
            cert.license_id = bad_id.clone();
            assert!(
                sign_offline_license(cert.clone(), &seed).is_err(),
                "sign_offline_license must reject {bad_id:?}"
            );
            let msg = build_license_message(&cert);
            cert.signature_hex = hex::encode(signing_key.sign(&msg).to_bytes());
            assert!(
                verify_offline_license(&cert, &vk, 2_000).is_err(),
                "verify_offline_license must reject {bad_id:?}"
            );
        }
    }

    #[test]
    fn stateful_crl_tracker_prevents_stale_k1_from_rolling_back_same_ts_k2_on_disk() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("crl_rotate_rollback.json");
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
        let tracker = |seed: u8| {
            let vk = derive_license_verifying_key(&[seed; 32]).expect("vk");
            let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
            StatefulCrlTracker::with_persistence(verifier, &path).expect("tracker")
        };

        let mut k1 = tracker(1);
        k1.record_crl(&signed(1, "a"), 6_000, 10_000).expect("k1");
        let mut k2 = tracker(2);
        k2.record_crl(&signed(2, "b"), 6_000, 10_000)
            .expect("forward rotate k1 -> k2");
        let k2_disk_bytes = fs::read(&path).expect("read k2 state");

        // Stale in-memory K1 re-verifying its old CRL must NOT overwrite K2 state on disk.
        k1.record_crl(&signed(1, "a"), 6_000, 10_000)
            .expect("stale k1 stays non-wedged");
        assert_eq!(
            fs::read(&path).expect("read state after stale k1"),
            k2_disk_bytes,
            "stale K1 must not roll back K2 state on disk"
        );

        // Fresh K1 instance trying to replay old CRL is rejected outright.
        assert!(tracker(1)
            .record_crl(&signed(1, "a"), 6_000, 10_000)
            .is_err());
        // Stale K1 trying a different CRL at same timestamp is rejected outright.
        assert!(k1.record_crl(&signed(1, "evil"), 6_000, 10_000).is_err());
        // K2 still rejects a conflicting CRL at the same timestamp.
        assert!(tracker(2)
            .record_crl(&signed(2, "c"), 6_000, 10_000)
            .is_err());
        // Forward rotation to K3 at same timestamp still succeeds.
        tracker(3)
            .record_crl(&signed(3, "d"), 6_000, 10_000)
            .expect("forward rotate k2 -> k3");
    }

    #[test]
    fn merge_crl_high_water_preserves_retired_keys_at_equal_timestamp() {
        let h = |tag: u8| hex::encode([tag; 32]);
        let mem = CrlHighWaterState {
            high_water_issued_at_ms: 5_000,
            high_water_digest_hex: Some(h(0xd1)),
            high_water_key_sha256_hex: Some(h(1)),
            retired_key_sha256_hex: vec![h(10), h(11)],
        };
        let disk = CrlHighWaterState {
            high_water_issued_at_ms: 5_000,
            high_water_digest_hex: Some(h(0xd2)),
            high_water_key_sha256_hex: Some(h(2)),
            retired_key_sha256_hex: vec![h(1), h(12)],
        };
        let merged = merge_crl_high_water(&mem, &disk).expect("merge");
        assert_eq!(
            merged.high_water_key_sha256_hex.as_deref(),
            Some(h(2).as_str())
        );
        for expected in [h(1), h(10), h(11), h(12)] {
            assert!(
                merged.retired_key_sha256_hex.contains(&expected),
                "missing retired key {expected}: {:?}",
                merged.retired_key_sha256_hex
            );
        }
        assert!(!merged.retired_key_sha256_hex.contains(&h(2)));

        // load_crl_high_water rejects key metadata without digest and self-retired active key.
        let dir = tempfile::tempdir().expect("tempdir");
        let bad_no_digest = dir.path().join("no_digest.json");
        fs::write(
            &bad_no_digest,
            serde_json::to_vec(&CrlHighWaterState {
                high_water_issued_at_ms: 5_000,
                high_water_digest_hex: None,
                high_water_key_sha256_hex: Some(h(1)),
                retired_key_sha256_hex: vec![],
            })
            .expect("ser"),
        )
        .expect("write");
        assert!(load_crl_high_water(&bad_no_digest).is_err());

        let bad_retired_only = dir.path().join("retired_only.json");
        fs::write(
            &bad_retired_only,
            serde_json::to_vec(&CrlHighWaterState {
                high_water_issued_at_ms: 5_000,
                high_water_digest_hex: None,
                high_water_key_sha256_hex: None,
                retired_key_sha256_hex: vec![h(1)],
            })
            .expect("ser"),
        )
        .expect("write");
        assert!(load_crl_high_water(&bad_retired_only).is_err());

        let bad_self_retired = dir.path().join("self_retired.json");
        fs::write(
            &bad_self_retired,
            serde_json::to_vec(&CrlHighWaterState {
                high_water_issued_at_ms: 5_000,
                high_water_digest_hex: Some(h(0xd1)),
                high_water_key_sha256_hex: Some(h(1)),
                retired_key_sha256_hex: vec![h(1)],
            })
            .expect("ser"),
        )
        .expect("write");
        assert!(load_crl_high_water(&bad_self_retired).is_err());
    }

    #[test]
    fn byoc_rejects_whitespace_padded_license_id_and_crl_issuer() {
        let seed = [0x91u8; 32];
        let signing_key = SigningKey::from_bytes(&seed);
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let base_cert = OfflineLicenseCert {
            license_id: "lic-1".to_string(),
            entitlement: LicenseEntitlement::AirGappedOffline,
            customer_id_hash: anonymize_identifier("cust-1"),
            max_gpus: 4,
            issued_at_ms: 1_000,
            expires_at_ms: 10_000,
            signature_hex: String::new(),
        };
        for padded in [" lic-1", "lic-1 "] {
            let mut cert = base_cert.clone();
            cert.license_id = padded.to_string();
            assert!(matches!(
                sign_offline_license(cert.clone(), &seed),
                Err(BoltError::LicenseError(_))
            ));
            let msg = build_license_message(&cert);
            cert.signature_hex = hex::encode(signing_key.sign(&msg).to_bytes());
            assert!(matches!(
                verify_offline_license(&cert, &vk, 2_000),
                Err(BoltError::LicenseError(_))
            ));

            let crl = LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: 1_000,
                revoked_license_ids: vec![padded.to_string()],
                signature_hex: String::new(),
            };
            assert!(matches!(
                sign_crl(crl.clone(), &seed),
                Err(BoltError::LicenseError(_))
            ));
            assert!(matches!(
                verify_crl(&crl, &vk),
                Err(BoltError::LicenseError(_))
            ));
        }

        let padded_issuer = LicenseRevocationList {
            issuer: " craton-ca ".to_string(),
            issued_at_unix_ms: 1_000,
            revoked_license_ids: vec!["lic-1".to_string()],
            signature_hex: String::new(),
        };
        assert!(matches!(
            sign_crl(padded_issuer.clone(), &seed),
            Err(BoltError::LicenseError(_))
        ));
        assert!(matches!(
            verify_crl(&padded_issuer, &vk),
            Err(BoltError::LicenseError(_))
        ));
    }

    #[test]
    fn with_persistence_acquires_state_lock_when_parent_exists_and_skips_missing_dir() {
        let seed = [0x61u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");

        let dir = tempfile::tempdir().expect("tempdir");
        let missing_dir = dir.path().join("not-yet-created");
        let missing_state = missing_dir.join("crl-state.json");
        let tracker = StatefulCrlTracker::with_persistence(verifier.clone(), &missing_state)
            .expect("missing parent dir should load default state");
        assert!(!tracker.has_recorded_crl());
        assert!(
            !missing_dir.exists(),
            "with_persistence must not eagerly create missing parent directory"
        );

        let state_path = dir.path().join("crl-state.json");
        let held = crate::StateFileLock::acquire(
            &state_path,
            "CRL state",
            "state directory",
            BoltError::LicenseError,
        )
        .expect("acquire test lock");
        let writer_path = state_path.clone();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            let state = CrlHighWaterState {
                high_water_issued_at_ms: 42_000,
                high_water_digest_hex: None,
                high_water_key_sha256_hex: None,
                retired_key_sha256_hex: Vec::new(),
            };
            persist_crl_high_water(&writer_path, &state).expect("persist while locked");
            drop(held);
        });

        let loaded = StatefulCrlTracker::with_persistence(verifier, &state_path)
            .expect("with_persistence should wait for lock and observe persisted state");
        releaser.join().expect("join releaser");
        assert_eq!(loaded.high_water_issued_at_ms(), 42_000);
    }

    #[test]
    fn verify_with_crl_max_age_checks_freshness_before_revocation() {
        let seed = [0x72u8; 32];
        let vk = derive_license_verifying_key(&seed).expect("vk");
        let verifier = OfflineLicenseVerifier::new(&vk).expect("verifier");
        let now_ms = 20_000;
        let max_age_ms = 5_000;

        let cert = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-revoked".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "a".repeat(64),
                max_gpus: 4,
                issued_at_ms: 1_000,
                expires_at_ms: 100_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign cert");
        let make_crl = |issued_at_unix_ms: u64, revoked: bool| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms,
                    revoked_license_ids: if revoked {
                        vec!["lic-revoked".to_string()]
                    } else {
                        vec![]
                    },
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        let stale_revoked = make_crl(now_ms - max_age_ms - 1, true);
        let err = verifier
            .verify_with_crl_max_age(&cert, &stale_revoked, now_ms, max_age_ms)
            .expect_err("stale CRL must fail with staleness error before revocation");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("CRL is stale")),
            "expected stale CRL error, got {err:?}"
        );

        let future_revoked = make_crl(now_ms + 1, true);
        let err = verifier
            .verify_with_crl_max_age(&cert, &future_revoked, now_ms, max_age_ms)
            .expect_err("future CRL must fail with future-dated error before revocation");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("in the future")),
            "expected future CRL error, got {err:?}"
        );

        let fresh_revoked = make_crl(now_ms, true);
        let err = verifier
            .verify_with_crl_max_age(&cert, &fresh_revoked, now_ms, max_age_ms)
            .expect_err("fresh CRL listing cert must report revocation");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("revoked")),
            "expected revoked error, got {err:?}"
        );

        let fresh_clean = make_crl(now_ms, false);
        verifier
            .verify_with_crl_max_age(&cert, &fresh_clean, now_ms, max_age_ms)
            .expect("fresh clean CRL must succeed");
    }
}
