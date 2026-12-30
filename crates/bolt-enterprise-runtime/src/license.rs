// SPDX-License-Identifier: BUSL-1.1

//! Runtime license enforcement for Craton Bolt Enterprise (BSL 1.1).
//!
//! Permits free [`LicenseMode::NonProductionBsl`] use for development, testing,
//! staging, benchmarking, and non-commercial academic research, and refuses
//! commercial or air-gapped production boot without a valid signed
//! [`OfflineLicenseCert`] verified via [`craton_operator::verify_offline_license`].

use bolt_core_spi::{BoltError, BoltResult};
use craton_operator::{
    verify_offline_license, LicenseEntitlement, LicenseRevocationList, OfflineLicenseCert,
    OfflineLicenseVerifier, StatefulCrlTracker,
};
use serde::{Deserialize, Serialize};
use zeroize::Zeroizing;

/// Operating license mode configured for an `EnterpriseEngine` instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LicenseMode {
    /// Free BSL 1.1 Additional Use Grant (dev, test, staging, benchmarking, academic).
    NonProductionBsl,
    /// Paid commercial production deployment requiring a signed license certificate.
    Commercial,
    /// Regulated air-gapped offline deployment requiring a signed offline certificate.
    AirGappedOffline,
}

/// Configuration validated on engine startup before serving queries.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeLicenseConfig {
    pub mode: LicenseMode,
    pub certificate: Option<OfflineLicenseCert>,
    /// Verification key bytes (zeroized on drop, never serialized/deserialized, and redacted in `Debug` output).
    #[serde(skip)]
    pub verification_key: Option<Zeroizing<Vec<u8>>>,
    /// Number of GPUs requested by this runtime instance (`0` skips explicit cap check
    /// during standalone verification; `EnterpriseEngineBuilder` enforces `devices.len()`).
    pub requested_gpus: u32,
}

impl std::fmt::Debug for RuntimeLicenseConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RuntimeLicenseConfig")
            .field("mode", &self.mode)
            .field("certificate", &self.certificate)
            .field(
                "verification_key",
                &self.verification_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("requested_gpus", &self.requested_gpus)
            .finish()
    }
}

impl Default for RuntimeLicenseConfig {
    fn default() -> Self {
        Self::non_production()
    }
}

impl RuntimeLicenseConfig {
    pub fn non_production() -> Self {
        Self {
            mode: LicenseMode::NonProductionBsl,
            certificate: None,
            verification_key: None,
            requested_gpus: 0,
        }
    }

    pub fn commercial(
        certificate: OfflineLicenseCert,
        verification_key: Vec<u8>,
        requested_gpus: u32,
    ) -> Self {
        Self {
            mode: LicenseMode::Commercial,
            certificate: Some(certificate),
            verification_key: Some(Zeroizing::new(verification_key)),
            requested_gpus,
        }
    }

    pub fn air_gapped(
        certificate: OfflineLicenseCert,
        verification_key: Vec<u8>,
        requested_gpus: u32,
    ) -> Self {
        Self {
            mode: LicenseMode::AirGappedOffline,
            certificate: Some(certificate),
            verification_key: Some(Zeroizing::new(verification_key)),
            requested_gpus,
        }
    }
}

/// Verified license status recorded on a running `EnterpriseEngine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseStatus {
    pub mode: LicenseMode,
    pub entitlement: LicenseEntitlement,
    pub valid: bool,
    pub license_id: Option<String>,
    pub max_gpus: Option<u32>,
    #[serde(default)]
    pub issued_at_ms: Option<u64>,
    pub expires_at_ms: Option<u64>,
    /// Remaining license lifetime in whole seconds (`None` for [`LicenseMode::NonProductionBsl`],
    /// `Some(0)` once expired). Refreshed dynamically by
    /// [`crate::EnterpriseEngine::license_status`] and [`crate::EnterpriseEngine::status_snapshot`].
    #[serde(default)]
    pub license_seconds_remaining: Option<u64>,
}

/// Computes whole seconds remaining until `expires_at_ms` relative to `now_ms`.
pub(crate) fn seconds_remaining(expires_at_ms: Option<u64>, now_ms: u64) -> Option<u64> {
    expires_at_ms.map(|exp| exp.saturating_sub(now_ms) / 1000)
}

/// Extracts the required certificate and verification key for commercial/air-gapped modes.
pub(crate) fn require_cert_and_key(
    cfg: &RuntimeLicenseConfig,
) -> BoltResult<(&OfflineLicenseCert, &[u8])> {
    let cert = cfg.certificate.as_ref().ok_or_else(|| {
        BoltError::LicenseError(format!(
            "{:?} mode requires a signed OfflineLicenseCert",
            cfg.mode
        ))
    })?;
    let key = cfg
        .verification_key
        .as_deref()
        .map(Vec::as_slice)
        .ok_or_else(|| {
            BoltError::LicenseError(format!(
                "{:?} mode requires a license verification key",
                cfg.mode
            ))
        })?;
    Ok((cert, key))
}

/// Checks that `cert.license_id` does not appear in an already-verified `crl`.
///
/// Used on hot-reload paths that have already verified the CRL signature outside the
/// license write lock and must evaluate revocation independently of certificate expiry.
pub(crate) fn check_cert_not_revoked(
    cert: &OfflineLicenseCert,
    crl: &LicenseRevocationList,
) -> BoltResult<()> {
    if crl
        .revoked_license_ids
        .iter()
        .any(|id| id == &cert.license_id)
    {
        return Err(BoltError::LicenseError(format!(
            "license '{}' has been revoked by CRL issued by '{}'",
            cert.license_id, crl.issuer
        )));
    }
    Ok(())
}

/// Default maximum age (30 days in milliseconds) accepted for a signed CRL.
pub const DEFAULT_MAX_CRL_AGE_MS: u64 = 30 * 24 * 60 * 60 * 1000;

/// Verifies a CRL signature and rejects CRLs issued in the future or older than `max_crl_age_ms`
/// relative to `now_ms` by delegating to [`OfflineLicenseVerifier`] and [`StatefulCrlTracker`].
pub(crate) fn verify_crl_at_with_max_age(
    crl: &LicenseRevocationList,
    key: &[u8],
    now_ms: u64,
    max_crl_age_ms: u64,
) -> BoltResult<()> {
    let verifier = OfflineLicenseVerifier::new(key)?;
    StatefulCrlTracker::new(verifier).record_crl(crl, now_ms, max_crl_age_ms)
}

/// Verifies `cert` and `crl` signatures, CRL freshness (`<= max_crl_age_ms`), and revocation
/// status via [`OfflineLicenseVerifier`] and [`StatefulCrlTracker::verify_with_crl`] (checking
/// CRL signature and freshness before revocation so future/stale CRLs fail before revocation).
pub(crate) fn verify_cert_with_crl_max_age(
    cert: &OfflineLicenseCert,
    crl: &LicenseRevocationList,
    key: &[u8],
    now_ms: u64,
    max_crl_age_ms: u64,
) -> BoltResult<()> {
    let verifier = OfflineLicenseVerifier::new(key)?;
    StatefulCrlTracker::new(verifier).verify_with_crl(cert, crl, now_ms, max_crl_age_ms)
}

/// Verifies a CRL signature and rejects CRLs issued in the future or older than
/// [`DEFAULT_MAX_CRL_AGE_MS`] relative to `now_ms`.
#[cfg(test)]
pub(crate) fn verify_crl_at(
    crl: &LicenseRevocationList,
    key: &[u8],
    now_ms: u64,
) -> BoltResult<()> {
    verify_crl_at_with_max_age(crl, key, now_ms, DEFAULT_MAX_CRL_AGE_MS)
}

/// Verifies runtime licensing configuration against the current Unix timestamp in milliseconds.
///
/// Refuses [`LicenseMode::Commercial`] and [`LicenseMode::AirGappedOffline`] startup
/// if the certificate or verification key is missing, expired, tampered, mismatched in
/// entitlement, or covers fewer GPUs than `cfg.requested_gpus`.
pub fn verify_runtime_license(
    cfg: &RuntimeLicenseConfig,
    now_ms: u64,
) -> BoltResult<LicenseStatus> {
    match cfg.mode {
        LicenseMode::NonProductionBsl => Ok(LicenseStatus {
            mode: LicenseMode::NonProductionBsl,
            entitlement: LicenseEntitlement::NonProductionBsl,
            valid: true,
            license_id: None,
            max_gpus: None,
            issued_at_ms: None,
            expires_at_ms: None,
            license_seconds_remaining: None,
        }),
        LicenseMode::Commercial | LicenseMode::AirGappedOffline => {
            let (cert, key) = require_cert_and_key(cfg)?;

            let entitlement = verify_offline_license(cert, key, now_ms)?;
            let expected = match cfg.mode {
                LicenseMode::Commercial => LicenseEntitlement::CommercialSigned,
                LicenseMode::AirGappedOffline => LicenseEntitlement::AirGappedOffline,
                LicenseMode::NonProductionBsl => unreachable!(),
            };
            if entitlement != expected {
                return Err(BoltError::LicenseError(format!(
                    "license entitlement {entitlement:?} does not satisfy required mode {:?}",
                    cfg.mode
                )));
            }
            if cfg.requested_gpus > cert.max_gpus {
                return Err(BoltError::LicenseError(format!(
                    "requested {} GPU(s) exceeds licensed maximum of {} GPU(s)",
                    cfg.requested_gpus, cert.max_gpus
                )));
            }

            Ok(LicenseStatus {
                mode: cfg.mode,
                entitlement,
                valid: true,
                license_id: Some(cert.license_id.clone()),
                max_gpus: Some(cert.max_gpus),
                issued_at_ms: Some(cert.issued_at_ms),
                expires_at_ms: Some(cert.expires_at_ms),
                license_seconds_remaining: seconds_remaining(Some(cert.expires_at_ms), now_ms),
            })
        }
    }
}

/// Verifies runtime licensing configuration against `now_unix_ms`, optionally checking a
/// signed [`LicenseRevocationList`] when running in [`LicenseMode::Commercial`] or
/// [`LicenseMode::AirGappedOffline`] mode.
pub fn verify_runtime_license_with_crl(
    cfg: &RuntimeLicenseConfig,
    crl: Option<&LicenseRevocationList>,
    now_unix_ms: u64,
) -> BoltResult<LicenseStatus> {
    verify_runtime_license_with_crl_max_age(cfg, crl, now_unix_ms, DEFAULT_MAX_CRL_AGE_MS)
}

pub(crate) fn verify_runtime_license_with_crl_max_age(
    cfg: &RuntimeLicenseConfig,
    crl: Option<&LicenseRevocationList>,
    now_unix_ms: u64,
    max_crl_age_ms: u64,
) -> BoltResult<LicenseStatus> {
    let status = verify_runtime_license(cfg, now_unix_ms)?;
    if status.mode != LicenseMode::NonProductionBsl {
        if let Some(crl) = crl {
            let (cert, key) = require_cert_and_key(cfg)?;
            verify_cert_with_crl_max_age(cert, crl, key, now_unix_ms, max_crl_age_ms)?;
        }
    }
    Ok(status)
}

#[cfg(test)]
mod tests {
    use super::*;
    use craton_operator::{derive_license_verifying_key, sign_crl, sign_offline_license};

    #[test]
    fn verify_runtime_license_with_crl_rejects_future_dated_crl() {
        let seed = [0x73u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let cert = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-73".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "a".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign cert");
        let future_crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now + 1,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign future crl");
        let cfg = RuntimeLicenseConfig::commercial(cert, key, 2);
        let err = verify_runtime_license_with_crl(&cfg, Some(&future_crl), now)
            .expect_err("future-dated CRL must be rejected");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("future")),
            "expected future-dated CRL LicenseError, got {err:?}"
        );
    }

    #[test]
    fn verify_crl_at_accepts_current_and_rejects_tampered_or_future() {
        let seed = [0x74u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl");
        verify_crl_at(&crl, &key, now).expect("exact timestamp must succeed");
        assert!(matches!(
            verify_crl_at(&crl, &key, now - 1),
            Err(BoltError::LicenseError(ref msg)) if msg.contains("future")
        ));
        let mut tampered = crl;
        tampered.revoked_license_ids.push("forged".to_string());
        assert!(matches!(
            verify_crl_at(&tampered, &key, now),
            Err(BoltError::LicenseError(_))
        ));
    }
}
