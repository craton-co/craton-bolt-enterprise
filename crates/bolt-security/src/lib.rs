// SPDX-License-Identifier: BUSL-1.1

//! Enterprise security, governance, federation, audit logging, and KMS encryption.

pub mod audit;
pub mod federation;
pub mod fips;
pub mod kms;
pub mod policy;

pub use audit::{
    compute_entry_hash, recover_truncated_tail, scrub_sql_literals,
    scrub_sql_literals_with_dialect, verify_entries, verify_inclusion_proof,
    verify_inclusion_proof_against_checkpoint, AuditConfig, AuditEntry, AuditRecordRef,
    MerkleAuditLog, MerkleCheckpoint, MerkleInclusionProof, SqlDialect, GENESIS_HASH_HEX,
    MAX_AUDIT_LINE_BYTES, MAX_RAW_AUDIT_SQL_BYTES,
};
pub use federation::{
    FederationConfig, FederationGateway, JwkKey, JwksCache, LdapGroupCache, OidcClaims,
    ReplayStore, SamlAssertion, DEFAULT_MAX_TOKEN_LIFETIME_SECS, DEFAULT_REPLAY_CACHE_ENTRIES,
    DEFAULT_REPLAY_CACHE_ENTRIES_PER_SUBJECT, MAX_CLOCK_SKEW_SECS,
};
pub use fips::{
    verify_fips_mode, verify_fips_mode_with, FipsCryptoProvider, FipsStatus, PureRustFipsProvider,
};
pub use kms::{
    EncryptedEnvelope, EnvelopeCipher, KeyManagementProvider, KmsProviderKind, LocalHsmKmsProvider,
    PlaintextDek, WrappedDataKey, MAX_AES_GCM_INVOCATIONS, MAX_ENVELOPE_AAD_BYTES,
    MAX_ENVELOPE_CIPHERTEXT_BYTES, MAX_KEY_ID_BYTES, MAX_RETAINED_KEK_VERSIONS,
    MAX_WRAPPED_KEY_CIPHERTEXT_BYTES,
};
pub use policy::{
    apply_mask_value, AbacPolicy, ColumnMaskRule, MaskKind, RlsRule, UnifiedPolicyEngine,
};
