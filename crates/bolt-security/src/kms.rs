// SPDX-License-Identifier: BUSL-1.1

//! Encryption-at-rest AES-256-GCM envelope cipher and pluggable KMS / `craton-hsm` providers.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use bolt_core_spi::{BoltError, BoltResult};
use hmac::{Hmac, Mac};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use zeroize::{Zeroize, Zeroizing};

type HmacSha256 = Hmac<Sha256>;

const DEK_WRAP_DOMAIN: &[u8] = b"bolt-kms-dek-wrap-v1";
const AUDIT_ROOT_SIGN_DOMAIN: &[u8] = b"bolt-kms-audit-sign-v1";
const AES_GCM_TAG_BYTES: usize = 16;

/// NIST SP 800-38D §8.3 random 96-bit nonce invocation limit (2^32) per AES-256-GCM key.
pub const MAX_AES_GCM_INVOCATIONS: u64 = 1u64 << 32;

/// Maximum number of KEK versions retained per `key_id` in [`LocalHsmKmsProvider`].
///
/// Adding one more is an error until an old version is removed with
/// [`LocalHsmKmsProvider::retire_kek_version`]; versions are never dropped implicitly.
pub const MAX_RETAINED_KEK_VERSIONS: usize = 64;

/// Maximum number of retired `wrap_subkey` SHA-256 digests kept per `key_id`.
///
/// Forms a 4096-entry FIFO window: once more than 4096 versions have been retired
/// under a single `key_id`, the oldest digest rolls out and is no longer tracked for reuse checks.
const MAX_RETIRED_WRAP_SUBKEY_DIGESTS: usize = 4096;

/// Maximum permitted byte length for a KMS `key_id` during deserialization, wrap, and unwrap.
pub const MAX_KEY_ID_BYTES: usize = 4096;

/// Maximum permitted ciphertext length for a [`WrappedDataKey`] during deserialization and unwrap.
pub const MAX_WRAPPED_KEY_CIPHERTEXT_BYTES: usize = 4 * 1024;

/// Maximum permitted AAD length for envelopes and wrapped data keys during deserialization and decryption.
pub const MAX_ENVELOPE_AAD_BYTES: usize = 64 * 1024;

/// Maximum permitted ciphertext length for an [`EncryptedEnvelope`] during deserialization and decryption.
pub const MAX_ENVELOPE_CIPHERTEXT_BYTES: usize = 16 * 1024 * 1024;

fn serialize_base64<S: serde::Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&BASE64.encode(bytes))
}

fn deserialize_bounded_bytes<'de, D, const MAX: usize>(deserializer: D) -> Result<Vec<u8>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct BoundedBytesVisitor<const MAX: usize>;

    impl<'de, const MAX: usize> serde::de::Visitor<'de> for BoundedBytesVisitor<MAX> {
        type Value = Vec<u8>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a base64 string or byte array of at most {MAX} bytes")
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let max_b64 = MAX.div_ceil(3).saturating_mul(4);
            if v.len() > max_b64 {
                return Err(E::custom(format!(
                    "base64 byte field length {} exceeds maximum {max_b64}",
                    v.len()
                )));
            }
            let decoded = BASE64
                .decode(v)
                .map_err(|e| E::custom(format!("invalid base64 byte field: {e}")))?;
            if decoded.len() > MAX {
                return Err(E::custom(format!(
                    "byte field length {} exceeds maximum {MAX}",
                    decoded.len()
                )));
            }
            Ok(decoded)
        }

        fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::custom(format!(
                    "byte field length {} exceeds maximum {MAX}",
                    v.len()
                )));
            }
            Ok(v.to_vec())
        }

        fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::custom(format!(
                    "byte field length {} exceeds maximum {MAX}",
                    v.len()
                )));
            }
            Ok(v)
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> Result<Self::Value, A::Error> {
            let hint = seq.size_hint().unwrap_or(0).min(MAX).min(4096);
            let mut out = Vec::with_capacity(hint);
            while let Some(b) = seq.next_element::<u8>()? {
                if out.len() >= MAX {
                    return Err(serde::de::Error::custom(format!(
                        "byte field length exceeds maximum {MAX}"
                    )));
                }
                out.push(b);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_any(BoundedBytesVisitor::<MAX>)
}

fn deserialize_bounded_string<'de, D, const MAX: usize>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct BoundedStringVisitor<const MAX: usize>;

    impl<'de, const MAX: usize> serde::de::Visitor<'de> for BoundedStringVisitor<MAX> {
        type Value = String;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "a string of at most {MAX} bytes")
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::custom(format!(
                    "string field length {} exceeds maximum {MAX}",
                    v.len()
                )));
            }
            Ok(v.to_owned())
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            if v.len() > MAX {
                return Err(E::custom(format!(
                    "string field length {} exceeds maximum {MAX}",
                    v.len()
                )));
            }
            Ok(v)
        }
    }

    deserializer.deserialize_string(BoundedStringVisitor::<MAX>)
}

/// Supported Key Management System and Hardware Security Module backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KmsProviderKind {
    AwsKms,
    GcpKms,
    AzureKeyVault,
    HashiCorpVault,
    CratonHsmPkcs11,
}

/// Encrypted Data Encryption Key (DEK) wrapped by an external KEK.
///
/// Callers deserializing untrusted JSON must enforce a raw wire payload size cap before calling
/// `serde_json::from_str`, because serde allocates strings before `MAX_KEY_ID_BYTES` is checked.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WrappedDataKey {
    pub provider: KmsProviderKind,
    #[serde(deserialize_with = "deserialize_bounded_string::<_, MAX_KEY_ID_BYTES>")]
    pub key_id: String,
    pub nonce: [u8; 12],
    #[serde(
        serialize_with = "serialize_base64",
        deserialize_with = "deserialize_bounded_bytes::<_, MAX_WRAPPED_KEY_CIPHERTEXT_BYTES>"
    )]
    pub ciphertext: Vec<u8>,
    #[serde(
        serialize_with = "serialize_base64",
        deserialize_with = "deserialize_bounded_bytes::<_, MAX_ENVELOPE_AAD_BYTES>"
    )]
    pub aad: Vec<u8>,
}

/// Zeroizing 256-bit plaintext DEK wrapper that redacts raw key material in `Debug`.
pub struct PlaintextDek(pub Zeroizing<[u8; 32]>);

impl PlaintextDek {
    pub fn from_bytes(mut bytes: [u8; 32]) -> Self {
        let wrapped = Zeroizing::new(bytes);
        bytes.zeroize();
        Self(wrapped)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Debug for PlaintextDek {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PlaintextDek([REDACTED])")
    }
}

/// Pluggable KMS / HSM root-of-trust interface.
pub trait KeyManagementProvider: Send + Sync {
    fn provider_kind(&self) -> KmsProviderKind;

    fn generate_data_key(
        &self,
        key_id: &str,
        aad: &[u8],
    ) -> BoltResult<(PlaintextDek, WrappedDataKey)>;

    fn decrypt_data_key(&self, wrapped: &WrappedDataKey, aad: &[u8]) -> BoltResult<PlaintextDek>;

    fn sign_audit_root(&self, key_id: &str, root_hash_hex: &str) -> BoltResult<Vec<u8>>;
}

/// AES-256-GCM encrypted payload paired with its unique 96-bit random nonce.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptedEnvelope {
    pub nonce: [u8; 12],
    #[serde(
        serialize_with = "serialize_base64",
        deserialize_with = "deserialize_bounded_bytes::<_, MAX_ENVELOPE_CIPHERTEXT_BYTES>"
    )]
    pub ciphertext: Vec<u8>,
}

/// Stateful AES-256-GCM envelope cipher for spill files, NVMe cache, and checkpoints.
///
/// Caches the expanded AES-256-GCM key schedule and enforces the NIST SP 800-38D 2^32
/// random-nonce invocation limit via an atomic counter.
///
/// # Example
/// ```
/// use bolt_security::{EnvelopeCipher, PlaintextDek};
///
/// let dek = PlaintextDek::from_bytes([0x42u8; 32]);
/// let cipher = EnvelopeCipher::new(&dek).unwrap();
/// let env = cipher.encrypt_payload(b"spill-page", b"tenant=7").unwrap();
/// let plain = cipher.decrypt_payload(&env, b"tenant=7").unwrap();
/// assert_eq!(plain, b"spill-page");
/// ```
pub struct EnvelopeCipher {
    // Workspace `Cargo.toml` enables `aes-gcm`'s `zeroize` feature, clearing the expanded key schedule on drop.
    cipher: Aes256Gcm,
    encrypt_count: AtomicU64,
}

impl std::fmt::Debug for EnvelopeCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EnvelopeCipher")
            .field("cipher", &"[REDACTED]")
            .field("encrypt_count", &self.encrypt_count.load(Ordering::Relaxed))
            .finish()
    }
}

impl EnvelopeCipher {
    /// Initializes a reusable cipher with a cached AES-256-GCM key schedule.
    pub fn new(dek: &PlaintextDek) -> BoltResult<Self> {
        let cipher = Aes256Gcm::new_from_slice(dek.as_bytes())
            .map_err(|e| BoltError::Internal(format!("AES-256-GCM init failed: {e}")))?;
        Ok(Self {
            cipher,
            encrypt_count: AtomicU64::new(0),
        })
    }

    /// Encrypts `plaintext` with a fresh 96-bit random nonce and authenticates `aad`,
    /// failing closed once [`MAX_AES_GCM_INVOCATIONS`] encryptions have been performed.
    pub fn encrypt_payload(&self, plaintext: &[u8], aad: &[u8]) -> BoltResult<EncryptedEnvelope> {
        let ct_len = plaintext.len().checked_add(AES_GCM_TAG_BYTES);
        if ct_len.is_none_or(|len| len > MAX_ENVELOPE_CIPHERTEXT_BYTES) {
            return Err(BoltError::SecurityViolation(format!(
                "envelope ciphertext length exceeds maximum {MAX_ENVELOPE_CIPHERTEXT_BYTES}"
            )));
        }
        if aad.len() > MAX_ENVELOPE_AAD_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "envelope AAD length {} exceeds maximum {MAX_ENVELOPE_AAD_BYTES}",
                aad.len()
            )));
        }
        self.encrypt_raw(plaintext, aad)
    }

    /// Internal encryptor skipping caller-facing AAD/ciphertext size caps so KEK wrapping
    /// can append its length-prefixed `key_id` domain binding to full-size caller AAD.
    fn encrypt_raw(&self, plaintext: &[u8], aad: &[u8]) -> BoltResult<EncryptedEnvelope> {
        // Guard against overshooting MAX_AES_GCM_INVOCATIONS on rejection.
        if self
            .encrypt_count
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                (cur < MAX_AES_GCM_INVOCATIONS).then_some(cur + 1)
            })
            .is_err()
        {
            return Err(BoltError::SecurityViolation(
                "AES-256-GCM invocation limit (2^32) exceeded; rotate key".to_string(),
            ));
        }
        let mut nonce_bytes = [0u8; 12];
        getrandom::fill(&mut nonce_bytes)
            .map_err(|e| BoltError::Internal(format!("RNG failure generating nonce: {e}")))?;

        let nonce = Nonce::from_slice(&nonce_bytes);
        let ciphertext = self
            .cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| {
                BoltError::SecurityViolation(format!("AES-256-GCM encrypt failed: {e}"))
            })?;

        Ok(EncryptedEnvelope {
            nonce: nonce_bytes,
            ciphertext,
        })
    }

    /// Decrypts and authenticates an [`EncryptedEnvelope`], failing closed on any tamper.
    pub fn decrypt_payload(&self, envelope: &EncryptedEnvelope, aad: &[u8]) -> BoltResult<Vec<u8>> {
        self.decrypt_slice(&envelope.nonce, &envelope.ciphertext, aad)
    }

    /// Zero-clone decryptor taking borrowed `nonce` and `ciphertext` slices directly.
    pub fn decrypt_slice(
        &self,
        nonce_bytes: &[u8; 12],
        ciphertext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>> {
        if ciphertext.len() > MAX_ENVELOPE_CIPHERTEXT_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "envelope ciphertext length {} exceeds maximum {MAX_ENVELOPE_CIPHERTEXT_BYTES}",
                ciphertext.len()
            )));
        }
        if aad.len() > MAX_ENVELOPE_AAD_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "envelope AAD length {} exceeds maximum {MAX_ENVELOPE_AAD_BYTES}",
                aad.len()
            )));
        }
        self.decrypt_raw(nonce_bytes, ciphertext, aad)
    }

    fn decrypt_raw(
        &self,
        nonce_bytes: &[u8; 12],
        ciphertext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>> {
        let nonce = Nonce::from_slice(nonce_bytes);
        self.cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|_| {
                BoltError::SecurityViolation(
                    "envelope decryption failed: authentication tag or AAD mismatch".to_string(),
                )
            })
    }

    /// Returns the number of encryptions performed with this cipher instance.
    pub fn encrypt_count(&self) -> u64 {
        self.encrypt_count.load(Ordering::Relaxed)
    }

    /// One-shot convenience encryptor; creates a fresh cipher instance whose counter starts at 0.
    /// Callers encrypting many messages under the same DEK must reuse a stateful [`EnvelopeCipher`]
    /// via [`Self::new`] + [`Self::encrypt_payload`] so `MAX_AES_GCM_INVOCATIONS` is enforced.
    pub fn encrypt(
        dek: &PlaintextDek,
        plaintext: &[u8],
        aad: &[u8],
    ) -> BoltResult<EncryptedEnvelope> {
        Self::new(dek)?.encrypt_payload(plaintext, aad)
    }

    /// One-shot convenience decryptor; prefer [`Self::new`] + [`Self::decrypt_payload`]
    /// on hot paths to reuse the expanded key schedule.
    pub fn decrypt(
        dek: &PlaintextDek,
        envelope: &EncryptedEnvelope,
        aad: &[u8],
    ) -> BoltResult<Vec<u8>> {
        Self::new(dek)?.decrypt_payload(envelope, aad)
    }
}

fn validate_key_id(key_id: &str) -> BoltResult<()> {
    if key_id.len() > MAX_KEY_ID_BYTES {
        return Err(BoltError::SecurityViolation(format!(
            "KMS key_id length {} exceeds maximum {MAX_KEY_ID_BYTES}",
            key_id.len()
        )));
    }
    Ok(())
}

fn derive_subkey(kek: &[u8; 32], parts: &[&[u8]]) -> Zeroizing<[u8; 32]> {
    let mut mac =
        <HmacSha256 as Mac>::new_from_slice(kek).expect("HMAC-SHA256 accepts any 32-byte KEK");
    for part in parts {
        mac.update(part);
    }
    let mut tag = mac.finalize().into_bytes();
    let mut out = Zeroizing::new([0u8; 32]);
    out.copy_from_slice(&tag);
    tag.zeroize();
    out
}

fn derive_provider_bound_subkey(
    kek: &[u8; 32],
    domain: &[u8],
    provider: KmsProviderKind,
    key_id: &str,
) -> Zeroizing<[u8; 32]> {
    let provider_tag = [LocalHsmKmsProvider::provider_aad_tag(provider)];
    let id_bytes = key_id.as_bytes();
    let id_len = (id_bytes.len() as u64).to_be_bytes();
    derive_subkey(kek, &[domain, &provider_tag, &id_len, id_bytes])
}

fn wrap_subkey_digest(wrap_subkey: &[u8; 32]) -> [u8; 32] {
    Sha256::digest(wrap_subkey).into()
}

struct KekSlot {
    version: u64,
    wrap_subkey: Zeroizing<[u8; 32]>,
    wrap_cipher: Arc<EnvelopeCipher>,
    audit_sign_key: Zeroizing<[u8; 32]>,
}

impl KekSlot {
    fn from_raw_kek(
        version: u64,
        provider: KmsProviderKind,
        key_id: &str,
        kek: &Zeroizing<[u8; 32]>,
        wrap_subkey: Zeroizing<[u8; 32]>,
    ) -> Self {
        let wrap_key = PlaintextDek(wrap_subkey.clone());
        let wrap_cipher =
            Arc::new(EnvelopeCipher::new(&wrap_key).expect("32-byte AES-256 wrap subkey is valid"));
        let audit_sign_key =
            derive_provider_bound_subkey(kek, AUDIT_ROOT_SIGN_DOMAIN, provider, key_id);
        Self {
            version,
            wrap_subkey,
            wrap_cipher,
            audit_sign_key,
        }
    }
}

/// Versioned KEK ring retaining prior versions for decryption after non-destructive rotation.
struct KekRing {
    next_version: u64,
    versions: Vec<KekSlot>,
    /// Bounded 4096-entry FIFO window of SHA-256 digests of retired `wrap_subkey`s to
    /// block KEK reuse; entries older than the 4096 most recent retirements roll out.
    retired_wrap_digests: VecDeque<[u8; 32]>,
}

impl KekRing {
    fn new() -> Self {
        Self {
            next_version: 1,
            versions: Vec::new(),
            retired_wrap_digests: VecDeque::new(),
        }
    }

    fn record_retired_digest(&mut self, wrap_subkey: &[u8; 32]) {
        if self.retired_wrap_digests.len() >= MAX_RETIRED_WRAP_SUBKEY_DIGESTS {
            self.retired_wrap_digests.pop_front();
        }
        self.retired_wrap_digests
            .push_back(wrap_subkey_digest(wrap_subkey));
    }

    fn push_version(
        &mut self,
        provider: KmsProviderKind,
        key_id: &str,
        kek: Zeroizing<[u8; 32]>,
    ) -> BoltResult<u64> {
        let wrap_subkey = derive_provider_bound_subkey(&kek, DEK_WRAP_DOMAIN, provider, key_id);
        let candidate_digest = wrap_subkey_digest(&wrap_subkey);
        let mut duplicate = 0u8;
        for slot in &self.versions {
            duplicate |= slot
                .wrap_subkey
                .as_slice()
                .ct_eq(wrap_subkey.as_slice())
                .unwrap_u8();
        }
        for retired_digest in &self.retired_wrap_digests {
            duplicate |= retired_digest
                .as_slice()
                .ct_eq(candidate_digest.as_slice())
                .unwrap_u8();
        }
        if duplicate != 0 {
            return Err(BoltError::SecurityViolation(
                "refusing to reuse KEK or derived wrap subkey material; would reset AES-GCM invocation counter"
                    .to_string(),
            ));
        }
        // Dropping the oldest version here would make every DEK it wrapped unreadable.
        if self.versions.len() >= MAX_RETAINED_KEK_VERSIONS {
            return Err(BoltError::InvalidArgument(format!(
                "KMS key_id '{key_id}' already retains {MAX_RETAINED_KEK_VERSIONS} KEK versions; \
                 re-wrap its data and call retire_kek_version first (oldest version: {})",
                self.versions[0].version
            )));
        }
        let version = self.next_version;
        self.next_version = self
            .next_version
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("KEK version counter overflow".to_string()))?;
        self.versions.push(KekSlot::from_raw_kek(
            version,
            provider,
            key_id,
            &kek,
            wrap_subkey,
        ));
        Ok(version)
    }

    fn retire_version(&mut self, version: u64) -> BoltResult<bool> {
        if self.active().version == version {
            return Err(BoltError::InvalidArgument(format!(
                "cannot retire active KEK version {version}"
            )));
        }
        if let Some(pos) = self
            .versions
            .iter()
            .position(|slot| slot.version == version)
        {
            let removed = self.versions.remove(pos);
            self.record_retired_digest(&removed.wrap_subkey);
            return Ok(true);
        }
        Ok(false)
    }

    fn active(&self) -> &KekSlot {
        self.versions
            .last()
            .expect("KekRing always has >=1 version")
    }
}

/// Pure-Rust software-isolated HSM slot modeling `craton-hsm-core` PKCS#11 v3.0.
///
/// shortcut: stores KEKs in process memory rather than hardware `cryptoki` HSM slots;
/// replace with real PKCS#11 / cloud KMS clients in air-gapped or BYOC deployments.
pub struct LocalHsmKmsProvider {
    slot_id: u32,
    kind: KmsProviderKind,
    keks: RwLock<HashMap<String, KekRing>>,
}

impl std::fmt::Debug for LocalHsmKmsProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self.keks.read().len();
        f.debug_struct("LocalHsmKmsProvider")
            .field("slot_id", &self.slot_id)
            .field("kind", &self.kind)
            .field("kek_count", &count)
            .finish()
    }
}

impl LocalHsmKmsProvider {
    /// Creates a provider modeling a `craton-hsm-core` PKCS#11 v3.0 slot.
    pub fn new_craton_hsm(slot_id: u32) -> Self {
        Self::with_provider_kind(slot_id, KmsProviderKind::CratonHsmPkcs11)
    }

    /// Creates a local provider tagged with any [`KmsProviderKind`].
    pub fn with_provider_kind(slot_id: u32, kind: KmsProviderKind) -> Self {
        Self {
            slot_id,
            kind,
            keks: RwLock::new(HashMap::new()),
        }
    }

    pub fn slot_id(&self) -> u32 {
        self.slot_id
    }

    /// Installs an explicit 256-bit Key Encryption Key under `key_id`, immediately deriving
    /// domain-separated DEK-wrapping and audit-signing subkeys.
    ///
    /// Non-destructive: if `key_id` already exists, prior versions remain decryptable while
    /// the newly provisioned key becomes active for new wraps and signatures.
    ///
    /// Fails without changing the active version or AES-GCM invocation counter in the cases
    /// listed on [`Self::provision_kek_zeroizing`].
    pub fn provision_kek(&self, key_id: impl Into<String>, mut kek: [u8; 32]) -> BoltResult<()> {
        let wrapped = Zeroizing::new(kek);
        kek.zeroize();
        self.provision_kek_zeroizing(key_id, wrapped)
    }

    /// Installs an explicit zeroizing 256-bit Key Encryption Key under `key_id`, immediately
    /// deriving domain-separated DEK-wrapping and audit-signing subkeys.
    ///
    /// Non-destructive: retains prior versions for decryption and marks the new key active.
    /// Rejects identical KEK / derived wrap-subkey material retained or retired under `key_id`,
    /// and a new version once [`MAX_RETAINED_KEK_VERSIONS`] are retained.
    pub fn provision_kek_zeroizing(
        &self,
        key_id: impl Into<String>,
        kek: Zeroizing<[u8; 32]>,
    ) -> BoltResult<()> {
        let key_id = key_id.into();
        validate_key_id(&key_id)?;
        let mut keks = self.keks.write();
        match keks.get_mut(&key_id) {
            Some(ring) => {
                ring.push_version(self.kind, &key_id, kek)?;
            }
            None => {
                let mut ring = KekRing::new();
                ring.push_version(self.kind, &key_id, kek)?;
                keks.insert(key_id, ring);
            }
        }
        Ok(())
    }

    /// Rotates `key_id` to a new 256-bit KEK while retaining prior versions for decryption.
    /// Returns the new version number.
    pub fn rotate_kek(&self, key_id: &str, mut new_kek: [u8; 32]) -> BoltResult<u64> {
        let wrapped = Zeroizing::new(new_kek);
        new_kek.zeroize();
        self.rotate_kek_zeroizing(key_id, wrapped)
    }

    /// Rotates `key_id` to a new zeroizing 256-bit KEK while retaining prior versions for
    /// decryption. Returns the new version number.
    /// Rejects identical KEK / derived wrap-subkey material retained or retired under `key_id`,
    /// and a new version once [`MAX_RETAINED_KEK_VERSIONS`] are retained.
    pub fn rotate_kek_zeroizing(
        &self,
        key_id: &str,
        new_kek: Zeroizing<[u8; 32]>,
    ) -> BoltResult<u64> {
        validate_key_id(key_id)?;
        let mut keks = self.keks.write();
        let ring = keks
            .get_mut(key_id)
            .ok_or_else(|| BoltError::NotFound(format!("KMS key_id not found: {key_id}")))?;
        ring.push_version(self.kind, key_id, new_kek)
    }

    /// Returns the active version number for `key_id`, if provisioned.
    pub fn active_kek_version(&self, key_id: &str) -> Option<u64> {
        self.keks
            .read()
            .get(key_id)
            .map(|ring| ring.active().version)
    }

    /// Retires a non-active KEK `version` for `key_id`, returning `Ok(true)` if removed or
    /// `Ok(false)` if that version is not retained. Refuses to retire the active version.
    pub fn retire_kek_version(&self, key_id: &str, version: u64) -> BoltResult<bool> {
        validate_key_id(key_id)?;
        let mut keks = self.keks.write();
        let ring = keks
            .get_mut(key_id)
            .ok_or_else(|| BoltError::NotFound(format!("KMS key_id not found: {key_id}")))?;
        ring.retire_version(version)
    }

    /// Generates and installs a random 256-bit Key Encryption Key under `key_id`.
    pub fn generate_kek(&self, key_id: impl Into<String>) -> BoltResult<()> {
        let mut kek = Zeroizing::new([0u8; 32]);
        getrandom::fill(kek.as_mut())
            .map_err(|e| BoltError::Internal(format!("RNG failure generating KEK: {e}")))?;
        self.provision_kek_zeroizing(key_id, kek)
    }

    /// Verifies a signature produced by [`Self::sign_audit_root`] against the active or any
    /// retained prior KEK version in constant time.
    pub fn verify_audit_root_signature(
        &self,
        key_id: &str,
        root_hash_hex: &str,
        signature: &[u8],
    ) -> BoltResult<()> {
        validate_key_id(key_id)?;
        let keks = self.keks.read();
        let ring = keks
            .get(key_id)
            .ok_or_else(|| BoltError::NotFound(format!("KMS key_id not found: {key_id}")))?;
        let mut matched = 0u8;
        for slot in ring.versions.iter().rev() {
            let mut sign_mac = <HmacSha256 as Mac>::new_from_slice(slot.audit_sign_key.as_slice())
                .map_err(|e| BoltError::Internal(format!("HMAC init failed: {e}")))?;
            sign_mac.update(root_hash_hex.as_bytes());
            let expected = sign_mac.finalize().into_bytes();
            matched |= expected.as_slice().ct_eq(signature).unwrap_u8();
        }
        if matched != 1 {
            return Err(BoltError::SecurityViolation(
                "audit root signature verification failed".to_string(),
            ));
        }
        Ok(())
    }

    fn active_wrap_cipher_for(&self, key_id: &str) -> BoltResult<Arc<EnvelopeCipher>> {
        self.keks
            .read()
            .get(key_id)
            .map(|ring| Arc::clone(&ring.active().wrap_cipher))
            .ok_or_else(|| BoltError::NotFound(format!("KMS key_id not found: {key_id}")))
    }

    fn audit_sign_key_for(&self, key_id: &str) -> BoltResult<Zeroizing<[u8; 32]>> {
        self.keks
            .read()
            .get(key_id)
            .map(|ring| ring.active().audit_sign_key.clone())
            .ok_or_else(|| BoltError::NotFound(format!("KMS key_id not found: {key_id}")))
    }

    fn provider_aad_tag(provider: KmsProviderKind) -> u8 {
        match provider {
            KmsProviderKind::AwsKms => 1,
            KmsProviderKind::GcpKms => 2,
            KmsProviderKind::AzureKeyVault => 3,
            KmsProviderKind::HashiCorpVault => 4,
            KmsProviderKind::CratonHsmPkcs11 => 5,
        }
    }

    #[cfg(test)]
    fn bind_aad(provider: KmsProviderKind, key_id: &str, aad: &[u8]) -> Vec<u8> {
        Self::bind_aad_into(provider, key_id, aad, |b| b.to_vec())
    }

    fn bind_aad_into<R>(
        provider: KmsProviderKind,
        key_id: &str,
        aad: &[u8],
        f: impl FnOnce(&[u8]) -> R,
    ) -> R {
        let id_bytes = key_id.as_bytes();
        let total = 1 + 8 + id_bytes.len() + aad.len();
        if total <= 128 {
            let mut stack = [0u8; 128];
            stack[0] = Self::provider_aad_tag(provider);
            stack[1..9].copy_from_slice(&(id_bytes.len() as u64).to_be_bytes());
            let mut off = 9;
            stack[off..off + id_bytes.len()].copy_from_slice(id_bytes);
            off += id_bytes.len();
            stack[off..off + aad.len()].copy_from_slice(aad);
            return f(&stack[..total]);
        }
        let mut bound = Vec::with_capacity(total);
        bound.push(Self::provider_aad_tag(provider));
        bound.extend_from_slice(&(id_bytes.len() as u64).to_be_bytes());
        bound.extend_from_slice(id_bytes);
        bound.extend_from_slice(aad);
        f(&bound)
    }
}

impl KeyManagementProvider for LocalHsmKmsProvider {
    fn provider_kind(&self) -> KmsProviderKind {
        self.kind
    }

    fn generate_data_key(
        &self,
        key_id: &str,
        aad: &[u8],
    ) -> BoltResult<(PlaintextDek, WrappedDataKey)> {
        validate_key_id(key_id)?;
        if aad.len() > MAX_ENVELOPE_AAD_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "KMS wrapped key AAD length exceeds maximum {MAX_ENVELOPE_AAD_BYTES}"
            )));
        }
        let wrap_cipher = self.active_wrap_cipher_for(key_id)?;

        let mut raw_dek = Zeroizing::new([0u8; 32]);
        getrandom::fill(raw_dek.as_mut())
            .map_err(|e| BoltError::Internal(format!("RNG failure generating DEK: {e}")))?;
        let dek = PlaintextDek(raw_dek);

        let wrapped_env = Self::bind_aad_into(self.kind, key_id, aad, |bound_aad| {
            wrap_cipher.encrypt_raw(dek.as_bytes(), bound_aad)
        })?;

        Ok((
            dek,
            WrappedDataKey {
                provider: self.kind,
                key_id: key_id.to_string(),
                nonce: wrapped_env.nonce,
                ciphertext: wrapped_env.ciphertext,
                aad: aad.to_vec(),
            },
        ))
    }

    fn decrypt_data_key(&self, wrapped: &WrappedDataKey, aad: &[u8]) -> BoltResult<PlaintextDek> {
        validate_key_id(&wrapped.key_id)?;
        if wrapped.ciphertext.len() > MAX_WRAPPED_KEY_CIPHERTEXT_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "wrapped key ciphertext length {} exceeds maximum {MAX_WRAPPED_KEY_CIPHERTEXT_BYTES}",
                wrapped.ciphertext.len()
            )));
        }
        if wrapped.aad.len() > MAX_ENVELOPE_AAD_BYTES || aad.len() > MAX_ENVELOPE_AAD_BYTES {
            return Err(BoltError::SecurityViolation(format!(
                "KMS wrapped key AAD length exceeds maximum {MAX_ENVELOPE_AAD_BYTES}"
            )));
        }
        if wrapped.provider != self.kind {
            return Err(BoltError::SecurityViolation(format!(
                "KMS provider mismatch: expected {:?}, got {:?}",
                self.kind, wrapped.provider
            )));
        }
        if wrapped.aad.as_slice() != aad {
            return Err(BoltError::SecurityViolation(
                "KMS wrapped key AAD mismatch".to_string(),
            ));
        }

        let raw = Self::bind_aad_into(wrapped.provider, &wrapped.key_id, aad, |bound_aad| {
            let keks = self.keks.read();
            let ring = keks.get(&wrapped.key_id).ok_or_else(|| {
                BoltError::NotFound(format!("KMS key_id not found: {}", wrapped.key_id))
            })?;
            // Try active KEK first without cloning all retained versions.
            ring.versions
                .iter()
                .rev()
                .find_map(|slot| {
                    slot.wrap_cipher
                        .decrypt_raw(&wrapped.nonce, &wrapped.ciphertext, bound_aad)
                        .ok()
                        .map(Zeroizing::new)
                })
                .ok_or_else(|| {
                    BoltError::SecurityViolation(
                        "KMS DEK unwrap failed: authentication tag mismatch".to_string(),
                    )
                })
        })?;
        if raw.len() != 32 {
            return Err(BoltError::SecurityViolation(
                "unwrapped DEK has invalid length (expected 32 bytes)".to_string(),
            ));
        }
        let mut out = Zeroizing::new([0u8; 32]);
        out.copy_from_slice(raw.as_slice());
        Ok(PlaintextDek(out))
    }

    fn sign_audit_root(&self, key_id: &str, root_hash_hex: &str) -> BoltResult<Vec<u8>> {
        validate_key_id(key_id)?;
        let signing_key = self.audit_sign_key_for(key_id)?;
        let mut sign_mac = <HmacSha256 as Mac>::new_from_slice(signing_key.as_slice())
            .map_err(|e| BoltError::Internal(format!("HMAC init failed: {e}")))?;
        sign_mac.update(root_hash_hex.as_bytes());
        Ok(sign_mac.finalize().into_bytes().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_cipher_enforces_nist_invocation_limit() {
        let dek = PlaintextDek::from_bytes([0x33u8; 32]);
        let cipher = EnvelopeCipher::new(&dek).expect("cipher init");
        cipher
            .encrypt_count
            .store(MAX_AES_GCM_INVOCATIONS - 1, Ordering::Relaxed);

        // Final allowed invocation succeeds.
        let env = cipher.encrypt_payload(b"ok", b"aad").expect("last allowed");
        assert_eq!(cipher.decrypt_payload(&env, b"aad").unwrap(), b"ok");
        assert_eq!(cipher.encrypt_count(), MAX_AES_GCM_INVOCATIONS);

        // Next invocation fails closed without overshooting encrypt_count.
        let err = cipher
            .encrypt_payload(b"over-limit", b"aad")
            .expect_err("must reject beyond 2^32");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert_eq!(cipher.encrypt_count(), MAX_AES_GCM_INVOCATIONS);
    }

    #[test]
    fn provision_kek_zeroizing_supports_wrap_and_unwrap() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek_zeroizing("k1", Zeroizing::new([0x42u8; 32]))
            .expect("provision");
        let (dek, wrapped) = kms.generate_data_key("k1", b"tenant-1").expect("gen");
        let unwrapped = kms.decrypt_data_key(&wrapped, b"tenant-1").expect("unwrap");
        assert_eq!(dek.as_bytes(), unwrapped.as_bytes());
    }

    #[test]
    fn kek_rotation_and_reprovision_retain_prior_versions_for_decryption() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        assert!(matches!(
            kms.rotate_kek("missing", [0x11u8; 32]),
            Err(BoltError::NotFound(_))
        ));

        // Provision v1 and wrap DEK + sign audit root.
        kms.provision_kek("kek-rot", [0x11u8; 32])
            .expect("provision");
        assert_eq!(kms.active_kek_version("kek-rot"), Some(1));
        let (dek1, wrapped1) = kms.generate_data_key("kek-rot", b"t1").expect("wrap v1");
        let sig1 = kms.sign_audit_root("kek-rot", "deadbeef").expect("sign v1");

        // Rotate to v2 and wrap another DEK + sign another audit root.
        let v2 = kms.rotate_kek("kek-rot", [0x22u8; 32]).expect("rotate v2");
        assert_eq!(v2, 2);
        assert_eq!(kms.active_kek_version("kek-rot"), Some(2));
        let (dek2, wrapped2) = kms.generate_data_key("kek-rot", b"t1").expect("wrap v2");
        let sig2 = kms.sign_audit_root("kek-rot", "cafebabe").expect("sign v2");

        // Both v1 and v2 DEKs unwrap cleanly, and both signatures verify.
        assert_eq!(
            kms.decrypt_data_key(&wrapped1, b"t1").unwrap().as_bytes(),
            dek1.as_bytes()
        );
        assert_eq!(
            kms.decrypt_data_key(&wrapped2, b"t1").unwrap().as_bytes(),
            dek2.as_bytes()
        );
        kms.verify_audit_root_signature("kek-rot", "deadbeef", &sig1)
            .expect("v1 sig still valid after rotation");
        kms.verify_audit_root_signature("kek-rot", "cafebabe", &sig2)
            .expect("v2 sig valid");

        // New provision_kek on the same key_id is also non-destructive (v3).
        kms.provision_kek("kek-rot", [0x33u8; 32])
            .expect("provision");
        assert_eq!(kms.active_kek_version("kek-rot"), Some(3));
        let (dek3, wrapped3) = kms.generate_data_key("kek-rot", b"t1").expect("wrap v3");
        assert_eq!(
            kms.decrypt_data_key(&wrapped1, b"t1").unwrap().as_bytes(),
            dek1.as_bytes()
        );
        assert_eq!(
            kms.decrypt_data_key(&wrapped2, b"t1").unwrap().as_bytes(),
            dek2.as_bytes()
        );
        assert_eq!(
            kms.decrypt_data_key(&wrapped3, b"t1").unwrap().as_bytes(),
            dek3.as_bytes()
        );

        // Wrong AAD still fails closed across all versions.
        assert!(matches!(
            kms.decrypt_data_key(&wrapped1, b"wrong"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            kms.verify_audit_root_signature("kek-rot", "deadbeef", b"bad"),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn retire_kek_version_and_max_retained_bound_enforced() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        assert!(matches!(
            kms.retire_kek_version("missing", 1),
            Err(BoltError::NotFound(_))
        ));

        kms.provision_kek("kek-cap", [0x01u8; 32])
            .expect("provision");
        let (dek1, wrapped1) = kms.generate_data_key("kek-cap", b"aad").unwrap();
        let sig1 = kms.sign_audit_root("kek-cap", "root1").unwrap();

        let v2 = kms.rotate_kek("kek-cap", [0x02u8; 32]).unwrap();
        let (dek2, wrapped2) = kms.generate_data_key("kek-cap", b"aad").unwrap();
        assert_eq!(v2, 2);

        // Refuses to retire active version.
        assert!(matches!(
            kms.retire_kek_version("kek-cap", v2),
            Err(BoltError::InvalidArgument(_))
        ));

        // Retiring non-active v1 removes it; repeating returns Ok(false).
        assert!(kms.retire_kek_version("kek-cap", 1).unwrap());
        assert!(!kms.retire_kek_version("kek-cap", 1).unwrap());
        assert!(matches!(
            kms.decrypt_data_key(&wrapped1, b"aad"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            kms.verify_audit_root_signature("kek-cap", "root1", &sig1),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(
            kms.decrypt_data_key(&wrapped2, b"aad").unwrap().as_bytes(),
            dek2.as_bytes()
        );
        let _ = dek1;

        // At MAX_RETAINED_KEK_VERSIONS a rotation fails instead of dropping the oldest version (v2).
        let distinct_kek = |i: u64| {
            let mut key = [0u8; 32];
            key[0..8].copy_from_slice(&i.to_le_bytes());
            key
        };
        let last = MAX_RETAINED_KEK_VERSIONS as u64 + 1;
        for i in 3..=last {
            assert_eq!(kms.rotate_kek("kek-cap", distinct_kek(i)).unwrap(), i);
        }
        for res in [
            kms.rotate_kek("kek-cap", distinct_kek(last + 1))
                .map(|_| ()),
            kms.provision_kek("kek-cap", distinct_kek(last + 1)),
        ] {
            assert!(
                matches!(res, Err(BoltError::InvalidArgument(ref m)) if m.contains("retire_kek_version"))
            );
        }
        assert_eq!(kms.active_kek_version("kek-cap"), Some(last));
        assert_eq!(
            kms.decrypt_data_key(&wrapped2, b"aad").unwrap().as_bytes(),
            dek2.as_bytes()
        );

        // Explicit retirement frees the slot; the failed attempts did not burn a version number.
        assert!(kms.retire_kek_version("kek-cap", 2).unwrap());
        assert_eq!(
            kms.rotate_kek("kek-cap", distinct_kek(last + 1)).unwrap(),
            last + 1
        );
    }

    #[test]
    fn reprovision_and_rotate_reject_identical_kek_without_resetting_counter() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        let k1 = [0x19u8; 32];
        let k2 = [0x29u8; 32];
        kms.provision_kek_zeroizing("kek-dup", Zeroizing::new(k1))
            .expect("initial provision");
        let _ = kms.generate_data_key("kek-dup", b"aad-1").expect("wrap 1");
        let count_before = kms
            .active_wrap_cipher_for("kek-dup")
            .unwrap()
            .encrypt_count();
        assert_eq!(count_before, 1);

        // Re-provisioning identical active KEK via zeroizing API fails closed.
        let err = kms
            .provision_kek_zeroizing("kek-dup", Zeroizing::new(k1))
            .expect_err("same-key reprovision must fail");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert_eq!(kms.active_kek_version("kek-dup"), Some(1));
        assert_eq!(
            kms.active_wrap_cipher_for("kek-dup")
                .unwrap()
                .encrypt_count(),
            count_before
        );

        // Plain-array wrapper must also refuse to reset version or invocation counter.
        assert!(matches!(
            kms.provision_kek("kek-dup", k1),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(kms.active_kek_version("kek-dup"), Some(1));
        assert_eq!(
            kms.active_wrap_cipher_for("kek-dup")
                .unwrap()
                .encrypt_count(),
            count_before
        );

        // Rotating to the active KEK fails closed.
        assert!(matches!(
            kms.rotate_kek("kek-dup", k1),
            Err(BoltError::SecurityViolation(_))
        ));

        // Rotating to a distinct KEK succeeds, but rotating back to retained k1 fails closed.
        assert_eq!(kms.rotate_kek("kek-dup", k2).expect("rotate k2"), 2);
        assert!(matches!(
            kms.rotate_kek("kek-dup", k1),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(kms.active_kek_version("kek-dup"), Some(2));
    }

    #[test]
    fn wrapped_data_key_and_envelope_enforce_size_limits_on_deserialize_and_decrypt() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("kek-bounds", [0x55u8; 32])
            .expect("provision");
        let (dek, valid_wrapped) = kms.generate_data_key("kek-bounds", b"ok").expect("wrap");

        // Round-trip valid WrappedDataKey and EncryptedEnvelope.
        let w_json = serde_json::to_string(&valid_wrapped).expect("ser wrapped");
        let w_de: WrappedDataKey = serde_json::from_str(&w_json).expect("de wrapped");
        assert_eq!(w_de, valid_wrapped);

        let valid_env = EnvelopeCipher::encrypt(&dek, b"hello", b"ok").expect("enc");
        let e_json = serde_json::to_string(&valid_env).expect("ser env");
        let e_de: EncryptedEnvelope = serde_json::from_str(&e_json).expect("de env");
        assert_eq!(e_de, valid_env);

        // Deserialization rejects oversized WrappedDataKey ciphertext and aad.
        let bad_wrapped_ct = serde_json::json!({
            "provider": "CratonHsmPkcs11",
            "key_id": "kek-bounds",
            "nonce": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "ciphertext": vec![0u8; MAX_WRAPPED_KEY_CIPHERTEXT_BYTES + 1],
            "aad": [],
        });
        assert!(serde_json::from_value::<WrappedDataKey>(bad_wrapped_ct).is_err());

        let bad_wrapped_aad_json = format!(
            r#"{{"provider":"CratonHsmPkcs11","key_id":"kek-bounds","nonce":[0,0,0,0,0,0,0,0,0,0,0,0],"ciphertext":[],"aad":[{}]}}"#,
            vec!["0"; MAX_ENVELOPE_AAD_BYTES + 1].join(",")
        );
        assert!(serde_json::from_str::<WrappedDataKey>(&bad_wrapped_aad_json).is_err());

        // Runtime decrypt_data_key rejects oversized ciphertext and AAD.
        let mut oversized_ct = valid_wrapped.clone();
        oversized_ct.ciphertext = vec![0u8; MAX_WRAPPED_KEY_CIPHERTEXT_BYTES + 1];
        assert!(matches!(
            kms.decrypt_data_key(&oversized_ct, b"ok"),
            Err(BoltError::SecurityViolation(_))
        ));
        let mut oversized_aad = valid_wrapped;
        oversized_aad.aad = vec![0u8; MAX_ENVELOPE_AAD_BYTES + 1];
        assert!(matches!(
            kms.decrypt_data_key(&oversized_aad, b"ok"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            kms.decrypt_data_key(&w_de, &vec![0u8; MAX_ENVELOPE_AAD_BYTES + 1]),
            Err(BoltError::SecurityViolation(_))
        ));

        // Runtime EnvelopeCipher::decrypt rejects oversized ciphertext and AAD.
        let oversized_env = EncryptedEnvelope {
            nonce: [0u8; 12],
            ciphertext: vec![0u8; MAX_ENVELOPE_CIPHERTEXT_BYTES + 1],
        };
        assert!(matches!(
            EnvelopeCipher::decrypt(&dek, &oversized_env, b"ok"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            EnvelopeCipher::decrypt(&dek, &valid_env, &vec![0u8; MAX_ENVELOPE_AAD_BYTES + 1]),
            Err(BoltError::SecurityViolation(_))
        ));

        // Deserialization rejects oversized EncryptedEnvelope ciphertext before finishing array.
        let mut huge_env_json = String::with_capacity(MAX_ENVELOPE_CIPHERTEXT_BYTES * 2 + 64);
        huge_env_json.push_str(r#"{"nonce":[0,0,0,0,0,0,0,0,0,0,0,0],"ciphertext":["#);
        for i in 0..=MAX_ENVELOPE_CIPHERTEXT_BYTES {
            if i > 0 {
                huge_env_json.push(',');
            }
            huge_env_json.push('0');
        }
        huge_env_json.push_str("]}");
        assert!(serde_json::from_str::<EncryptedEnvelope>(&huge_env_json).is_err());
    }

    #[test]
    fn kms_max_aad_round_trips_and_encrypt_enforces_bounds() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("kek-max-aad", [0x77u8; 32])
            .expect("provision");

        // Full MAX_ENVELOPE_AAD_BYTES must wrap, serialize, and unwrap even with bound_aad prefix.
        let max_aad = vec![b'a'; MAX_ENVELOPE_AAD_BYTES];
        let (dek, wrapped) = kms
            .generate_data_key("kek-max-aad", &max_aad)
            .expect("wrap with max AAD");
        let json = serde_json::to_string(&wrapped).expect("ser wrapped");
        let roundtrip: WrappedDataKey = serde_json::from_str(&json).expect("de wrapped");
        let unwrapped = kms
            .decrypt_data_key(&roundtrip, &max_aad)
            .expect("unwrap with max AAD");
        assert_eq!(dek.as_bytes(), unwrapped.as_bytes());

        // Over-limit AAD must be rejected before incrementing the wrap cipher counter.
        let count_before = kms
            .active_wrap_cipher_for("kek-max-aad")
            .unwrap()
            .encrypt_count();
        let over_aad = vec![b'b'; MAX_ENVELOPE_AAD_BYTES + 1];
        assert!(matches!(
            kms.generate_data_key("kek-max-aad", &over_aad),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(
            kms.active_wrap_cipher_for("kek-max-aad")
                .unwrap()
                .encrypt_count(),
            count_before
        );

        // EnvelopeCipher::encrypt_payload rejects over-limit AAD and plaintext+tag before bumping counter.
        let cipher = EnvelopeCipher::new(&dek).expect("cipher init");
        assert!(matches!(
            cipher.encrypt_payload(b"ok", &over_aad),
            Err(BoltError::SecurityViolation(_))
        ));
        let over_pt = vec![0u8; MAX_ENVELOPE_CIPHERTEXT_BYTES - AES_GCM_TAG_BYTES + 1];
        assert!(matches!(
            cipher.encrypt_payload(&over_pt, b"ok"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert_eq!(cipher.encrypt_count(), 0);
    }

    #[test]
    fn audit_root_signing_key_binds_key_id() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        let shared_kek = [0x44u8; 32];
        kms.provision_kek("audit-a", shared_kek).expect("provision");
        kms.provision_kek("audit-b", shared_kek).expect("provision");

        let sig_a = kms.sign_audit_root("audit-a", "deadbeef").expect("sign a");
        let sig_b = kms.sign_audit_root("audit-b", "deadbeef").expect("sign b");
        assert_ne!(sig_a, sig_b);

        kms.verify_audit_root_signature("audit-a", "deadbeef", &sig_a)
            .expect("verify a");
        assert!(matches!(
            kms.verify_audit_root_signature("audit-b", "deadbeef", &sig_a),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn kek_ring_push_version_returns_error_on_u64_max_overflow() {
        let mut ring = KekRing::new();
        ring.next_version = u64::MAX;
        let err = ring
            .push_version(
                KmsProviderKind::CratonHsmPkcs11,
                "kek-overflow",
                Zeroizing::new([0x88u8; 32]),
            )
            .expect_err("overflow must fail");
        assert!(matches!(err, BoltError::Internal(_)));
        assert!(ring.versions.is_empty());
        assert_eq!(ring.next_version, u64::MAX);
    }

    #[test]
    fn wrap_subkey_binds_key_id_distinctly() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        let shared_kek = [0x66u8; 32];
        kms.provision_kek("wrap-a", shared_kek).expect("provision");
        kms.provision_kek("wrap-b", shared_kek).expect("provision");

        let (subkey_a, cipher_b) = {
            let keks = kms.keks.read();
            (
                keks["wrap-a"].active().wrap_subkey.clone(),
                Arc::clone(&keks["wrap-b"].active().wrap_cipher),
            )
        };
        let subkey_b = kms.keks.read()["wrap-b"].active().wrap_subkey.clone();
        assert_ne!(
            subkey_a.as_slice(),
            subkey_b.as_slice(),
            "identical raw KEK under distinct key_ids must derive distinct wrap subkeys"
        );

        // Even with identical raw KEK and matching bound AAD, wrap-b's AES-GCM key must fail to unwrap wrap-a's ciphertext.
        let (_, wrapped_a) = kms
            .generate_data_key("wrap-a", b"tenant-1")
            .expect("wrap a");
        let bound_aad_a =
            LocalHsmKmsProvider::bind_aad(KmsProviderKind::CratonHsmPkcs11, "wrap-a", b"tenant-1");
        assert!(cipher_b
            .decrypt_raw(&wrapped_a.nonce, &wrapped_a.ciphertext, &bound_aad_a)
            .is_err());
    }

    #[test]
    fn retired_kek_wrap_subkeys_cannot_be_reimported() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        let mut v1_kek = [0u8; 32];
        v1_kek[0..8].copy_from_slice(&1u64.to_le_bytes());
        kms.provision_kek("kek-hist", v1_kek).expect("provision");

        for i in 2..=11u64 {
            let mut key = [0u8; 32];
            key[0..8].copy_from_slice(&i.to_le_bytes());
            kms.rotate_kek("kek-hist", key).expect("rotate");
        }
        assert!(kms.retire_kek_version("kek-hist", 1).unwrap());

        // Re-importing retired v1 must fail closed through both entry points.
        assert!(matches!(
            kms.rotate_kek("kek-hist", v1_kek),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            kms.provision_kek_zeroizing("kek-hist", Zeroizing::new(v1_kek)),
            Err(BoltError::SecurityViolation(_))
        ));

        // Explicitly retired non-active key must also be rejected on re-import.
        let mut v_ret = [0u8; 32];
        v_ret[0..8].copy_from_slice(&10u64.to_le_bytes());
        assert!(kms.retire_kek_version("kek-hist", 10).unwrap());
        assert!(matches!(
            kms.rotate_kek("kek-hist", v_ret),
            Err(BoltError::SecurityViolation(_))
        ));

        // Retired digest history stays strictly bounded at MAX_RETIRED_WRAP_SUBKEY_DIGESTS.
        let mut ring = KekRing::new();
        for i in 0..=(MAX_RETIRED_WRAP_SUBKEY_DIGESTS as u64 + 10) {
            let mut key = [0u8; 32];
            key[0..8].copy_from_slice(&i.to_le_bytes());
            ring.record_retired_digest(&key);
        }
        assert_eq!(
            ring.retired_wrap_digests.len(),
            MAX_RETIRED_WRAP_SUBKEY_DIGESTS
        );
    }

    #[test]
    fn wrapped_data_key_and_kms_enforce_max_key_id_bytes() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("kek-ok", [0x55; 32]).expect("provision");
        let (_, valid) = kms.generate_data_key("kek-ok", b"ctx").unwrap();

        // Exact boundary JSON deserializes; one byte over fails closed.
        let mut at_limit = valid.clone();
        at_limit.key_id = "k".repeat(MAX_KEY_ID_BYTES);
        let json_ok = serde_json::to_string(&at_limit).unwrap();
        let parsed: WrappedDataKey = serde_json::from_str(&json_ok).expect("MAX_KEY_ID_BYTES ok");
        assert_eq!(parsed.key_id.len(), MAX_KEY_ID_BYTES);

        let mut over_limit = valid.clone();
        over_limit.key_id = "k".repeat(MAX_KEY_ID_BYTES + 1);
        let json_bad = serde_json::to_string(&over_limit).unwrap();
        let de_err = serde_json::from_str::<WrappedDataKey>(&json_bad)
            .expect_err("oversized key_id must fail deserialization");
        assert!(de_err.to_string().contains("exceeds maximum"));

        // Direct API calls enforce the same bound before key lookup.
        assert!(matches!(
            kms.generate_data_key(&over_limit.key_id, b"ctx"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            kms.decrypt_data_key(&over_limit, b"ctx"),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn provision_kek_zeroizing_rejects_oversized_key_id_without_inserting() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        let oversized = "k".repeat(MAX_KEY_ID_BYTES + 1);
        let err = kms
            .provision_kek_zeroizing(oversized.clone(), Zeroizing::new([0x33; 32]))
            .expect_err("oversized key_id must fail provisioning");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(kms.active_kek_version(&oversized).is_none());
    }

    #[test]
    fn sign_audit_root_enforces_max_key_id_bytes_and_bind_aad_binds_provider() {
        let kms = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::AwsKms);
        let oversized = "k".repeat(MAX_KEY_ID_BYTES + 1);
        assert!(matches!(
            kms.sign_audit_root(&oversized, "deadbeef"),
            Err(BoltError::SecurityViolation(_))
        ));

        let shared_kek = [0x66u8; 32];
        kms.provision_kek("k-prov", shared_kek).expect("provision");
        let (_, wrapped) = kms.generate_data_key("k-prov", b"aad").expect("wrap");

        let other = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::GcpKms);
        other
            .provision_kek("k-prov", shared_kek)
            .expect("provision other");
        let other_cipher = other.active_wrap_cipher_for("k-prov").unwrap();
        let other_bound_aad =
            LocalHsmKmsProvider::bind_aad(KmsProviderKind::GcpKms, "k-prov", b"aad");
        assert!(other_cipher
            .decrypt_raw(&wrapped.nonce, &wrapped.ciphertext, &other_bound_aad)
            .is_err());
    }

    #[test]
    fn decrypt_data_key_rejects_stripped_empty_aad() {
        let kms = LocalHsmKmsProvider::new_craton_hsm(0);
        kms.provision_kek("k-aad", [0x55u8; 32]).expect("provision");
        let (_, mut wrapped) = kms
            .generate_data_key("k-aad", b"tenant:1")
            .expect("generate");
        wrapped.aad.clear();
        let err = kms
            .decrypt_data_key(&wrapped, b"tenant:1")
            .expect_err("stripped empty wrapped.aad must be rejected");
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(err.to_string().contains("AAD mismatch"));
    }

    #[test]
    fn kms_rejects_oversized_key_id_on_rotate_retire_verify_and_binds_provider_to_audit_sign_key() {
        let aws = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::AwsKms);
        let oversized = "k".repeat(MAX_KEY_ID_BYTES + 1);
        assert!(matches!(
            aws.rotate_kek_zeroizing(&oversized, Zeroizing::new([0x11; 32])),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            aws.retire_kek_version(&oversized, 1),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            aws.verify_audit_root_signature(&oversized, "deadbeef", &[0u8; 32]),
            Err(BoltError::SecurityViolation(_))
        ));

        // Same KEK + key_id under different KmsProviderKind must derive distinct audit_sign_key.
        let shared_kek = [0x99u8; 32];
        aws.provision_kek("audit-k", shared_kek).unwrap();
        let gcp = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::GcpKms);
        gcp.provision_kek("audit-k", shared_kek).unwrap();

        let aws_sig = aws.sign_audit_root("audit-k", "root-hex").unwrap();
        let gcp_sig = gcp.sign_audit_root("audit-k", "root-hex").unwrap();
        assert_ne!(aws_sig, gcp_sig);
        aws.verify_audit_root_signature("audit-k", "root-hex", &aws_sig)
            .unwrap();
        assert!(matches!(
            gcp.verify_audit_root_signature("audit-k", "root-hex", &aws_sig),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn wrap_subkey_binds_provider_kind_distinctly() {
        let shared_kek = [0x77u8; 32];
        let aws = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::AwsKms);
        let gcp = LocalHsmKmsProvider::with_provider_kind(0, KmsProviderKind::GcpKms);
        aws.provision_kek("shared-id", shared_kek).unwrap();
        gcp.provision_kek("shared-id", shared_kek).unwrap();

        let aws_subkey = aws.keks.read()["shared-id"].active().wrap_subkey.clone();
        let (gcp_subkey, gcp_cipher) = {
            let keks = gcp.keks.read();
            let slot = keks["shared-id"].active();
            (slot.wrap_subkey.clone(), Arc::clone(&slot.wrap_cipher))
        };
        assert_ne!(
            aws_subkey.as_slice(),
            gcp_subkey.as_slice(),
            "identical raw KEK and key_id under distinct KmsProviderKind must derive distinct wrap subkeys"
        );

        let (_, wrapped_aws) = aws
            .generate_data_key("shared-id", b"tenant-1")
            .expect("wrap aws");
        let aws_bound_aad =
            LocalHsmKmsProvider::bind_aad(KmsProviderKind::AwsKms, "shared-id", b"tenant-1");
        assert!(gcp_cipher
            .decrypt_raw(&wrapped_aws.nonce, &wrapped_aws.ciphertext, &aws_bound_aad)
            .is_err());
    }
}
