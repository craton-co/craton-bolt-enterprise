// SPDX-License-Identifier: BUSL-1.1

//! Authenticated encryption hook and built-in AES-256-GCM spill cipher with key rotation.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Key, Nonce};
use bolt_core_spi::{BoltError, BoltResult};
use parking_lot::RwLock;
use zeroize::Zeroizing;

/// NIST SP 800-38D §8.3 random 96-bit nonce invocation limit (2^32) per AES-256-GCM key.
pub const MAX_GCM_INVOCATIONS: u64 = 1u64 << 32;

pub(crate) const KEY_ID_LEN: usize = 4;
pub(crate) const NONCE_LEN: usize = 12;
pub(crate) const TAG_LEN: usize = 16;
const BLOCK_AAD_LEN: usize = 16;

/// Optional authenticated encryption hook for Tier 2 NVMe spill files.
///
/// Note: [`super::SpillManager::reserve_spill_budget`] assumes up to 32 bytes of ciphertext
/// overhead (matching [`Aes256GcmSpillCipher`]); hooks with larger overhead still
/// enforce the NVMe budget accurately during commit.
///
/// Key IDs returned by [`Self::current_key_id`] must be monotonically non-decreasing when
/// paired with [`Aes256GcmSpillCipher::prune_keys_before`] (or any equivalent pruning policy
/// driven by [`super::SpillManager::min_live_key_id`]).
pub trait BlockCipherHook: Send + Sync {
    fn encrypt(&self, plaintext: &[u8], aad: &[u8]) -> BoltResult<Vec<u8>>;
    fn decrypt(&self, ciphertext: &[u8], aad: &[u8]) -> BoltResult<Vec<u8>>;

    /// Active encryption key ID for rotation-aware pruning and lazy compaction re-encryption.
    ///
    /// Must be monotonically non-decreasing when paired with `prune_keys_before`.
    /// Custom implementations that do not support key rotation can keep the default `None`.
    fn current_key_id(&self) -> Option<u64> {
        None
    }

    /// Encrypt `plaintext`, returning the ciphertext and the key ID used.
    ///
    /// The returned ID must never be newer than the key used: pruning would drop that key.
    fn encrypt_with_key_id(
        &self,
        plaintext: &[u8],
        aad: &[u8],
    ) -> BoltResult<(Vec<u8>, Option<u64>)> {
        // Read first: a rotation in between then only keeps the old key longer than needed.
        let key_id = self.current_key_id();
        Ok((self.encrypt(plaintext, aad)?, key_id))
    }
}

struct KeySlot {
    cipher: Aes256Gcm,
    pub(crate) encrypt_count: AtomicU64,
}

impl KeySlot {
    fn new(key: Zeroizing<[u8; 32]>) -> Self {
        let cipher = Aes256Gcm::new(Key::<Aes256Gcm>::from_slice(key.as_slice()));
        Self {
            cipher,
            encrypt_count: AtomicU64::new(0),
        }
    }
}

enum BoundAad {
    Stack([u8; KEY_ID_LEN + BLOCK_AAD_LEN]),
    Heap(Vec<u8>),
}

impl BoundAad {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Stack(buf) => buf.as_slice(),
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

fn bind_key_id_aad(key_id: u32, aad: &[u8]) -> BoundAad {
    let kid_bytes = key_id.to_le_bytes();
    if aad.len() == BLOCK_AAD_LEN {
        let mut buf = [0u8; KEY_ID_LEN + BLOCK_AAD_LEN];
        buf[..KEY_ID_LEN].copy_from_slice(&kid_bytes);
        buf[KEY_ID_LEN..].copy_from_slice(aad);
        BoundAad::Stack(buf)
    } else {
        let mut bound = Vec::with_capacity(KEY_ID_LEN + aad.len());
        bound.extend_from_slice(&kid_bytes);
        bound.extend_from_slice(aad);
        BoundAad::Heap(bound)
    }
}

/// Built-in AES-256-GCM spill cipher with cached key schedule (raw key material zeroized
/// immediately after expansion) and live `key_id` rotation so previous keys remain decryptable
/// for live spilled blocks.
///
/// Enforces the NIST SP 800-38D §8.3 2^32 random-nonce invocation limit per key.
pub struct Aes256GcmSpillCipher {
    keys: RwLock<Vec<Option<Arc<KeySlot>>>>,
}

impl fmt::Debug for Aes256GcmSpillCipher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let keys = self.keys.read();
        let active_id = keys.len().saturating_sub(1);
        let live_keys = keys.iter().filter(|s| s.is_some()).count();
        let active_count = keys
            .last()
            .and_then(Option::as_ref)
            .map_or(0, |s| s.encrypt_count.load(Ordering::Relaxed));
        f.debug_struct("Aes256GcmSpillCipher")
            .field("active_key_id", &active_id)
            .field("key_count", &live_keys)
            .field("encrypt_count", &active_count)
            .finish_non_exhaustive()
    }
}

impl Aes256GcmSpillCipher {
    pub fn new(key: [u8; 32]) -> Self {
        let slot = Arc::new(KeySlot::new(Zeroizing::new(key)));
        Self {
            keys: RwLock::new(vec![Some(slot)]),
        }
    }

    pub fn generate() -> BoltResult<Self> {
        let mut key = Zeroizing::new([0u8; 32]);
        getrandom::fill(key.as_mut()).map_err(|e| {
            BoltError::Internal(format!("CSPRNG failure generating spill key: {e}"))
        })?;
        let slot = Arc::new(KeySlot::new(key));
        Ok(Self {
            keys: RwLock::new(vec![Some(slot)]),
        })
    }

    /// Rotate to a fresh 256-bit key while retaining previous keys by `key_id` for decryption.
    /// Returns the newly assigned `key_id`.
    // shortcut: key_id is u32 (~4.29B rotations); switch to u64 if a cipher ever exceeds u32::MAX rotations.
    pub fn rotate_key(&self, new_key: [u8; 32]) -> u32 {
        let slot = Arc::new(KeySlot::new(Zeroizing::new(new_key)));
        let mut keys = self.keys.write();
        keys.push(Some(slot));
        u32::try_from(keys.len() - 1).expect("key_id fits in u32")
    }

    /// Return the currently active encryption `key_id`.
    pub fn active_key_id(&self) -> u32 {
        let keys = self.keys.read();
        u32::try_from(keys.len().saturating_sub(1)).expect("key_id fits in u32")
    }

    /// Drop and zeroize retained keys with `key_id < min_key_id`, never pruning
    /// the currently active encryption key. Returns the number of keys pruned.
    pub fn prune_keys_before(&self, min_key_id: u64) -> usize {
        let mut keys = self.keys.write();
        let active_idx = keys.len().saturating_sub(1);
        let limit = usize::try_from(min_key_id)
            .unwrap_or(active_idx)
            .min(active_idx);
        let mut pruned = 0usize;
        for slot in &mut keys[..limit] {
            if slot.take().is_some() {
                pruned += 1;
            }
        }
        pruned
    }

    #[cfg(test)]
    pub(crate) fn set_encrypt_count_for_test(&self, key_id: usize, count: u64) {
        let keys = self.keys.read();
        keys[key_id]
            .as_ref()
            .unwrap()
            .encrypt_count
            .store(count, Ordering::Relaxed);
    }
}

impl BlockCipherHook for Aes256GcmSpillCipher {
    fn current_key_id(&self) -> Option<u64> {
        Some(u64::from(Self::active_key_id(self)))
    }

    fn encrypt_with_key_id(
        &self,
        plaintext: &[u8],
        aad: &[u8],
    ) -> BoltResult<(Vec<u8>, Option<u64>)> {
        let (key_id, slot) = {
            let keys = self.keys.read();
            let key_id = u32::try_from(keys.len() - 1).expect("key_id fits in u32");
            let slot = keys
                .last()
                .and_then(Option::as_ref)
                .map(Arc::clone)
                .expect("active spill key is never pruned");
            (key_id, slot)
        };
        if slot
            .encrypt_count
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                (c < MAX_GCM_INVOCATIONS).then_some(c + 1)
            })
            .is_err()
        {
            return Err(BoltError::SecurityViolation(
                "AES-256-GCM invocation limit (2^32) exceeded; rotate spill key".into(),
            ));
        }
        let mut nonce_bytes = [0u8; NONCE_LEN];
        getrandom::fill(&mut nonce_bytes)
            .map_err(|e| BoltError::Internal(format!("CSPRNG failure generating nonce: {e}")))?;

        let nonce = Nonce::from_slice(&nonce_bytes);
        let bound_aad = bind_key_id_aad(key_id, aad);
        let ct = slot
            .cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad: bound_aad.as_slice(),
                },
            )
            .map_err(|e| BoltError::SecurityViolation(format!("spill encryption failed: {e}")))?;

        let mut out = Vec::with_capacity(KEY_ID_LEN + NONCE_LEN + ct.len());
        out.extend_from_slice(&key_id.to_le_bytes());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ct);
        Ok((out, Some(u64::from(key_id))))
    }

    fn encrypt(&self, plaintext: &[u8], aad: &[u8]) -> BoltResult<Vec<u8>> {
        self.encrypt_with_key_id(plaintext, aad).map(|(ct, _)| ct)
    }

    fn decrypt(&self, ciphertext: &[u8], aad: &[u8]) -> BoltResult<Vec<u8>> {
        if ciphertext.len() < KEY_ID_LEN + NONCE_LEN + TAG_LEN {
            return Err(BoltError::SecurityViolation(
                "truncated encrypted spill block".into(),
            ));
        }
        let key_id =
            u32::from_le_bytes(ciphertext[..KEY_ID_LEN].try_into().expect("4-byte key_id"));
        let slot = {
            let keys = self.keys.read();
            keys.get(key_id as usize)
                .and_then(Option::as_ref)
                .map(Arc::clone)
                .ok_or_else(|| {
                    BoltError::SecurityViolation(format!("unknown or pruned spill key_id {key_id}"))
                })?
        };
        let nonce_bytes = &ciphertext[KEY_ID_LEN..KEY_ID_LEN + NONCE_LEN];
        let ct = &ciphertext[KEY_ID_LEN + NONCE_LEN..];
        let nonce = Nonce::from_slice(nonce_bytes);
        let bound_aad = bind_key_id_aad(key_id, aad);
        slot.cipher
            .decrypt(
                nonce,
                Payload {
                    msg: ct,
                    aad: bound_aad.as_slice(),
                },
            )
            .map_err(|e| BoltError::SecurityViolation(format!("spill decryption failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bind_key_id_aad_uses_stack_fast_path_for_block_aad() {
        let block_aad = [0x42u8; BLOCK_AAD_LEN];
        let bound = bind_key_id_aad(7, &block_aad);
        assert!(matches!(bound, BoundAad::Stack(_)));
        assert_eq!(bound.as_slice().len(), 20);
        assert_eq!(&bound.as_slice()[..4], &7u32.to_le_bytes());
        assert_eq!(&bound.as_slice()[4..], &block_aad);

        let custom = bind_key_id_aad(9, b"short");
        assert!(matches!(custom, BoundAad::Heap(_)));
        assert_eq!(&custom.as_slice()[..4], &9u32.to_le_bytes());
        assert_eq!(&custom.as_slice()[4..], b"short");
    }

    #[test]
    fn current_key_id_default_and_override() {
        struct NoKeyIdCipher;
        impl BlockCipherHook for NoKeyIdCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }
        assert_eq!(NoKeyIdCipher.current_key_id(), None);

        struct RotatingCipher(u64);
        impl BlockCipherHook for RotatingCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
            fn current_key_id(&self) -> Option<u64> {
                Some(self.0)
            }
        }
        let cipher = RotatingCipher(42);
        assert_eq!(cipher.current_key_id(), Some(42));
        let (_, key_id) = cipher.encrypt_with_key_id(b"hi", b"aad").unwrap();
        assert_eq!(key_id, Some(42));

        let gcm = Aes256GcmSpillCipher::new([0x11u8; 32]);
        assert_eq!(BlockCipherHook::current_key_id(&gcm), Some(0));
        gcm.rotate_key([0x22u8; 32]);
        assert_eq!(BlockCipherHook::current_key_id(&gcm), Some(1));
    }

    #[test]
    fn default_encrypt_with_key_id_never_reports_a_newer_key_than_the_one_used() {
        // A rotation lands right after `encrypt` picked its key.
        struct RotatesDuringEncrypt(AtomicU64);
        impl BlockCipherHook for RotatesDuringEncrypt {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
            fn current_key_id(&self) -> Option<u64> {
                Some(self.0.load(Ordering::Relaxed))
            }
        }
        let cipher = RotatesDuringEncrypt(AtomicU64::new(7));
        let (_, key_id) = cipher.encrypt_with_key_id(b"hi", b"aad").unwrap();
        assert_eq!(key_id, Some(7));
    }

    #[test]
    fn encrypt_rejects_at_invocation_limit_without_overflowing_counter() {
        let gcm = Aes256GcmSpillCipher::new([0x33u8; 32]);
        gcm.set_encrypt_count_for_test(0, MAX_GCM_INVOCATIONS);
        let err = gcm.encrypt_with_key_id(b"hi", b"aad").unwrap_err();
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        let count = gcm.keys.read()[0]
            .as_ref()
            .unwrap()
            .encrypt_count
            .load(Ordering::Acquire);
        assert_eq!(count, MAX_GCM_INVOCATIONS);
    }
}
