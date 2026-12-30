// SPDX-License-Identifier: BUSL-1.1

//! FIPS 140-3 startup self-test boundary (`--features fips`).

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use bolt_core_spi::{BoltError, BoltResult};
use ed25519_dalek::{Signature, VerifyingKey};
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

/// Cryptographic backend seam for FIPS 140-3 self-tests and CMVP provider drop-in.
///
/// Pure-Rust [`PureRustFipsProvider`] is the default implementation; CMVP FIPS 140-3
/// builds can supply an `aws-lc-rs` (`fips` feature) implementation of this trait.
pub trait FipsCryptoProvider: Send + Sync {
    fn sha256(&self, data: &[u8]) -> [u8; 32];
    fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]>;
    fn aes_256_gcm_encrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        plaintext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>>;
    fn aes_256_gcm_decrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        ciphertext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>>;
    fn ed25519_verify(
        &self,
        public_key: &[u8; 32],
        message: &[u8],
        signature: &[u8; 64],
    ) -> BoltResult<()>;
}

/// Default pure-Rust [`FipsCryptoProvider`] backed by RustCrypto and `ed25519-dalek`.
#[derive(Debug, Default, Clone, Copy)]
pub struct PureRustFipsProvider;

impl FipsCryptoProvider for PureRustFipsProvider {
    fn sha256(&self, data: &[u8]) -> [u8; 32] {
        Sha256::digest(data).into()
    }

    fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
        let mut mac = <HmacSha256 as Mac>::new_from_slice(key)
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS HMAC init failed: {e}")))?;
        mac.update(data);
        Ok(mac.finalize().into_bytes().into())
    }

    fn aes_256_gcm_encrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        plaintext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>> {
        let cipher = Aes256Gcm::new_from_slice(key)
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS AES-GCM init failed: {e}")))?;
        cipher
            .encrypt(
                Nonce::from_slice(nonce),
                Payload {
                    msg: plaintext,
                    aad,
                },
            )
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS AES-GCM encrypt failed: {e}")))
    }

    fn aes_256_gcm_decrypt(
        &self,
        key: &[u8; 32],
        nonce: &[u8; 12],
        ciphertext: &[u8],
        aad: &[u8],
    ) -> BoltResult<Vec<u8>> {
        let cipher = Aes256Gcm::new_from_slice(key)
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS AES-GCM init failed: {e}")))?;
        cipher
            .decrypt(
                Nonce::from_slice(nonce),
                Payload {
                    msg: ciphertext,
                    aad,
                },
            )
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS AES-GCM decrypt failed: {e}")))
    }

    fn ed25519_verify(
        &self,
        public_key: &[u8; 32],
        message: &[u8],
        signature: &[u8; 64],
    ) -> BoltResult<()> {
        let key = VerifyingKey::from_bytes(public_key).map_err(|e| {
            BoltError::SecurityViolation(format!("FIPS Ed25519 key parse failed: {e}"))
        })?;
        let sig = Signature::from_bytes(signature);
        key.verify_strict(message, &sig)
            .map_err(|e| BoltError::SecurityViolation(format!("FIPS Ed25519 verify failed: {e}")))
    }
}

/// Result of running runtime cryptographic self-tests.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FipsStatus {
    pub enabled: bool,
    pub self_tests_passed: bool,
    pub module: String,
    pub checks: Vec<String>,
}

/// Verifies FIPS mode cryptographic Known-Answer Tests (KAT) on engine startup.
///
/// When compiled with `--features fips`, runs NIST/RFC KAT checks for SHA-256,
/// HMAC-SHA-256, AES-256-GCM (including SP 800-38D TC16 non-empty AAD), and Ed25519
/// (RFC 8032 §7.1 Test 1) and refuses startup if any check fails.
///
/// shortcut: KATs validate the pure-Rust crypto primitives; full CMVP FIPS 140-3
/// builds swap the backend to `aws-lc-rs` with its `fips` feature enabled via
/// [`FipsCryptoProvider`].
pub fn verify_fips_mode() -> BoltResult<FipsStatus> {
    #[cfg(feature = "fips")]
    {
        verify_fips_mode_with(&PureRustFipsProvider)
    }

    #[cfg(not(feature = "fips"))]
    {
        Ok(FipsStatus {
            enabled: false,
            self_tests_passed: false,
            module: "standard-non-fips".to_string(),
            checks: Vec::new(),
        })
    }
}

/// Runs the FIPS KAT suite against an explicit [`FipsCryptoProvider`] backend.
pub fn verify_fips_mode_with(provider: &dyn FipsCryptoProvider) -> BoltResult<FipsStatus> {
    fips_impl::run_kat_suite_with(provider)
}

mod fips_impl {
    use bolt_core_spi::{BoltError, BoltResult};
    use subtle::ConstantTimeEq;

    #[cfg(test)]
    use super::PureRustFipsProvider;
    use super::{FipsCryptoProvider, FipsStatus};

    #[cfg(test)]
    pub(super) fn run_kat_suite() -> BoltResult<FipsStatus> {
        run_kat_suite_with(&PureRustFipsProvider)
    }

    pub(super) fn run_kat_suite_with(provider: &dyn FipsCryptoProvider) -> BoltResult<FipsStatus> {
        let mut checks = Vec::with_capacity(4);

        kat_sha256(provider)?;
        checks.push("SHA-256 KAT".to_string());

        kat_hmac_sha256(provider)?;
        checks.push("HMAC-SHA-256 KAT".to_string());

        kat_aes_256_gcm(provider)?;
        checks.push("AES-256-GCM KAT".to_string());

        kat_ed25519(provider)?;
        checks.push("Ed25519 KAT".to_string());

        Ok(FipsStatus {
            enabled: cfg!(feature = "fips"),
            self_tests_passed: true,
            module: "bolt-security-kat".to_string(),
            checks,
        })
    }

    fn assert_kat_hex(actual: &[u8], expected_hex: &str, label: &str) -> BoltResult<()> {
        let expected = decode_kat_hex(expected_hex);
        if actual.ct_eq(&expected).unwrap_u8() != 1 {
            return Err(BoltError::SecurityViolation(format!(
                "FIPS KAT failed: {label} mismatch"
            )));
        }
        Ok(())
    }

    fn decode_kat_hex(s: &str) -> Vec<u8> {
        hex::decode(s).expect("valid compiled-in FIPS KAT hex")
    }

    fn kat_sha256(provider: &dyn FipsCryptoProvider) -> BoltResult<()> {
        // NIST FIPS 180-4 vectors for "", "abc", and the multi-block 448-bit message.
        const EXPECTED_EMPTY: &str =
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        const EXPECTED_ABC: &str =
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        const EXPECTED_MULTI_BLOCK: &str =
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1";

        assert_kat_hex(
            &provider.sha256(b""),
            EXPECTED_EMPTY,
            "SHA-256 empty vector",
        )?;
        assert_kat_hex(
            &provider.sha256(b"abc"),
            EXPECTED_ABC,
            "SHA-256 'abc' vector",
        )?;
        assert_kat_hex(
            &provider.sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            EXPECTED_MULTI_BLOCK,
            "SHA-256 multi-block vector",
        )
    }

    fn kat_hmac_sha256(provider: &dyn FipsCryptoProvider) -> BoltResult<()> {
        // RFC 4231 Test Case 2.
        const EXPECTED_TC2: &str =
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";

        let tag = provider.hmac_sha256(b"Jefe", b"what do ya want for nothing?")?;
        assert_kat_hex(&tag, EXPECTED_TC2, "HMAC-SHA-256 RFC 4231 TC2 vector")?;

        // RFC 4231 Test Case 6: key longer than SHA-256 block size (131 > 64 bytes) exercises key hashing.
        const EXPECTED_TC6: &str =
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54";
        let key_tc6 = [0xaa; 131];
        let tag_tc6 = provider.hmac_sha256(
            &key_tc6,
            b"Test Using Larger Than Block-Size Key - Hash Key First",
        )?;
        assert_kat_hex(&tag_tc6, EXPECTED_TC6, "HMAC-SHA-256 RFC 4231 TC6 vector")
    }

    fn kat_aes_256_gcm(provider: &dyn FipsCryptoProvider) -> BoltResult<()> {
        // NIST SP 800-38D Test Case 13: zero key, zero 96-bit IV, empty PT/AAD.
        const EXPECTED_TAG: &str = "530f8afbc74536b9a963b4f1c4cb738b";

        let key = [0u8; 32];
        let iv = [0u8; 12];

        let ct_and_tag = provider.aes_256_gcm_encrypt(&key, &iv, b"", b"")?;
        assert_kat_hex(&ct_and_tag, EXPECTED_TAG, "AES-256-GCM tag")?;

        let pt = provider.aes_256_gcm_decrypt(&key, &iv, &ct_and_tag, b"")?;
        if !pt.is_empty() {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM decrypted plaintext mismatch".to_string(),
            ));
        }

        // NIST SP 800-38D Test Case 14: zero key, zero 96-bit IV, 16-byte zero plaintext, empty AAD.
        // Exercises AES-CTR block encryption + GHASH tag verification on non-empty plaintext.
        const EXPECTED_TC14_CT_TAG: &str =
            "cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919";
        let pt16 = [0u8; 16];
        let ct16 = provider.aes_256_gcm_encrypt(&key, &iv, &pt16, b"")?;
        assert_kat_hex(
            &ct16,
            EXPECTED_TC14_CT_TAG,
            "AES-256-GCM TC14 ciphertext/tag",
        )?;

        let dec16 = provider.aes_256_gcm_decrypt(&key, &iv, &ct16, b"")?;
        if dec16.as_slice().ct_eq(&pt16).unwrap_u8() != 1 {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM TC14 plaintext mismatch".to_string(),
            ));
        }

        // Negative KATs: verify authentication tag tampering and AAD mismatch fail closed.
        let mut tampered = ct16.clone();
        if let Some(last) = tampered.last_mut() {
            *last ^= 0x01;
        }
        if provider
            .aes_256_gcm_decrypt(&key, &iv, &tampered, b"")
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM accepted tampered tag".to_string(),
            ));
        }
        if provider
            .aes_256_gcm_decrypt(&key, &iv, &ct16, b"aad")
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM accepted mismatched AAD".to_string(),
            ));
        }
        for short_ct in [&ct16[..15], &[][..]] {
            if provider
                .aes_256_gcm_decrypt(&key, &iv, short_ct, b"")
                .is_ok()
            {
                return Err(BoltError::SecurityViolation(
                    "FIPS KAT failed: AES-256-GCM accepted truncated ciphertext".to_string(),
                ));
            }
        }

        // NIST SP 800-38D Test Case 16: non-zero 256-bit key, 96-bit IV, 60-byte PT, 20-byte AAD.
        let tc16_key: [u8; 32] =
            decode_kat_hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308")
                .try_into()
                .expect("32-byte TC16 key");
        let tc16_iv: [u8; 12] = decode_kat_hex("cafebabefacedbaddecaf888")
            .try_into()
            .expect("12-byte TC16 IV");
        let tc16_pt = decode_kat_hex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let tc16_aad = decode_kat_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        const EXPECTED_TC16_CT_TAG: &str =
            "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
             8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662\
             76fc6ece0f4e1768cddf8853bb2d551b";

        let tc16_ct = provider.aes_256_gcm_encrypt(&tc16_key, &tc16_iv, &tc16_pt, &tc16_aad)?;
        assert_kat_hex(
            &tc16_ct,
            EXPECTED_TC16_CT_TAG,
            "AES-256-GCM TC16 ciphertext/tag",
        )?;
        let tc16_dec = provider.aes_256_gcm_decrypt(&tc16_key, &tc16_iv, &tc16_ct, &tc16_aad)?;
        if tc16_dec.as_slice().ct_eq(&tc16_pt).unwrap_u8() != 1 {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM TC16 plaintext mismatch".to_string(),
            ));
        }

        // Negative TC16 KATs: tag flip, AAD flip, and ciphertext body flip must fail closed.
        let mut tc16_tampered = tc16_ct.clone();
        if let Some(last) = tc16_tampered.last_mut() {
            *last ^= 0x01;
        }
        if provider
            .aes_256_gcm_decrypt(&tc16_key, &tc16_iv, &tc16_tampered, &tc16_aad)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM TC16 accepted tampered tag".to_string(),
            ));
        }
        let mut tc16_bad_aad = tc16_aad.clone();
        tc16_bad_aad[0] ^= 0x01;
        if provider
            .aes_256_gcm_decrypt(&tc16_key, &tc16_iv, &tc16_ct, &tc16_bad_aad)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM TC16 accepted tampered AAD".to_string(),
            ));
        }
        let mut tc16_bad_ct = tc16_ct.clone();
        tc16_bad_ct[0] ^= 0x01;
        if provider
            .aes_256_gcm_decrypt(&tc16_key, &tc16_iv, &tc16_bad_ct, &tc16_aad)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: AES-256-GCM TC16 accepted tampered ciphertext".to_string(),
            ));
        }

        Ok(())
    }

    fn kat_ed25519(provider: &dyn FipsCryptoProvider) -> BoltResult<()> {
        // RFC 8032 §7.1 TEST 1 (empty message).
        let pub_key: [u8; 32] =
            decode_kat_hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
                .try_into()
                .expect("32-byte Ed25519 public key");
        let sig: [u8; 64] = decode_kat_hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        )
        .try_into()
        .expect("64-byte Ed25519 signature");

        provider.ed25519_verify(&pub_key, b"", &sig)?;

        // Negative KAT: flipping one bit in the signature or changing the message must fail closed.
        let mut tampered_sig = sig;
        tampered_sig[0] ^= 0x01;
        if provider
            .ed25519_verify(&pub_key, b"", &tampered_sig)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: Ed25519 accepted tampered signature".to_string(),
            ));
        }
        if provider.ed25519_verify(&pub_key, b"x", &sig).is_ok() {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: Ed25519 accepted mismatched message".to_string(),
            ));
        }
        let mut wrong_pub_key = pub_key;
        wrong_pub_key[0] ^= 0x01;
        if provider.ed25519_verify(&wrong_pub_key, b"", &sig).is_ok() {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: Ed25519 accepted wrong public key".to_string(),
            ));
        }

        // Negative KAT: malleable signature (S + L >= L) must fail strict RFC 8032 verification.
        // Ed25519 group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian).
        const ED25519_ORDER_L_LE: [u8; 32] = [
            0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9,
            0xde, 0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x10,
        ];
        let mut malleable_sig = sig;
        let mut carry = 0u16;
        for (s_byte, &l_byte) in malleable_sig[32..64]
            .iter_mut()
            .zip(ED25519_ORDER_L_LE.iter())
        {
            let sum = u16::from(*s_byte) + u16::from(l_byte) + carry;
            *s_byte = sum as u8;
            carry = sum >> 8;
        }
        debug_assert_eq!(carry, 0, "RFC 8032 test 1 S + L must fit in 32 bytes");
        if provider
            .ed25519_verify(&pub_key, b"", &malleable_sig)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: Ed25519 accepted malleable S >= L signature".to_string(),
            ));
        }

        // Negative KAT: small-order (identity) public key with torsion forgery (R=Identity, S=0)
        // must fail strict verification (`Verifier::verify` accepts it).
        let mut small_order_key = [0u8; 32];
        small_order_key[0] = 1;
        let mut small_order_sig = [0u8; 64];
        small_order_sig[0] = 1;
        if provider
            .ed25519_verify(&small_order_key, b"", &small_order_sig)
            .is_ok()
        {
            return Err(BoltError::SecurityViolation(
                "FIPS KAT failed: Ed25519 accepted small-order public key".to_string(),
            ));
        }

        // RFC 8032 §7.1 TEST 2 (1-byte message 0x72).
        let pub_key_2: [u8; 32] =
            decode_kat_hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
                .try_into()
                .expect("32-byte Ed25519 public key");
        let sig_2: [u8; 64] = decode_kat_hex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        )
        .try_into()
        .expect("64-byte Ed25519 signature");
        provider.ed25519_verify(&pub_key_2, &[0x72], &sig_2)?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn kat_hex_helper_accepts_match_and_rejects_mismatch() {
            assert_kat_hex(&[0xde, 0xad], "dead", "test vector").expect("matching hex passes");
            let err = assert_kat_hex(&[0xde, 0xad], "beef", "test vector")
                .expect_err("mismatching hex must fail");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("test vector"));
        }

        #[test]
        fn fips_kat_suite_runs_all_four_checks() {
            let status = run_kat_suite().expect("KAT suite passes");
            assert_eq!(status.enabled, cfg!(feature = "fips"));
            assert!(status.self_tests_passed);
            assert_eq!(status.module, "bolt-security-kat");
            assert_eq!(
                status.checks,
                vec![
                    "SHA-256 KAT",
                    "HMAC-SHA-256 KAT",
                    "AES-256-GCM KAT",
                    "Ed25519 KAT",
                ]
            );
        }

        #[test]
        fn kat_suite_fails_closed_when_ed25519_or_aes_gcm_tc16_provider_is_broken() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};

            struct BadEd25519Provider;
            impl FipsCryptoProvider for BadEd25519Provider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    _public_key: &[u8; 32],
                    _message: &[u8],
                    _signature: &[u8; 64],
                ) -> BoltResult<()> {
                    // Always accept (even tampered signatures) -> KAT must reject!
                    Ok(())
                }
            }

            let err = run_kat_suite_with(&BadEd25519Provider)
                .expect_err("broken Ed25519 verifier must fail KAT");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("Ed25519"));
        }

        #[test]
        fn kat_suite_fails_closed_when_aes_gcm_ignores_aad() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};

            struct BadAadProvider;
            impl FipsCryptoProvider for BadAadProvider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    let eff_aad = if aad.len() == 20 { b"" } else { aad };
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, eff_aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    let eff_aad = if aad.len() == 20 { b"" } else { aad };
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, eff_aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }

            let err = run_kat_suite_with(&BadAadProvider)
                .expect_err("AES-GCM ignoring AAD must fail TC16 KAT");
            assert!(matches!(err, BoltError::SecurityViolation(_)));
            assert!(err.to_string().contains("TC16"));
        }

        #[test]
        fn kat_suite_fails_closed_when_tc16_accepts_tampered_tag_or_aad() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};

            struct BadTc16DecryptProvider {
                accept_bad_tag: bool,
            }
            impl FipsCryptoProvider for BadTc16DecryptProvider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    if aad.len() == 20 {
                        if let Ok(pt) =
                            PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                        {
                            return Ok(pt);
                        }
                        if self.accept_bad_tag && ciphertext.len() == 76 {
                            return Ok(vec![]);
                        }
                        if !self.accept_bad_tag && aad[0] == 0xff {
                            return Ok(vec![]);
                        }
                    }
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }

            let err_tag = run_kat_suite_with(&BadTc16DecryptProvider {
                accept_bad_tag: true,
            })
            .expect_err("TC16 tampered tag must fail");
            assert!(err_tag.to_string().contains("TC16 accepted tampered tag"));

            let err_aad = run_kat_suite_with(&BadTc16DecryptProvider {
                accept_bad_tag: false,
            })
            .expect_err("TC16 tampered AAD must fail");
            assert!(err_aad.to_string().contains("TC16 accepted tampered AAD"));
        }

        #[test]
        fn kat_suite_fails_closed_when_ed25519_ignores_message() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};

            struct MessageIgnoringEd25519;
            impl FipsCryptoProvider for MessageIgnoringEd25519 {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    _message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, b"", signature)
                }
            }

            let err = run_kat_suite_with(&MessageIgnoringEd25519)
                .expect_err("Ed25519 ignoring message must fail KAT");
            assert!(err.to_string().contains("mismatched message"));
        }

        #[test]
        fn kat_suite_fails_closed_when_ed25519_ignores_public_key() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};

            struct PubKeyIgnoringEd25519;
            impl FipsCryptoProvider for PubKeyIgnoringEd25519 {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    _public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    let valid_pk: [u8; 32] = decode_kat_hex(
                        "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                    )
                    .try_into()
                    .expect("32-byte key");
                    PureRustFipsProvider.ed25519_verify(&valid_pk, message, signature)
                }
            }

            let err = run_kat_suite_with(&PubKeyIgnoringEd25519)
                .expect_err("Ed25519 ignoring public key must fail KAT");
            assert!(err.to_string().contains("wrong public key"));
        }

        #[test]
        fn ed25519_kat_rejects_provider_hardcoded_only_for_rfc8032_test1() {
            struct Test1OnlyEd25519;
            impl FipsCryptoProvider for Test1OnlyEd25519 {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    if message == [0x72] {
                        return Err(BoltError::SecurityViolation(
                            "rejected RFC 8032 test 2".to_string(),
                        ));
                    }
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }

            let err = run_kat_suite_with(&Test1OnlyEd25519)
                .expect_err("Ed25519 rejecting RFC 8032 test 2 must fail KAT");
            assert!(err.to_string().contains("RFC 8032 test 2"));
        }

        #[test]
        fn kat_rejects_truncated_gcm_ciphertext_and_ed25519_malleable_or_small_order() {
            struct AcceptTruncatedGcm;
            impl FipsCryptoProvider for AcceptTruncatedGcm {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    if ciphertext.len() < 16 {
                        return Ok(Vec::new());
                    }
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }
            let err = run_kat_suite_with(&AcceptTruncatedGcm)
                .expect_err("AES-256-GCM accepting <16-byte ciphertext must fail KAT");
            assert!(err.to_string().contains("truncated"));

            struct AcceptMalleableOrSmallOrderEd25519 {
                accept_small_order: bool,
            }
            impl FipsCryptoProvider for AcceptMalleableOrSmallOrderEd25519 {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    let is_identity = public_key[0] == 1 && public_key[1..].iter().all(|&b| b == 0);
                    if self.accept_small_order && is_identity {
                        return Ok(());
                    }
                    if !self.accept_small_order && signature[63] >= 0x10 {
                        return Ok(());
                    }
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }
            let err_mal = run_kat_suite_with(&AcceptMalleableOrSmallOrderEd25519 {
                accept_small_order: false,
            })
            .expect_err("Ed25519 accepting malleable S >= L signature must fail KAT");
            assert!(err_mal.to_string().contains("malleable"));

            let err_small = run_kat_suite_with(&AcceptMalleableOrSmallOrderEd25519 {
                accept_small_order: true,
            })
            .expect_err("Ed25519 accepting small-order public key must fail KAT");
            assert!(err_small.to_string().contains("small-order"));
        }

        #[test]
        fn ed25519_kat_rejects_non_strict_verifier_accepting_torsion_forgery() {
            use super::super::{FipsCryptoProvider, PureRustFipsProvider};
            use ed25519_dalek::{Signature, Verifier, VerifyingKey};

            struct NonStrictEd25519Provider;
            impl FipsCryptoProvider for NonStrictEd25519Provider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    let key = VerifyingKey::from_bytes(public_key).map_err(|e| {
                        BoltError::SecurityViolation(format!("key parse failed: {e}"))
                    })?;
                    let sig = Signature::from_bytes(signature);
                    key.verify(message, &sig)
                        .map_err(|e| BoltError::SecurityViolation(format!("verify failed: {e}")))
                }
            }

            let err = super::super::verify_fips_mode_with(&NonStrictEd25519Provider)
                .expect_err("verify_fips_mode_with must run KATs and catch non-strict Ed25519");
            assert!(err.to_string().contains("small-order"), "got: {err}");
        }

        #[test]
        fn verify_fips_mode_with_runs_kats_regardless_of_fips_feature() {
            let status = super::super::verify_fips_mode_with(&super::super::PureRustFipsProvider)
                .expect("verify_fips_mode_with executes KAT suite");
            assert_eq!(status.enabled, cfg!(feature = "fips"));
            assert!(status.self_tests_passed);
            assert_eq!(status.checks.len(), 4);

            let default_status = super::super::verify_fips_mode().expect("verify_fips_mode");
            assert_eq!(default_status.enabled, cfg!(feature = "fips"));
            assert_eq!(default_status.self_tests_passed, cfg!(feature = "fips"));
            assert_eq!(default_status.checks.is_empty(), !cfg!(feature = "fips"));
        }

        #[test]
        fn kat_rejects_broken_hmac_tc6_and_tampered_tc16_ciphertext_body() {
            struct BadHmacTc6Provider;
            impl FipsCryptoProvider for BadHmacTc6Provider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    if key.len() > 64 {
                        return Ok([0u8; 32]);
                    }
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }

            let err_hmac = run_kat_suite_with(&BadHmacTc6Provider)
                .expect_err("broken >block-size HMAC must fail TC6 KAT");
            assert!(err_hmac.to_string().contains("TC6"));

            struct AcceptTamperedCtBodyProvider;
            impl FipsCryptoProvider for AcceptTamperedCtBodyProvider {
                fn sha256(&self, data: &[u8]) -> [u8; 32] {
                    PureRustFipsProvider.sha256(data)
                }
                fn hmac_sha256(&self, key: &[u8], data: &[u8]) -> BoltResult<[u8; 32]> {
                    PureRustFipsProvider.hmac_sha256(key, data)
                }
                fn aes_256_gcm_encrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    plaintext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    PureRustFipsProvider.aes_256_gcm_encrypt(key, nonce, plaintext, aad)
                }
                fn aes_256_gcm_decrypt(
                    &self,
                    key: &[u8; 32],
                    nonce: &[u8; 12],
                    ciphertext: &[u8],
                    aad: &[u8],
                ) -> BoltResult<Vec<u8>> {
                    if aad.len() == 20 && ciphertext.len() == 76 && ciphertext[0] == (0x52 ^ 0x01) {
                        return Ok(vec![]);
                    }
                    PureRustFipsProvider.aes_256_gcm_decrypt(key, nonce, ciphertext, aad)
                }
                fn ed25519_verify(
                    &self,
                    public_key: &[u8; 32],
                    message: &[u8],
                    signature: &[u8; 64],
                ) -> BoltResult<()> {
                    PureRustFipsProvider.ed25519_verify(public_key, message, signature)
                }
            }

            let err_ct = run_kat_suite_with(&AcceptTamperedCtBodyProvider)
                .expect_err("TC16 tampered ciphertext body must fail KAT");
            assert!(err_ct
                .to_string()
                .contains("TC16 accepted tampered ciphertext"));
        }
    }
}
