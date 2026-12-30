// SPDX-License-Identifier: Apache-2.0

//! Seeded SplitMix64 hasher for internal trusted integer-keyed maps and sets.
//!
//! Uses a per-instance random seed derived from [`std::collections::hash_map::RandomState`]
//! to prevent cross-run hash collisions without adding external dependencies.
//! Keep SipHash (`std::collections::HashMap`) for maps keyed by untrusted external input.

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};

const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_A: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_B: u64 = 0x94d0_49bb_1331_11eb;

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(MIX_A);
    x = (x ^ (x >> 27)).wrapping_mul(MIX_B);
    x ^ (x >> 31)
}

/// Fast non-cryptographic hasher tuned for small integer and composite-ID keys.
#[derive(Debug, Clone)]
pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn mix_u64(&mut self, value: u64) {
        self.state = splitmix64(self.state.wrapping_add(value.wrapping_add(GOLDEN_GAMMA)));
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            self.mix_u64(word);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            self.mix_u64(tail);
        }
        // Always mix total length so empty inputs do not leak the seed and tails stay distinct.
        self.mix_u64(bytes.len() as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix_u64(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix_u64(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix_u64(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix_u64(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix_u64(i as u64);
        self.mix_u64((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix_u64(i as u64);
    }
}

/// [`BuildHasher`] producing [`FastHasher`] instances initialized with a random seed.
#[derive(Debug, Clone, Copy)]
pub struct FastBuildHasher {
    seed: u64,
}

impl FastBuildHasher {
    /// Construct a deterministic builder with an explicit seed (primarily for tests).
    #[inline]
    pub const fn with_seed(seed: u64) -> Self {
        Self { seed }
    }
}

impl Default for FastBuildHasher {
    #[inline]
    fn default() -> Self {
        let rs = RandomState::new();
        Self {
            seed: rs.hash_one(GOLDEN_GAMMA),
        }
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher::new(self.seed)
    }
}

/// [`HashMap`] backed by [`FastBuildHasher`] for internal integer-keyed maps.
pub type FastHashMap<K, V> = HashMap<K, V, FastBuildHasher>;

/// [`HashSet`] backed by [`FastBuildHasher`] for internal integer-keyed sets.
pub type FastHashSet<K> = HashSet<K, FastBuildHasher>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_for_same_seed_and_randomized_by_default() {
        let b1 = FastBuildHasher::with_seed(42);
        let b2 = FastBuildHasher::with_seed(42);
        assert_eq!(b1.hash_one(123u64), b2.hash_one(123u64));
        assert_eq!(b1.hash_one(b"abc"), b2.hash_one(b"abc"));
        assert_ne!(b1.hash_one(&[0u8][..]), b1.hash_one(&[0u8, 0u8][..]));
        assert_ne!(b1.hash_one("abcdefg"), b1.hash_one("abcdefg\x07"));
        assert_ne!(b1.hash_one([0u8; 7]), b1.hash_one([0, 0, 0, 0, 0, 0, 0, 7]));
        assert_ne!(b1.hash_one([0u8; 0]), 42);

        let first = FastBuildHasher::default().hash_one(999u64);
        assert!((0..8).any(|_| FastBuildHasher::default().hash_one(999u64) != first));
    }

    #[test]
    fn map_and_set_round_trip() {
        let mut map: FastHashMap<(u32, u32), u64> = FastHashMap::default();
        assert!(map.insert((1, 2), 100).is_none());
        assert_eq!(map.get(&(1, 2)), Some(&100));
        assert_eq!(map.insert((1, 2), 200), Some(100));
        assert_eq!(map.remove(&(1, 2)), Some(200));
        assert!(map.is_empty());

        let mut set: FastHashSet<u64> = FastHashSet::default();
        assert!(set.insert(7));
        assert!(!set.insert(7));
        assert!(set.contains(&7));
        assert!(set.remove(&7));
        assert!(!set.contains(&7));
    }
}
