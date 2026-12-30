// SPDX-License-Identifier: BUSL-1.1

//! Compact Count-Min Sketch frequency estimator and TinyLFU-managed L1 VRAM slack cache.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::key::CacheBlockKey;

/// Default number of columns per row in the Count-Min Sketch.
pub const DEFAULT_CMS_WIDTH: usize = 1024;
/// Default number of hash rows in the Count-Min Sketch.
pub const DEFAULT_CMS_DEPTH: usize = 4;
/// Default sample count before counters are halved (aging).
pub const DEFAULT_CMS_SAMPLE_WINDOW: usize = DEFAULT_CMS_WIDTH * 10;
/// Maximum hash rows in a [`CountMinSketch`].
const MAX_CMS_DEPTH: usize = 64;
/// Maximum total counter cells in a [`CountMinSketch`] (1 MiB) to prevent overflow/OOM.
const MAX_CMS_CELLS: usize = 1024 * 1024;
/// Number of independent lock stripes for [`L1VramCache`].
const NUM_SHARDS: usize = 64;
/// Maximum number of LRU entries scanned in a single-shard victim search.
const MAX_LOCAL_VICTIM_SCAN: usize = 32;
/// Maximum total LRU entries inspected across shards during cross-shard victim search.
const MAX_CROSS_SHARD_VICTIM_SCAN: usize = 256;
/// Minimum per-shard Count-Min Sketch width after dividing by `NUM_SHARDS`.
const MIN_SHARD_CMS_WIDTH: usize = 64;
/// Sub-tick bit width per shard before advancing the global `main_epoch` on L1 hits.
const MAIN_EPOCH_SHIFT: u32 = 6;
/// Number of shard-local L1 main hits per global `main_epoch` increment (`1 << MAIN_EPOCH_SHIFT`).
const MAIN_EPOCH_STRIDE: u8 = 1 << MAIN_EPOCH_SHIFT;

/// Minimum accounting weight of 1 byte so 0-byte blocks cannot bypass `capacity_bytes`.
fn entry_weight(len: usize) -> usize {
    len.max(1)
}

/// Admission policy hint controlling whether a block competes for L1 VRAM residency.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AdmitHint {
    /// Standard TinyLFU / W-TinyLFU admission.
    #[default]
    Normal,
    /// One-pass sequential scan hint: skip promoting cold reads into L1 VRAM so
    /// hot resident blocks are not displaced by streaming scans.
    ScanBypass,
}

/// Compact 8-bit saturating Count-Min Sketch with periodic halving (TinyLFU aging).
#[derive(Debug, Clone)]
pub struct CountMinSketch {
    width: usize,
    mask: usize,
    depth: usize,
    sample_window: usize,
    sample_count: usize,
    seed: u64,
    counters: Vec<u8>,
}

impl Default for CountMinSketch {
    fn default() -> Self {
        Self::new(
            DEFAULT_CMS_WIDTH,
            DEFAULT_CMS_DEPTH,
            DEFAULT_CMS_SAMPLE_WINDOW,
        )
    }
}

impl CountMinSketch {
    /// Create a new Count-Min Sketch.
    ///
    /// Dimensions are clamped to `[1, MAX_CMS_DEPTH]` rows and at most 1 MiB total cells
    /// to prevent multiplication overflow or OOM; `width` is rounded to a power of two within
    /// `[1, max_width]` so column indexing uses a bitmask; `sample_window` is clamped to at least 2.
    pub fn new(width: usize, depth: usize, sample_window: usize) -> Self {
        Self::new_seeded(width, depth, sample_window, 0)
    }

    pub(crate) fn new_seeded(width: usize, depth: usize, sample_window: usize, seed: u64) -> Self {
        let depth = depth.clamp(1, MAX_CMS_DEPTH);
        let max_width = (MAX_CMS_CELLS / depth).max(1);
        let clamped = width.clamp(1, max_width);
        let width = clamped
            .checked_next_power_of_two()
            .filter(|&p| p <= max_width)
            .unwrap_or_else(|| 1usize << (usize::BITS - 1 - max_width.leading_zeros()));
        let mask = width - 1;
        let sample_window = sample_window.max(2);
        let total = width.saturating_mul(depth);
        Self {
            width,
            mask,
            depth,
            sample_window,
            sample_count: 0,
            seed,
            counters: vec![0u8; total],
        }
    }

    /// Increment frequency counters for `key` and return its updated estimate.
    pub fn increment(&mut self, key: &CacheBlockKey) -> u8 {
        self.increment_hash(key_hash64_seeded(key, self.seed))
    }

    pub(crate) fn increment_hash_no_age(&mut self, base: u64) -> u8 {
        let mut min_val = u8::MAX;
        for row in 0..self.depth {
            let idx = row * self.width + row_slot(base, row, self.mask);
            let updated = self.counters[idx].saturating_add(1);
            self.counters[idx] = updated;
            if updated < min_val {
                min_val = updated;
            }
        }
        min_val
    }

    pub(crate) fn increment_hash(&mut self, base: u64) -> u8 {
        let min_val = self.increment_hash_no_age(base);
        self.sample_count += 1;
        if self.sample_count >= self.sample_window {
            self.reset_age();
            return self.estimate_hash(base);
        }
        min_val
    }

    /// Estimate the recent access frequency for `key`.
    pub fn estimate(&self, key: &CacheBlockKey) -> u8 {
        self.estimate_hash(key_hash64_seeded(key, self.seed))
    }

    pub(crate) fn estimate_hash(&self, base: u64) -> u8 {
        let mut min_val = u8::MAX;
        for row in 0..self.depth {
            let idx = row * self.width + row_slot(base, row, self.mask);
            let val = self.counters[idx];
            if val < min_val {
                min_val = val;
            }
        }
        min_val
    }

    /// Halve all counters and sample count to age out stale hot blocks.
    pub fn reset_age(&mut self) {
        for c in &mut self.counters {
            *c >>= 1;
        }
        self.sample_count >>= 1;
    }

    /// Clear all sketch counters.
    pub fn clear(&mut self) {
        self.counters.fill(0);
        self.sample_count = 0;
    }
}

fn random_hash_seed() -> u64 {
    let mut buf = [0u8; 8];
    getrandom::fill(&mut buf).expect("OS randomness unavailable");
    u64::from_le_bytes(buf)
}

/// Seeded FNV-1a 64-bit hash over key fields (length-framed).
fn key_hash64_seeded(key: &CacheBlockKey, seed: u64) -> u64 {
    use crate::rendezvous::fnv1a_feed;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ seed;
    fnv1a_feed(&mut h, &(key.object_uri.len() as u64).to_le_bytes());
    fnv1a_feed(&mut h, key.object_uri.as_bytes());
    fnv1a_feed(&mut h, &(key.etag_or_snapshot.len() as u64).to_le_bytes());
    fnv1a_feed(&mut h, key.etag_or_snapshot.as_bytes());
    fnv1a_feed(&mut h, &key.offset.to_le_bytes());
    fnv1a_feed(&mut h, &key.length.to_le_bytes());
    h
}

/// Derive an independent column index for `row` using SplitMix64 finalizer and power-of-2 mask.
fn row_slot(base_hash: u64, row: usize, mask: usize) -> usize {
    let mut x = base_hash.wrapping_add((row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & mask
}

fn shard_index_from_hash(base: u64) -> usize {
    let mut x = base;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x as usize) & (NUM_SHARDS - 1)
}

fn beats_victim(candidate_freq: u8, victim_freq: u8) -> bool {
    candidate_freq > victim_freq || (candidate_freq == u8::MAX && victim_freq == u8::MAX)
}

/// Decay a frequency estimate using the same per-epoch halving rule as [`L1Shard::sync_epoch`].
fn age_freq(freq: u8, from_epoch: u64, to_epoch: u64) -> u8 {
    let delta = to_epoch.saturating_sub(from_epoch);
    if delta >= 8 {
        0
    } else {
        freq >> delta
    }
}

/// Snapshot of L1 VRAM cache statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct L1Metrics {
    pub hits: u64,
    pub misses: u64,
    pub admissions: u64,
    pub rejections: u64,
    pub evictions: u64,
    pub pressure_evictions: u64,
    pub used_bytes: usize,
    pub capacity_bytes: usize,
    pub entry_count: usize,
}

#[derive(Debug)]
struct LruNode {
    key: Option<Arc<CacheBlockKey>>,
    hash: u64,
    tick: u64,
    prev: Option<u32>,
    next: Option<u32>,
}

/// Zero-`unsafe`, index-based doubly-linked intrusive LRU list backed by a contiguous slab.
#[derive(Debug, Default)]
struct SlabLru {
    nodes: Vec<LruNode>,
    free_list: Vec<u32>,
    head: Option<u32>,
    tail: Option<u32>,
    len: usize,
}

impl SlabLru {
    fn link_tail(&mut self, idx: u32) {
        let old_tail = self.tail;
        self.nodes[idx as usize].prev = old_tail;
        self.nodes[idx as usize].next = None;
        match old_tail {
            Some(t) => self.nodes[t as usize].next = Some(idx),
            None => self.head = Some(idx),
        }
        self.tail = Some(idx);
    }

    fn unlink(&mut self, idx: u32) {
        let prev = self.nodes[idx as usize].prev;
        let next = self.nodes[idx as usize].next;
        match prev {
            Some(p) => self.nodes[p as usize].next = next,
            None => self.head = next,
        }
        match next {
            Some(n) => self.nodes[n as usize].prev = prev,
            None => self.tail = prev,
        }
        self.nodes[idx as usize].prev = None;
        self.nodes[idx as usize].next = None;
    }

    #[cfg(test)]
    fn push_back(&mut self, key: Arc<CacheBlockKey>, tick: u64) -> u32 {
        self.push_back_with_hash(key, tick, 0)
    }

    fn push_back_with_hash(&mut self, key: Arc<CacheBlockKey>, tick: u64, hash: u64) -> u32 {
        let idx = if let Some(free) = self.free_list.pop() {
            let node = &mut self.nodes[free as usize];
            node.key = Some(key);
            node.hash = hash;
            node.tick = tick;
            node.prev = None;
            node.next = None;
            free
        } else {
            let idx = u32::try_from(self.nodes.len()).expect("SlabLru exceeded u32::MAX nodes");
            self.nodes.push(LruNode {
                key: Some(key),
                hash,
                tick,
                prev: None,
                next: None,
            });
            idx
        };
        self.link_tail(idx);
        self.len += 1;
        idx
    }

    fn move_to_back(&mut self, idx: u32, tick: u64) {
        debug_assert!(self.nodes[idx as usize].key.is_some());
        self.nodes[idx as usize].tick = tick;
        if self.tail == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.link_tail(idx);
    }

    fn pop_front(&mut self) -> Option<(Arc<CacheBlockKey>, u64)> {
        let idx = self.head?;
        self.remove(idx)
    }

    fn remove(&mut self, idx: u32) -> Option<(Arc<CacheBlockKey>, u64)> {
        let node = self.nodes.get(idx as usize)?;
        node.key.as_ref()?;
        let tick = node.tick;
        self.unlink(idx);
        let key = self.nodes[idx as usize].key.take()?;
        self.free_list.push(idx);
        self.len -= 1;
        // Reclaim burst slab allocations once empty while keeping steady-state small slabs O(1).
        if self.len == 0 && self.nodes.capacity() > 64 {
            self.nodes = Vec::new();
            self.free_list = Vec::new();
            self.head = None;
            self.tail = None;
        }
        Some((key, tick))
    }

    /// Remove `idx` only if its slot is still occupied by the same `expected_tick`
    /// (guards against ABA slot reuse between cross-shard lock releases).
    fn remove_if_tick(&mut self, idx: u32, expected_tick: u64) -> Option<Arc<CacheBlockKey>> {
        let node = self.nodes.get(idx as usize)?;
        if node.key.is_none() || node.tick != expected_tick {
            return None;
        }
        self.remove(idx).map(|(key, _)| key)
    }

    fn peek_front_with_idx(&self) -> Option<(u32, u64, u64, &Arc<CacheBlockKey>)> {
        let idx = self.head?;
        let node = &self.nodes[idx as usize];
        Some((idx, node.tick, node.hash, node.key.as_ref()?))
    }

    fn peek_front(&self) -> Option<(u64, &Arc<CacheBlockKey>)> {
        self.peek_front_with_idx()
            .map(|(_, tick, _, key)| (tick, key))
    }

    #[cfg(test)]
    fn peek_back(&self) -> Option<(u64, &Arc<CacheBlockKey>)> {
        let idx = self.tail?;
        let node = &self.nodes[idx as usize];
        Some((node.tick, node.key.as_ref()?))
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.len
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear(&mut self) {
        if self.nodes.capacity() > 64 {
            self.nodes = Vec::new();
            self.free_list = Vec::new();
        } else {
            self.nodes.clear();
            self.free_list.clear();
        }
        self.head = None;
        self.tail = None;
        self.len = 0;
    }

    fn iter(&self) -> SlabLruIter<'_> {
        SlabLruIter {
            nodes: &self.nodes,
            cur: self.head,
        }
    }
}

struct SlabLruIter<'a> {
    nodes: &'a [LruNode],
    cur: Option<u32>,
}

impl<'a> Iterator for SlabLruIter<'a> {
    type Item = (u32, u64, u64, &'a Arc<CacheBlockKey>);

    fn next(&mut self) -> Option<Self::Item> {
        let idx = self.cur?;
        let node = &self.nodes[idx as usize];
        self.cur = node.next;
        Some((idx, node.tick, node.hash, node.key.as_ref()?))
    }
}

#[derive(Debug)]
struct L1Entry {
    data: Bytes,
    lru_idx: u32,
    in_window: bool,
}

#[repr(align(64))]
#[derive(Debug)]
struct CachePadded<T>(T);

impl<T> std::ops::Deref for CachePadded<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[derive(Debug)]
struct L1Shard {
    used_bytes: usize,
    window_used_bytes: usize,
    hits: u64,
    misses: u64,
    epoch: u64,
    local_samples: u64,
    cached_epoch: u64,
    local_subtick: u8,
    entries: HashMap<Arc<CacheBlockKey>, L1Entry>,
    /// Intrusive O(1) LRU slab for main segment so eviction inspects oldest victims without BTreeMap overhead.
    lru_order: SlabLru,
    /// Intrusive O(1) LRU slab for W-TinyLFU window segment.
    window_lru_order: SlabLru,
    sketch: CountMinSketch,
}

impl L1Shard {
    fn new(sketch: CountMinSketch) -> Self {
        Self {
            used_bytes: 0,
            window_used_bytes: 0,
            hits: 0,
            misses: 0,
            epoch: 0,
            local_samples: 0,
            cached_epoch: 0,
            local_subtick: 0,
            entries: HashMap::new(),
            lru_order: SlabLru::default(),
            window_lru_order: SlabLru::default(),
            sketch,
        }
    }

    fn sync_epoch(&mut self, target_epoch: u64) {
        let delta = target_epoch.saturating_sub(self.epoch);
        if delta == 0 {
            return;
        }
        if delta >= 8 {
            self.sketch.clear();
        } else {
            for _ in 0..delta {
                self.sketch.reset_age();
            }
        }
        self.epoch = target_epoch;
    }

    fn remove_key(&mut self, key: &CacheBlockKey) -> Option<(usize, bool)> {
        let removed = self.entries.remove(key)?;
        let weight = entry_weight(removed.data.len());
        if removed.in_window {
            self.window_lru_order.remove(removed.lru_idx);
            self.window_used_bytes = self.window_used_bytes.saturating_sub(weight);
        } else {
            self.lru_order.remove(removed.lru_idx);
        }
        self.used_bytes = self.used_bytes.saturating_sub(weight);
        Some((weight, removed.in_window))
    }

    fn remove_victim(&mut self, lru_idx: u32, tick: u64, in_window: bool) -> Option<usize> {
        let key = if in_window {
            self.window_lru_order.remove_if_tick(lru_idx, tick)?
        } else {
            self.lru_order.remove_if_tick(lru_idx, tick)?
        };
        let removed = self.entries.remove(&key)?;
        let weight = entry_weight(removed.data.len());
        if removed.in_window {
            self.window_used_bytes = self.window_used_bytes.saturating_sub(weight);
        }
        self.used_bytes = self.used_bytes.saturating_sub(weight);
        Some(weight)
    }

    fn pop_oldest_window(&mut self) -> Option<(Arc<CacheBlockKey>, Bytes, usize)> {
        let (key, _) = self.window_lru_order.pop_front()?;
        let removed = self.entries.remove(&key)?;
        let weight = entry_weight(removed.data.len());
        self.window_used_bytes = self.window_used_bytes.saturating_sub(weight);
        self.used_bytes = self.used_bytes.saturating_sub(weight);
        Some((key, removed.data, weight))
    }

    fn upsert_entry(
        &mut self,
        key: CacheBlockKey,
        data: Bytes,
        in_window: bool,
        tick: u64,
    ) -> (bool, usize, bool) {
        let new_weight = entry_weight(data.len());
        let (was_existing, old_weight, old_in_window) = match self.remove_key(&key) {
            Some((w, was_win)) => (true, w, was_win),
            None => (false, 0, false),
        };
        let key_hash = key_hash64_seeded(&key, self.sketch.seed);
        let key_arc = Arc::new(key);
        let lru_idx = if in_window {
            self.window_used_bytes = self.window_used_bytes.saturating_add(new_weight);
            self.window_lru_order
                .push_back_with_hash(Arc::clone(&key_arc), tick, key_hash)
        } else {
            self.lru_order
                .push_back_with_hash(Arc::clone(&key_arc), tick, key_hash)
        };
        self.entries.insert(
            key_arc,
            L1Entry {
                data,
                lru_idx,
                in_window,
            },
        );
        self.used_bytes = self.used_bytes.saturating_add(new_weight);
        (was_existing, old_weight, old_in_window)
    }

    fn collect_lru_victims(
        &self,
        candidate_freq: u8,
        needed: usize,
        skip_key: Option<&CacheBlockKey>,
    ) -> (Vec<Arc<CacheBlockKey>>, usize) {
        let mut freed = 0usize;
        let mut victims = Vec::new();
        let mut scanned = 0usize;
        for (_, _, vhash, vkey) in self.lru_order.iter() {
            if skip_key.is_some_and(|k| vkey.as_ref() == k) {
                continue;
            }
            scanned += 1;
            if scanned > MAX_LOCAL_VICTIM_SCAN {
                break;
            }
            let vfreq = self.sketch.estimate_hash(vhash);
            if !beats_victim(candidate_freq, vfreq) {
                continue;
            }
            if let Some(entry) = self.entries.get(vkey) {
                freed = freed.saturating_add(entry_weight(entry.data.len()));
                victims.push(Arc::clone(vkey));
                if freed >= needed {
                    break;
                }
            }
        }
        (victims, freed)
    }
}

/// L1 GPU VRAM slack cache governed by TinyLFU admission and instant pressure eviction.
///
/// Sharded across `NUM_SHARDS` independent lock stripes so concurrent reads on distinct
/// keys proceed in parallel while global capacity is enforced across shards.
///
/// In `cuda-stub` mode, cached payloads are backed by host [`bytes::Bytes`] buffers
/// rather than physical GPU VRAM allocations.
///
/// # Examples
///
/// ```
/// use bolt_dist_cache::{AdmitHint, CacheBlockKey, L1VramCache};
/// use bytes::Bytes;
///
/// let cache = L1VramCache::new(1024).with_window_fraction(0.25);
/// let key = CacheBlockKey::new("s3://lake/part-0.parquet", "etag-1", 0, 64);
/// assert!(cache.insert(key.clone(), Bytes::from(vec![1u8; 64])));
/// assert!(cache.get(&key).is_some());
///
/// let cold_scan = CacheBlockKey::new("s3://lake/scan.parquet", "etag-1", 0, 64);
/// assert!(!cache.insert_with_hint(
///     cold_scan.clone(),
///     Bytes::from(vec![2u8; 64]),
///     AdmitHint::ScanBypass,
/// ));
/// assert!(!cache.contains(&cold_scan));
/// ```
#[derive(Debug)]
pub struct L1VramCache {
    capacity_bytes: usize,
    window_capacity_bytes: usize,
    main_capacity_bytes: usize,
    sample_window: u64,
    hash_seed: u64,
    window_evict_cursor: AtomicUsize,
    global_samples: AtomicU64,
    global_epoch: AtomicU64,
    main_epoch: CachePadded<AtomicU64>,
    shards: [CachePadded<Mutex<L1Shard>>; NUM_SHARDS],
    main_used_bytes: AtomicUsize,
    window_used_bytes: AtomicUsize,
    total_entries: AtomicUsize,
    admissions: AtomicU64,
    rejections: AtomicU64,
    evictions: AtomicU64,
    pressure_evictions: AtomicU64,
}

impl L1VramCache {
    /// Create a new L1 cache with the given byte capacity and default TinyLFU sketch.
    pub fn new(capacity_bytes: usize) -> Self {
        Self::with_sketch(capacity_bytes, CountMinSketch::default())
    }

    /// Create a new L1 cache sized from a [`CountMinSketch`] template.
    ///
    /// Only `sketch`'s `width`, `depth`, and `sample_window` are extracted as sizing parameters;
    /// each shard initializes an empty sketch with a fresh per-cache random hash seed (preserving
    /// collision-DoS randomization) and width rounded up to `width.div_ceil(64).max(64)`.
    pub fn with_sketch(capacity_bytes: usize, sketch: CountMinSketch) -> Self {
        let sample_window = (sketch.sample_window as u64).max(2);
        let hash_seed = random_hash_seed();
        // Floor per-shard sketch width so small global sketches keep bounded collision noise after sharding.
        let shard_width = sketch.width.div_ceil(NUM_SHARDS).max(MIN_SHARD_CMS_WIDTH);
        let shard_sketch =
            CountMinSketch::new_seeded(shard_width, sketch.depth, usize::MAX, hash_seed);
        Self {
            capacity_bytes,
            window_capacity_bytes: 0,
            main_capacity_bytes: capacity_bytes,
            sample_window,
            hash_seed,
            window_evict_cursor: AtomicUsize::new(0),
            global_samples: AtomicU64::new(0),
            global_epoch: AtomicU64::new(0),
            main_epoch: CachePadded(AtomicU64::new(0)),
            shards: std::array::from_fn(|_| {
                CachePadded(Mutex::new(L1Shard::new(shard_sketch.clone())))
            }),
            main_used_bytes: AtomicUsize::new(0),
            window_used_bytes: AtomicUsize::new(0),
            total_entries: AtomicUsize::new(0),
            admissions: AtomicU64::new(0),
            rejections: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            pressure_evictions: AtomicU64::new(0),
        }
    }

    /// Configure an optional W-TinyLFU LRU window admission segment as a fraction of
    /// `capacity_bytes` (default `0.0` = strict TinyLFU).
    ///
    /// When `fraction > 0.0`, newly inserted items enter the window LRU segment first
    /// and window victims are promoted into the main segment through the TinyLFU filter.
    ///
    /// `capacity_bytes` is partitioned statically into `window_capacity_bytes` and
    /// `main_capacity_bytes = capacity_bytes - window_capacity_bytes`. Items larger than
    /// `window_capacity_bytes` bypass the window and compete directly in the main segment,
    /// and any item or window victim larger than `main_capacity_bytes` cannot reside in
    /// the main segment. Size `capacity_bytes` and `fraction` so that both segments meet
    /// at least the expected single-block size floor when window admission is enabled.
    pub fn with_window_fraction(mut self, fraction: f64) -> Self {
        self.clear();
        self.admissions.store(0, Ordering::Relaxed);
        self.rejections.store(0, Ordering::Relaxed);
        self.evictions.store(0, Ordering::Relaxed);
        self.pressure_evictions.store(0, Ordering::Relaxed);
        self.global_samples.store(0, Ordering::Relaxed);
        self.global_epoch.store(0, Ordering::Release);
        for shard_lock in &self.shards {
            let mut s = shard_lock.lock();
            s.hits = 0;
            s.misses = 0;
            s.epoch = 0;
            s.local_samples = 0;
            s.cached_epoch = 0;
            s.local_subtick = 0;
            s.sketch.clear();
        }
        let clamped = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.window_capacity_bytes = if clamped <= 0.0 || self.capacity_bytes == 0 {
            0
        } else {
            ((self.capacity_bytes as f64) * clamped)
                .round()
                .clamp(1.0, self.capacity_bytes as f64) as usize
        }
        .min(self.capacity_bytes);
        self.main_capacity_bytes = self
            .capacity_bytes
            .saturating_sub(self.window_capacity_bytes);
        self
    }

    fn flush_samples(&self, count: u64) -> u64 {
        let prev = self.global_samples.fetch_add(count, Ordering::Relaxed);
        let next = prev.saturating_add(count);
        let epochs_crossed = (next / self.sample_window) - (prev / self.sample_window);
        if epochs_crossed > 0 {
            self.global_epoch
                .fetch_add(epochs_crossed, Ordering::AcqRel)
                .saturating_add(epochs_crossed)
        } else {
            self.global_epoch.load(Ordering::Acquire)
        }
    }

    fn increment_shard_sketch(&self, s: &mut L1Shard, base_hash: u64) -> u8 {
        let cur_epoch = self.global_epoch.load(Ordering::Acquire);
        s.sync_epoch(cur_epoch);
        let freq = s.sketch.increment_hash_no_age(base_hash);
        s.local_samples += 1;
        let batch = self.sample_window.clamp(1, 64);
        if s.local_samples >= batch {
            let flushed = s.local_samples;
            s.local_samples = 0;
            let next_epoch = self.flush_samples(flushed);
            if next_epoch > s.epoch {
                s.sync_epoch(next_epoch);
                return s.sketch.estimate_hash(base_hash);
            }
        }
        freq
    }

    fn next_main_insert_tick(&self, s: &mut L1Shard) -> u64 {
        s.cached_epoch = self
            .main_epoch
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1);
        s.local_subtick = 0;
        s.cached_epoch << MAIN_EPOCH_SHIFT
    }

    fn next_main_hit_tick(&self, s: &mut L1Shard) -> u64 {
        let global = self.main_epoch.load(Ordering::Relaxed);
        if s.cached_epoch < global {
            s.cached_epoch = global;
            s.local_subtick = 1;
        } else {
            s.local_subtick += 1;
            if s.local_subtick >= MAIN_EPOCH_STRIDE || s.cached_epoch == 0 {
                s.cached_epoch = self
                    .main_epoch
                    .fetch_add(1, Ordering::Relaxed)
                    .wrapping_add(1);
                s.local_subtick = 0;
            }
        }
        (s.cached_epoch << MAIN_EPOCH_SHIFT) | u64::from(s.local_subtick)
    }

    fn commit_main_entry(
        &self,
        s: &mut L1Shard,
        key: CacheBlockKey,
        data: Bytes,
        count_admission: bool,
    ) {
        let tick = self.next_main_insert_tick(s);
        let (was_existing, old_w, old_win) = s.upsert_entry(key, data, false, tick);
        if old_win {
            self.window_used_bytes.fetch_sub(old_w, Ordering::Release);
        }
        self.record_reserved_upsert(was_existing, count_admission);
    }

    fn try_reserve_atomic(
        atom: &AtomicUsize,
        existing_weight: usize,
        new_weight: usize,
        max_bytes: usize,
    ) -> Result<(), usize> {
        let mut cur = atom.load(Ordering::Acquire);
        loop {
            let Some(projected) = cur.saturating_sub(existing_weight).checked_add(new_weight)
            else {
                return Err(usize::MAX);
            };
            if projected > max_bytes {
                return Err(projected - max_bytes);
            }
            match atom.compare_exchange_weak(cur, projected, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(()),
                Err(actual) => cur = actual,
            }
        }
    }

    fn try_reserve_main(
        &self,
        existing_main_weight: usize,
        new_weight: usize,
    ) -> Result<(), usize> {
        Self::try_reserve_atomic(
            &self.main_used_bytes,
            existing_main_weight,
            new_weight,
            self.main_capacity_bytes,
        )
    }

    fn try_reserve_window(&self, existing_win_weight: usize, new_weight: usize) -> bool {
        Self::try_reserve_atomic(
            &self.window_used_bytes,
            existing_win_weight,
            new_weight,
            self.window_capacity_bytes,
        )
        .is_ok()
    }

    fn record_reserved_upsert(&self, was_existing: bool, count_admission: bool) {
        if !was_existing {
            self.total_entries.fetch_add(1, Ordering::Relaxed);
        }
        if count_admission && !was_existing {
            self.admissions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn key_hash(&self, key: &CacheBlockKey) -> u64 {
        key_hash64_seeded(key, self.hash_seed)
    }

    fn shard_index(&self, key: &CacheBlockKey) -> usize {
        shard_index_from_hash(self.key_hash(key))
    }

    fn promote_window_victim(&self, vkey: Arc<CacheBlockKey>, vdata: Bytes, main_capacity: usize) {
        if main_capacity == 0 {
            self.evictions.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let vhash = self.key_hash(&vkey);
        let vidx = shard_index_from_hash(vhash);
        let vweight = entry_weight(vdata.len());
        if vweight > main_capacity
            || !self.admit_main(
                (*vkey).clone(),
                vdata,
                vhash,
                vidx,
                vweight,
                false,
                true,
                false,
            )
        {
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_window_self_victim(
        &self,
        pending: &mut Option<(Arc<CacheBlockKey>, Bytes)>,
        evicted: Option<(Arc<CacheBlockKey>, Bytes)>,
        inserted: bool,
    ) {
        let count_eviction = match evicted {
            Some((vkey, vdata)) => inserted || pending.replace((vkey, vdata)).is_some(),
            None => inserted && pending.take().is_some(),
        };
        if count_eviction {
            self.evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn record_eviction(&self, weight: usize, in_window: bool, pressure: bool) {
        if in_window {
            self.window_used_bytes.fetch_sub(weight, Ordering::Release);
        } else {
            self.main_used_bytes.fetch_sub(weight, Ordering::Release);
        }
        self.total_entries.fetch_sub(1, Ordering::Relaxed);
        self.evictions.fetch_add(1, Ordering::Relaxed);
        if pressure {
            self.pressure_evictions.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Look up a block, updating TinyLFU frequency and LRU timestamp.
    pub fn get(&self, key: &CacheBlockKey) -> Option<Bytes> {
        self.get_inner(key, true)
    }

    /// Internal lookup used inside single-flight deduplication after the outer
    /// `get` already incremented TinyLFU for `key` (avoids double-counting misses).
    pub(crate) fn get_without_increment(&self, key: &CacheBlockKey) -> Option<Bytes> {
        self.get_inner(key, false)
    }

    fn get_inner(&self, key: &CacheBlockKey, increment: bool) -> Option<Bytes> {
        let base_hash = self.key_hash(key);
        let mut guard = self.shards[shard_index_from_hash(base_hash)].lock();
        let s = &mut *guard;
        if increment {
            self.increment_shard_sketch(s, base_hash);
        }
        if let Some(entry) = s.entries.get_mut(key) {
            let lru_idx = entry.lru_idx;
            let in_window = entry.in_window;
            let data = entry.data.clone();
            if in_window {
                let tick = self.next_main_hit_tick(s);
                s.window_lru_order.move_to_back(lru_idx, tick);
            } else {
                let tick = self.next_main_hit_tick(s);
                s.lru_order.move_to_back(lru_idx, tick);
            }
            s.hits += 1;
            Some(data)
        } else {
            if increment {
                s.misses += 1;
            }
            None
        }
    }

    /// Attempt to insert a block using TinyLFU admission.
    ///
    /// Returns `true` if admitted, or `false` if rejected (e.g., colder than
    /// existing victims or larger than total cache capacity).
    pub fn insert(&self, key: CacheBlockKey, data: Bytes) -> bool {
        self.admit(key, data, true)
    }

    /// Attempt to insert a block respecting an [`AdmitHint`].
    ///
    /// With [`AdmitHint::ScanBypass`], returns `false` without admitting cold
    /// sequential data, polluting frequency counters, or evicting hot blocks.
    pub fn insert_with_hint(&self, key: CacheBlockKey, data: Bytes, hint: AdmitHint) -> bool {
        match hint {
            AdmitHint::Normal => self.admit(key, data, true),
            AdmitHint::ScanBypass => false,
        }
    }

    /// Internal admission path used by [`crate::DistributedBlockCache`] after an L1
    /// miss already incremented the sketch for `key`.
    pub(crate) fn admit_without_increment_with_hint(
        &self,
        key: CacheBlockKey,
        data: Bytes,
        hint: AdmitHint,
    ) -> bool {
        match hint {
            AdmitHint::Normal => self.admit(key, data, false),
            AdmitHint::ScanBypass => false,
        }
    }

    fn admit(&self, key: CacheBlockKey, data: Bytes, increment_sketch: bool) -> bool {
        let base_hash = self.key_hash(&key);
        let target_idx = shard_index_from_hash(base_hash);
        let new_weight = entry_weight(data.len());

        if new_weight > self.capacity_bytes {
            let mut s = self.shards[target_idx].lock();
            if increment_sketch {
                self.increment_shard_sketch(&mut s, base_hash);
            }
            if let Some((removed_weight, was_win)) = s.remove_key(&key) {
                self.record_eviction(removed_weight, was_win, false);
            }
            drop(s);
            self.rejections.fetch_add(1, Ordering::Relaxed);
            return false;
        }

        if self.window_capacity_bytes > 0 && new_weight <= self.window_capacity_bytes {
            return self.admit_window(
                key,
                data,
                base_hash,
                target_idx,
                new_weight,
                increment_sketch,
            );
        }

        self.admit_main(
            key,
            data,
            base_hash,
            target_idx,
            new_weight,
            increment_sketch,
            false,
            true,
        )
    }

    fn admit_window(
        &self,
        key: CacheBlockKey,
        data: Bytes,
        base_hash: u64,
        target_idx: usize,
        new_weight: usize,
        increment_sketch: bool,
    ) -> bool {
        // Fast path: key already resident -> update in place if it fits.
        {
            let mut s = self.shards[target_idx].lock();
            if increment_sketch {
                self.increment_shard_sketch(&mut s, base_hash);
            }
            if let Some(existing) = s.entries.get(&key) {
                let existing_weight = entry_weight(existing.data.len());
                let existing_in_window = existing.in_window;
                if existing_in_window {
                    if self.try_reserve_window(existing_weight, new_weight) {
                        let wtick = self.next_main_insert_tick(&mut s);
                        let (was_existing, _, _) = s.upsert_entry(key, data, true, wtick);
                        self.record_reserved_upsert(was_existing, true);
                        return true;
                    }
                } else if self.try_reserve_main(existing_weight, new_weight).is_ok() {
                    self.commit_main_entry(&mut s, key, data, true);
                    return true;
                }
            }
        }

        // Lock-free contention trade-off: avoid a global lock across eviction, reservation, and
        // promotion so concurrent callers do not serialize. Under heavy window races a caller may
        // lose its freed slot between loops, so we retry up to `MAX_WINDOW_ADMIT_ATTEMPTS` before
        // rejecting (promoting any `pending_self_victim` to main on the final failure).
        const MAX_WINDOW_ADMIT_ATTEMPTS: usize = 3;
        const MAX_WINDOW_EMPTY_POPS: usize = 64;
        // shortcut: sample at most 8 shards for window eviction instead of scanning all 64 to keep lock contention bounded; raise or scan all shards if window tail skew appears under real workloads.
        const WINDOW_SAMPLE_SHARDS: usize = 8;
        let main_capacity = self
            .capacity_bytes
            .saturating_sub(self.window_capacity_bytes);
        // Carry an uninserted evicted copy of `key` across retries so we only demote it
        // to main if the final retry still fails to insert the new value for `key`.
        let mut pending_self_victim: Option<(Arc<CacheBlockKey>, Bytes)> = None;
        for attempt in 0..MAX_WINDOW_ADMIT_ATTEMPTS {
            // Subtract this key's resident window weight so in-place updates do not pop peers needlessly.
            let mut existing_win_weight =
                self.shards[target_idx]
                    .lock()
                    .entries
                    .get(&key)
                    .map_or(0, |e| {
                        if e.in_window {
                            entry_weight(e.data.len())
                        } else {
                            0
                        }
                    });
            // Evict oldest window LRU entries until enough bytes are freed for `new_weight`,
            // avoiding premature failure when the window holds many tiny entries.
            let mut window_victims: Vec<(Arc<CacheBlockKey>, Bytes)> = Vec::new();
            let mut needed = self
                .window_used_bytes
                .load(Ordering::Acquire)
                .saturating_sub(existing_win_weight)
                .saturating_add(new_weight)
                .saturating_sub(self.window_capacity_bytes);
            let mut evicted_bytes = 0usize;
            let mut empty_pops = 0usize;
            let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
            while evicted_bytes < needed
                && empty_pops < MAX_WINDOW_EMPTY_POPS
                && self
                    .window_used_bytes
                    .load(Ordering::Acquire)
                    .saturating_sub(existing_win_weight)
                    .saturating_add(new_weight)
                    > self.window_capacity_bytes
            {
                if heap.is_empty() {
                    let start = self
                        .window_evict_cursor
                        .fetch_add(WINDOW_SAMPLE_SHARDS, Ordering::Relaxed)
                        % NUM_SHARDS;
                    for offset in 0..WINDOW_SAMPLE_SHARDS {
                        let idx = (start + offset) % NUM_SHARDS;
                        let s = self.shards[idx].lock();
                        if let Some((tick, _)) = s.window_lru_order.peek_front() {
                            heap.push(Reverse((tick, idx)));
                        }
                    }
                    // Fall back to the remaining shards only if all sampled windows are empty.
                    if heap.is_empty() {
                        for offset in WINDOW_SAMPLE_SHARDS..NUM_SHARDS {
                            let idx = (start + offset) % NUM_SHARDS;
                            let s = self.shards[idx].lock();
                            if let Some((tick, _)) = s.window_lru_order.peek_front() {
                                heap.push(Reverse((tick, idx)));
                            }
                        }
                    }
                }
                let Some(Reverse((_, victim_shard))) = heap.pop() else {
                    break;
                };
                let (popped, next_tick) = {
                    let mut s = self.shards[victim_shard].lock();
                    let popped = s.pop_oldest_window();
                    if let Some((_, _, vweight)) = &popped {
                        self.window_used_bytes
                            .fetch_sub(*vweight, Ordering::Release);
                        self.total_entries.fetch_sub(1, Ordering::Relaxed);
                    }
                    let next_tick = s.window_lru_order.peek_front().map(|(t, _)| t);
                    (popped, next_tick)
                };
                if let Some(t) = next_tick {
                    heap.push(Reverse((t, victim_shard)));
                }
                if let Some((vkey, vdata, vweight)) = popped {
                    empty_pops = 0;
                    evicted_bytes = evicted_bytes.saturating_add(vweight);
                    if vkey.as_ref() == &key {
                        needed = needed.saturating_add(existing_win_weight);
                        existing_win_weight = 0;
                    }
                    window_victims.push((vkey, vdata));
                } else {
                    empty_pops += 1;
                }
            }

            // Insert the new item into the window segment before promoting victims to main
            // so concurrent threads cannot steal the freshly freed window slot during `admit_main`.
            let inserted = {
                let mut s = self.shards[target_idx].lock();
                let existing_win_weight = s.entries.get(&key).map_or(0, |e| {
                    if e.in_window {
                        entry_weight(e.data.len())
                    } else {
                        0
                    }
                });
                if self.try_reserve_window(existing_win_weight, new_weight) {
                    let wtick = self.next_main_insert_tick(&mut s);
                    let (was_existing, old_w, old_in_window) =
                        s.upsert_entry(key.clone(), data.clone(), true, wtick);
                    if was_existing && !old_in_window {
                        self.main_used_bytes.fetch_sub(old_w, Ordering::Release);
                    }
                    self.record_reserved_upsert(was_existing, true);
                    true
                } else {
                    false
                }
            };

            // Promote evicted window victims into the main segment through the TinyLFU filter.
            for (vkey, vdata) in window_victims {
                if vkey.as_ref() == &key {
                    self.record_window_self_victim(
                        &mut pending_self_victim,
                        Some((vkey, vdata)),
                        inserted,
                    );
                    continue;
                }
                self.promote_window_victim(vkey, vdata, main_capacity);
            }

            if inserted {
                self.record_window_self_victim(&mut pending_self_victim, None, true);
                return true;
            }
            if attempt + 1 < MAX_WINDOW_ADMIT_ATTEMPTS {
                std::hint::spin_loop();
            }
        }
        if let Some((vkey, vdata)) = pending_self_victim {
            self.promote_window_victim(vkey, vdata, main_capacity);
        }
        self.rejections.fetch_add(1, Ordering::Relaxed);
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_main(
        &self,
        key: CacheBlockKey,
        data: Bytes,
        base_hash: u64,
        target_idx: usize,
        new_weight: usize,
        increment_sketch: bool,
        only_if_absent: bool,
        count_admission: bool,
    ) -> bool {
        // Fast path: check target shard first so common admissions touch only one stripe.
        let (candidate_freq, initial_epoch, mut needed) = {
            let mut s = self.shards[target_idx].lock();
            if only_if_absent && s.entries.contains_key(&key) {
                return false;
            }
            let candidate_freq = if increment_sketch {
                self.increment_shard_sketch(&mut s, base_hash)
            } else {
                s.sync_epoch(self.global_epoch.load(Ordering::Acquire));
                s.sketch.estimate_hash(base_hash)
            };
            if new_weight > self.main_capacity_bytes {
                drop(s);
                if count_admission {
                    self.rejections.fetch_add(1, Ordering::Relaxed);
                }
                return false;
            }
            let initial_epoch = s.epoch;
            let existing_main_weight = s.entries.get(&key).map_or(0, |e| {
                if e.in_window {
                    0
                } else {
                    entry_weight(e.data.len())
                }
            });

            let needed = match self.try_reserve_main(existing_main_weight, new_weight) {
                Ok(()) => {
                    self.commit_main_entry(&mut s, key, data, count_admission);
                    return true;
                }
                Err(usize::MAX) => {
                    drop(s);
                    if count_admission {
                        self.rejections.fetch_add(1, Ordering::Relaxed);
                    }
                    return false;
                }
                Err(needed) => needed,
            };

            let (victims, freed) = s.collect_lru_victims(candidate_freq, needed, Some(&key));
            if freed >= needed {
                for vkey in victims {
                    if let Some((w, was_win)) = s.remove_key(&vkey) {
                        self.record_eviction(w, was_win, false);
                    }
                }
                match self.try_reserve_main(existing_main_weight, new_weight) {
                    Ok(()) => {
                        self.commit_main_entry(&mut s, key, data, count_admission);
                        return true;
                    }
                    Err(usize::MAX) => {
                        drop(s);
                        if count_admission {
                            self.rejections.fetch_add(1, Ordering::Relaxed);
                        }
                        return false;
                    }
                    // Lost reservation race after local eviction: fall through to cross-shard scan / retry.
                    Err(retry_needed) => (candidate_freq, initial_epoch, retry_needed),
                }
            } else {
                (candidate_freq, initial_epoch, needed)
            }
        };

        // A frequency-0 candidate cannot beat any victim (beats_victim(0, _) is always false).
        if candidate_freq == 0 {
            if count_admission {
                self.rejections.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }

        // Cross-shard coordination (never holds >1 shard lock at a time):
        // verify sufficient beat-able victims exist before evicting anything.
        // Retry a bounded number of times if concurrent admissions steal freed space.
        const MAX_MAIN_ADMIT_ATTEMPTS: usize = 3;
        for attempt in 0..MAX_MAIN_ADMIT_ATTEMPTS {
            let mut target_victims: Vec<(u8, u64, u32)> = Vec::new();
            let mut other_victims: Vec<(u8, u64, u32, usize)> = Vec::new();
            let mut available = 0usize;
            let mut scanned = 0usize;

            let scan_epoch = self.global_epoch.load(Ordering::Acquire);
            let scan_candidate_freq = age_freq(candidate_freq, initial_epoch, scan_epoch);
            {
                let mut s = self.shards[target_idx].lock();
                if only_if_absent && s.entries.contains_key(&key) {
                    return false;
                }
                if attempt > 0 {
                    let existing_main_weight = s.entries.get(&key).map_or(0, |e| {
                        if e.in_window {
                            0
                        } else {
                            entry_weight(e.data.len())
                        }
                    });
                    match self.try_reserve_main(existing_main_weight, new_weight) {
                        Ok(()) => {
                            self.commit_main_entry(&mut s, key, data, count_admission);
                            return true;
                        }
                        Err(usize::MAX) => {
                            drop(s);
                            if count_admission {
                                self.rejections.fetch_add(1, Ordering::Relaxed);
                            }
                            return false;
                        }
                        Err(retry_needed) => needed = retry_needed,
                    }
                }
                if scan_candidate_freq == 0 {
                    break;
                }
                s.sync_epoch(scan_epoch);
                let shard_candidate_freq = age_freq(scan_candidate_freq, scan_epoch, s.epoch);
                for (lru_idx, tick, vhash, vkey) in s.lru_order.iter() {
                    if scanned >= MAX_CROSS_SHARD_VICTIM_SCAN {
                        break;
                    }
                    if vkey.as_ref() == &key {
                        continue;
                    }
                    scanned += 1;
                    let vfreq = s.sketch.estimate_hash(vhash);
                    if !beats_victim(shard_candidate_freq, vfreq) {
                        continue;
                    }
                    if let Some(entry) = s.entries.get(vkey) {
                        target_victims.push((vfreq, tick, lru_idx));
                        available = available.saturating_add(entry_weight(entry.data.len()));
                        if available >= needed {
                            break;
                        }
                    }
                }
            }

            if available < needed && scanned < MAX_CROSS_SHARD_VICTIM_SCAN {
                'scan: for offset in 1..NUM_SHARDS {
                    let idx = (target_idx + offset) % NUM_SHARDS;
                    let mut s = self.shards[idx].lock();
                    s.sync_epoch(scan_epoch);
                    let shard_candidate_freq = age_freq(scan_candidate_freq, scan_epoch, s.epoch);
                    for (lru_idx, tick, vhash, vkey) in s.lru_order.iter() {
                        if scanned >= MAX_CROSS_SHARD_VICTIM_SCAN {
                            break 'scan;
                        }
                        scanned += 1;
                        let vfreq = s.sketch.estimate_hash(vhash);
                        if !beats_victim(shard_candidate_freq, vfreq) {
                            continue;
                        }
                        if let Some(entry) = s.entries.get(vkey) {
                            other_victims.push((vfreq, tick, lru_idx, idx));
                            available = available.saturating_add(entry_weight(entry.data.len()));
                        }
                    }
                }
            }

            if available < needed {
                if count_admission {
                    self.rejections.fetch_add(1, Ordering::Relaxed);
                }
                return false;
            }

            // Evict colder peer-shard blocks before hotter target-shard blocks; break frequency
            // ties in favor of `target_idx`, then older global tick.
            let mut candidates: Vec<(u8, bool, u64, u32, usize)> =
                Vec::with_capacity(target_victims.len() + other_victims.len());
            candidates.extend(
                target_victims
                    .into_iter()
                    .map(|(vfreq, tick, lru_idx)| (vfreq, false, tick, lru_idx, target_idx)),
            );
            candidates.extend(
                other_victims
                    .into_iter()
                    .map(|(vfreq, tick, lru_idx, idx)| (vfreq, true, tick, lru_idx, idx)),
            );
            candidates
                .sort_unstable_by_key(|&(vfreq, is_other, tick, _, _)| (vfreq, is_other, tick));

            let mut freed = 0usize;
            for (_, _, tick, lru_idx, idx) in candidates {
                if freed >= needed {
                    break;
                }
                let mut s = self.shards[idx].lock();
                if let Some(w) = s.remove_victim(lru_idx, tick, false) {
                    freed = freed.saturating_add(w);
                    self.record_eviction(w, false, false);
                }
            }

            let mut s = self.shards[target_idx].lock();
            if only_if_absent && s.entries.contains_key(&key) {
                return false;
            }
            let existing_main_weight = s.entries.get(&key).map_or(0, |e| {
                if e.in_window {
                    0
                } else {
                    entry_weight(e.data.len())
                }
            });
            match self.try_reserve_main(existing_main_weight, new_weight) {
                Ok(()) => {
                    self.commit_main_entry(&mut s, key, data, count_admission);
                    return true;
                }
                Err(usize::MAX) => {
                    drop(s);
                    break;
                }
                Err(retry_needed) => {
                    needed = retry_needed;
                    drop(s);
                    if attempt + 1 < MAX_MAIN_ADMIT_ATTEMPTS {
                        std::hint::spin_loop();
                    }
                }
            }
        }
        if count_admission {
            self.rejections.fetch_add(1, Ordering::Relaxed);
        }
        false
    }

    /// Instantly evict the coldest entries to free at least `needed_bytes` so
    /// active queries requesting VRAM never starve. Returns bytes actually freed.
    pub fn evict_for_pressure(&self, needed_bytes: usize) -> usize {
        if needed_bytes == 0 {
            return 0;
        }
        let current_used = self.used_bytes();
        if current_used == 0 {
            return 0;
        }
        if needed_bytes >= current_used {
            return self.evict_all_up_to(needed_bytes);
        }

        // Bounded iterative LRU-head sampling: hold at most one head per (shard, segment)
        // (`<= 2 * NUM_SHARDS`) instead of copying the entire cache. Each step evicts the
        // coldest `(freq, tick)` head and advances only that shard/segment cursor.
        const MAX_PRESSURE_EMPTY_POPS: usize = 64;
        const MAX_PRESSURE_REFILLS: usize = 2;
        fn peek_segment_head(s: &L1Shard, in_window: bool) -> Option<(u8, u64, u32)> {
            let order = if in_window {
                &s.window_lru_order
            } else {
                &s.lru_order
            };
            let (lru_idx, tick, vhash, _) = order.peek_front_with_idx()?;
            Some((s.sketch.estimate_hash(vhash), tick, lru_idx))
        }

        type PressureHead = (u8, u64, usize, bool, u32);
        let scan_epoch = self.global_epoch.load(Ordering::Acquire);
        let mut heap: BinaryHeap<Reverse<PressureHead>> = BinaryHeap::with_capacity(NUM_SHARDS * 2);
        let fill_heap = |heap: &mut BinaryHeap<Reverse<PressureHead>>| {
            for (shard_idx, shard_lock) in self.shards.iter().enumerate() {
                let mut s = shard_lock.lock();
                s.sync_epoch(scan_epoch);
                for in_window in [true, false] {
                    if let Some((freq, tick, lru_idx)) = peek_segment_head(&s, in_window) {
                        heap.push(Reverse((freq, tick, shard_idx, in_window, lru_idx)));
                    }
                }
            }
        };

        fill_heap(&mut heap);
        let mut freed = 0usize;
        let mut empty_pops = 0usize;
        let mut refills = 0usize;
        while freed < needed_bytes && empty_pops < MAX_PRESSURE_EMPTY_POPS {
            if heap.is_empty() {
                if refills >= MAX_PRESSURE_REFILLS || self.used_bytes() == 0 {
                    break;
                }
                refills += 1;
                fill_heap(&mut heap);
                if heap.is_empty() {
                    break;
                }
            }
            let Some(Reverse((_, tick, shard_idx, in_window, lru_idx))) = heap.pop() else {
                break;
            };
            let (removed_weight, next_head) = {
                let mut s = self.shards[shard_idx].lock();
                let removed = s.remove_victim(lru_idx, tick, in_window);
                if let Some(weight) = removed {
                    self.record_eviction(weight, in_window, true);
                }
                s.sync_epoch(scan_epoch);
                (removed, peek_segment_head(&s, in_window))
            };
            if let Some(weight) = removed_weight {
                empty_pops = 0;
                freed = freed.saturating_add(weight);
            } else {
                empty_pops += 1;
            }
            let should_repush = removed_weight.is_some()
                || next_head.is_some_and(|(_, _, next_idx)| next_idx != lru_idx)
                || heap.is_empty();
            if should_repush {
                if let Some((freq, next_tick, next_idx)) = next_head {
                    heap.push(Reverse((freq, next_tick, shard_idx, in_window, next_idx)));
                }
            }
        }
        if freed < needed_bytes && self.used_bytes() > 0 {
            freed = freed.saturating_add(self.evict_all_up_to(needed_bytes - freed));
        }
        freed
    }

    fn evict_all_up_to(&self, needed_bytes: usize) -> usize {
        self.clear_shards(Some(needed_bytes), true)
    }

    fn clear_shards(&self, stop_at: Option<usize>, pressure: bool) -> usize {
        let mut freed = 0usize;
        for shard_lock in &self.shards {
            let mut s = shard_lock.lock();
            let count = s.entries.len();
            if count == 0 {
                continue;
            }
            let shard_freed = s.used_bytes;
            let shard_win_freed = s.window_used_bytes;
            let shard_main_freed = shard_freed.saturating_sub(shard_win_freed);
            s.entries.clear();
            s.lru_order.clear();
            s.window_lru_order.clear();
            s.used_bytes = 0;
            s.window_used_bytes = 0;
            if shard_win_freed > 0 {
                self.window_used_bytes
                    .fetch_sub(shard_win_freed, Ordering::Release);
            }
            if shard_main_freed > 0 {
                self.main_used_bytes
                    .fetch_sub(shard_main_freed, Ordering::Release);
            }
            self.total_entries.fetch_sub(count, Ordering::Relaxed);
            drop(s);
            if pressure {
                self.evictions.fetch_add(count as u64, Ordering::Relaxed);
                self.pressure_evictions
                    .fetch_add(count as u64, Ordering::Relaxed);
            }
            freed = freed.saturating_add(shard_freed);
            if stop_at.is_some_and(|needed| freed >= needed) {
                break;
            }
        }
        freed
    }

    /// Return `true` if `key` is currently resident in L1 without modifying stats.
    pub fn contains(&self, key: &CacheBlockKey) -> bool {
        self.shards[self.shard_index(key)]
            .lock()
            .entries
            .contains_key(key)
    }

    /// Current resident byte count.
    ///
    /// Sums the independent `main` and `window` atomics, so during a concurrent migration between
    /// segments this value can transiently exceed `capacity_bytes` even though each segment
    /// enforces its own cap.
    pub fn used_bytes(&self) -> usize {
        self.main_used_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.window_used_bytes.load(Ordering::Acquire))
    }

    /// Maximum configured byte capacity.
    pub fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Number of resident entries.
    pub fn len(&self) -> usize {
        self.total_entries.load(Ordering::Relaxed)
    }

    /// Return `true` if no blocks are resident.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove all resident blocks (sketch counters are preserved for admission).
    pub fn clear(&self) {
        self.clear_shards(None, false);
    }

    /// Snapshot current hit/miss/admission/eviction metrics.
    pub fn metrics(&self) -> L1Metrics {
        let mut hits = 0u64;
        let mut misses = 0u64;
        for shard_lock in &self.shards {
            let s = shard_lock.lock();
            hits = hits.saturating_add(s.hits);
            misses = misses.saturating_add(s.misses);
        }
        L1Metrics {
            hits,
            misses,
            admissions: self.admissions.load(Ordering::Relaxed),
            rejections: self.rejections.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            pressure_evictions: self.pressure_evictions.load(Ordering::Relaxed),
            used_bytes: self.used_bytes(),
            capacity_bytes: self.capacity_bytes,
            entry_count: self.total_entries.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u64) -> CacheBlockKey {
        CacheBlockKey::new(format!("s3://bucket/obj-{id}"), "v1", 0, 16)
    }

    #[test]
    fn quiet_shard_ages_in_lockstep_with_busy_shards() {
        // Small sample window so busy traffic rapidly advances global_epoch.
        let sketch = CountMinSketch::new(1024, 4, 16);
        let cache = L1VramCache::with_sketch(32, sketch);

        // Pick a quiet key on shard A, warm it up, and insert it into L1.
        let quiet_key = key(0);
        let quiet_shard = cache.shard_index(&quiet_key);
        assert!(cache.insert(quiet_key.clone(), Bytes::from_static(&[1u8; 16])));
        for _ in 0..8 {
            assert!(cache.get(&quiet_key).is_some());
        }

        // Verify per-shard sketch width is scaled down rather than 64x amplified.
        assert_eq!(cache.shards[quiet_shard].lock().sketch.width, 64);

        // Generate traffic exclusively on shards other than `quiet_shard` to advance global_epoch
        // by at least 8 epochs (which decays all stale counters in quiet_shard to 0).
        let busy_keys: Vec<CacheBlockKey> = (1..200)
            .map(key)
            .filter(|k| cache.shard_index(k) != quiet_shard)
            .take(4)
            .collect();
        for _ in 0..40 {
            for bk in &busy_keys {
                let _ = cache.get(bk);
            }
        }
        assert!(cache.global_epoch.load(Ordering::Acquire) >= 8);

        // Fill remaining capacity with a busy key (freq > 0) so cache is full (32/32 bytes).
        let busy_hot = busy_keys[0].clone();
        assert!(cache.insert(busy_hot.clone(), Bytes::from_static(&[2u8; 16])));
        assert_eq!(cache.used_bytes(), 32);

        // Now a moderately accessed challenger on another shard must evict the aged-out `quiet_key`
        // (whose effective frequency decayed to 0 via global_epoch) rather than being blocked by stale counts.
        let challenger = busy_keys[1].clone();
        assert!(cache.insert(challenger.clone(), Bytes::from_static(&[3u8; 16])));
        assert!(cache.contains(&challenger));
        assert!(
            !cache.contains(&quiet_key),
            "quiet shard entry should have aged in lockstep and been evicted"
        );
    }

    #[test]
    fn w_tinylfu_window_segment_improves_bursty_recency_workload() {
        // Capacity = 128 bytes (8 blocks of 16 bytes).
        // Strict TinyLFU (window_fraction = 0.0) vs W-TinyLFU (window_fraction = 0.25 -> 32B window, 96B main).
        let strict = L1VramCache::new(128);
        let windowed = L1VramCache::new(128).with_window_fraction(0.25);

        // Warm 8 historical hot blocks (high frequency = 20 each).
        for id in 0..8u64 {
            let k = key(id);
            let data = Bytes::from(vec![id as u8; 16]);
            strict.insert(k.clone(), data.clone());
            windowed.insert(k.clone(), data);
            for _ in 0..20 {
                let _ = strict.get(&k);
                let _ = windowed.get(&k);
            }
        }

        // Now a burst of 2 fresh keys arrives, each accessed 5 times in a row.
        let mut strict_hits = 0usize;
        let mut windowed_hits = 0usize;
        for id in 100..102u64 {
            let k = key(id);
            let data = Bytes::from(vec![id as u8; 16]);
            for _ in 0..5 {
                if strict.get(&k).is_some() {
                    strict_hits += 1;
                } else {
                    strict.insert(k.clone(), data.clone());
                }
                if windowed.get(&k).is_some() {
                    windowed_hits += 1;
                } else {
                    windowed.insert(k.clone(), data.clone());
                }
            }
        }

        assert_eq!(
            strict_hits, 0,
            "strict TinyLFU rejects cold burst against freq=20 main"
        );
        assert!(
            windowed_hits >= 8,
            "W-TinyLFU window should admit burst immediately and hit on repeats, got {windowed_hits}"
        );
        assert!(windowed.used_bytes() <= windowed.capacity_bytes());
    }

    #[test]
    fn shards_are_cache_line_padded_and_batch_global_sample_flushes() {
        assert!(std::mem::align_of::<CachePadded<Mutex<L1Shard>>>() >= 64);

        let cache = L1VramCache::new(1024);
        let k = key(42);
        assert!(cache.insert(k.clone(), Bytes::from_static(&[7u8; 16])));

        // First 62 gets (63 total samples with insert) stay shard-local without touching global_samples.
        for _ in 0..62 {
            assert!(cache.get(&k).is_some());
        }
        assert_eq!(cache.global_samples.load(Ordering::Relaxed), 0);

        // 64th sample flushes the batch into global_samples in one atomic add.
        assert!(cache.get(&k).is_some());
        assert_eq!(cache.global_samples.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn window_upsert_uses_window_clock_without_colliding_or_retagging_wrong_key() {
        let cache = L1VramCache::new(64).with_window_fraction(1.0);
        // Find two distinct keys mapping to the same shard so they share `window_lru_order`.
        let k1 = key(0);
        let target = cache.shard_index(&k1);
        let k2 = (1..1000)
            .map(key)
            .find(|k| cache.shard_index(k) == target)
            .expect("second key on same shard");

        // Insert k1 (window_clock=1) and k2 (window_clock=2), while shard-local `clock` is still 0.
        assert!(cache.insert(k1.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache.insert(k2.clone(), Bytes::from_static(&[2u8; 16])));
        // Bump k2 so it is definitely newer than k1 (window_clock=3), then update k1 in place.
        assert!(cache.get(&k2).is_some());
        assert!(cache.insert(k1.clone(), Bytes::from_static(&[9u8; 16])));

        {
            let s = cache.shards[target].lock();
            assert_eq!(s.entries.len(), 2);
            assert_eq!(
                s.window_lru_order.len(),
                2,
                "window_lru_order must not lose entries to clock-space collisions"
            );
            assert_eq!(
                s.window_lru_order.peek_back().map(|(_, k)| k.as_ref()),
                Some(&k1),
                "updated window key must become most-recently-used"
            );
        }
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 32);
        assert_eq!(cache.used_bytes(), 32);
    }

    #[test]
    fn concurrent_w_tinylfu_and_pressure_eviction_preserve_bounds() {
        let cap = 256;
        let win_cap = 64;
        let cache = Arc::new(L1VramCache::new(cap).with_window_fraction(0.25));
        assert_eq!(cache.window_capacity_bytes, win_cap);
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for tid in 0u64..8 {
            let c = Arc::clone(&cache);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0u64..200 {
                    let k = key(tid * 4 + (i % 16));
                    let len = if i % 3 == 0 { 16 } else { 32 };
                    let _ = c.insert(k.clone(), Bytes::from(vec![tid as u8; len]));
                    let _ = c.get(&k);
                    assert!(
                        c.window_used_bytes.load(Ordering::Acquire) <= win_cap,
                        "window_used_bytes exceeded window_capacity_bytes"
                    );
                    assert!(
                        c.used_bytes() <= cap,
                        "total_used_bytes exceeded capacity_bytes"
                    );
                    assert!(
                        c.len() <= cap,
                        "total_entries underflowed or exceeded max entries"
                    );
                    if i % 25 == 0 {
                        let _ = c.evict_for_pressure(64);
                    }
                    if i % 60 == 0 {
                        c.clear();
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let mut sum_entries = 0usize;
        let mut sum_used = 0usize;
        let mut sum_win = 0usize;
        for shard_lock in &cache.shards {
            let s = shard_lock.lock();
            sum_entries += s.entries.len();
            sum_used += s.used_bytes;
            sum_win += s.window_used_bytes;
            let total_lru = s.lru_order.len() + s.window_lru_order.len();
            assert_eq!(total_lru, s.entries.len());
        }
        assert_eq!(cache.len(), sum_entries);
        assert_eq!(cache.used_bytes(), sum_used);
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), sum_win);
        assert!(sum_win <= win_cap);
        assert!(sum_used <= cap);
    }

    #[test]
    fn slab_lru_operations_and_free_list_reuse() {
        let mut lru = SlabLru::default();
        assert!(lru.is_empty());
        assert_eq!(lru.len(), 0);
        assert!(lru.pop_front().is_none());
        assert!(lru.peek_front().is_none());

        let k = |id: u64| Arc::new(key(id));
        let keys: Vec<_> = (0..5).map(k).collect();

        // Single-element insert and remove.
        let i0 = lru.push_back(Arc::clone(&keys[0]), 1);
        assert_eq!(lru.len(), 1);
        assert!(!lru.is_empty());
        assert_eq!(lru.peek_front().unwrap().1, &keys[0]);
        assert_eq!(lru.peek_back().unwrap().1, &keys[0]);
        // Moving sole element to back updates tick without corrupting links.
        lru.move_to_back(i0, 2);
        assert_eq!(lru.peek_front().unwrap().0, 2);
        assert!(lru.remove_if_tick(i0, 1).is_none());
        assert_eq!(lru.remove_if_tick(i0, 2).as_ref(), Some(&keys[0]));
        assert!(lru.is_empty());
        assert!(lru.head.is_none() && lru.tail.is_none());

        // Slot reuse via free_list.
        let ia = lru.push_back(Arc::clone(&keys[0]), 10);
        assert_eq!(ia, i0, "freed slot should be reused");
        let ib = lru.push_back(Arc::clone(&keys[1]), 11);
        let ic = lru.push_back(Arc::clone(&keys[2]), 12);
        let id = lru.push_back(Arc::clone(&keys[3]), 13);
        let order = |l: &SlabLru| -> Vec<CacheBlockKey> {
            l.iter().map(|(_, _, _, arc)| (**arc).clone()).collect()
        };
        assert_eq!(
            order(&lru),
            vec![key(0), key(1), key(2), key(3)],
            "push_back preserves FIFO order"
        );

        // Touch head, middle, and tail.
        lru.move_to_back(ia, 14);
        assert_eq!(order(&lru), vec![key(1), key(2), key(3), key(0)]);
        lru.move_to_back(ic, 15);
        assert_eq!(order(&lru), vec![key(1), key(3), key(0), key(2)]);
        lru.move_to_back(ic, 16);
        assert_eq!(order(&lru), vec![key(1), key(3), key(0), key(2)]);

        // Remove middle, head, tail.
        assert_eq!(lru.remove(id).unwrap().0, keys[3]);
        assert_eq!(order(&lru), vec![key(1), key(0), key(2)]);
        assert_eq!(lru.remove(ib).unwrap().0, keys[1]);
        assert_eq!(order(&lru), vec![key(0), key(2)]);
        assert_eq!(lru.remove(ic).unwrap().0, keys[2]);
        assert_eq!(order(&lru), vec![key(0)]);

        // Double-remove returns None cleanly.
        assert!(lru.remove(ic).is_none());
        assert_eq!(lru.len(), 1);

        // Re-insert reuses free slots and pop_front drains in LRU order.
        let _ie = lru.push_back(Arc::clone(&keys[4]), 20);
        assert_eq!(lru.nodes.len(), 4, "slab must reuse freed slots");
        assert_eq!(lru.pop_front().unwrap().0, keys[0]);
        assert_eq!(lru.pop_front().unwrap().0, keys[4]);
        assert!(lru.is_empty());
        assert!(lru.pop_front().is_none());
    }

    #[test]
    fn slab_lru_reclaims_burst_capacity_when_drained() {
        let mut lru = SlabLru::default();
        // Steady-state small workload (<= 64) retains slab capacity for O(1) reuse.
        let small_indices: Vec<_> = (0..16)
            .map(|i| lru.push_back(Arc::new(key(i)), i))
            .collect();
        let small_cap = lru.nodes.capacity();
        assert!(small_cap <= 64);
        for idx in small_indices {
            assert!(lru.remove(idx).is_some());
        }
        assert!(lru.is_empty());
        assert_eq!(lru.nodes.capacity(), small_cap);

        // Burst workload (> 64) followed by full eviction/removal reclaims both Vec allocations.
        for i in 0..256u64 {
            lru.push_back(Arc::new(key(i)), i);
        }
        assert!(lru.nodes.capacity() > 64);
        while lru.pop_front().is_some() {}
        assert!(lru.is_empty());
        assert_eq!(lru.nodes.capacity(), 0);
        assert_eq!(lru.free_list.capacity(), 0);
        assert!(lru.head.is_none() && lru.tail.is_none());

        // Slab remains usable after reset (indices restart at 0).
        let idx = lru.push_back(Arc::new(key(999)), 999);
        assert_eq!(idx, 0);
        assert_eq!(lru.pop_front().unwrap().0, Arc::new(key(999)));
        assert!(lru.is_empty());
    }

    #[test]
    fn cms_width_rounds_to_power_of_two_within_bounds() {
        let s1 = CountMinSketch::new(100, 4, 10);
        assert!(s1.width.is_power_of_two());
        assert_eq!(s1.width, 128);
        assert_eq!(s1.mask, 127);

        let s2 = CountMinSketch::new(0, 4, 10);
        assert_eq!(s2.width, 1);
        assert_eq!(s2.mask, 0);

        let s3 = CountMinSketch::new(usize::MAX, 4, 10);
        assert!(s3.width.is_power_of_two());
        assert_eq!(s3.mask, s3.width - 1);
        assert!(s3.width * s3.depth <= MAX_CMS_CELLS);
    }

    #[test]
    fn multithreaded_shard_hit_miss_metrics_are_exact() {
        let cache = Arc::new(L1VramCache::new(64 * 1024));
        let num_threads = 8u64;
        let resident_per_thread = 16u64;
        let hits_per_key = 5u64;
        let misses_per_thread = 10u64;

        for tid in 0..num_threads {
            for i in 0..resident_per_thread {
                assert!(cache.insert(key(tid * 100 + i), Bytes::from_static(&[1u8; 16])));
            }
        }

        let barrier = Arc::new(std::sync::Barrier::new(num_threads as usize));
        let mut handles = Vec::new();
        for tid in 0..num_threads {
            let c = Arc::clone(&cache);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0..resident_per_thread {
                    let k = key(tid * 100 + i);
                    for _ in 0..hits_per_key {
                        assert!(c.get(&k).is_some());
                    }
                }
                for m in 0..misses_per_thread {
                    assert!(c.get(&key(10_000 + tid * 100 + m)).is_none());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let m = cache.metrics();
        assert_eq!(m.hits, num_threads * resident_per_thread * hits_per_key);
        assert_eq!(m.misses, num_threads * misses_per_thread);
        assert_eq!(m.admissions, num_threads * resident_per_thread);
        assert_eq!(m.evictions, 0);
    }

    #[test]
    fn window_to_main_upgrade_does_not_double_count_old_window_weight() {
        // cap = 100, window = 40, main = 60.
        let cache = L1VramCache::new(100).with_window_fraction(0.4);
        assert_eq!(cache.window_capacity_bytes, 40);

        let k_win = CacheBlockKey::new("s3://bucket/win-upgrade", "v1", 0, 40);
        let m_big = CacheBlockKey::new("s3://bucket/main-big", "v1", 0, 50);
        // k_win (40B) enters window (win=40, main=0).
        assert!(cache.insert(k_win.clone(), Bytes::from(vec![1u8; 40])));
        // m_big (50B > window_cap=40) enters main directly (win=40, main=50, total=90).
        assert!(cache.insert(m_big.clone(), Bytes::from(vec![2u8; 50])));
        // Make m_big hotter than k_win so k_win cannot evict m_big.
        for _ in 0..10 {
            assert!(cache.get(&m_big).is_some());
        }
        // Attempt to upgrade k_win (40B -> 50B, > window_cap=40) directly into main.
        // After removing k_win from window, window_used=0 and main_limit=60.
        // m_big (50B) + upgraded k_win (50B) = 100B > main_limit (60B), so it MUST be rejected!
        let upgraded = cache.insert(k_win.clone(), Bytes::from(vec![9u8; 50]));
        assert!(
            !upgraded,
            "window-to-main upgrade must not double-count old_win weight and exceed main_limit (main={} win={} total={})",
            cache.used_bytes().saturating_sub(cache.window_used_bytes.load(Ordering::Acquire)),
            cache.window_used_bytes.load(Ordering::Acquire),
            cache.used_bytes()
        );
        let main_used = cache
            .used_bytes()
            .saturating_sub(cache.window_used_bytes.load(Ordering::Acquire));
        assert!(
            main_used <= 60,
            "main segment exceeded limit: {main_used} > 60"
        );
        assert!(cache.contains(&k_win));
        assert!(cache.contains(&m_big));
    }

    #[test]
    fn concurrent_window_insertions_retry_without_spurious_rejections() {
        // Every item fits cleanly inside the window (16B <= 256B window), and main holds evicted items.
        let cache = Arc::new(L1VramCache::new(1024).with_window_fraction(0.25));
        let admitted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for tid in 0u64..8 {
            let c = Arc::clone(&cache);
            let a = Arc::clone(&admitted);
            let r = Arc::clone(&rejected);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0u64..32 {
                    let k = key(tid * 100 + i);
                    if c.insert(k, Bytes::from(vec![tid as u8; 16])) {
                        a.fetch_add(1, Ordering::Relaxed);
                    } else {
                        r.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let ok = admitted.load(Ordering::Relaxed);
        let rej = rejected.load(Ordering::Relaxed);
        assert_eq!(ok + rej, 8 * 32);
        assert!(
            rej < 32,
            "bounded retry should keep spurious concurrent window rejections rare (admitted={ok}, rejected={rej})"
        );
        assert!(cache.window_used_bytes.load(Ordering::Acquire) <= cache.window_capacity_bytes);
        assert!(cache.used_bytes() <= cache.capacity_bytes());
        assert!(cache.metrics().rejections >= rej as u64);
    }

    #[test]
    fn global_main_clock_orders_cross_shard_victims_monotonically() {
        let cache = L1VramCache::new(64);
        let k1 = key(0);
        let s1 = cache.shard_index(&k1);
        let k2 = (1..1000)
            .map(key)
            .find(|k| cache.shard_index(k) != s1)
            .expect("key on distinct shard");
        let s2 = cache.shard_index(&k2);
        assert_ne!(s1, s2);

        assert!(cache.insert(k1.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache.insert(k2.clone(), Bytes::from_static(&[2u8; 16])));

        let t1 = cache.shards[s1].lock().lru_order.peek_front().unwrap().0;
        let t2 = cache.shards[s2].lock().lru_order.peek_front().unwrap().0;
        assert!(
            t1 < t2,
            "global main clock must strictly order cross-shard inserts: {t1} vs {t2}"
        );

        // Touching k1 gives it a strictly newer tick than k2 across shards.
        assert!(cache.get(&k1).is_some());
        let t1_after = cache.shards[s1].lock().lru_order.peek_front().unwrap().0;
        assert!(
            t1_after > t2,
            "touching k1 must advance global main tick past k2: {t1_after} vs {t2}"
        );
    }

    #[test]
    fn scan_bypass_hint_skips_l1_admission_and_protects_hot_blocks() {
        let cache = L1VramCache::new(32).with_window_fraction(0.5);
        let hot = key(1);
        assert!(cache.insert(hot.clone(), Bytes::from_static(&[1u8; 16])));
        for _ in 0..5 {
            assert!(cache.get(&hot).is_some());
        }
        let metrics_before = cache.metrics();
        for id in 100..110u64 {
            let cold = key(id);
            assert!(!cache.insert_with_hint(
                cold.clone(),
                Bytes::from_static(&[9u8; 16]),
                AdmitHint::ScanBypass,
            ));
            assert!(!cache.contains(&cold));
        }
        assert!(cache.contains(&hot));
        let metrics_after = cache.metrics();
        assert_eq!(metrics_after.admissions, metrics_before.admissions);
        assert_eq!(metrics_after.rejections, metrics_before.rejections);
        assert_eq!(metrics_after.evictions, metrics_before.evictions);
    }

    #[test]
    fn coarse_main_epoch_batches_hit_ticks_and_stays_strictly_monotonic() {
        let cache = L1VramCache::new(1024);
        let k = key(77);
        let s_idx = cache.shard_index(&k);
        assert!(cache.insert(k.clone(), Bytes::from_static(&[5u8; 16])));

        let epoch_after_insert = cache.main_epoch.load(Ordering::Relaxed);
        assert_eq!(epoch_after_insert, 1);
        let mut prev_tick = cache.shards[s_idx].lock().lru_order.peek_front().unwrap().0;
        assert_eq!(prev_tick, 1u64 << MAIN_EPOCH_SHIFT);

        // First MAIN_EPOCH_STRIDE - 1 hits advance shard-local subticks without touching main_epoch.
        for _ in 1..MAIN_EPOCH_STRIDE {
            assert!(cache.get(&k).is_some());
            assert_eq!(
                cache.main_epoch.load(Ordering::Relaxed),
                epoch_after_insert,
                "main_epoch must not advance before MAIN_EPOCH_STRIDE hits"
            );
            let tick = cache.shards[s_idx].lock().lru_order.peek_front().unwrap().0;
            assert!(tick > prev_tick, "ticks must be strictly increasing");
            prev_tick = tick;
        }

        // The MAIN_EPOCH_STRIDE-th hit rolls over into a new global epoch.
        assert!(cache.get(&k).is_some());
        assert_eq!(
            cache.main_epoch.load(Ordering::Relaxed),
            epoch_after_insert + 1
        );
        let rollover_tick = cache.shards[s_idx].lock().lru_order.peek_front().unwrap().0;
        assert!(rollover_tick > prev_tick);
        assert_eq!(rollover_tick, (epoch_after_insert + 1) << MAIN_EPOCH_SHIFT);
    }

    #[test]
    fn concurrent_window_upgrade_and_main_insert_respect_segment_bounds() {
        let cap = 100;
        let win_cap = 40;
        let main_cap = 60;
        let cache = Arc::new(L1VramCache::new(cap).with_window_fraction(0.4));
        assert_eq!(cache.window_capacity_bytes, win_cap);
        assert_eq!(cache.main_capacity_bytes, main_cap);

        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for tid in 0u64..8 {
            let c = Arc::clone(&cache);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0u64..250 {
                    let k = key(i % 12);
                    // Alternate between window-sized (20B/40B) and main-sized (50B) inserts
                    // to hammer window<->main transitions alongside concurrent main admissions.
                    let len = match (tid + i) % 3 {
                        0 => 20,
                        1 => 40,
                        _ => 50,
                    };
                    let _ = c.insert(k.clone(), Bytes::from(vec![tid as u8; len]));
                    let m = c.main_used_bytes.load(Ordering::Acquire);
                    let w = c.window_used_bytes.load(Ordering::Acquire);
                    assert!(
                        m <= main_cap,
                        "main_used_bytes exceeded main_capacity_bytes: {m} > {main_cap}"
                    );
                    assert!(
                        w <= win_cap,
                        "window_used_bytes exceeded window_capacity_bytes: {w} > {win_cap}"
                    );
                    assert!(
                        m + w <= cap,
                        "combined used exceeded capacity: {m}+{w} > {cap}"
                    );
                    if i % 40 == 0 {
                        let _ = c.evict_for_pressure(30);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        let mut sum_entries = 0usize;
        let mut sum_win = 0usize;
        let mut sum_main = 0usize;
        for shard_lock in &cache.shards {
            let s = shard_lock.lock();
            sum_entries += s.entries.len();
            sum_win += s.window_used_bytes;
            sum_main += s.used_bytes.saturating_sub(s.window_used_bytes);
        }
        assert_eq!(cache.len(), sum_entries);
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), sum_win);
        assert_eq!(cache.main_used_bytes.load(Ordering::Acquire), sum_main);
        assert!(sum_main <= main_cap);
        assert!(sum_win <= win_cap);
    }

    #[test]
    fn evict_for_pressure_respects_global_lru_across_shards_within_freq_zero() {
        let cache = L1VramCache::new(1024);
        let old_key = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) > 0)
            .expect("key on shard > 0");
        let new_key = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 0)
            .expect("key on shard 0");

        assert!(cache.insert(old_key.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache.insert(new_key.clone(), Bytes::from_static(&[2u8; 16])));

        // Advance global epoch so both entries age down to frequency 0.
        cache.global_epoch.fetch_add(1, Ordering::AcqRel);
        assert_eq!(cache.evict_for_pressure(16), 16);
        assert!(
            !cache.contains(&old_key),
            "older freq-0 entry on higher shard must be evicted before newer entry on shard 0"
        );
        assert!(
            cache.contains(&new_key),
            "newer freq-0 entry on shard 0 must survive"
        );
    }

    #[test]
    fn evict_for_pressure_respects_global_lru_across_window_and_main() {
        // cap = 1024, window = 256, main = 768.
        let cache = L1VramCache::new(1024).with_window_fraction(0.25);
        let old_main = CacheBlockKey::new("s3://bucket/old-main", "v1", 0, 300);
        let new_win = CacheBlockKey::new("s3://bucket/new-win", "v1", 0, 16);

        // old_main (300B > 256B window) enters main first; new_win (16B <= 256B) enters window later.
        assert!(cache.insert(old_main.clone(), Bytes::from(vec![1u8; 300])));
        assert!(cache.insert(new_win.clone(), Bytes::from(vec![2u8; 16])));

        // Age both entries to frequency 0 so eviction breaks ties by global LRU tick.
        cache.global_epoch.fetch_add(1, Ordering::AcqRel);
        let freed = cache.evict_for_pressure(16);
        assert_eq!(freed, 300);
        assert!(
            !cache.contains(&old_main),
            "older main entry must be evicted before newer window entry"
        );
        assert!(
            cache.contains(&new_win),
            "newer window entry must survive pressure eviction"
        );
    }

    #[test]
    fn window_victim_promotion_does_not_overwrite_newer_entry() {
        let cache = L1VramCache::new(128).with_window_fraction(0.5);
        let k = key(123);
        let k_hash = cache.key_hash(&k);
        let k_idx = shard_index_from_hash(k_hash);

        // Newer value v2 is already resident in the cache (e.g., inserted after a window pop).
        let v2 = Bytes::from(vec![0x22u8; 16]);
        let v1_stale = Bytes::from(vec![0x11u8; 16]);
        assert!(cache.insert(k.clone(), v2.clone()));

        // Promoting stale popped window victim v1 with only_if_absent=true must preserve v2
        // and return false so `promote_window_victim` counts the discarded popped copy as evicted.
        let evictions_before = cache.metrics().evictions;
        assert!(!cache.admit_main(k.clone(), v1_stale, k_hash, k_idx, 16, false, true, false));
        assert_eq!(cache.get(&k), Some(v2));
        assert_eq!(cache.metrics().evictions, evictions_before);
    }

    #[test]
    fn age_freq_matches_epoch_halving_semantics() {
        assert_eq!(age_freq(128, 5, 5), 128);
        assert_eq!(age_freq(128, 5, 3), 128);
        assert_eq!(age_freq(128, 2, 3), 64);
        assert_eq!(age_freq(128, 2, 5), 16);
        assert_eq!(age_freq(255, 0, 7), 1);
        assert_eq!(age_freq(255, 0, 8), 0);
        assert_eq!(age_freq(255, 0, 100), 0);
    }

    #[test]
    fn admit_main_caps_cross_shard_victim_scan() {
        let cap = (MAX_CROSS_SHARD_VICTIM_SCAN + 1) * 16;
        let cache = L1VramCache::new(cap);
        // Pick target shard 0, hot shard 1, and cold shard 2.
        let hot_keys: Vec<CacheBlockKey> = (0u64..)
            .map(key)
            .filter(|k| cache.shard_index(k) == 1)
            .take(MAX_CROSS_SHARD_VICTIM_SCAN)
            .collect();
        let cold_key = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 2)
            .expect("key on shard 2");
        let candidate = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 0)
            .expect("key on shard 0");
        for hk in &hot_keys {
            assert!(cache.insert(hk.clone(), Bytes::from_static(&[1u8; 16])));
            for _ in 0..8 {
                assert!(cache.get(hk).is_some());
            }
        }
        assert!(cache.insert(cold_key.clone(), Bytes::from_static(&[2u8; 16])));
        assert_eq!(cache.used_bytes(), cap);

        // Warm candidate so it would beat `cold_key` (freq=1) if the scan were unbounded,
        // while staying colder than all 256 hot entries on shard 1.
        assert!(cache.get(&candidate).is_none());
        assert!(cache.get(&candidate).is_none());
        let rejections_before = cache.metrics().rejections;
        assert!(
            !cache.insert(candidate.clone(), Bytes::from_static(&[3u8; 16])),
            "cross-shard victim scan must stop at MAX_CROSS_SHARD_VICTIM_SCAN entries"
        );
        assert_eq!(cache.metrics().rejections, rejections_before + 1);
        assert!(cache.contains(&cold_key));
        assert!(!cache.contains(&candidate));
    }

    #[test]
    fn evict_all_up_to_stops_once_needed_bytes_freed() {
        let cache = L1VramCache::new(128);
        let s0_keys: Vec<CacheBlockKey> = (0u64..)
            .map(key)
            .filter(|k| cache.shard_index(k) == 0)
            .take(2)
            .collect();
        let s1_key = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 1)
            .expect("key on shard 1");
        for k in &s0_keys {
            assert!(cache.insert(k.clone(), Bytes::from_static(&[1u8; 16])));
        }
        assert!(cache.insert(s1_key.clone(), Bytes::from_static(&[2u8; 16])));
        assert_eq!(cache.used_bytes(), 48);

        // Simulate the fast-path clearing shards after concurrent inserts pushed total past snapshot.
        let freed = cache.evict_all_up_to(32);
        assert_eq!(freed, 32);
        assert!(
            !cache.contains(&s0_keys[0]) && !cache.contains(&s0_keys[1]),
            "shard 0 must be cleared to satisfy needed_bytes"
        );
        assert!(
            cache.contains(&s1_key),
            "shard 1 must survive once freed >= needed_bytes"
        );
        assert_eq!(cache.used_bytes(), 16);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.metrics().pressure_evictions, 2);
    }

    #[test]
    fn admit_main_early_rejects_oversized_entry_without_evicting_or_scanning() {
        // cap = 100, window = 40, main = 60.
        let cache = L1VramCache::new(100).with_window_fraction(0.4);
        let m1 = CacheBlockKey::new("s3://bucket/m1", "v1", 0, 50);
        assert!(cache.insert(m1.clone(), Bytes::from(vec![1u8; 50])));
        // Warm `big` so its sketch frequency beats `m1` (which is cold) — without the
        // early reject, admit_main would scan and evict `m1` before failing reservation.
        let big = CacheBlockKey::new("s3://bucket/big", "v1", 0, 70);
        for _ in 0..5 {
            assert!(cache.get(&big).is_none());
        }
        let rejections_before = cache.metrics().rejections;
        let evictions_before = cache.metrics().evictions;

        // 70B fits in total capacity (100B) but exceeds main_capacity_bytes (60B).
        assert!(!cache.insert(big.clone(), Bytes::from(vec![9u8; 70])));
        assert_eq!(cache.metrics().rejections, rejections_before + 1);
        assert_eq!(cache.metrics().evictions, evictions_before);
        assert!(cache.contains(&m1));

        // Sketch must still have been incremented for `big`.
        let s_idx = cache.shard_index(&big);
        assert_eq!(cache.shards[s_idx].lock().sketch.estimate(&big), 6);

        // Updating an existing main entry to 70B (> main_capacity_bytes) must also early-reject.
        assert!(!cache.insert(m1.clone(), Bytes::from(vec![8u8; 70])));
        assert_eq!(cache.metrics().rejections, rejections_before + 2);
        assert_eq!(cache.metrics().evictions, evictions_before);
        assert!(cache.contains(&m1));
    }

    #[test]
    fn admit_window_in_place_update_does_not_evict_resident_window_peer() {
        // cap = 64, window = 32, main = 32.
        let cache = L1VramCache::new(64).with_window_fraction(0.5);
        let k1 = key(0);
        let k2 = key(1);
        assert!(cache.insert(k2.clone(), Bytes::from(vec![2u8; 16])));
        assert!(cache.insert(k1.clone(), Bytes::from(vec![1u8; 16])));
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 32);

        // Grow k1 from 16B to 32B: subtracting existing_win_weight (16B) only needs to evict
        // older k2 (16B) and promotes k2 to main, keeping k1 in window without popping it.
        assert!(cache.insert(k1.clone(), Bytes::from(vec![9u8; 32])));
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 32);
        assert_eq!(cache.get(&k1), Some(Bytes::from(vec![9u8; 32])));
        assert!(cache.contains(&k2));
    }

    #[test]
    fn admit_window_evicts_more_than_64_tiny_entries_to_fit_block() {
        // cap = 1024, window = 256, main = 768.
        let cache = L1VramCache::new(1024).with_window_fraction(0.25);
        for i in 0..256u64 {
            assert!(cache.insert(key(i), Bytes::new()));
        }
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 256);

        let full_win = CacheBlockKey::new("s3://bucket/full-win", "v1", 0, 256);
        assert!(
            cache.insert(full_win.clone(), Bytes::from(vec![0x7Au8; 256])),
            "window insert must evict all 256 1-byte entries instead of stopping at 64"
        );
        assert!(cache.contains(&full_win));
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 256);
        assert!(cache.used_bytes() <= 1024);
    }

    #[test]
    fn admit_window_evicts_mixed_small_and_large_entries_in_lru_order() {
        // cap = 512, window = 128, main = 384.
        let cache = L1VramCache::new(512).with_window_fraction(0.25);
        // Place all 4 entries on the same shard to verify exact LRU ordering under bounded sampling.
        let mut s0 = (0u64..).map(key).filter(|k| cache.shard_index(k) == 0);
        let small_old = s0.next().unwrap();
        let med_mid = s0.next().unwrap();
        let small_mid = s0.next().unwrap();
        let large_new = s0.next().unwrap();
        assert!(cache.insert(small_old.clone(), Bytes::from(vec![1u8; 16])));
        assert!(cache.insert(med_mid.clone(), Bytes::from(vec![2u8; 32])));
        assert!(cache.insert(small_mid.clone(), Bytes::from(vec![3u8; 16])));
        assert!(cache.insert(large_new.clone(), Bytes::from(vec![4u8; 64])));
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 128);

        // Touch `small_old` so it becomes most-recently-used in the window.
        assert!(cache.get(&small_old).is_some());

        // Insert a 60B block into the window -> must evict `med_mid` (32B), `small_mid` (16B),
        // and `large_new` (64B) in strict LRU order, freeing 112B (keeping `small_old` 16B + 60B = 76B).
        let incoming = CacheBlockKey::new("s3://bucket/incoming-60", "v1", 0, 60);
        assert!(cache.insert(incoming.clone(), Bytes::from(vec![9u8; 60])));
        assert!(cache.contains(&incoming));
        assert!(cache.contains(&small_old));
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 76);
        assert_eq!(
            cache.shards[cache.shard_index(&small_old)]
                .lock()
                .entries
                .get(&small_old)
                .map(|e| e.in_window),
            Some(true),
            "recently touched small window entry must remain in window"
        );
        // Evicted victims are promoted into main (384B capacity).
        for victim in [&med_mid, &small_mid, &large_new] {
            assert_eq!(
                cache.shards[cache.shard_index(victim)]
                    .lock()
                    .entries
                    .get(victim)
                    .map(|e| e.in_window),
                Some(false),
                "evicted window victim should have been promoted to main"
            );
        }
    }

    #[test]
    fn admit_main_ages_candidate_when_other_shard_is_ahead_of_scan_epoch() {
        let cache = L1VramCache::new(32);
        let victim = key(0);
        let victim_shard = cache.shard_index(&victim);
        let candidate = (1..1000)
            .map(key)
            .find(|k| cache.shard_index(k) != victim_shard)
            .expect("candidate on distinct shard");

        // Fill capacity with two 16B entries on victim_shard (total 32B).
        let victim2 = (1..1000)
            .map(key)
            .find(|k| cache.shard_index(k) == victim_shard && *k != victim)
            .expect("second victim on same shard");
        assert!(cache.insert(victim.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache.insert(victim2.clone(), Bytes::from_static(&[2u8; 16])));
        for _ in 0..15 {
            assert!(cache.get(&victim).is_some());
            assert!(cache.get(&victim2).is_some());
        }
        // Simulate victim_shard having already advanced 3 epochs ahead of scan_epoch (0):
        // effective victim frequency is 16 >> 3 == 2.
        cache.shards[victim_shard].lock().sync_epoch(3);

        // Candidate has frequency 4 at epoch 0, which equals 4 >> 3 == 0 < 2 at epoch 3.
        for _ in 0..3 {
            assert!(cache.get(&candidate).is_none());
        }
        assert!(
            !cache.insert(candidate.clone(), Bytes::from_static(&[3u8; 16])),
            "candidate must be aged to victim_shard epoch before beating victims"
        );
        assert!(cache.contains(&victim));
        assert!(cache.contains(&victim2));
        assert!(!cache.contains(&candidate));
    }

    #[test]
    fn window_to_main_promotion_restores_total_entries_without_double_counting() {
        // cap = 64, window = 32, main = 32.
        let cache = L1VramCache::new(64).with_window_fraction(0.5);
        let hot = key(10);
        let cold = key(11);
        let incoming = key(12);

        // Admit `hot` into window and warm it up so it defends main.
        assert!(cache.insert(hot.clone(), Bytes::from(vec![1u8; 32])));
        assert_eq!(cache.metrics().admissions, 1);
        assert_eq!(cache.metrics().entry_count, 1);
        for _ in 0..8 {
            assert!(cache.get(&hot).is_some());
        }

        // Insert `cold` into window: evicts `hot` from window and promotes `hot` to main.
        assert!(cache.insert(cold.clone(), Bytes::from(vec![2u8; 32])));
        assert!(cache.contains(&hot));
        assert!(cache.contains(&cold));
        let m_after_promo = cache.metrics();
        assert_eq!(m_after_promo.entry_count, 2);
        assert_eq!(
            m_after_promo.admissions, 2,
            "window-to-main promotion must not double-count admissions"
        );
        assert_eq!(m_after_promo.evictions, 0);
        assert_eq!(m_after_promo.rejections, 0);

        // Insert `incoming` into window: evicts `cold` from window; `cold` loses TinyLFU
        // against `hot` in main and must count as 1 eviction and 0 rejections.
        assert!(cache.insert(incoming.clone(), Bytes::from(vec![3u8; 32])));
        assert!(cache.contains(&hot));
        assert!(cache.contains(&incoming));
        assert!(!cache.contains(&cold));
        let m_after_loss = cache.metrics();
        assert_eq!(m_after_loss.entry_count, 2);
        assert_eq!(
            m_after_loss.admissions, 3,
            "only the new window insert should increment admissions"
        );
        assert_eq!(m_after_loss.evictions, 1);
        assert_eq!(
            m_after_loss.rejections, 0,
            "a promoted window victim losing TinyLFU must not increment rejections"
        );
    }

    #[test]
    fn admit_main_contention_preserves_accounting_invariants() {
        let cache = Arc::new(L1VramCache::new(64).with_window_fraction(0.0));
        let admitted = Arc::new(AtomicUsize::new(0));
        let rejected = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for tid in 0u64..8 {
            let c = Arc::clone(&cache);
            let a = Arc::clone(&admitted);
            let r = Arc::clone(&rejected);
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                for i in 0u64..64 {
                    let k = key(tid * 1000 + i);
                    // Bump frequency so candidates routinely beat cold victims on local & peer shards.
                    assert!(c.get(&k).is_none());
                    assert!(c.get(&k).is_none());
                    if c.insert(k, Bytes::from(vec![tid as u8; 16])) {
                        a.fetch_add(1, Ordering::Relaxed);
                    } else {
                        r.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let ok = admitted.load(Ordering::Relaxed);
        let rej = rejected.load(Ordering::Relaxed);
        let m = cache.metrics();
        let actual_entries: usize = cache.shards.iter().map(|s| s.lock().entries.len()).sum();
        assert_eq!(ok + rej, 8 * 64);
        assert_eq!(m.admissions as usize, ok);
        assert_eq!(m.rejections as usize, rej);
        assert_eq!(m.entry_count, actual_entries);
        assert_eq!(m.admissions - m.evictions, actual_entries as u64);
        assert!(cache.used_bytes() <= cache.capacity_bytes());
    }

    #[test]
    fn overwriting_resident_keys_does_not_inflate_admissions() {
        let cache = L1VramCache::new(1024).with_window_fraction(0.25);
        let k_win = key(1);
        let k_main = key(2);

        // Insert into window and overwrite repeatedly.
        assert!(cache.insert(k_win.clone(), Bytes::from(vec![1u8; 64])));
        for v in 2u8..=6 {
            assert!(cache.insert(k_win.clone(), Bytes::from(vec![v; 64])));
        }
        // Force a main-segment entry (bigger than window_capacity_bytes = 256) and overwrite it.
        assert!(cache.insert(k_main.clone(), Bytes::from(vec![10u8; 300])));
        for v in 11u8..=15 {
            assert!(cache.insert(k_main.clone(), Bytes::from(vec![v; 300])));
        }

        let m = cache.metrics();
        assert_eq!(cache.len(), 2);
        assert_eq!(m.entry_count, 2);
        assert_eq!(m.evictions, 0);
        assert_eq!(m.admissions, 2);
        assert_eq!(m.admissions - m.evictions, cache.len() as u64);
    }

    #[test]
    fn evict_for_pressure_samples_shard_lru_heads_without_full_scan() {
        let cache = L1VramCache::new(1024).with_window_fraction(0.25);
        let mut s0_keys = (0u64..).map(key).filter(|k| cache.shard_index(k) == 0);
        let hot_head = s0_keys.next().expect("first key on shard 0");
        let cold_behind = s0_keys.next().expect("second key on shard 0");
        let warm_other = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 1)
            .expect("key on shard 1");

        // Shard 0 LRU order: hot_head (freq 21) at head, cold_behind (freq 1) behind it.
        assert!(cache.insert(hot_head.clone(), Bytes::from_static(&[1u8; 16])));
        for _ in 0..20 {
            assert!(cache.get(&hot_head).is_some());
        }
        assert!(cache.insert(cold_behind.clone(), Bytes::from_static(&[2u8; 16])));

        // Shard 1 LRU order: warm_other (freq 3) at head.
        assert!(cache.insert(warm_other.clone(), Bytes::from_static(&[3u8; 16])));
        for _ in 0..2 {
            assert!(cache.get(&warm_other).is_some());
        }

        // Bounded LRU-head sampling compares heads (21 vs 3) and evicts warm_other
        // instead of scanning behind hot_head to find cold_behind.
        assert_eq!(cache.evict_for_pressure(16), 16);
        assert!(!cache.contains(&warm_other));
        assert!(cache.contains(&hot_head));
        assert!(cache.contains(&cold_behind));
        assert_eq!(cache.used_bytes(), 32);
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 32);
        assert_eq!(cache.main_used_bytes.load(Ordering::Acquire), 0);
        assert_eq!(cache.len(), 2);
        let m = cache.metrics();
        assert_eq!(m.evictions, 1);
        assert_eq!(m.pressure_evictions, 1);

        // Next pressure call evicts hot_head, then iteratively advances to cold_behind.
        assert_eq!(cache.evict_for_pressure(24), 32);
        assert!(cache.is_empty());
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.window_used_bytes.load(Ordering::Acquire), 0);
        assert_eq!(cache.main_used_bytes.load(Ordering::Acquire), 0);
        let m = cache.metrics();
        assert_eq!(m.evictions, 3);
        assert_eq!(m.pressure_evictions, 3);
    }

    #[test]
    fn clear_does_not_inflate_evictions_metric() {
        let cache = L1VramCache::new(1024).with_window_fraction(0.25);
        for i in 0..8u64 {
            assert!(cache.insert(key(i), Bytes::from(vec![i as u8; 16])));
        }
        let before = cache.metrics();
        assert_eq!(before.entry_count, 8);
        assert_eq!(before.evictions, 0);

        cache.clear();
        let after = cache.metrics();
        assert_eq!(after.entry_count, 0);
        assert_eq!(after.used_bytes, 0);
        assert_eq!(after.evictions, 0, "clear() must not inflate evictions");
        assert_eq!(after.pressure_evictions, 0);
    }

    #[test]
    fn two_l1_instances_use_different_hash_seeds() {
        let c1 = L1VramCache::new(1024);
        let c2 = L1VramCache::new(1024);
        assert_ne!(
            c1.hash_seed, c2.hash_seed,
            "independent L1VramCache instances must get distinct hash seeds"
        );
        let k = key(42);
        assert_ne!(c1.key_hash(&k), c2.key_hash(&k));
        assert_eq!(c1.shards[0].lock().sketch.seed, c1.hash_seed);
        assert_eq!(c2.shards[0].lock().sketch.seed, c2.hash_seed);
    }

    #[test]
    fn pending_self_victim_counts_eviction_when_retry_inserts() {
        let cache = L1VramCache::new(64).with_window_fraction(0.5);
        let mut pending = None;
        let k0 = Arc::new(key(0));
        let v1 = Bytes::from_static(&[1u8; 16]);
        let v2 = Bytes::from_static(&[2u8; 16]);

        // Attempt 0: pops k0 (v1), fails to insert -> stashes pending_self_victim without evicting yet.
        cache.record_window_self_victim(&mut pending, Some((Arc::clone(&k0), v1.clone())), false);
        assert!(pending.is_some());
        assert_eq!(cache.metrics().evictions, 0);

        // Attempt 1: succeeds inserting new value -> stashed pending_self_victim MUST count 1 eviction.
        cache.record_window_self_victim(&mut pending, None, true);
        assert!(pending.is_none());
        assert_eq!(cache.metrics().evictions, 1);

        // Same-attempt pop + successful insert also counts 1 eviction.
        cache.record_window_self_victim(&mut pending, Some((Arc::clone(&k0), v2.clone())), true);
        assert!(pending.is_none());
        assert_eq!(cache.metrics().evictions, 2);

        // Replacing an already-stashed pending victim counts 1 eviction for the displaced copy.
        cache.record_window_self_victim(&mut pending, Some((Arc::clone(&k0), v1)), false);
        cache.record_window_self_victim(&mut pending, Some((k0, v2)), false);
        assert!(pending.is_some());
        assert_eq!(cache.metrics().evictions, 3);
    }

    #[test]
    fn with_window_fraction_clears_existing_entries_and_respects_caps() {
        let cache = L1VramCache::new(100);
        assert!(cache.insert(key(0), Bytes::from(vec![1u8; 80])));
        let cache = cache.with_window_fraction(0.5);
        assert_eq!(cache.used_bytes(), 0);
        let _ = cache.insert(key(1), Bytes::from(vec![2u8; 50]));
        let _ = cache.insert(key(2), Bytes::from(vec![3u8; 60]));
        assert!(cache.used_bytes() <= 100);
        assert!(cache.main_used_bytes.load(Ordering::Acquire) <= 50);
        assert!(cache.window_used_bytes.load(Ordering::Acquire) <= 50);
    }

    #[test]
    fn with_window_fraction_resets_metrics_and_sketch_state() {
        let cache = L1VramCache::with_sketch(64, CountMinSketch::new(64, 2, 4));
        let k0 = key(0);
        let k_miss = key(1);
        assert!(cache.insert(k0.clone(), Bytes::from(vec![1u8; 32])));
        assert!(cache.get(&k0).is_some());
        assert!(cache.get(&k_miss).is_none());
        assert!(!cache.insert(key(2), Bytes::from(vec![2u8; 128]))); // rejection
        cache.evict_for_pressure(32); // pressure eviction
                                      // Ensure global_samples / global_epoch advance past 0.
        for _ in 0..8 {
            let _ = cache.get(&k_miss);
        }
        assert!(cache.global_samples.load(Ordering::Relaxed) > 0);

        let reconfigured = cache.with_window_fraction(0.25);
        let m = reconfigured.metrics();
        assert_eq!(m.hits, 0);
        assert_eq!(m.misses, 0);
        assert_eq!(m.admissions, 0);
        assert_eq!(m.rejections, 0);
        assert_eq!(m.evictions, 0);
        assert_eq!(m.pressure_evictions, 0);
        assert_eq!(m.entry_count, 0);
        assert_eq!(m.admissions - m.evictions, m.entry_count as u64);
        assert_eq!(reconfigured.global_samples.load(Ordering::Relaxed), 0);
        assert_eq!(reconfigured.global_epoch.load(Ordering::Acquire), 0);
        for shard_lock in &reconfigured.shards {
            let s = shard_lock.lock();
            assert_eq!(s.hits, 0);
            assert_eq!(s.misses, 0);
            assert_eq!(s.epoch, 0);
            assert_eq!(s.local_samples, 0);
            assert_eq!(s.sketch.estimate(&k0), 0);
            assert_eq!(s.sketch.estimate(&k_miss), 0);
        }
    }

    #[test]
    fn admit_main_evicts_colder_peer_before_hotter_target_and_breaks_ties_to_target() {
        // Case A: colder peer blocks are evicted before a hotter target-shard block.
        let cache = L1VramCache::new(48);
        let target_hot = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 0)
            .unwrap();
        let peer_cold1 = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 1)
            .unwrap();
        let peer_cold2 = (0u64..)
            .map(key)
            .find(|k| cache.shard_index(k) == 2)
            .unwrap();
        let cand_a = (1u64..)
            .map(|id| CacheBlockKey::new(format!("s3://bucket/cand-a-{id}"), "v1", 0, 32))
            .find(|k| cache.shard_index(k) == 0)
            .unwrap();
        assert!(cache.insert(target_hot.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache.get(&target_hot).is_some());
        assert!(cache.get(&target_hot).is_some()); // freq 3
        assert!(cache.insert(peer_cold1.clone(), Bytes::from_static(&[2u8; 16]))); // freq 1
        assert!(cache.insert(peer_cold2.clone(), Bytes::from_static(&[3u8; 16]))); // freq 1
        for _ in 0..4 {
            assert!(cache.get(&cand_a).is_none()); // freq 4
        }
        assert!(cache.insert(cand_a.clone(), Bytes::from_static(&[9u8; 32])));
        assert!(cache.contains(&cand_a));
        assert!(
            cache.contains(&target_hot),
            "colder peer-shard blocks must be evicted before hotter target-shard block"
        );
        assert!(!cache.contains(&peer_cold1));
        assert!(!cache.contains(&peer_cold2));

        // Case B: on a frequency tie, target_idx is evicted before an older peer-shard block.
        let cache2 = L1VramCache::new(48);
        let peer_tie = (0u64..)
            .map(key)
            .find(|k| cache2.shard_index(k) == 1)
            .unwrap();
        let target_tie = (0u64..)
            .map(key)
            .find(|k| cache2.shard_index(k) == 0)
            .unwrap();
        let peer_cold = (0u64..)
            .map(key)
            .find(|k| cache2.shard_index(k) == 2)
            .unwrap();
        let cand_b = (1u64..)
            .map(|id| CacheBlockKey::new(format!("s3://bucket/cand-b-{id}"), "v1", 0, 32))
            .find(|k| cache2.shard_index(k) == 0)
            .unwrap();
        assert!(cache2.insert(peer_tie.clone(), Bytes::from_static(&[1u8; 16])));
        assert!(cache2.get(&peer_tie).is_some()); // freq 2, older tick
        assert!(cache2.insert(target_tie.clone(), Bytes::from_static(&[2u8; 16])));
        assert!(cache2.get(&target_tie).is_some()); // freq 2, newer tick
        assert!(cache2.insert(peer_cold.clone(), Bytes::from_static(&[3u8; 16]))); // freq 1
        for _ in 0..4 {
            assert!(cache2.get(&cand_b).is_none()); // freq 4
        }
        assert!(cache2.insert(cand_b.clone(), Bytes::from_static(&[8u8; 32])));
        assert!(cache2.contains(&cand_b));
        assert!(!cache2.contains(&peer_cold));
        assert!(
            !cache2.contains(&target_tie),
            "frequency tie must break in favor of evicting target_idx"
        );
        assert!(
            cache2.contains(&peer_tie),
            "peer-shard block tied on frequency must survive target_idx tie-break"
        );
    }

    #[test]
    fn wtinylfu_metrics_invariant_on_inplace_window_growth_and_concurrent_reinsert() {
        // 1. In-place window growth when key itself is popped during eviction loop.
        let cache = L1VramCache::new(64).with_window_fraction(0.5);
        let k0 = key(0);
        let k1 = key(1);
        assert!(cache.insert(k0.clone(), Bytes::from(vec![1u8; 16])));
        assert!(cache.insert(k1.clone(), Bytes::from(vec![2u8; 16])));
        // Grow k0 from 16B -> 32B (window capacity is 32B, so k0 and k1 must be popped first).
        assert!(cache.insert(k0.clone(), Bytes::from(vec![3u8; 32])));
        let m = cache.metrics();
        let actual_entries: usize = cache.shards.iter().map(|s| s.lock().entries.len()).sum();
        assert_eq!(m.entry_count, actual_entries);
        assert_eq!(
            m.admissions - m.evictions,
            m.entry_count as u64,
            "in-place window growth must preserve admissions - evictions == entry_count: {m:?}"
        );

        // 2. Concurrent re-insert of a popped window key before promote_window_victim runs.
        let cache2 = L1VramCache::new(64).with_window_fraction(0.5);
        let k_pop = key(10);
        assert!(cache2.insert(k_pop.clone(), Bytes::from(vec![4u8; 16])));
        // Simulate pop_oldest_window removing k_pop from the window.
        let (vkey, vdata) = {
            let idx = cache2.shard_index(&k_pop);
            let mut s = cache2.shards[idx].lock();
            let (vk, vd, vw) = s.pop_oldest_window().expect("k_pop in window");
            cache2.window_used_bytes.fetch_sub(vw, Ordering::Release);
            cache2.total_entries.fetch_sub(1, Ordering::Relaxed);
            (vk, vd)
        };
        // A concurrent thread re-inserts a newer copy of k_pop before promotion runs.
        assert!(cache2.insert(k_pop.clone(), Bytes::from(vec![5u8; 16])));
        // Now promote_window_victim sees the newer resident copy via `only_if_absent`
        // and must count the discarded popped copy as an eviction.
        cache2.promote_window_victim(vkey, vdata, cache2.main_capacity_bytes);
        let m2 = cache2.metrics();
        let actual2: usize = cache2.shards.iter().map(|s| s.lock().entries.len()).sum();
        assert_eq!(m2.entry_count, actual2);
        assert_eq!(
            m2.admissions - m2.evictions,
            m2.entry_count as u64,
            "concurrent re-insert of popped window key must preserve admissions - evictions == entry_count: {m2:?}"
        );
        assert_eq!(cache2.get(&k_pop), Some(Bytes::from(vec![5u8; 16])));
    }

    #[test]
    fn evict_for_pressure_frees_needed_bytes_under_concurrent_head_hits() {
        use std::sync::atomic::AtomicBool;

        for touch_all_shards in [false, true] {
            let cache = Arc::new(L1VramCache::new(8192));
            let s0_keys: Vec<_> = (0u64..)
                .map(key)
                .filter(|k| cache.shard_index(k) == 0)
                .take(4)
                .collect();
            let target_shard_limit = if touch_all_shards { NUM_SHARDS } else { 4 };
            let hot_keys: Vec<_> = (1..target_shard_limit)
                .map(|shard| {
                    (0u64..)
                        .map(key)
                        .find(|k| cache.shard_index(k) == shard)
                        .expect("key on target shard")
                })
                .collect();

            for k in &s0_keys {
                assert!(cache.insert(k.clone(), Bytes::from(vec![0xabu8; 1024])));
            }
            for k in &hot_keys {
                assert!(cache.insert(k.clone(), Bytes::from(vec![0xcdu8; 16])));
            }

            let mut touch_keys = hot_keys;
            if touch_all_shards {
                touch_keys.extend(s0_keys.iter().cloned());
            }

            let stop = Arc::new(AtomicBool::new(false));
            let started = Arc::new(std::sync::Barrier::new(2));
            let c_bg = Arc::clone(&cache);
            let stop_bg = Arc::clone(&stop);
            let started_bg = Arc::clone(&started);
            let bg = std::thread::spawn(move || {
                started_bg.wait();
                while !stop_bg.load(Ordering::Relaxed) {
                    for k in &touch_keys {
                        let _ = c_bg.get(k);
                    }
                }
            });

            started.wait();
            let freed = cache.evict_for_pressure(2048);
            stop.store(true, Ordering::Relaxed);
            bg.join().unwrap();

            assert!(
                freed >= 2048,
                "expected freed >= 2048 (touch_all_shards={touch_all_shards}), got {freed}"
            );
        }
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;
        use std::collections::{HashMap, VecDeque};

        #[derive(Debug, Clone)]
        enum Op {
            Push(u8),
            Touch(u8),
            Remove(u8),
            PopFront,
        }

        fn op_strategy() -> impl Strategy<Value = Op> {
            prop_oneof![
                (0u8..16).prop_map(Op::Push),
                (0u8..16).prop_map(Op::Touch),
                (0u8..16).prop_map(Op::Remove),
                Just(Op::PopFront),
            ]
        }

        proptest! {
            #[test]
            fn slab_lru_matches_vec_deque_model(ops in prop::collection::vec(op_strategy(), 0..200)) {
                let mut lru = SlabLru::default();
                let mut model: VecDeque<(u64, u64)> = VecDeque::new();
                let mut slots: HashMap<u64, u32> = HashMap::new();
                let mut next_tick = 1u64;

                let drain_order = |l: &SlabLru| -> Vec<(u64, u64)> {
                    l.iter()
                        .map(|(_, tick, _, k)| (k.offset, tick))
                        .collect()
                };

                for op in ops {
                    match op {
                        Op::Push(id) => {
                            let id = u64::from(id);
                            if let std::collections::hash_map::Entry::Vacant(e) = slots.entry(id) {
                                let tick = next_tick;
                                next_tick += 1;
                                let k = Arc::new(CacheBlockKey::new("s3://b/lru", "v1", id, 16));
                                let idx = lru.push_back(k, tick);
                                e.insert(idx);
                                model.push_back((id, tick));
                            }
                        }
                        Op::Touch(id) => {
                            let id = u64::from(id);
                            if let Some(&idx) = slots.get(&id) {
                                let tick = next_tick;
                                next_tick += 1;
                                lru.move_to_back(idx, tick);
                                let pos = model.iter().position(|&(k, _)| k == id).unwrap();
                                model.remove(pos);
                                model.push_back((id, tick));
                            }
                        }
                        Op::Remove(id) => {
                            let id = u64::from(id);
                            if let Some(idx) = slots.remove(&id) {
                                let (removed_k, removed_tick) = lru.remove(idx).unwrap();
                                let pos = model.iter().position(|&(k, _)| k == id).unwrap();
                                let (mk, mt) = model.remove(pos).unwrap();
                                prop_assert_eq!(removed_k.offset, mk);
                                prop_assert_eq!(removed_tick, mt);
                            }
                        }
                        Op::PopFront => {
                            let got = lru.pop_front().map(|(k, t)| (k.offset, t));
                            let exp = model.pop_front();
                            prop_assert_eq!(got, exp);
                            if let Some((id, _)) = exp {
                                slots.remove(&id);
                            }
                        }
                    }

                    prop_assert_eq!(lru.len(), model.len());
                    prop_assert_eq!(lru.is_empty(), model.is_empty());
                    prop_assert_eq!(
                        lru.peek_front().map(|(t, k)| (k.offset, t)),
                        model.front().copied()
                    );
                    prop_assert_eq!(
                        lru.peek_back().map(|(t, k)| (k.offset, t)),
                        model.back().copied()
                    );
                    let expected: Vec<(u64, u64)> = model.iter().copied().collect();
                    prop_assert_eq!(drain_order(&lru), expected);
                }
            }
        }
    }

    #[test]
    fn slab_lru_clear_reclaims_burst_capacity() {
        let mut lru = SlabLru::default();
        for i in 0..10u64 {
            let k = Arc::new(CacheBlockKey::new("s3://b/small.parquet", "v1", i, 1));
            lru.push_back(k, i);
        }
        let small_cap = lru.nodes.capacity();
        assert!((10..=64).contains(&small_cap));
        lru.clear();
        assert_eq!(lru.nodes.capacity(), small_cap);
        assert!(lru.is_empty());

        for i in 0..100u64 {
            let k = Arc::new(CacheBlockKey::new("s3://b/burst.parquet", "v1", i, 1));
            lru.push_back(k, i);
        }
        assert!(lru.nodes.capacity() > 64);
        lru.clear();
        assert_eq!(lru.nodes.capacity(), 0);
        assert_eq!(lru.free_list.capacity(), 0);
        assert!(lru.is_empty());
        assert!(lru.peek_front().is_none());
        assert!(lru.peek_back().is_none());
    }
}
