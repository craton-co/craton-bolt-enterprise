// SPDX-License-Identifier: BUSL-1.1

//! Out-of-core physical operators backed by [`SpillManager`]:
//! - [`grace_hash_join`]: radix-partitioned Grace Hash Join with recursive skew handling.
//! - [`spillable_group_by_sum`]: bounded open-addressing hash aggregation with sorted run flush.
//! - [`external_radix_sort`]: chunked sort + NVMe spill + k-way `BinaryHeap` merge.
//!
//! In `cuda-stub` mode, all operators execute on CPU host slices (`&[(i64, i64)]`, `&[i64]`)
//! while exercising the real tiered spilling and merge/partition logic.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use bolt_core_spi::{BoltError, BoltResult, ExecutionTier};

use crate::spill::{SpillHandle, SpillManager, SpillTier};

const PAIR_BYTES: usize = 16;
const I64_BYTES: usize = 8;
/// Maximum number of concurrent run readers open during any k-way merge pass.
const MAX_MERGE_FAN_IN: usize = 64;

/// Size run chunks so all `run_count` concurrent merge streams fit within one
/// NVMe alignment block (minus header/cipher overhead), keeping merge RAM
/// bounded while enforcing at least a 4 KiB sector floor (capped at alignment)
/// to avoid tiny sub-sector spill chunks under high fan-in.
fn merge_chunk_elems(spill: &SpillManager, elem_bytes: usize, run_count: usize) -> usize {
    let align = spill.config().nvme_alignment;
    let budget = align.saturating_sub(64);
    let max_elems = (budget / elem_bytes).max(1);
    let per_run_bytes = budget / run_count.clamp(1, MAX_MERGE_FAN_IN);
    let sector_floor = align.min(4096).saturating_sub(64);
    (per_run_bytes.max(sector_floor) / elem_bytes).clamp(1, max_elems)
}

type EncodeSliceFn<T> = for<'b> fn(&'b [T], &'b mut Vec<u8>) -> &'b [u8];

fn spill_chunk<'a, T>(
    chunk: &[T],
    spill: &'a SpillManager,
    encode: EncodeSliceFn<T>,
    scratch: &mut Vec<u8>,
    spilled_bytes: &mut u64,
) -> BoltResult<SpillGuard<'a>> {
    let encoded = encode(chunk, scratch);
    let handle = spill.spill(encoded)?;
    *spilled_bytes = spilled_bytes.saturating_add(encoded.len() as u64);
    Ok(SpillGuard::new(spill, handle))
}

fn merge_pair_readers(
    mut readers: Vec<ChunkedRunReader<'_, (i64, i64)>>,
    mut emit: impl FnMut((i64, i64)) -> BoltResult<()>,
) -> BoltResult<()> {
    let mut heap: BinaryHeap<Reverse<(i64, usize, i64)>> = BinaryHeap::with_capacity(readers.len());
    for (run_idx, reader) in readers.iter_mut().enumerate() {
        if let Some((k, v)) = reader.next_item()? {
            heap.push(Reverse((k, run_idx, v)));
        }
    }
    let mut pending: Option<(i64, i64)> = None;
    while let Some(Reverse((k, run_idx, v))) = heap.pop() {
        match &mut pending {
            Some((pk, psum)) if *pk == k => {
                *psum = psum.wrapping_add(v);
            }
            Some(_) => {
                if let Some(done) = pending.replace((k, v)) {
                    emit(done)?;
                }
            }
            None => {
                pending = Some((k, v));
            }
        }
        if let Some((nk, nv)) = readers[run_idx].next_item()? {
            heap.push(Reverse((nk, run_idx, nv)));
        }
    }
    if let Some(done) = pending {
        emit(done)?;
    }
    Ok(())
}

fn merge_i64_readers(
    mut readers: Vec<ChunkedRunReader<'_, i64>>,
    mut emit: impl FnMut(i64) -> BoltResult<()>,
) -> BoltResult<()> {
    let mut heap: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::with_capacity(readers.len());
    for (run_idx, reader) in readers.iter_mut().enumerate() {
        if let Some(val) = reader.next_item()? {
            heap.push(Reverse((val, run_idx)));
        }
    }
    while let Some(Reverse((val, run_idx))) = heap.pop() {
        emit(val)?;
        if let Some(next_val) = readers[run_idx].next_item()? {
            heap.push(Reverse((next_val, run_idx)));
        }
    }
    Ok(())
}

struct MergeCodec<T> {
    elem_bytes: usize,
    encode: EncodeSliceFn<T>,
    decode_into: fn(&[u8], &mut Vec<T>) -> BoltResult<()>,
}

type MergeBatchFn<'a, T> =
    fn(Vec<ChunkedRunReader<'a, T>>, &mut dyn FnMut(T) -> BoltResult<()>) -> BoltResult<()>;

fn reduce_runs_bounded<'a, T: Copy>(
    mut runs: Vec<Vec<SpillGuard<'a>>>,
    max_final_runs: usize,
    spill: &'a SpillManager,
    codec: MergeCodec<T>,
    merge_batch: MergeBatchFn<'a, T>,
    spilled_bytes: &mut u64,
) -> BoltResult<Vec<Vec<SpillGuard<'a>>>> {
    let flush_elems = merge_chunk_elems(spill, codec.elem_bytes, MAX_MERGE_FAN_IN);
    let mut encode_scratch = Vec::new();
    while runs.len() > max_final_runs {
        let mut next_runs = Vec::with_capacity(runs.len().div_ceil(MAX_MERGE_FAN_IN));
        let mut iter = runs.into_iter();
        loop {
            let batch: Vec<Vec<SpillGuard<'a>>> = iter.by_ref().take(MAX_MERGE_FAN_IN).collect();
            if batch.is_empty() {
                break;
            }
            if batch.len() == 1 {
                next_runs.extend(batch);
                continue;
            }
            let readers = batch
                .into_iter()
                .map(|guards| ChunkedRunReader::from_guards(guards, codec.decode_into))
                .collect();
            let mut merged_guards = Vec::new();
            let mut flush_buf = Vec::with_capacity(flush_elems);
            let mut emit = |item: T| -> BoltResult<()> {
                flush_buf.push(item);
                if flush_buf.len() >= flush_elems {
                    merged_guards.push(spill_chunk(
                        &flush_buf,
                        spill,
                        codec.encode,
                        &mut encode_scratch,
                        spilled_bytes,
                    )?);
                    flush_buf.clear();
                }
                Ok(())
            };
            merge_batch(readers, &mut emit)?;
            if !flush_buf.is_empty() {
                merged_guards.push(spill_chunk(
                    &flush_buf,
                    spill,
                    codec.encode,
                    &mut encode_scratch,
                    spilled_bytes,
                )?);
            }
            next_runs.push(merged_guards);
        }
        runs = next_runs;
    }
    Ok(runs)
}

/// Streaming reader over a sorted run split into bounded spill chunks,
/// reusing decode and raw-byte scratch buffers across chunks.
struct ChunkedRunReader<'a, T> {
    chunks: VecDeque<SpillGuard<'a>>,
    raw_scratch: Vec<u8>,
    buf: Vec<T>,
    pos: usize,
    decode_into: fn(&[u8], &mut Vec<T>) -> BoltResult<()>,
}

impl<'a, T: Copy> ChunkedRunReader<'a, T> {
    fn from_guards(
        chunks: Vec<SpillGuard<'a>>,
        decode_into: fn(&[u8], &mut Vec<T>) -> BoltResult<()>,
    ) -> Self {
        Self {
            chunks: VecDeque::from(chunks),
            raw_scratch: Vec::new(),
            buf: Vec::new(),
            pos: 0,
            decode_into,
        }
    }

    fn from_resident(items: Vec<T>, decode_into: fn(&[u8], &mut Vec<T>) -> BoltResult<()>) -> Self {
        Self {
            chunks: VecDeque::new(),
            raw_scratch: Vec::new(),
            buf: items,
            pos: 0,
            decode_into,
        }
    }

    fn next_item(&mut self) -> BoltResult<Option<T>> {
        loop {
            if self.pos < self.buf.len() {
                let item = self.buf[self.pos];
                self.pos += 1;
                return Ok(Some(item));
            }
            let Some(guard) = self.chunks.pop_front() else {
                return Ok(None);
            };
            guard.restore_into(&mut self.raw_scratch)?;
            (self.decode_into)(&self.raw_scratch, &mut self.buf)?;
            self.pos = 0;
        }
    }
}

/// Guard ensuring spilled partition/run handles are discarded on early error return.
struct SpillGuard<'a> {
    spill: &'a SpillManager,
    handle: Option<SpillHandle>,
}

impl<'a> SpillGuard<'a> {
    fn new(spill: &'a SpillManager, handle: SpillHandle) -> Self {
        Self {
            spill,
            handle: Some(handle),
        }
    }

    fn handle(&self) -> Option<&SpillHandle> {
        self.handle.as_ref()
    }

    #[cfg(test)]
    fn restore(self) -> BoltResult<Vec<u8>> {
        let mut out = Vec::new();
        self.restore_into(&mut out)?;
        Ok(out)
    }

    fn restore_into(mut self, dst: &mut Vec<u8>) -> BoltResult<()> {
        match self.handle.as_ref() {
            Some(h) => {
                self.spill.restore_into(h, dst)?;
                self.handle = None;
                Ok(())
            }
            None => Err(BoltError::Internal("spill handle already consumed".into())),
        }
    }
}

impl Drop for SpillGuard<'_> {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = self.spill.discard(&h);
        }
    }
}

fn random_hash_seed() -> BoltResult<u64> {
    let mut bytes = [0u8; 8];
    getrandom::fill(&mut bytes)
        .map_err(|e| BoltError::Internal(format!("CSPRNG failure generating hash seed: {e}")))?;
    Ok(u64::from_le_bytes(bytes))
}

fn hash_key(key: i64, level: u32, seed: u64) -> u64 {
    let mut x =
        ((key as u64) ^ seed).wrapping_add((level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[cfg(target_endian = "little")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RawPair {
    k: i64,
    v: i64,
}

fn encode_pairs_into(out: &mut Vec<u8>, pairs: &[(i64, i64)]) {
    out.clear();
    let raw_len = pairs.len() * PAIR_BYTES;
    #[cfg(target_endian = "little")]
    {
        out.resize(raw_len, 0);
        if let Ok(dst) = bytemuck::try_cast_slice_mut::<u8, RawPair>(&mut out[..]) {
            for (d, &(k, v)) in dst.iter_mut().zip(pairs) {
                *d = RawPair { k, v };
            }
        } else {
            for (chunk, &(k, v)) in out.chunks_exact_mut(PAIR_BYTES).zip(pairs) {
                chunk[..8].copy_from_slice(&k.to_le_bytes());
                chunk[8..].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        out.reserve(raw_len);
        for &(k, v) in pairs {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
}

fn encode_pairs_ref<'a>(pairs: &'a [(i64, i64)], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    encode_pairs_into(scratch, pairs);
    scratch.as_slice()
}

#[cfg(test)]
fn encode_pairs(pairs: &[(i64, i64)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.len() * PAIR_BYTES);
    encode_pairs_into(&mut out, pairs);
    out
}

fn decode_pairs_into(bytes: &[u8], out: &mut Vec<(i64, i64)>) -> BoltResult<()> {
    if bytes.len() % PAIR_BYTES != 0 {
        return Err(BoltError::Internal(
            "corrupted pair spill block length".into(),
        ));
    }
    out.clear();
    out.reserve(bytes.len() / PAIR_BYTES);
    #[cfg(target_endian = "little")]
    {
        if let Ok(raw) = bytemuck::try_cast_slice::<u8, RawPair>(bytes) {
            out.extend(raw.iter().map(|p| (p.k, p.v)));
            return Ok(());
        }
    }
    for chunk in bytes.chunks_exact(PAIR_BYTES) {
        let k = i64::from_le_bytes(chunk[..8].try_into().expect("8-byte key"));
        let v = i64::from_le_bytes(chunk[8..].try_into().expect("8-byte value"));
        out.push((k, v));
    }
    Ok(())
}

#[cfg(test)]
fn decode_pairs(bytes: &[u8]) -> BoltResult<Vec<(i64, i64)>> {
    let mut out = Vec::new();
    decode_pairs_into(bytes, &mut out)?;
    Ok(out)
}

fn encode_i64s_ref<'a>(vals: &'a [i64], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    #[cfg(target_endian = "little")]
    {
        let _ = scratch;
        bytemuck::cast_slice(vals)
    }
    #[cfg(not(target_endian = "little"))]
    {
        scratch.clear();
        scratch.reserve(vals.len() * I64_BYTES);
        for &v in vals {
            scratch.extend_from_slice(&v.to_le_bytes());
        }
        scratch.as_slice()
    }
}

#[cfg(test)]
fn encode_i64s(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_i64s_ref(vals, &mut out).to_vec()
}

fn decode_i64s_into(bytes: &[u8], out: &mut Vec<i64>) -> BoltResult<()> {
    if bytes.len() % I64_BYTES != 0 {
        return Err(BoltError::Internal(
            "corrupted i64 spill block length".into(),
        ));
    }
    out.clear();
    out.reserve(bytes.len() / I64_BYTES);
    #[cfg(target_endian = "little")]
    {
        if let Ok(vals) = bytemuck::try_cast_slice::<u8, i64>(bytes) {
            out.extend_from_slice(vals);
            return Ok(());
        }
    }
    for chunk in bytes.chunks_exact(I64_BYTES) {
        out.push(i64::from_le_bytes(chunk.try_into().expect("8-byte i64")));
    }
    Ok(())
}

#[cfg(test)]
fn decode_i64s(bytes: &[u8]) -> BoltResult<Vec<i64>> {
    let mut out = Vec::new();
    decode_i64s_into(bytes, &mut out)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Grace Hash Join
// ---------------------------------------------------------------------------

/// Configuration for [`grace_hash_join`].
#[derive(Debug, Clone)]
pub struct JoinConfig {
    pub vram_budget_bytes: usize,
    /// Number of radix partitions `K = 1 << radix_bits` (must be >= 1).
    pub radix_bits: u32,
    /// Maximum recursive re-partition depth before chunked skew fallback.
    pub max_recursion_depth: u32,
}

impl Default for JoinConfig {
    fn default() -> Self {
        Self {
            vram_budget_bytes: 64 * 1024 * 1024,
            radix_bits: 4,
            max_recursion_depth: 6,
        }
    }
}

/// Execution statistics for [`grace_hash_join`].
#[derive(Debug, Clone)]
pub struct JoinStats {
    pub spilled_partitions: usize,
    pub spilled_bytes: u64,
    pub max_depth_reached: u32,
    pub execution_tier: ExecutionTier,
}

impl Default for JoinStats {
    fn default() -> Self {
        Self {
            spilled_partitions: 0,
            spilled_bytes: 0,
            max_depth_reached: 0,
            execution_tier: ExecutionTier::Gpu,
        }
    }
}

fn flat_table_cap(rows: usize) -> usize {
    // Keep load factor <= 0.5 for short linear-probe chains.
    rows.saturating_mul(2)
        .max(8)
        .checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1))
}

/// Model peak host/VRAM bytes for [`FlatBuildTable::build`]:
/// `cap * (sizeof(i64) + sizeof((u32, u32))) + rows * (sizeof(i64) + sizeof(u32))`.
fn estimate_build_bytes(rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    flat_table_cap(rows)
        .saturating_mul(16)
        .saturating_add(rows.saturating_mul(12))
}

/// Peak RAM when materializing a spilled build partition into a temporary `Vec<(i64, i64)>`
/// before calling [`FlatBuildTable::build_with_seed`].
fn estimate_spilled_build_bytes(rows: usize) -> usize {
    if rows == 0 {
        return 0;
    }
    estimate_build_bytes(rows).saturating_add(rows.saturating_mul(PAIR_BYTES))
}

fn chunk_rows_for_budget(budget_bytes: usize, estimate: fn(usize) -> usize) -> usize {
    let mut lo = 1usize;
    let mut hi = (budget_bytes / 12).clamp(1, (u32::MAX as usize) / 2 + 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if estimate(mid) <= budget_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// Open-addressing power-of-two CSR build hash table storing all build values contiguously.
/// Uses seeded SplitMix64 hashing instead of SipHash and `start_plus_one == 0` as the
/// empty-slot sentinel (during build Pass 1, `len == 0` marks empty slots).
struct FlatBuildTable {
    seed: u64,
    mask: usize,
    keys: Vec<i64>,
    /// `(start_plus_one, len)` in `vals`; `start_plus_one == 0` denotes an empty slot.
    slots: Vec<(u32, u32)>,
    vals: Vec<i64>,
}

#[inline]
fn fast_i64_hash(k: i64, seed: u64) -> usize {
    let mut x = ((k as u64) ^ seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (x ^ (x >> 31)) as usize
}

impl FlatBuildTable {
    #[cfg(test)]
    fn build(build: &[(i64, i64)]) -> BoltResult<Self> {
        Self::build_with_seed(build, random_hash_seed()?)
    }

    fn build_with_seed(build: &[(i64, i64)], seed: u64) -> BoltResult<Self> {
        if build.len() > u32::MAX as usize {
            return Err(BoltError::InvalidArgument(format!(
                "build partition exceeds u32::MAX rows ({})",
                build.len()
            )));
        }
        if build.is_empty() {
            return Ok(Self {
                seed,
                mask: 0,
                keys: Vec::new(),
                slots: Vec::new(),
                vals: Vec::new(),
            });
        }
        let cap = flat_table_cap(build.len());
        let mask = cap - 1;
        if build.len() >= cap || u32::try_from(mask).is_err() {
            return Err(BoltError::InvalidArgument(format!(
                "build partition table capacity exceeds u32::MAX ({cap})"
            )));
        }
        let mut keys = vec![0i64; cap];
        let mut slots = vec![(0u32, 0u32); cap];

        // Pass 1: count rows per distinct key and record each row's resolved slot index.
        let mut slot_indices = Vec::with_capacity(build.len());
        for &(k, _) in build {
            let mut idx = fast_i64_hash(k, seed) & mask;
            loop {
                let slot = &mut slots[idx];
                if slot.1 == 0 {
                    keys[idx] = k;
                    slot.1 = 1;
                    slot_indices.push(idx as u32);
                    break;
                }
                if keys[idx] == k {
                    slot.1 += 1;
                    slot_indices.push(idx as u32);
                    break;
                }
                idx = (idx + 1) & mask;
            }
        }

        // Prefix-sum offsets for contiguous CSR value storage.
        // Store `start + 1` in `slot.0` so `slot.0 != 0` uniquely identifies occupied slots.
        let mut cursor = 0u32;
        for slot in &mut slots {
            if slot.1 != 0 {
                slot.0 = cursor + 1;
                cursor += slot.1;
                slot.1 = 0;
            }
        }

        // Pass 2: scatter values into contiguous CSR slices using recorded slot indices
        // (zero second hash, zero linear probing).
        let mut vals = vec![0i64; build.len()];
        for (&(_, v), &slot_idx) in build.iter().zip(&slot_indices) {
            let slot = &mut slots[slot_idx as usize];
            let start = slot.0 - 1;
            vals[(start + slot.1) as usize] = v;
            slot.1 += 1;
        }

        Ok(Self {
            seed,
            mask,
            keys,
            slots,
            vals,
        })
    }

    #[inline]
    fn get(&self, key: i64) -> Option<&[i64]> {
        if self.slots.is_empty() {
            return None;
        }
        let mut idx = fast_i64_hash(key, self.seed) & self.mask;
        loop {
            let (start_plus_one, len) = self.slots[idx];
            if start_plus_one == 0 {
                return None;
            }
            if self.keys[idx] == key {
                let s = (start_plus_one - 1) as usize;
                return Some(&self.vals[s..s + len as usize]);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn build_hash_table(build: &[(i64, i64)], seed: u64) -> BoltResult<FlatBuildTable> {
    FlatBuildTable::build_with_seed(build, seed)
}

#[derive(Clone, Copy)]
enum PairChunk<'a> {
    Tuples(&'a [(i64, i64)]),
    #[cfg(target_endian = "little")]
    Raw(&'a [RawPair]),
}

impl PairChunk<'_> {
    #[inline]
    fn for_each(&self, mut f: impl FnMut((i64, i64))) {
        match self {
            PairChunk::Tuples(s) => {
                for &pair in *s {
                    f(pair);
                }
            }
            #[cfg(target_endian = "little")]
            PairChunk::Raw(s) => {
                for p in *s {
                    f((p.k, p.v));
                }
            }
        }
    }

    #[inline]
    fn try_for_each(&self, mut f: impl FnMut((i64, i64)) -> BoltResult<()>) -> BoltResult<()> {
        match self {
            PairChunk::Tuples(s) => {
                for &pair in *s {
                    f(pair)?;
                }
            }
            #[cfg(target_endian = "little")]
            PairChunk::Raw(s) => {
                for p in *s {
                    f((p.k, p.v))?;
                }
            }
        }
        Ok(())
    }

    fn extend_into(&self, dst: &mut Vec<(i64, i64)>) {
        match self {
            PairChunk::Tuples(s) => dst.extend_from_slice(s),
            #[cfg(target_endian = "little")]
            PairChunk::Raw(s) => dst.extend(s.iter().map(|p| (p.k, p.v))),
        }
    }
}

fn for_each_decoded_pair_slice(
    bytes: &[u8],
    scratch: &mut Vec<(i64, i64)>,
    f: &mut impl FnMut(PairChunk<'_>) -> BoltResult<()>,
) -> BoltResult<()> {
    if bytes.len() % PAIR_BYTES != 0 {
        return Err(BoltError::Internal(
            "corrupted pair spill block length".into(),
        ));
    }
    if bytes.is_empty() {
        return Ok(());
    }
    #[cfg(target_endian = "little")]
    if (bytes.as_ptr() as usize) % std::mem::align_of::<RawPair>() == 0 {
        return f(PairChunk::Raw(bytemuck::cast_slice::<u8, RawPair>(bytes)));
    }
    decode_pairs_into(bytes, scratch)?;
    if !scratch.is_empty() {
        f(PairChunk::Tuples(scratch))?;
    }
    Ok(())
}

fn probe_hash_table(ht: &FlatBuildTable, probe: PairChunk<'_>, out: &mut Vec<(i64, i64, i64)>) {
    probe.for_each(|(k, pv)| {
        if let Some(bvals) = ht.get(k) {
            for &bv in bvals {
                out.push((k, bv, pv));
            }
        }
    });
}

/// Streaming pair source used for both build and probe sides of Grace Hash Join
/// so recursive skew handling never materializes oversized partitions in RAM.
enum PairSource<'a> {
    Slice(&'a [(i64, i64)]),
    Spilled {
        spill: &'a SpillManager,
        tail: &'a [(i64, i64)],
        handles: &'a [SpillHandle],
        row_count: usize,
    },
}

impl PairSource<'_> {
    fn len(&self) -> usize {
        match self {
            PairSource::Slice(s) => s.len(),
            PairSource::Spilled { row_count, .. } => *row_count,
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn for_each_chunk(&self, f: impl FnMut(PairChunk<'_>) -> BoltResult<()>) -> BoltResult<()> {
        let mut scratch = Vec::new();
        self.for_each_chunk_with_scratch(&mut scratch, f)
    }

    fn for_each_chunk_with_scratch(
        &self,
        scratch: &mut Vec<(i64, i64)>,
        mut f: impl FnMut(PairChunk<'_>) -> BoltResult<()>,
    ) -> BoltResult<()> {
        match self {
            PairSource::Slice(s) => {
                if !s.is_empty() {
                    f(PairChunk::Tuples(s))?;
                }
            }
            PairSource::Spilled {
                spill,
                tail,
                handles,
                ..
            } => {
                if !tail.is_empty() {
                    f(PairChunk::Tuples(tail))?;
                }
                let mut raw_scratch = Vec::new();
                for h in *handles {
                    if h.tier() == SpillTier::Nvme {
                        spill.read_into(h, &mut raw_scratch)?;
                        for_each_decoded_pair_slice(&raw_scratch, scratch, &mut f)?;
                    } else {
                        let bytes = spill.read_shared(h)?;
                        for_each_decoded_pair_slice(&bytes, scratch, &mut f)?;
                    }
                }
            }
        }
        Ok(())
    }
}

fn chunked_skew_join(
    build: &PairSource<'_>,
    probe: &PairSource<'_>,
    budget_bytes: usize,
    hash_seed: u64,
    out: &mut Vec<(i64, i64, i64)>,
) -> BoltResult<()> {
    let mut probe_scratch = Vec::new();
    let mut join_chunk = |chunk: &[(i64, i64)]| -> BoltResult<()> {
        let ht = build_hash_table(chunk, hash_seed)?;
        probe.for_each_chunk_with_scratch(&mut probe_scratch, |p_chunk| {
            probe_hash_table(&ht, p_chunk, out);
            Ok(())
        })
    };
    let row_count = match build {
        PairSource::Slice(s) => {
            let chunk_rows = chunk_rows_for_budget(budget_bytes, estimate_build_bytes);
            return s.chunks(chunk_rows).try_for_each(join_chunk);
        }
        PairSource::Spilled { row_count, .. } => *row_count,
    };
    // Every hash table costs a full probe pass, so fill it across small spilled chunks.
    let chunk_rows = chunk_rows_for_budget(budget_bytes, estimate_spilled_build_bytes);
    let mut pending = Vec::with_capacity(chunk_rows.min(row_count));
    let mut build_scratch = Vec::new();
    build.for_each_chunk_with_scratch(&mut build_scratch, |b_chunk| {
        b_chunk.try_for_each(|row| {
            pending.push(row);
            if pending.len() == chunk_rows {
                join_chunk(&pending)?;
                pending.clear();
            }
            Ok(())
        })
    })?;
    if pending.is_empty() {
        return Ok(());
    }
    join_chunk(&pending)
}

fn effective_radix_bits(configured_bits: u32, vram_budget_bytes: usize, build_rows: usize) -> u32 {
    let max_useful_k = (vram_budget_bytes / PAIR_BYTES).min(build_rows).max(2);
    let max_bits = max_useful_k.ilog2().max(1);
    configured_bits.min(max_bits)
}

struct JoinCtx<'a> {
    config: &'a JoinConfig,
    spill: &'a SpillManager,
    hash_seed: u64,
}

fn grace_hash_join_inner(
    build: &PairSource<'_>,
    probe: &PairSource<'_>,
    depth: u32,
    ctx: &JoinCtx<'_>,
    out: &mut Vec<(i64, i64, i64)>,
    stats: &mut JoinStats,
) -> BoltResult<()> {
    let JoinCtx {
        config,
        spill,
        hash_seed,
    } = *ctx;
    if build.is_empty() || probe.is_empty() {
        return Ok(());
    }
    if depth > stats.max_depth_reached {
        stats.max_depth_reached = depth;
    }

    let est_build = match build {
        PairSource::Slice(_) => estimate_build_bytes(build.len()),
        PairSource::Spilled { .. } => estimate_spilled_build_bytes(build.len()),
    };
    if build.len() == 1
        || (build.len() <= (u32::MAX as usize) / 2 + 1 && est_build <= config.vram_budget_bytes)
    {
        let mut resident_build;
        let ht = match build {
            PairSource::Slice(s) => build_hash_table(s, hash_seed)?,
            PairSource::Spilled { .. } => {
                resident_build = Vec::with_capacity(build.len());
                build.for_each_chunk(|b_chunk| {
                    b_chunk.extend_into(&mut resident_build);
                    Ok(())
                })?;
                build_hash_table(&resident_build, hash_seed)?
            }
        };
        probe.for_each_chunk(|p_chunk| {
            probe_hash_table(&ht, p_chunk, out);
            Ok(())
        })?;
        return Ok(());
    }

    // All remaining rows exceed VRAM budget; switch to out-of-core tier.
    stats.execution_tier = ExecutionTier::GpuOutOfCore;

    if depth >= config.max_recursion_depth {
        chunked_skew_join(build, probe, config.vram_budget_bytes, hash_seed, out)?;
        return Ok(());
    }

    let k =
        1usize << effective_radix_bits(config.radix_bits, config.vram_budget_bytes, build.len());
    let mask = k - 1;
    let flush_rows = (config.vram_budget_bytes / (k * PAIR_BYTES)).max(1);
    // Partition 0 stays resident while within VRAM budget, and spills incrementally if it grows past budget.
    let p0_flush_rows = chunk_rows_for_budget(config.vram_budget_bytes, estimate_build_bytes);

    let mut build_parts: Vec<Vec<(i64, i64)>> = vec![Vec::new(); k];
    let mut probe_parts: Vec<Vec<(i64, i64)>> = vec![Vec::new(); k];
    let mut build_spilled: Vec<Vec<SpillGuard<'_>>> = (0..k).map(|_| Vec::new()).collect();
    let mut probe_spilled: Vec<Vec<SpillGuard<'_>>> = (0..k).map(|_| Vec::new()).collect();
    let mut build_counts = vec![0usize; k];
    let mut probe_counts = vec![0usize; k];
    let mut pending_spilled_bytes = 0u64;
    let mut scratch: Vec<u8> = Vec::new();

    // Scatter build rows, flushing partitions incrementally so scatter never
    // buffers an unbounded relation in host RAM before spilling.
    let mut first_key: Option<i64> = None;
    let mut all_same_key = true;
    build.for_each_chunk(|b_chunk| {
        b_chunk.try_for_each(|row| {
            match first_key {
                None => first_key = Some(row.0),
                Some(k) if all_same_key && k != row.0 => all_same_key = false,
                _ => {}
            }
            let bucket = (hash_key(row.0, depth, hash_seed) as usize) & mask;
            build_counts[bucket] += 1;
            let limit = if bucket == 0 {
                p0_flush_rows
            } else {
                flush_rows
            };
            let part = &mut build_parts[bucket];
            part.push(row);
            if part.len() >= limit {
                encode_pairs_into(&mut scratch, part);
                let handle = spill.spill(&scratch)?;
                pending_spilled_bytes = pending_spilled_bytes.saturating_add(scratch.len() as u64);
                build_spilled[bucket].push(SpillGuard::new(spill, handle));
                part.clear();
            }
            Ok(())
        })
    })?;

    // If every build row hashed into one bucket, retry at `depth + 1` when distinct keys exist
    // and recursion budget remains; only fall back to chunked skew join on true key skew or max depth.
    if build_counts.contains(&build.len()) {
        stats.spilled_bytes = stats.spilled_bytes.saturating_add(pending_spilled_bytes);
        stats.spilled_partitions += build_spilled.iter().filter(|g| !g.is_empty()).count();
        drop(build_spilled);
        drop(build_parts);
        drop(scratch);
        if !all_same_key && depth.saturating_add(1) < config.max_recursion_depth {
            return grace_hash_join_inner(build, probe, depth.saturating_add(1), ctx, out, stats);
        }
        chunked_skew_join(build, probe, config.vram_budget_bytes, hash_seed, out)?;
        return Ok(());
    }

    // Scatter probe rows, skipping empty build partitions and flushing incrementally.
    probe.for_each_chunk(|p_chunk| {
        p_chunk.try_for_each(|row| {
            let bucket = (hash_key(row.0, depth, hash_seed) as usize) & mask;
            if build_counts[bucket] == 0 {
                return Ok(());
            }
            probe_counts[bucket] += 1;
            let limit = if bucket == 0 {
                p0_flush_rows
            } else {
                flush_rows
            };
            let part = &mut probe_parts[bucket];
            part.push(row);
            if part.len() >= limit {
                encode_pairs_into(&mut scratch, part);
                let handle = spill.spill(&scratch)?;
                pending_spilled_bytes = pending_spilled_bytes.saturating_add(scratch.len() as u64);
                probe_spilled[bucket].push(SpillGuard::new(spill, handle));
                part.clear();
            }
            Ok(())
        })
    })?;

    // Flush remaining build tails for non-empty partitions 1..K-1 (and partition 0 if it spilled),
    // keeping each partition's bounded in-memory probe tail alongside its spilled probe chunks
    // so both build and probe sides can stream chunk-by-chunk without materializing oversized partitions.
    type SpilledPartition<'a> = (
        usize,
        Vec<SpillGuard<'a>>,
        Vec<(i64, i64)>,
        usize,
        Vec<SpillGuard<'a>>,
    );
    let mut spilled: Vec<SpilledPartition<'_>> = Vec::with_capacity(k);
    let mut b_parts_iter = build_parts.into_iter();
    let mut p_parts_iter = probe_parts.into_iter();
    let mut b_spilled_iter = build_spilled.into_iter();
    let mut p_spilled_iter = probe_spilled.into_iter();

    let mut build0 = b_parts_iter.next().unwrap_or_default();
    let mut probe0 = p_parts_iter.next().unwrap_or_default();
    let mut b0_guards = b_spilled_iter.next().unwrap_or_default();
    let mut p0_guards = p_spilled_iter.next().unwrap_or_default();
    let b0_spilled = !b0_guards.is_empty();
    if b0_spilled {
        if build_counts[0] > 0 && probe_counts[0] > 0 {
            if !build0.is_empty() {
                encode_pairs_into(&mut scratch, &build0);
                let handle = spill.spill(&scratch)?;
                pending_spilled_bytes = pending_spilled_bytes.saturating_add(scratch.len() as u64);
                b0_guards.push(SpillGuard::new(spill, handle));
                build0.clear();
            }
            stats.spilled_partitions +=
                usize::from(!b0_guards.is_empty()) + usize::from(!p0_guards.is_empty());
            spilled.push((
                build_counts[0],
                b0_guards,
                std::mem::take(&mut probe0),
                probe_counts[0],
                std::mem::take(&mut p0_guards),
            ));
        } else {
            stats.spilled_partitions += 1;
            build0.clear();
            probe0.clear();
            p0_guards.clear();
        }
    } else if !p0_guards.is_empty() {
        stats.spilled_partitions += 1;
    }

    for b in 1..k {
        let bp = b_parts_iter.next().unwrap_or_default();
        let pp = p_parts_iter.next().unwrap_or_default();
        let mut bg = b_spilled_iter.next().unwrap_or_default();
        let pg = p_spilled_iter.next().unwrap_or_default();

        if build_counts[b] == 0 || probe_counts[b] == 0 {
            stats.spilled_partitions += usize::from(!bg.is_empty());
            continue;
        }
        if !bp.is_empty() {
            encode_pairs_into(&mut scratch, &bp);
            let handle = spill.spill(&scratch)?;
            pending_spilled_bytes = pending_spilled_bytes.saturating_add(scratch.len() as u64);
            bg.push(SpillGuard::new(spill, handle));
        }
        stats.spilled_partitions += usize::from(!bg.is_empty()) + usize::from(!pg.is_empty());
        spilled.push((build_counts[b], bg, pp, probe_counts[b], pg));
    }
    drop(scratch);
    stats.spilled_bytes = stats.spilled_bytes.saturating_add(pending_spilled_bytes);

    let mut raw_scratch = Vec::new();
    let mut chunk_scratch = Vec::new();

    // Probe resident partition 0 directly (even when probe0 spilled) without spilling build0.
    if !b0_spilled {
        if !build0.is_empty() && probe_counts[0] > 0 {
            let next_depth = depth.saturating_add(1);
            if next_depth > stats.max_depth_reached {
                stats.max_depth_reached = next_depth;
            }
            let ht = build_hash_table(&build0, hash_seed)?;
            drop(build0);
            if !probe0.is_empty() {
                probe_hash_table(&ht, PairChunk::Tuples(&probe0), out);
            }
            drop(probe0);
            for g in p0_guards {
                g.restore_into(&mut raw_scratch)?;
                for_each_decoded_pair_slice(&raw_scratch, &mut chunk_scratch, &mut |chunk| {
                    probe_hash_table(&ht, chunk, out);
                    Ok(())
                })?;
            }
        } else {
            drop(build0);
            drop(probe0);
            drop(p0_guards);
        }
    } else {
        drop(build0);
        drop(probe0);
        drop(p0_guards);
    }

    // Process each spilled partition: materialize build only if it fits within VRAM budget
    // (or is a 1-row partition that cannot be split further), otherwise recurse with streaming
    // `PairSource::Spilled` on BOTH sides.
    for (b_rows, b_guards, p_mem, p_rows, p_guards) in spilled {
        if b_rows == 1
            || (b_rows <= (u32::MAX as usize) / 2 + 1
                && estimate_spilled_build_bytes(b_rows) <= config.vram_budget_bytes)
        {
            let mut bp = Vec::with_capacity(b_rows);
            for g in b_guards {
                g.restore_into(&mut raw_scratch)?;
                for_each_decoded_pair_slice(&raw_scratch, &mut chunk_scratch, &mut |chunk| {
                    chunk.extend_into(&mut bp);
                    Ok(())
                })?;
            }
            let next_depth = depth.saturating_add(1);
            if next_depth > stats.max_depth_reached {
                stats.max_depth_reached = next_depth;
            }
            let ht = build_hash_table(&bp, hash_seed)?;
            drop(bp);
            if !p_mem.is_empty() {
                probe_hash_table(&ht, PairChunk::Tuples(&p_mem), out);
            }
            drop(p_mem);
            for g in p_guards {
                g.restore_into(&mut raw_scratch)?;
                for_each_decoded_pair_slice(&raw_scratch, &mut chunk_scratch, &mut |chunk| {
                    probe_hash_table(&ht, chunk, out);
                    Ok(())
                })?;
            }
        } else {
            let b_handles: Vec<SpillHandle> = b_guards
                .iter()
                .filter_map(|g| g.handle().cloned())
                .collect();
            let p_handles: Vec<SpillHandle> = p_guards
                .iter()
                .filter_map(|g| g.handle().cloned())
                .collect();
            grace_hash_join_inner(
                &PairSource::Spilled {
                    spill,
                    tail: &[],
                    handles: &b_handles,
                    row_count: b_rows,
                },
                &PairSource::Spilled {
                    spill,
                    tail: &p_mem,
                    handles: &p_handles,
                    row_count: p_rows,
                },
                depth.saturating_add(1),
                ctx,
                out,
                stats,
            )?;
            drop(b_guards);
            drop(p_guards);
        }
    }

    Ok(())
}

/// Joined row `(key, build_val, probe_val)`.
pub type JoinRow = (i64, i64, i64);

/// Inner equi-join `(key, build_val) ⋈ (key, probe_val) -> (key, build_val, probe_val)`.
///
/// Spills radix partitions `1..K-1` via `spill` whenever the estimated build side
/// exceeds `config.vram_budget_bytes` (and also spills partition `0` incrementally
/// once it exceeds `p0_flush_rows`), recursing on skewed partitions and falling
/// back to chunked build-side slicing when keys cannot be split further.
pub fn grace_hash_join(
    build: &[(i64, i64)],
    probe: &[(i64, i64)],
    config: &JoinConfig,
    spill: &SpillManager,
) -> BoltResult<(Vec<JoinRow>, JoinStats)> {
    if config.vram_budget_bytes == 0 {
        return Err(BoltError::InvalidArgument(
            "vram_budget_bytes must be > 0".into(),
        ));
    }
    if config.radix_bits == 0 || config.radix_bits >= 16 {
        return Err(BoltError::InvalidArgument(
            "radix_bits must be in 1..16".into(),
        ));
    }
    let ctx = JoinCtx {
        config,
        spill,
        hash_seed: random_hash_seed()?,
    };
    let mut out = Vec::new();
    let mut stats = JoinStats::default();
    grace_hash_join_inner(
        &PairSource::Slice(build),
        &PairSource::Slice(probe),
        0,
        &ctx,
        &mut out,
        &mut stats,
    )?;
    Ok((out, stats))
}

// ---------------------------------------------------------------------------
// Spillable Hash GROUP BY SUM
// ---------------------------------------------------------------------------

/// Configuration for [`spillable_group_by_sum`].
#[derive(Debug, Clone)]
pub struct GroupByConfig {
    /// Bounded open-addressing hash table slot count (rounded up to power of two).
    pub table_slots: usize,
    /// Load factor threshold triggering partial-aggregate flush (default `0.75`).
    pub max_load_factor: f64,
}

impl Default for GroupByConfig {
    fn default() -> Self {
        Self {
            table_slots: 1024,
            max_load_factor: 0.75,
        }
    }
}

/// Execution statistics for [`spillable_group_by_sum`].
#[derive(Debug, Clone)]
pub struct GroupByStats {
    pub flushes: usize,
    pub spilled_bytes: u64,
    pub execution_tier: ExecutionTier,
}

impl Default for GroupByStats {
    fn default() -> Self {
        Self {
            flushes: 0,
            spilled_bytes: 0,
            execution_tier: ExecutionTier::Gpu,
        }
    }
}

/// Compact open-addressing sum table (16.125 B/slot vs 24 B/slot for `Option<(i64, i64)>`).
struct CompactSumTable {
    keys: Vec<i64>,
    sums: Vec<i64>,
    occupied: Vec<u64>,
    len: usize,
}

impl CompactSumTable {
    fn new(slots: usize) -> Self {
        Self {
            keys: vec![0; slots],
            sums: vec![0; slots],
            occupied: vec![0; slots.div_ceil(64)],
            len: 0,
        }
    }

    #[inline]
    fn is_occupied(&self, idx: usize) -> bool {
        (self.occupied[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    #[inline]
    fn set_occupied(&mut self, idx: usize) {
        self.occupied[idx >> 6] |= 1u64 << (idx & 63);
    }

    fn drain_sorted(&mut self) -> Vec<(i64, i64)> {
        let mut run = Vec::with_capacity(self.len);
        for (word_idx, word) in self.occupied.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let idx = (word_idx << 6) | bit;
                run.push((self.keys[idx], self.sums[idx]));
                bits &= bits - 1;
            }
            *word = 0;
        }
        self.len = 0;
        run.sort_unstable_by_key(|&(k, _)| k);
        run
    }
}

fn flush_sorted_run<'a>(
    table: &mut CompactSumTable,
    spill: &'a SpillManager,
    est_runs: usize,
    stats: &mut GroupByStats,
) -> BoltResult<Vec<SpillGuard<'a>>> {
    let run = table.drain_sorted();
    let chunk_elems = merge_chunk_elems(spill, PAIR_BYTES, est_runs);
    let mut guards = Vec::new();
    let mut scratch = Vec::new();
    for chunk in run.chunks(chunk_elems) {
        encode_pairs_into(&mut scratch, chunk);
        let handle = spill.spill(&scratch)?;
        stats.spilled_bytes = stats.spilled_bytes.saturating_add(scratch.len() as u64);
        guards.push(SpillGuard::new(spill, handle));
    }
    stats.flushes += 1;
    stats.execution_tier = ExecutionTier::GpuOutOfCore;
    Ok(guards)
}

/// Bounded open-addressing `GROUP BY key SUM(value)` with sorted-run spilling.
///
/// Flushes partial aggregates whenever load factor reaches `config.max_load_factor`,
/// resets the bounded table, and performs a streaming k-way merge producing sorted
/// wrapping 64-bit integer sums.
pub fn spillable_group_by_sum(
    rows: &[(i64, i64)],
    config: &GroupByConfig,
    spill: &SpillManager,
) -> BoltResult<(Vec<(i64, i64)>, GroupByStats)> {
    if config.table_slots < 2 {
        return Err(BoltError::InvalidArgument(
            "table_slots must be >= 2".into(),
        ));
    }
    if !(0.0 < config.max_load_factor && config.max_load_factor <= 1.0) {
        return Err(BoltError::InvalidArgument(
            "max_load_factor must be in (0.0, 1.0]".into(),
        ));
    }

    let slots = config
        .table_slots
        .checked_next_power_of_two()
        .ok_or_else(|| BoltError::InvalidArgument("table_slots overflow".into()))?;
    if slots > (isize::MAX as usize) / PAIR_BYTES {
        return Err(BoltError::InvalidArgument("table_slots overflow".into()));
    }
    let mask = slots - 1;
    // Clamp threshold in integer space to at most `slots - 1` so at least one empty
    // slot always terminates linear probing (avoiding f64 rounding when slots > 2^53).
    let threshold =
        (((slots as f64) * config.max_load_factor).floor() as usize).clamp(1, slots - 1);

    let hash_seed = random_hash_seed()?;
    let est_runs = rows.len().div_ceil(threshold).clamp(1, MAX_MERGE_FAN_IN);
    let mut table = CompactSumTable::new(slots);
    let mut spilled_runs: Vec<Vec<SpillGuard<'_>>> = Vec::new();
    let mut stats = GroupByStats::default();

    for &(key, val) in rows {
        let mut idx = (hash_key(key, 0, hash_seed) as usize) & mask;
        loop {
            if !table.is_occupied(idx) {
                if table.len >= threshold {
                    let guards = flush_sorted_run(&mut table, spill, est_runs, &mut stats)?;
                    spilled_runs.push(guards);
                    idx = (hash_key(key, 0, hash_seed) as usize) & mask;
                }
                table.set_occupied(idx);
                table.keys[idx] = key;
                table.sums[idx] = val;
                table.len += 1;
                break;
            }
            if table.keys[idx] == key {
                table.sums[idx] = table.sums[idx].wrapping_add(val);
                break;
            }
            idx = (idx + 1) & mask;
        }
    }

    let remaining = table.drain_sorted();

    if spilled_runs.is_empty() {
        return Ok((remaining, stats));
    }

    // Multi-pass bounded fan-in k-way merge: at most MAX_MERGE_FAN_IN readers open at once.
    let max_spilled_final = if remaining.is_empty() {
        MAX_MERGE_FAN_IN
    } else {
        MAX_MERGE_FAN_IN - 1
    };
    let spilled_runs = reduce_runs_bounded(
        spilled_runs,
        max_spilled_final,
        spill,
        MergeCodec {
            elem_bytes: PAIR_BYTES,
            encode: encode_pairs_ref,
            decode_into: decode_pairs_into,
        },
        |readers, emit| merge_pair_readers(readers, emit),
        &mut stats.spilled_bytes,
    )?;

    let mut readers: Vec<ChunkedRunReader<'_, (i64, i64)>> =
        Vec::with_capacity(spilled_runs.len() + usize::from(!remaining.is_empty()));
    for guards in spilled_runs {
        readers.push(ChunkedRunReader::from_guards(guards, decode_pairs_into));
    }
    if !remaining.is_empty() {
        readers.push(ChunkedRunReader::from_resident(
            remaining,
            decode_pairs_into,
        ));
    }

    let mut out: Vec<(i64, i64)> = Vec::new();
    merge_pair_readers(readers, |pair| {
        out.push(pair);
        Ok(())
    })?;

    Ok((out, stats))
}

// ---------------------------------------------------------------------------
// External Radix Sort (k-way merge tournament tree)
// ---------------------------------------------------------------------------

/// Configuration for [`external_radix_sort`].
#[derive(Debug, Clone)]
pub struct SortConfig {
    /// Maximum VRAM budget per sorted run in bytes (accounting for run keys plus scratch buffer
    /// when a run has >= 64 elements).
    pub run_budget_bytes: usize,
}

impl Default for SortConfig {
    fn default() -> Self {
        Self {
            run_budget_bytes: 64 * 1024 * 1024,
        }
    }
}

/// Execution statistics for [`external_radix_sort`].
#[derive(Debug, Clone)]
pub struct SortStats {
    pub runs_created: usize,
    pub spilled_bytes: u64,
    pub execution_tier: ExecutionTier,
}

impl Default for SortStats {
    fn default() -> Self {
        Self {
            runs_created: 0,
            spilled_bytes: 0,
            execution_tier: ExecutionTier::Gpu,
        }
    }
}

fn sort_run_chunk_len(run_budget_bytes: usize) -> usize {
    let budget_elems = run_budget_bytes / I64_BYTES;
    if budget_elems < 64 {
        // Runs < 64 elements use `sort_unstable` with zero scratch allocation.
        budget_elems
    } else {
        // Runs >= 64 elements allocate an equal-length scratch buffer (2x element bytes);
        // keep at least 63 when `64 <= budget_elems < 128` to stay on the scratchless path.
        (budget_elems / 2).max(63)
    }
}

/// O(N) single-pass-histogram 8-pass 256-bucket LSD radix sort for signed 64-bit integers,
/// reusing `scratch`.
///
/// Computes all 8 byte histograms in one pass, folds the sign-bit flip (`^ 0x80`) directly
/// into the MSB pass, skips uniform byte passes, and falls back to `sort_unstable` for small
/// runs (`< 64` elements) to avoid scratch allocation.
fn radix_sort_i64_with_scratch(slice: &mut [i64], scratch: &mut Vec<i64>) {
    if slice.len() < 64 {
        slice.sort_unstable();
        return;
    }
    let len = slice.len();
    let mut hist = [[0usize; 256]; 8];
    for &v in slice.iter() {
        let u = v as u64;
        for (pass, h) in hist.iter_mut().enumerate() {
            let flip = if pass == 7 { 0x80 } else { 0 };
            h[(((u >> (pass * 8)) & 0xFF) as usize) ^ flip] += 1;
        }
    }
    let mut active_passes = [0usize; 8];
    let mut active_len = 0usize;
    for (pass, h) in hist.iter().enumerate() {
        if !h.contains(&len) {
            active_passes[active_len] = pass;
            active_len += 1;
        }
    }
    if active_len == 0 {
        return;
    }
    scratch.clear();
    scratch.resize(len, 0i64);
    let mut in_scratch = false;
    for &pass in &active_passes[..active_len] {
        let shift = pass * 8;
        let flip = if pass == 7 { 0x80 } else { 0 };
        let counts = &mut hist[pass];
        let mut offset = 0usize;
        for c in counts.iter_mut() {
            let n = *c;
            *c = offset;
            offset += n;
        }
        if in_scratch {
            for &v in scratch.iter() {
                let b = ((((v as u64) >> shift) & 0xFF) as usize) ^ flip;
                slice[counts[b]] = v;
                counts[b] += 1;
            }
        } else {
            for &v in slice.iter() {
                let b = ((((v as u64) >> shift) & 0xFF) as usize) ^ flip;
                scratch[counts[b]] = v;
                counts[b] += 1;
            }
        }
        in_scratch = !in_scratch;
    }
    if in_scratch {
        slice.copy_from_slice(scratch);
    }
}

fn external_radix_sort_mapped<T>(
    input: &[T],
    config: &SortConfig,
    spill: &SpillManager,
    mut to_i64: impl FnMut(&T) -> i64,
    mut from_i64: impl FnMut(i64) -> T,
) -> BoltResult<(Vec<T>, SortStats)> {
    if config.run_budget_bytes < I64_BYTES {
        return Err(BoltError::InvalidArgument(
            "run_budget_bytes must be >= 8".into(),
        ));
    }
    if input.is_empty() {
        return Ok((Vec::new(), SortStats::default()));
    }

    let chunk_len = sort_run_chunk_len(config.run_budget_bytes);
    if input.len() <= chunk_len {
        let mut keys: Vec<i64> = input.iter().map(&mut to_i64).collect();
        let mut scratch = Vec::new();
        radix_sort_i64_with_scratch(&mut keys, &mut scratch);
        let sorted = keys.into_iter().map(from_i64).collect();
        return Ok((
            sorted,
            SortStats {
                runs_created: 1,
                spilled_bytes: 0,
                execution_tier: ExecutionTier::Gpu,
            },
        ));
    }

    let mut stats = SortStats {
        execution_tier: ExecutionTier::GpuOutOfCore,
        ..SortStats::default()
    };
    let run_count = input.len().div_ceil(chunk_len).max(1);
    let chunk_elems = merge_chunk_elems(spill, I64_BYTES, run_count.min(MAX_MERGE_FAN_IN));
    let mut run_guards: Vec<Vec<SpillGuard<'_>>> = Vec::new();
    let mut run: Vec<i64> = Vec::with_capacity(chunk_len);
    let mut scratch: Vec<i64> = if chunk_len >= 64 {
        Vec::with_capacity(chunk_len)
    } else {
        Vec::new()
    };
    let mut encode_scratch = Vec::new();
    for chunk in input.chunks(chunk_len) {
        run.clear();
        run.extend(chunk.iter().map(&mut to_i64));
        radix_sort_i64_with_scratch(&mut run, &mut scratch);
        let mut guards = Vec::new();
        for sub in run.chunks(chunk_elems) {
            guards.push(spill_chunk(
                sub,
                spill,
                encode_i64s_ref,
                &mut encode_scratch,
                &mut stats.spilled_bytes,
            )?);
        }
        stats.runs_created += 1;
        run_guards.push(guards);
    }

    let run_guards = reduce_runs_bounded(
        run_guards,
        MAX_MERGE_FAN_IN,
        spill,
        MergeCodec {
            elem_bytes: I64_BYTES,
            encode: encode_i64s_ref,
            decode_into: decode_i64s_into,
        },
        |readers, emit| merge_i64_readers(readers, emit),
        &mut stats.spilled_bytes,
    )?;

    let readers: Vec<ChunkedRunReader<'_, i64>> = run_guards
        .into_iter()
        .map(|guards| ChunkedRunReader::from_guards(guards, decode_i64s_into))
        .collect();

    let mut out = Vec::with_capacity(input.len());
    merge_i64_readers(readers, |val| {
        out.push(from_i64(val));
        Ok(())
    })?;

    Ok((out, stats))
}

/// External radix sort producing exact globally ascending output.
///
/// Sorts `run_budget_bytes`-sized runs with an O(N) 8-pass LSD radix sort, spills
/// runs through `spill` (Tier 1 pinned RAM first, overflowing to Tier 2 NVMe),
/// and merges them using a `BinaryHeap` min-heap tournament tree.
pub fn external_radix_sort(
    input: &[i64],
    config: &SortConfig,
    spill: &SpillManager,
) -> BoltResult<(Vec<i64>, SortStats)> {
    external_radix_sort_mapped(input, config, spill, |&v| v, |v| v)
}

/// Map an IEEE-754 `f64` to a `u64` whose unsigned ordering matches `f64::total_cmp`:
/// `-NaN < -Inf < ... < -0.0 < +0.0 < ... < +Inf < +NaN`.
#[inline]
pub fn f64_to_ordered_u64(v: f64) -> u64 {
    let bits = v.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1u64 << 63)
    }
}

/// Inverse of [`f64_to_ordered_u64`], restoring the exact original IEEE-754 bit pattern.
#[inline]
pub fn ordered_u64_to_f64(ord: u64) -> f64 {
    if (ord >> 63) != 0 {
        f64::from_bits(ord ^ (1u64 << 63))
    } else {
        f64::from_bits(!ord)
    }
}

/// External radix sort for `f64` producing exact globally ascending IEEE-754 total order
/// (`-NaN < -Inf < ... < -0.0 < +0.0 < ... < +Inf < +NaN`).
///
/// Transforms each run chunk in-place via [`f64_to_ordered_u64`], sorts using the same
/// O(N) 8-pass LSD radix sort and bounded fan-in k-way merge pipeline as
/// [`external_radix_sort`], and restores original `f64` bit patterns with
/// [`ordered_u64_to_f64`].
///
/// # Example
/// ```
/// # fn main() -> bolt_core_spi::BoltResult<()> {
/// use bolt_out_of_core::operators::{external_radix_sort_f64, SortConfig};
/// use bolt_out_of_core::spill::{SpillConfig, SpillManager};
///
/// let dir = tempfile::tempdir()?;
/// let spill = SpillManager::new(
///     SpillConfig {
///         pinned_host_budget_bytes: 0,
///         nvme_budget_bytes: 1024 * 1024,
///         nvme_dir: dir.path().to_path_buf(),
///         nvme_alignment: 4096,
///     },
///     None,
/// )?;
/// let input = [f64::INFINITY, 1.5, 0.0, -0.0, -2.5, f64::NEG_INFINITY];
/// let (sorted, _stats) = external_radix_sort_f64(
///     &input,
///     &SortConfig { run_budget_bytes: 16 },
///     &spill,
/// )?;
/// assert_eq!(sorted[0], f64::NEG_INFINITY);
/// assert!(sorted[2].is_sign_negative() && sorted[2] == 0.0);
/// assert!(sorted[3].is_sign_positive() && sorted[3] == 0.0);
/// assert_eq!(sorted[5], f64::INFINITY);
/// # Ok(())
/// # }
/// ```
pub fn external_radix_sort_f64(
    input: &[f64],
    config: &SortConfig,
    spill: &SpillManager,
) -> BoltResult<(Vec<f64>, SortStats)> {
    external_radix_sort_mapped(
        input,
        config,
        spill,
        |&v| (f64_to_ordered_u64(v) ^ (1u64 << 63)) as i64,
        |k| ordered_u64_to_f64((k as u64) ^ (1u64 << 63)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_radix_bits_clamps_to_budget_and_build_rows() {
        // Large configured radix_bits (15 => 32768 buckets) must clamp for small partitions.
        assert_eq!(effective_radix_bits(15, 256, 10), 3); // min(256/16=16, 10)=10 -> ilog2=3 (8 buckets)
        assert_eq!(effective_radix_bits(15, 16, 2), 1); // min(1, 2).max(2)=2 -> ilog2=1 (2 buckets)
        assert_eq!(effective_radix_bits(15, 64 * 1024, 5000), 12); // 4096 buckets
                                                                   // Never exceed configured radix_bits.
        assert_eq!(effective_radix_bits(4, 64 * 1024, 100_000), 4);
        assert_eq!(effective_radix_bits(2, 1024, 100), 2);
    }

    #[test]
    fn multi_pass_merge_spills_intermediate_runs_when_over_fan_in() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        // 130 1-element runs exceeds MAX_MERGE_FAN_IN (64) and must perform intermediate spill passes.
        let input: Vec<i64> = (0..130i64).rev().collect();
        let (sorted, stats) = external_radix_sort(
            &input,
            &SortConfig {
                run_budget_bytes: 8,
            },
            &spill,
        )
        .unwrap();
        assert_eq!(stats.runs_created, 130);
        assert_eq!(sorted, (0..130i64).collect::<Vec<_>>());
        assert!(
            spill.stats().spill_ops > 130,
            "expected intermediate merge spill ops (>130), got {}",
            spill.stats().spill_ops
        );
        // Writer flush_buf packs a full 4 KiB sector instead of 7-element fragments:
        // 130 initial runs + 2 merged 64-element runs + 1 merged 2-element run = 133 ops (not ~151).
        assert_eq!(
            spill.stats().spill_ops,
            133,
            "expected packed intermediate merge sectors (133 ops), got {}",
            spill.stats().spill_ops
        );
    }

    #[test]
    fn estimate_build_bytes_and_hash_seed_randomization() {
        assert_eq!(estimate_build_bytes(0), 0);
        // 1..=4 rows -> cap=8 (8*16 = 128B) + rows*12B.
        assert_eq!(estimate_build_bytes(1), 140);
        assert_eq!(estimate_build_bytes(4), 176);
        // 5 rows -> cap=16 (16*16 = 256B) + 5*12 = 316B.
        assert_eq!(estimate_build_bytes(5), 316);
        assert_eq!(estimate_build_bytes(usize::MAX), usize::MAX);

        assert_eq!(chunk_rows_for_budget(0, estimate_build_bytes), 1);
        assert_eq!(chunk_rows_for_budget(256, estimate_build_bytes), 4);
        assert!(
            estimate_build_bytes(chunk_rows_for_budget(10_000, estimate_build_bytes)) <= 10_000
        );
        assert!(
            estimate_build_bytes(chunk_rows_for_budget(10_000, estimate_build_bytes) + 1) > 10_000
        );

        // Per-invocation seeds vary hashes for the same key.
        assert_ne!(hash_key(42, 0, 1), hash_key(42, 0, 2));
        assert_ne!(fast_i64_hash(42, 1), fast_i64_hash(42, 2));
        let s1 = random_hash_seed().unwrap();
        let s2 = random_hash_seed().unwrap();
        assert_ne!(s1, s2);
    }

    #[test]
    fn bytemuck_codecs_match_little_endian_wire_format_and_handle_unaligned_slices() {
        let pairs = vec![
            (0i64, 0i64),
            (-1i64, 42i64),
            (i64::MIN, i64::MAX),
            (0x0102_0304_0506_0708i64, -0x0807_0605_0403_0201i64),
        ];
        let mut expected_pair_bytes = Vec::with_capacity(pairs.len() * PAIR_BYTES);
        for &(k, v) in &pairs {
            expected_pair_bytes.extend_from_slice(&k.to_le_bytes());
            expected_pair_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let encoded_pairs = encode_pairs(&pairs);
        assert_eq!(encoded_pairs, expected_pair_bytes);
        assert_eq!(decode_pairs(&encoded_pairs).unwrap(), pairs);

        // Unaligned byte slice (offset by 1 byte) must decode identically via fallback.
        let mut unaligned_pairs = vec![0xAAu8];
        unaligned_pairs.extend_from_slice(&encoded_pairs);
        assert_eq!(decode_pairs(&unaligned_pairs[1..]).unwrap(), pairs);

        // decode_pairs_into clears prior contents and handles unaligned slices.
        let mut scratch = vec![(999, 888)];
        decode_pairs_into(&unaligned_pairs[1..], &mut scratch).unwrap();
        assert_eq!(scratch, pairs);
        decode_pairs_into(&[], &mut scratch).unwrap();
        assert!(scratch.is_empty());

        // Corrupted pair length rejected.
        assert!(decode_pairs(&encoded_pairs[..PAIR_BYTES - 1]).is_err());
        assert!(decode_pairs_into(&encoded_pairs[..1], &mut scratch).is_err());

        let vals = vec![0i64, -1, 1, i64::MIN, i64::MAX, 0x1122_3344_5566_7788];
        let mut expected_i64_bytes = Vec::with_capacity(vals.len() * I64_BYTES);
        for &v in &vals {
            expected_i64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let encoded_i64s = encode_i64s(&vals);
        assert_eq!(encoded_i64s, expected_i64_bytes);
        assert_eq!(decode_i64s(&encoded_i64s).unwrap(), vals);

        let mut unaligned_i64s = vec![0xBBu8];
        unaligned_i64s.extend_from_slice(&encoded_i64s);
        assert_eq!(decode_i64s(&unaligned_i64s[1..]).unwrap(), vals);

        // Corrupted i64 length rejected.
        assert!(decode_i64s(&encoded_i64s[..I64_BYTES - 1]).is_err());
    }

    #[test]
    fn grace_hash_join_with_spilled_tier1_and_tier2_probe_chunks_matches_reference() {
        let dir = tempfile::tempdir().unwrap();
        // Mix of Tier-1 pinned probe chunks and Tier-2 NVMe probe chunks.
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 2048,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let build: Vec<(i64, i64)> = (0..180).map(|i| (i % 40, i)).collect();
        let probe: Vec<(i64, i64)> = (0..400).map(|i| ((i * 3) % 50, i * 10)).collect();
        let cfg = JoinConfig {
            vram_budget_bytes: 512,
            radix_bits: 2,
            max_recursion_depth: 5,
        };

        let (mut actual, stats) = grace_hash_join(&build, &probe, &cfg, &spill).unwrap();
        actual.sort_unstable();

        let mut expected = Vec::new();
        for &(bk, bv) in &build {
            for &(pk, pv) in &probe {
                if bk == pk {
                    expected.push((bk, bv, pv));
                }
            }
        }
        expected.sort_unstable();

        assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
        assert!(stats.spilled_partitions > 0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn single_bucket_skew_fallback_counts_spilled_partitions() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        // Every build row has identical key 777 so all rows hash to a single bucket and
        // incrementally spill before the single-bucket skew fallback fires.
        let build: Vec<(i64, i64)> = (0..120).map(|i| (777, i)).collect();
        let probe: Vec<(i64, i64)> = (0..10).map(|i| (777, i + 1000)).collect();
        let cfg = JoinConfig {
            vram_budget_bytes: 256,
            radix_bits: 2,
            max_recursion_depth: 4,
        };
        let (actual, stats) = grace_hash_join(&build, &probe, &cfg, &spill).unwrap();
        assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
        assert!(stats.spilled_bytes > 0);
        assert!(
            stats.spilled_partitions > 0,
            "single-bucket skew fallback must count already-spilled partitions"
        );
        assert_eq!(actual.len(), build.len() * probe.len());
        assert_eq!(spill.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn grace_hash_join_recursive_multi_level_spilled_build_source() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 16 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        // Many rows concentrated on a handful of distinct keys with tiny VRAM budget forces
        // multi-level recursion with spilled PairSource on both build and probe sides.
        let mut build = Vec::new();
        for k in 0..8i64 {
            for v in 0..40i64 {
                build.push((k, v));
            }
        }
        let mut probe = Vec::new();
        for k in 0..10i64 {
            for v in 0..30i64 {
                probe.push((k, v + 500));
            }
        }
        let cfg = JoinConfig {
            vram_budget_bytes: 256,
            radix_bits: 1, // 2 buckets per level forces deeper multi-level build spilling
            max_recursion_depth: 6,
        };
        // Use a deterministic seed so the 8-key / 2-bucket regression test never flakes
        // onto the single-bucket skew fallback under an unlucky random seed.
        let ctx = JoinCtx {
            config: &cfg,
            spill: &spill,
            hash_seed: 0,
        };
        let mut actual = Vec::new();
        let mut stats = JoinStats::default();
        grace_hash_join_inner(
            &PairSource::Slice(&build),
            &PairSource::Slice(&probe),
            0,
            &ctx,
            &mut actual,
            &mut stats,
        )
        .unwrap();
        actual.sort_unstable();

        let mut expected = Vec::new();
        for &(bk, bv) in &build {
            for &(pk, pv) in &probe {
                if bk == pk {
                    expected.push((bk, bv, pv));
                }
            }
        }
        expected.sort_unstable();

        assert_eq!(stats.execution_tier, ExecutionTier::GpuOutOfCore);
        assert!(
            stats.max_depth_reached >= 3,
            "expected deep multi-level build spill recursion, got {}",
            stats.max_depth_reached
        );
        assert!(stats.spilled_partitions > 0);
        assert_eq!(actual, expected);
        assert_eq!(spill.stats().nvme_used_bytes, 0);
        assert_eq!(spill.stats().nvme_spill_files, 0);
    }

    #[test]
    fn chunked_run_reader_reuses_decode_scratch_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let mut guards = Vec::new();
        for c in 0..3i64 {
            let chunk: Vec<i64> = (0..16).map(|i| c * 16 + i).collect();
            let h = spill.spill(&encode_i64s(&chunk)).unwrap();
            guards.push(SpillGuard::new(&spill, h));
        }
        let mut reader = ChunkedRunReader::from_guards(guards, decode_i64s_into);
        let mut out = Vec::new();
        assert_eq!(reader.next_item().unwrap(), Some(0));
        out.push(0);
        let first_ptr = reader.buf.as_ptr();
        let first_cap = reader.buf.capacity();
        while let Some(v) = reader.next_item().unwrap() {
            out.push(v);
        }
        assert_eq!(out, (0..48i64).collect::<Vec<_>>());
        assert_eq!(reader.buf.as_ptr(), first_ptr);
        assert_eq!(reader.buf.capacity(), first_cap);
    }

    #[test]
    fn f64_total_order_transform_and_external_radix_sort_f64() {
        let neg_qnan = f64::from_bits(0xFFF8_0000_0000_0001);
        let neg_qnan_hi = f64::from_bits(0xFFF8_0000_0000_0002);
        let neg_snan = f64::from_bits(0xFFF0_0000_0000_0001);
        let pos_snan = f64::from_bits(0x7FF0_0000_0000_0001);
        let pos_qnan = f64::from_bits(0x7FF8_0000_0000_0001);
        let pos_qnan_hi = f64::from_bits(0x7FF8_0000_0000_0002);
        let neg_sub = f64::from_bits(0x8000_0000_0000_0001);
        let pos_sub = f64::from_bits(0x0000_0000_0000_0001);

        let specials = vec![
            pos_qnan_hi,
            pos_qnan,
            pos_snan,
            f64::INFINITY,
            f64::MAX,
            1.5,
            pos_sub,
            0.0,
            -0.0,
            neg_sub,
            -1.5,
            f64::MIN,
            f64::NEG_INFINITY,
            neg_snan,
            neg_qnan,
            neg_qnan_hi,
        ];
        // Bijection preserves exact bit pattern and matches f64::total_cmp for all pairs.
        for &a in &specials {
            let ord = f64_to_ordered_u64(a);
            assert_eq!(ordered_u64_to_f64(ord).to_bits(), a.to_bits());
            for &b in &specials {
                assert_eq!(ord.cmp(&f64_to_ordered_u64(b)), a.total_cmp(&b));
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        // Invalid config & empty input.
        assert!(matches!(
            external_radix_sort_f64(
                &[],
                &SortConfig {
                    run_budget_bytes: 7
                },
                &spill
            ),
            Err(BoltError::InvalidArgument(_))
        ));
        let (empty, _) = external_radix_sort_f64(&[], &SortConfig::default(), &spill).unwrap();
        assert!(empty.is_empty());

        let mut expected_bits: Vec<u64> = {
            let mut v = specials.clone();
            v.sort_by(f64::total_cmp);
            v.into_iter().map(f64::to_bits).collect()
        };

        // Single-run sort.
        let (single, s_stats) = external_radix_sort_f64(
            &specials,
            &SortConfig {
                run_budget_bytes: 1024,
            },
            &spill,
        )
        .unwrap();
        assert_eq!(s_stats.runs_created, 1);
        assert_eq!(
            single.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected_bits
        );

        // Multi-run sort with spilled runs.
        let (multi, m_stats) = external_radix_sort_f64(
            &specials,
            &SortConfig {
                run_budget_bytes: 16,
            },
            &spill,
        )
        .unwrap();
        assert!(m_stats.runs_created >= 7);
        assert_eq!(m_stats.execution_tier, ExecutionTier::GpuOutOfCore);
        assert_eq!(
            multi.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected_bits
        );

        // Large multi-pass (> 64 runs) exercising 8-pass LSD radix sort and bounded merge.
        let mut big = specials;
        for i in 0..140 {
            let x = (i as f64) * -0.75 + 42.25;
            big.push(x);
        }
        expected_bits = {
            let mut v = big.clone();
            v.sort_by(f64::total_cmp);
            v.into_iter().map(f64::to_bits).collect()
        };
        // Single-run sort on >= 64 elements exercises the 8-pass LSD radix sort loop.
        let (big_single, big_single_stats) = external_radix_sort_f64(
            &big,
            &SortConfig {
                run_budget_bytes: big.len() * 8 * 2,
            },
            &spill,
        )
        .unwrap();
        assert_eq!(big_single_stats.runs_created, 1);
        assert_eq!(
            big_single.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected_bits
        );
        let (big_sorted, big_stats) = external_radix_sort_f64(
            &big,
            &SortConfig {
                run_budget_bytes: 16,
            },
            &spill,
        )
        .unwrap();
        assert!(big_stats.runs_created > MAX_MERGE_FAN_IN);
        assert_eq!(
            big_sorted.into_iter().map(f64::to_bits).collect::<Vec<_>>(),
            expected_bits
        );
        assert_eq!(spill.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn flat_build_table_single_hash_matches_reference_for_empty_unique_and_duplicate_keys() {
        let empty = FlatBuildTable::build(&[]).unwrap();
        assert_eq!(empty.get(0), None);
        assert_eq!(empty.get(42), None);

        let mut rows = Vec::new();
        for k in -64i64..64 {
            rows.push((k, k * 10));
        }
        // Duplicate keys including edge values i64::MIN / 0 / i64::MAX.
        for &(k, v) in &[
            (0, 100),
            (0, 200),
            (i64::MIN, -1),
            (i64::MIN, -2),
            (i64::MAX, 1),
            (i64::MAX, 2),
            (7, 700),
            (7, 701),
            (7, 702),
        ] {
            rows.push((k, v));
        }

        let ht = FlatBuildTable::build(&rows).unwrap();
        let mut expected: std::collections::HashMap<i64, Vec<i64>> =
            std::collections::HashMap::new();
        for &(k, v) in &rows {
            expected.entry(k).or_default().push(v);
        }
        for (k, exp_vals) in &expected {
            let got = ht.get(*k).expect("key must exist");
            assert_eq!(got, exp_vals.as_slice());
        }
        assert_eq!(ht.get(999_999), None);
    }

    #[test]
    fn pair_source_zero_copy_aligned_and_unaligned_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 1024 * 1024,
                nvme_budget_bytes: 4 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let pairs: Vec<(i64, i64)> = (0..64).map(|i| (i * 3 - 50, i * 17 + 1)).collect();
        let encoded = encode_pairs(&pairs);

        // 1. Spilled PairSource hits zero-copy PairChunk::Raw on little-endian aligned buffers.
        let handle = spill.spill(&encoded).unwrap();
        let source = PairSource::Spilled {
            spill: &spill,
            tail: &[],
            handles: std::slice::from_ref(&handle),
            row_count: pairs.len(),
        };
        let mut from_spill = Vec::new();
        #[cfg(target_endian = "little")]
        let mut saw_raw = false;
        source
            .for_each_chunk(|chunk| {
                #[cfg(target_endian = "little")]
                if matches!(chunk, PairChunk::Raw(_)) {
                    saw_raw = true;
                }
                chunk.extend_into(&mut from_spill);
                Ok(())
            })
            .unwrap();
        #[cfg(target_endian = "little")]
        assert!(
            saw_raw,
            "aligned little-endian spilled chunk should use zero-copy PairChunk::Raw"
        );
        assert_eq!(from_spill, pairs);

        // 2. Intentionally unaligned slice (offset +1) falls back cleanly to PairChunk::Tuples.
        let mut unaligned_backing = Vec::with_capacity(encoded.len() + 1);
        unaligned_backing.push(0xFFu8);
        unaligned_backing.extend_from_slice(&encoded);
        let unaligned_slice = &unaligned_backing[1..];
        let mut scratch = Vec::new();
        let mut from_unaligned = Vec::new();
        let mut saw_tuples = false;
        for_each_decoded_pair_slice(unaligned_slice, &mut scratch, &mut |chunk| {
            if matches!(chunk, PairChunk::Tuples(_)) {
                saw_tuples = true;
            }
            chunk.extend_into(&mut from_unaligned);
            Ok(())
        })
        .unwrap();
        assert!(
            saw_tuples,
            "unaligned slice must fall back to decoded tuples"
        );
        assert_eq!(from_unaligned, pairs);

        // 3. Corrupted length returns error.
        let err =
            for_each_decoded_pair_slice(&encoded[..encoded.len() - 1], &mut scratch, &mut |_| {
                Ok(())
            });
        assert!(err.is_err());
        spill.discard(&handle).unwrap();
    }

    #[test]
    fn spilled_build_estimate_accounts_for_temp_vec_and_falls_back() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 1024 * 1024,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let rows = 100usize;
        let build_data: Vec<(i64, i64)> = (0..rows as i64).map(|k| (k, k * 10)).collect();
        let probe_data: Vec<(i64, i64)> = (0..rows as i64).map(|k| (k, k + 1)).collect();
        let encoded_build = encode_pairs(&build_data);
        let handle = spill.spill(&encoded_build).unwrap();

        // Budget fits FlatBuildTable alone, but NOT FlatBuildTable + temporary Vec<(i64, i64)>.
        let slice_est = estimate_build_bytes(rows);
        assert!(slice_est + rows * PAIR_BYTES > slice_est);
        let cfg = JoinConfig {
            vram_budget_bytes: slice_est,
            radix_bits: 1,
            max_recursion_depth: 6,
        };
        let ctx = JoinCtx {
            config: &cfg,
            spill: &spill,
            hash_seed: 0x1234_5678_9ABC_DEF0,
        };
        let mut out = Vec::new();
        let mut stats = JoinStats::default();
        grace_hash_join_inner(
            &PairSource::Spilled {
                spill: &spill,
                tail: &[],
                handles: std::slice::from_ref(&handle),
                row_count: rows,
            },
            &PairSource::Slice(&probe_data),
            0,
            &ctx,
            &mut out,
            &mut stats,
        )
        .unwrap();

        assert_eq!(
            stats.execution_tier,
            ExecutionTier::GpuOutOfCore,
            "Spilled build exceeding budget with temp Vec must fall back to out-of-core"
        );
        assert!(stats.spilled_bytes > 0);
        assert!(stats.max_depth_reached >= 1);
        out.sort_unstable();
        let mut expected: Vec<(i64, i64, i64)> =
            (0..rows as i64).map(|k| (k, k * 10, k + 1)).collect();
        expected.sort_unstable();
        assert_eq!(out, expected);
        spill.discard(&handle).unwrap();
    }

    #[test]
    fn empty_probe_miss_on_spilled_build_counts_spilled_partitions() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 1024 * 1024,
                nvme_budget_bytes: 8 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let seed = 0xDEAD_BEEF_CAFE_BABEu64;
        let bucket_of = |k: i64| (hash_key(k, 0, seed) as usize) & 1;

        // Build rows: enough in bucket 1 to spill during scatter; only a few in bucket 0 so bucket 0 stays resident.
        let mut build = Vec::new();
        let mut b0_key = None;
        let mut k = 0i64;
        let mut b1_count = 0usize;
        while b0_key.is_none() || b1_count < 64 {
            if bucket_of(k) == 0 && b0_key.is_none() {
                b0_key = Some(k);
                build.push((k, 1));
            } else if bucket_of(k) == 1 && b1_count < 64 {
                build.push((k, 2));
                b1_count += 1;
            }
            k += 1;
        }
        // Probe only hits bucket 0, leaving spilled bucket 1 with probe_counts[1] == 0.
        let probe = vec![(b0_key.unwrap(), 10)];

        let cfg = JoinConfig {
            vram_budget_bytes: 256,
            radix_bits: 1,
            max_recursion_depth: 4,
        };
        let ctx = JoinCtx {
            config: &cfg,
            spill: &spill,
            hash_seed: seed,
        };
        let mut out = Vec::new();
        let mut stats = JoinStats::default();
        grace_hash_join_inner(
            &PairSource::Slice(&build),
            &PairSource::Slice(&probe),
            0,
            &ctx,
            &mut out,
            &mut stats,
        )
        .unwrap();

        assert_eq!(out, vec![(b0_key.unwrap(), 1, 10)]);
        assert!(stats.spilled_bytes > 0, "bucket 1 should have spilled");
        assert!(
            stats.spilled_partitions > 0,
            "spilled_bytes > 0 must imply spilled_partitions > 0 even when probe misses bucket 1"
        );

        // Also cover bucket 0 spilling with probe_counts[0] == 0.
        let mut build_p0 = Vec::new();
        let mut b1_key = None;
        let mut k2 = 0i64;
        let mut b0_count = 0usize;
        while b1_key.is_none() || b0_count < 64 {
            if bucket_of(k2) == 1 && b1_key.is_none() {
                b1_key = Some(k2);
                build_p0.push((k2, 3));
            } else if bucket_of(k2) == 0 && b0_count < 64 {
                build_p0.push((k2, 4));
                b0_count += 1;
            }
            k2 += 1;
        }
        let probe_p0 = vec![(b1_key.unwrap(), 20)];
        let mut out_p0 = Vec::new();
        let mut stats_p0 = JoinStats::default();
        grace_hash_join_inner(
            &PairSource::Slice(&build_p0),
            &PairSource::Slice(&probe_p0),
            0,
            &ctx,
            &mut out_p0,
            &mut stats_p0,
        )
        .unwrap();
        assert_eq!(out_p0, vec![(b1_key.unwrap(), 3, 20)]);
        assert!(stats_p0.spilled_bytes > 0);
        assert!(
            stats_p0.spilled_partitions >= 2,
            "both spilled bucket 0 (empty probe) and spilled bucket 1 must be counted, got {}",
            stats_p0.spilled_partitions
        );
    }

    #[test]
    fn spill_guard_discards_handle_when_restore_fails() {
        let dir = tempfile::tempdir().unwrap();
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let handle = spill.spill_to_nvme(b"corrupt-me-payload").unwrap();
        let path = spill.nvme_file_path(&handle).expect("nvme path");
        let mut raw = std::fs::read(&path).unwrap();
        raw[10] ^= 0xFF;
        std::fs::write(&path, &raw).unwrap();

        let guard = SpillGuard::new(&spill, handle);
        assert!(guard.restore().is_err());
        assert_eq!(spill.stats().nvme_used_bytes, 0);
        assert_eq!(spill.stats().nvme_spill_files, 0);
    }

    #[test]
    fn merge_chunk_elems_applies_sector_floor_for_4k_alignment_with_many_runs() {
        let dir = tempfile::tempdir().unwrap();
        let spill_4k = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();

        let expected_i64 = (4096 - 64) / I64_BYTES;
        let expected_pair = (4096 - 64) / PAIR_BYTES;
        assert_eq!(merge_chunk_elems(&spill_4k, I64_BYTES, 64), expected_i64);
        assert_eq!(merge_chunk_elems(&spill_4k, I64_BYTES, 128), expected_i64);
        assert_eq!(merge_chunk_elems(&spill_4k, PAIR_BYTES, 64), expected_pair);

        // Larger alignment still divides across fan-in when per-run bytes exceed the 4 KiB floor.
        let spill_4m = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 16 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4 * 1024 * 1024,
            },
            None,
        )
        .unwrap();
        assert_eq!(
            merge_chunk_elems(&spill_4m, I64_BYTES, 64),
            ((4 * 1024 * 1024 - 64) / 64) / I64_BYTES
        );
    }

    fn make_oom_spill(dir: &std::path::Path, nvme_budget_bytes: usize) -> SpillManager {
        SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes,
                nvme_dir: dir.to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap()
    }

    #[test]
    fn mid_run_nvme_oom_cleans_up_grace_hash_join() {
        let dir = tempfile::tempdir().unwrap();
        // Allow at least one small slab spill, then fail mid-partitioning.
        let spill = make_oom_spill(dir.path(), 4096);
        let build: Vec<(i64, i64)> = (0..1024).map(|k| (k, k)).collect();
        let probe: Vec<(i64, i64)> = (0..1024).map(|k| (k, k * 2)).collect();
        let cfg = JoinConfig {
            vram_budget_bytes: 1024,
            radix_bits: 2,
            ..JoinConfig::default()
        };
        let err = grace_hash_join(&build, &probe, &cfg, &spill).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }), "got {err:?}");
        let stats = spill.stats();
        assert!(
            stats.total_spilled_bytes > 0,
            "expected mid-run spill before OOM"
        );
        assert_eq!(stats.pinned_used_bytes, 0);
        assert_eq!(stats.nvme_used_bytes, 0);
        assert_eq!(stats.nvme_spill_files, 0);
    }

    #[test]
    fn mid_run_nvme_oom_cleans_up_spillable_group_by_sum() {
        let dir = tempfile::tempdir().unwrap();
        // Enough for one flushed run, too small for subsequent runs.
        let spill = make_oom_spill(dir.path(), 4096);
        let rows: Vec<(i64, i64)> = (0..2048).map(|k| (k, 1)).collect();
        let cfg = GroupByConfig {
            table_slots: 64,
            max_load_factor: 0.75,
        };
        let err = spillable_group_by_sum(&rows, &cfg, &spill).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }), "got {err:?}");
        let stats = spill.stats();
        assert!(
            stats.total_spilled_bytes > 0,
            "expected mid-run spill before OOM"
        );
        assert_eq!(stats.pinned_used_bytes, 0);
        assert_eq!(stats.nvme_used_bytes, 0);
        assert_eq!(stats.nvme_spill_files, 0);
    }

    #[test]
    fn mid_run_nvme_oom_cleans_up_external_radix_sort() {
        let dir = tempfile::tempdir().unwrap();
        // Enough for a few 1 KiB runs (slab-aligned), too small for all runs.
        let spill = make_oom_spill(dir.path(), 4096);
        let input: Vec<i64> = (0..2048).rev().collect();
        let cfg = SortConfig {
            run_budget_bytes: 1024,
        };
        let err = external_radix_sort(&input, &cfg, &spill).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }), "got {err:?}");
        let stats = spill.stats();
        assert!(
            stats.total_spilled_bytes > 0,
            "expected mid-run spill before OOM"
        );
        assert_eq!(stats.pinned_used_bytes, 0);
        assert_eq!(stats.nvme_used_bytes, 0);
        assert_eq!(stats.nvme_spill_files, 0);
    }

    #[test]
    fn chunked_skew_join_fills_build_table_across_small_spilled_chunks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        /// Counts NVMe block reads.
        #[derive(Default)]
        struct CountingCipher(AtomicUsize);
        impl crate::spill::BlockCipherHook for CountingCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let cipher = std::sync::Arc::new(CountingCipher::default());
        let spill = SpillManager::new(
            crate::spill::SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            Some(cipher.clone()),
        )
        .unwrap();
        // 8 build chunks of 4 rows; the budget fits 16 rows per hash table.
        let build: Vec<(i64, i64)> = (0..32).map(|v| (7, v)).collect();
        let probe = [(7, 100), (7, 101), (8, 102)];
        let build_handles: Vec<_> = build
            .chunks(4)
            .map(|c| spill.spill(&encode_pairs(c)).unwrap())
            .collect();
        let probe_handles = [spill.spill(&encode_pairs(&probe)).unwrap()];
        let source = |handles, row_count| PairSource::Spilled {
            spill: &spill,
            tail: &[],
            handles,
            row_count,
        };
        let mut out = Vec::new();
        chunked_skew_join(
            &source(&build_handles, build.len()),
            &source(&probe_handles, probe.len()),
            estimate_spilled_build_bytes(16),
            1,
            &mut out,
        )
        .unwrap();

        out.sort_unstable();
        let expected: Vec<_> = (0..32).flat_map(|v| [(7, v, 100), (7, v, 101)]).collect();
        assert_eq!(out, expected);
        // 8 build reads plus one probe read for each of the two hash tables.
        assert_eq!(cipher.0.load(Ordering::Relaxed), 8 + 2);
    }

    #[test]
    fn external_radix_sort_accounts_for_scratch_in_run_budget() {
        let dir = tempfile::tempdir().unwrap();
        let spill = make_oom_spill(dir.path(), 1024 * 1024);
        let input: Vec<i64> = (0..128).rev().collect();
        // 128 * 8 bytes fits input alone, but radix sort also needs an equal scratch buffer,
        // so chunk_len must be 64 and split into 2 runs.
        let (sorted, stats) = external_radix_sort(
            &input,
            &SortConfig {
                run_budget_bytes: 128 * I64_BYTES,
            },
            &spill,
        )
        .unwrap();
        assert_eq!(stats.runs_created, 2);
        assert_eq!(sorted, (0..128).collect::<Vec<_>>());
    }

    #[test]
    fn grace_hash_join_p0_respects_tight_vram_budget() {
        let dir = tempfile::tempdir().unwrap();
        let spill = make_oom_spill(dir.path(), 1024 * 1024);
        // Find keys such that 3 build rows land in bucket 0 and 1 row lands in bucket 1 at depth 0.
        let seed = 42u64;
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        for k in 0i64..1000 {
            let bucket = (hash_key(k, 0, seed) as usize) & 1;
            if bucket == 0 && b0.len() < 3 {
                b0.push((k, k * 10));
            } else if bucket == 1 && b1.is_empty() {
                b1.push((k, k * 10));
            }
            if b0.len() == 3 && b1.len() == 1 {
                break;
            }
        }
        assert_eq!((b0.len(), b1.len()), (3, 1));
        let mut build = b0;
        build.extend(b1);
        let probe: Vec<(i64, i64)> = build.iter().map(|&(k, _)| (k, k + 1)).collect();
        let cfg = JoinConfig {
            vram_budget_bytes: 128,
            radix_bits: 1,
            max_recursion_depth: 1,
        };
        let ctx = JoinCtx {
            config: &cfg,
            spill: &spill,
            hash_seed: seed,
        };
        let mut stats = JoinStats::default();
        let mut out = Vec::new();
        grace_hash_join_inner(
            &PairSource::Slice(&build),
            &PairSource::Slice(&probe),
            0,
            &ctx,
            &mut out,
            &mut stats,
        )
        .unwrap();
        out.sort_unstable();
        let mut expected: Vec<_> = build.iter().map(|&(k, v)| (k, v, k + 1)).collect();
        expected.sort_unstable();
        assert_eq!(out, expected);
        // With p0_flush_rows == 1 (instead of 4), bucket 0 spills immediately at depth 0
        // (3 build chunks + 3 probe chunks, plus 1 build/probe chunk for bucket 1 = 8 spilled chunks).
        assert!(stats.spilled_bytes >= 6 * (PAIR_BYTES as u64));
    }

    #[test]
    fn group_by_rejects_huge_table_slots_and_chunk_rows_capped_for_u32() {
        let dir = tempfile::tempdir().unwrap();
        let spill = make_oom_spill(dir.path(), 1024);
        let err = spillable_group_by_sum(
            &[],
            &GroupByConfig {
                table_slots: 1usize << 61,
                max_load_factor: 0.75,
            },
            &spill,
        )
        .unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(chunk_rows_for_budget(usize::MAX, estimate_build_bytes) <= (1usize << 31));
    }

    #[test]
    fn grace_hash_join_keeps_resident_build0_when_only_probe0_spills() {
        let dir = tempfile::tempdir().unwrap();
        let spill = make_oom_spill(dir.path(), 1024 * 1024);
        let seed = 0xCAFE_BABE_1234_5678u64;
        let bucket_of = |k: i64| (hash_key(k, 0, seed) as usize) & 1;

        // Budget fits 4 build rows in partition 0 (`estimate_build_bytes(4) == 176 <= 256`),
        // so `p0_flush_rows == 4`. Put 3 build rows in bucket 0 (stays resident!) and 20 in bucket 1.
        let mut b0_keys = Vec::new();
        let mut build = Vec::new();
        let mut b1_count = 0usize;
        let mut k = 0i64;
        while b0_keys.len() < 3 || b1_count < 20 {
            if bucket_of(k) == 0 && b0_keys.len() < 3 {
                b0_keys.push(k);
                build.push((k, k * 10));
            } else if bucket_of(k) == 1 && b1_count < 20 {
                build.push((k, k * 10));
                b1_count += 1;
            }
            k += 1;
        }
        // Probe only hits bucket 0 with 10 rows (>= p0_flush_rows == 4), so probe0 spills while
        // build0 remains resident and bucket 1 has 0 probe rows.
        let mut probe = Vec::new();
        for i in 0..10i64 {
            probe.push((b0_keys[(i as usize) % b0_keys.len()], i + 100));
        }

        let cfg = JoinConfig {
            vram_budget_bytes: 256,
            radix_bits: 1,
            max_recursion_depth: 4,
        };
        let ctx = JoinCtx {
            config: &cfg,
            spill: &spill,
            hash_seed: seed,
        };
        let mut out = Vec::new();
        let mut stats = JoinStats::default();
        grace_hash_join_inner(
            &PairSource::Slice(&build),
            &PairSource::Slice(&probe),
            0,
            &ctx,
            &mut out,
            &mut stats,
        )
        .unwrap();

        let mut expected = Vec::new();
        for &(bk, bv) in &build {
            for &(pk, pv) in &probe {
                if bk == pk {
                    expected.push((bk, bv, pv));
                }
            }
        }
        out.sort_unstable();
        expected.sort_unstable();
        assert_eq!(out, expected);
        // Spilled bytes = 16 rows of bucket 1 build (two 8-row scatter flushes; 4-row tail dropped
        // since probe_counts[1] == 0) + 8 rows of probe0 (two 4-row flushes; 2-row tail in memory).
        // None of the 3 resident build0 rows are spilled.
        let expected_spilled_rows = 16 + 8;
        assert_eq!(
            stats.spilled_bytes,
            (expected_spilled_rows * PAIR_BYTES) as u64,
            "resident build0 must not be spilled when only probe0 spills"
        );
        assert_eq!(spill.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn grace_hash_join_short_circuits_single_row_partitions() {
        let dir = tempfile::tempdir().unwrap();
        let spill = make_oom_spill(dir.path(), 1024 * 1024);
        // Budget smaller than `estimate_build_bytes(1) == 140`.
        let cfg = JoinConfig {
            vram_budget_bytes: 32,
            radix_bits: 1,
            max_recursion_depth: 4,
        };
        let (out, stats) = grace_hash_join(&[(42, 7)], &[(42, 9), (99, 1)], &cfg, &spill).unwrap();
        assert_eq!(out, vec![(42, 7, 9)]);
        assert_eq!(stats.spilled_bytes, 0);
        assert_eq!(stats.max_depth_reached, 0);
        assert_eq!(stats.execution_tier, ExecutionTier::Gpu);
    }
}
