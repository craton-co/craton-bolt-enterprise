// SPDX-License-Identifier: BUSL-1.1

//! Multi-GPU analytical operators with topology-aware P2P context validation.
//!
//! In `cuda-stub` mode, operator kernels execute on host CPU slices via
//! `GpuView::as_slice_stub()` while still enforcing `DeviceContext` and
//! `PeerAccessibleToken` validation across every transfer.

use std::borrow::Cow;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;
use std::mem::size_of;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use bolt_core_spi::{
    validate_kernel_view_context, BoltError, BoltResult, DeviceContext, DeviceId, GpuVec, GpuView,
};
use serde::{Deserialize, Serialize};
use tracing::debug;

use crate::morsel::{MorselScheduler, MorselStats};
use crate::topology::TopologyMatrix;

/// Default cardinality threshold separating peer-reduce vs radix-partitioned GROUP BY.
pub const LOW_CARD_GROUP_BY_THRESHOLD: usize = 100_000;

/// Default build-side size threshold separating Broadcast vs Partitioned Radix Join (512 MiB).
pub const BROADCAST_JOIN_THRESHOLD_BYTES: usize = 512 * 1024 * 1024;

/// Maximum number of output rows a hash join may emit before returning [`BoltError::OutOfMemory`].
pub const MAX_JOIN_OUTPUT_ROWS: usize = 64_000_000;

/// Output of [`multi_gpu_filter_sum`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilterSumResult {
    pub sum: i128,
    pub matched_rows: usize,
    pub stats: MorselStats,
}

/// Strategy selected by multi-GPU GROUP BY aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupByStrategy {
    /// Local hash aggregation per GPU followed by peer-reduce onto the root GPU.
    LowCardinalityPeerReduce,
    /// Radix-partition `hash(key) % num_gpus` across peers, then aggregate locally.
    HighCardinalityRadixPartition,
}

/// Output of [`multi_gpu_group_by_sum`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupByResult {
    pub strategy: GroupByStrategy,
    pub totals: HashMap<i64, i128>,
}

/// Strategy selected by multi-GPU hash join.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JoinStrategy {
    /// Build hash table on root GPU, broadcast to peers, probe morsels locally.
    Broadcast,
    /// Radix-partition both relations by `hash(key) % num_gpus` and join per GPU.
    PartitionedRadix,
}

/// Output row emitted by [`multi_gpu_hash_join`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JoinRow {
    pub key: i64,
    pub build_val: i64,
    pub probe_val: i64,
}

/// Output of [`multi_gpu_hash_join`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashJoinResult {
    pub strategy: JoinStrategy,
    pub rows: Vec<JoinRow>,
}

fn validate_topology_and_scheduler(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
) -> BoltResult<()> {
    if topology.num_gpus() == 0 {
        return Err(BoltError::InvalidArgument(
            "topology requires at least one device".into(),
        ));
    }
    if scheduler.devices().iter().any(|d| {
        topology
            .context(d.device())
            .is_none_or(|td| td.id() != d.id())
    }) {
        return Err(BoltError::InvalidArgument(
            "scheduler contains a DeviceContext not present in topology".into(),
        ));
    }
    Ok(())
}

/// Embarrassingly parallel filter + projection sum across GPUs (zero cross-GPU traffic).
pub fn multi_gpu_filter_sum(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    data: &[i64],
    morsel_rows: usize,
    predicate: impl Fn(i64) -> bool + Sync,
    projection: impl Fn(i64) -> i64 + Sync,
) -> BoltResult<FilterSumResult> {
    validate_topology_and_scheduler(topology, scheduler)?;
    let (partials, stats) =
        scheduler.execute_ranges(data.len(), morsel_rows, |ctx, _stream, range| {
            let slice = &data[range];
            if slice.is_empty() {
                return Ok((0i128, 0usize));
            }
            let gpu_col = GpuVec::from_slice(ctx, slice)?;
            let view = gpu_col.try_view()?;
            validate_kernel_view_context(view.ctx_id(), ctx.id(), None)?;
            let mut local_sum = 0i128;
            let mut local_count = 0usize;
            for &v in view_slice(&view)? {
                if predicate(v) {
                    local_sum += projection(v) as i128;
                    local_count += 1;
                }
            }
            Ok((local_sum, local_count))
        })?;

    let (sum, matched_rows) = partials
        .into_iter()
        .fold((0i128, 0usize), |(s, c), (ps, pc)| (s + ps, c + pc));
    Ok(FilterSumResult {
        sum,
        matched_rows,
        stats,
    })
}

/// Multi-GPU GROUP BY sum selecting strategy using [`LOW_CARD_GROUP_BY_THRESHOLD`].
pub fn multi_gpu_group_by_sum(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
) -> BoltResult<GroupByResult> {
    multi_gpu_group_by_sum_with_threshold(
        topology,
        scheduler,
        keys,
        values,
        morsel_rows,
        LOW_CARD_GROUP_BY_THRESHOLD,
    )
}

/// Row count above which HyperLogLog runs across all scheduler workers.
const HLL_PARALLEL_THRESHOLD: usize = 65_536;
/// Row count above which `FlatBuildTable` caps initial `HashMap` capacity via HLL.
const HLL_CAPACITY_THRESHOLD: usize = 16_384;
/// HyperLogLog precision (`p = 14` => 16 KiB registers, ~0.81% std error).
const HLL_P: u32 = 14;
const HLL_M: usize = 1 << HLL_P;

/// Extreme low-NDV skew (`ndv <= num_workers`) with 5% slack to absorb
/// HyperLogLog linear-counting overshoot (e.g. ~1.00003 for `ndv = 1`).
fn is_low_ndv_skewed(est_ndv: f64, num_workers: usize) -> bool {
    est_ndv <= (num_workers as f64) * 1.05
}

fn group_by_needs_radix(
    scheduler: &MorselScheduler,
    keys: &[i64],
    threshold: usize,
) -> BoltResult<bool> {
    if threshold == 0 {
        return Ok(true);
    }
    if threshold == usize::MAX || keys.len() < threshold {
        return Ok(false);
    }
    // Estimate cardinality via HyperLogLog on large inputs so we avoid both O(N)
    // full-set scans and strategy cliffs / periodic-stride bias around 131,072 rows.
    if keys.len() >= HLL_PARALLEL_THRESHOLD {
        let est_ndv = hll_estimate_distinct_parallel(scheduler, keys)?;
        if is_low_ndv_skewed(est_ndv, scheduler.num_workers()) {
            return Ok(false);
        }
        return Ok(est_ndv >= threshold as f64);
    }
    // Keep the exact scan aligned with `is_low_ndv_skewed` so adding one row at
    // `HLL_PARALLEL_THRESHOLD` cannot flip low-NDV skew from radix to peer reduce.
    let effective_threshold = threshold.max(scheduler.num_workers().saturating_add(1));
    Ok(exceeds_distinct_threshold(keys, effective_threshold))
}

/// Multi-GPU GROUP BY sum with an explicit cardinality threshold override.
pub fn multi_gpu_group_by_sum_with_threshold(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
    cardinality_threshold: usize,
) -> BoltResult<GroupByResult> {
    validate_topology_and_scheduler(topology, scheduler)?;
    if keys.len() != values.len() {
        return Err(BoltError::InvalidArgument(format!(
            "group_by key/value length mismatch: {} vs {}",
            keys.len(),
            values.len()
        )));
    }
    if keys.is_empty() {
        return Ok(GroupByResult {
            strategy: GroupByStrategy::LowCardinalityPeerReduce,
            totals: HashMap::new(),
        });
    }

    let is_high_card = group_by_needs_radix(scheduler, keys, cardinality_threshold)?;
    let strategy = if is_high_card {
        GroupByStrategy::HighCardinalityRadixPartition
    } else {
        GroupByStrategy::LowCardinalityPeerReduce
    };
    debug!(?strategy, rows = keys.len(), "selected group_by strategy");

    let totals = match strategy {
        GroupByStrategy::LowCardinalityPeerReduce => {
            group_by_peer_reduce(topology, scheduler, keys, values, morsel_rows)?
        }
        GroupByStrategy::HighCardinalityRadixPartition => {
            group_by_radix_partition(topology, scheduler, keys, values, morsel_rows)?
        }
    };

    Ok(GroupByResult { strategy, totals })
}

fn group_by_peer_reduce(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
) -> BoltResult<HashMap<i64, i128>> {
    struct PartialTable {
        src_dev: DeviceId,
        keys: GpuVec<i64>,
        sums_lo: GpuVec<i64>,
        sums_hi: GpuVec<i64>,
    }

    let step = morsel_rows.max(1);
    let total_morsels = keys.len().div_ceil(step);
    let next_morsel = AtomicUsize::new(0);

    // Accumulate partial sums per worker before uploading 3 GpuVecs per active worker
    // instead of 3 GpuVecs per morsel, capping active workers to `total_morsels`.
    let active_workers = scheduler.num_workers().min(total_morsels);
    let partials: Vec<Option<PartialTable>> =
        scheduler.run_per_worker_limited(active_workers, |_worker_idx, ctx, _stream| {
            let mut local: HashMap<i64, i128> = HashMap::new();
            loop {
                let idx = next_morsel.fetch_add(1, Ordering::Relaxed);
                if idx >= total_morsels {
                    break;
                }
                let start = idx * step;
                let end = start.saturating_add(step).min(keys.len());
                for (&k, &v) in keys[start..end].iter().zip(&values[start..end]) {
                    *local.entry(k).or_insert(0) += v as i128;
                }
            }
            if local.is_empty() {
                return Ok(None);
            }
            let device = ctx.device().0;
            let mut ks = try_vec_with_capacity(local.len(), device)?;
            let mut lo = try_vec_with_capacity(local.len(), device)?;
            let mut hi = try_vec_with_capacity(local.len(), device)?;
            for (k, sum) in local {
                ks.push(k);
                lo.push(sum as i64);
                hi.push((sum >> 64) as i64);
            }
            let keys = GpuVec::from_slice(ctx, &ks)?;
            let sums_lo = GpuVec::from_slice(ctx, &lo)?;
            let sums_hi = GpuVec::from_slice(ctx, &hi)?;
            validate_kernel_view_context(keys.ctx_id(), ctx.id(), None)?;
            validate_kernel_view_context(sums_lo.ctx_id(), ctx.id(), None)?;
            validate_kernel_view_context(sums_hi.ctx_id(), ctx.id(), None)?;
            Ok(Some(PartialTable {
                src_dev: ctx.device(),
                keys,
                sums_lo,
                sums_hi,
            }))
        })?;

    // Peer-reduce all partial tables onto the scheduler's root GPU (zero-copy on local/P2P).
    let root = &scheduler.devices()[0];
    let mut merged: HashMap<i64, i128> = HashMap::new();
    for partial in partials.into_iter().flatten() {
        let ks = read_vec_on_device(&partial.keys, partial.src_dev, root, topology)?;
        let lo = read_vec_on_device(&partial.sums_lo, partial.src_dev, root, topology)?;
        let hi = read_vec_on_device(&partial.sums_hi, partial.src_dev, root, topology)?;
        for ((&k, &l), &h) in ks.iter().zip(lo.iter()).zip(hi.iter()) {
            let val = ((h as i128) << 64) | (l as u64 as i128);
            *merged.entry(k).or_insert(0) += val;
        }
    }
    Ok(merged)
}

fn group_by_radix_partition(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
) -> BoltResult<HashMap<i64, i128>> {
    let num_workers = scheduler.num_workers();
    let scattered = scatter_relation(scheduler, keys, values, morsel_rows, num_workers)?;

    // Gather and reduce each radix partition in parallel on its owning GPU worker thread.
    let parts: Vec<HashMap<i64, i128>> =
        scheduler.run_per_worker(|part_idx, dst_ctx, _stream| {
            let mut local: HashMap<i64, i128> = HashMap::new();
            for worker_buckets in &scattered {
                if let Some((src_dev, gk, gv)) = &worker_buckets[part_idx] {
                    let ks = read_vec_on_device(gk, *src_dev, dst_ctx, topology)?;
                    let vs = read_vec_on_device(gv, *src_dev, dst_ctx, topology)?;
                    for (&k, &v) in ks.iter().zip(vs.iter()) {
                        *local.entry(k).or_insert(0) += v as i128;
                    }
                }
            }
            Ok(local)
        })?;

    let total_keys: usize = parts.iter().map(HashMap::len).sum();
    let mut final_totals: HashMap<i64, i128> = HashMap::new();
    final_totals
        .try_reserve(total_keys)
        .map_err(|_| BoltError::OutOfMemory {
            device: scheduler.devices()[0].device().0,
            requested: total_keys.saturating_mul(size_of::<(i64, i128)>()),
            available: 0,
        })?;
    for part in parts {
        final_totals.extend(part);
    }
    Ok(final_totals)
}

/// Multi-GPU hash join selecting strategy using [`BROADCAST_JOIN_THRESHOLD_BYTES`].
pub fn multi_gpu_hash_join(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build: (&[i64], &[i64]),
    probe: (&[i64], &[i64]),
    morsel_rows: usize,
) -> BoltResult<HashJoinResult> {
    multi_gpu_hash_join_with_threshold(
        topology,
        scheduler,
        build,
        probe,
        morsel_rows,
        BROADCAST_JOIN_THRESHOLD_BYTES,
    )
}

/// Multi-GPU hash join with an explicit build-side broadcast byte threshold override.
pub fn multi_gpu_hash_join_with_threshold(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build: (&[i64], &[i64]),
    probe: (&[i64], &[i64]),
    morsel_rows: usize,
    broadcast_threshold_bytes: usize,
) -> BoltResult<HashJoinResult> {
    let (build_keys, build_values) = build;
    let (probe_keys, probe_values) = probe;

    validate_topology_and_scheduler(topology, scheduler)?;
    if build_keys.len() != build_values.len() {
        return Err(BoltError::InvalidArgument(format!(
            "hash_join build key/value length mismatch: {} vs {}",
            build_keys.len(),
            build_values.len()
        )));
    }
    if probe_keys.len() != probe_values.len() {
        return Err(BoltError::InvalidArgument(format!(
            "hash_join probe key/value length mismatch: {} vs {}",
            probe_keys.len(),
            probe_values.len()
        )));
    }

    let build_bytes = build_keys.len().saturating_mul(size_of::<i64>() * 2);
    if build_keys.is_empty() || probe_keys.is_empty() {
        let strategy = if build_bytes <= broadcast_threshold_bytes {
            JoinStrategy::Broadcast
        } else {
            JoinStrategy::PartitionedRadix
        };
        return Ok(HashJoinResult {
            strategy,
            rows: Vec::new(),
        });
    }

    let mut build_ndv_hint: Option<usize> = None;
    let strategy = if build_bytes <= broadcast_threshold_bytes {
        JoinStrategy::Broadcast
    } else if broadcast_threshold_bytes > 0 {
        // Under extreme low-NDV skew (ndv <= worker_count), broadcast avoids routing
        // nearly all build/probe rows onto a single hot radix partition.
        if build_keys.len() >= HLL_PARALLEL_THRESHOLD {
            let est_ndv = hll_estimate_distinct_parallel(scheduler, build_keys)?;
            build_ndv_hint = Some(hll_capacity(est_ndv, build_keys.len()));
            if is_low_ndv_skewed(est_ndv, scheduler.num_workers()) {
                JoinStrategy::Broadcast
            } else {
                JoinStrategy::PartitionedRadix
            }
        } else if !exceeds_distinct_threshold(build_keys, scheduler.num_workers().saturating_add(1))
        {
            JoinStrategy::Broadcast
        } else {
            JoinStrategy::PartitionedRadix
        }
    } else {
        JoinStrategy::PartitionedRadix
    };
    debug!(?strategy, build_bytes, "selected hash_join strategy");

    let rows = match strategy {
        JoinStrategy::Broadcast => hash_join_broadcast(
            topology,
            scheduler,
            build,
            probe,
            morsel_rows,
            build_ndv_hint,
        )?,
        JoinStrategy::PartitionedRadix => {
            hash_join_radix(topology, scheduler, build, probe, morsel_rows)?
        }
    };
    Ok(HashJoinResult { strategy, rows })
}

/// Seeded SplitMix64 open-addressing CSR build hash table storing all build values contiguously.
/// Uses `start_plus_one == 0` as the empty-slot sentinel (during build Pass 1, `len == 0` marks empty).
struct FlatBuildTable {
    seed: u64,
    mask: usize,
    keys: Vec<i64>,
    slots: Vec<(u32, u32)>,
    values: Vec<i64>,
}

#[inline]
fn fast_i64_hash(k: i64, seed: u64) -> usize {
    mix_hash(k ^ seed as i64) as usize
}

fn flat_table_cap(ndv_hint: usize) -> usize {
    ndv_hint
        .saturating_mul(2)
        .max(8)
        .checked_next_power_of_two()
        .unwrap_or(1usize << (usize::BITS - 1))
}

fn try_vec_with_capacity<T>(cap: usize, device: u32) -> BoltResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| BoltError::OutOfMemory {
            device,
            requested: cap.saturating_mul(size_of::<T>()),
            available: 0,
        })?;
    Ok(v)
}

fn try_alloc_zeroed<T: Copy + Default>(len: usize, device: u32) -> BoltResult<Vec<T>> {
    let mut v = try_vec_with_capacity(len, device)?;
    v.resize(len, T::default());
    Ok(v)
}

fn try_alloc_zeroed_values(len: usize, device: u32) -> BoltResult<Vec<i64>> {
    try_alloc_zeroed(len, device)
}

impl FlatBuildTable {
    fn from_chunks(chunks: &[(&[i64], &[i64])], device: u32) -> BoltResult<Self> {
        Self::from_chunks_with_ndv(chunks, None, device)
    }

    fn grow_table(
        seed: u64,
        keys: &mut Vec<i64>,
        slots: &mut Vec<(u32, u32)>,
        device: u32,
    ) -> BoltResult<usize> {
        let new_cap = keys.len().checked_mul(2).ok_or(BoltError::OutOfMemory {
            device,
            requested: usize::MAX,
            available: 0,
        })?;
        if u32::try_from(new_cap - 1).is_err() {
            return Err(BoltError::OutOfMemory {
                device,
                requested: new_cap.saturating_mul(size_of::<i64>() + size_of::<(u32, u32)>()),
                available: 0,
            });
        }
        let new_mask = new_cap - 1;
        let mut new_keys = try_alloc_zeroed::<i64>(new_cap, device)?;
        let mut new_slots = try_alloc_zeroed::<(u32, u32)>(new_cap, device)?;
        for (&k, &slot) in keys.iter().zip(slots.iter()) {
            if slot.1 == 0 {
                continue;
            }
            let mut idx = fast_i64_hash(k, seed) & new_mask;
            while new_slots[idx].1 != 0 {
                idx = (idx + 1) & new_mask;
            }
            new_keys[idx] = k;
            new_slots[idx] = slot;
        }
        *keys = new_keys;
        *slots = new_slots;
        Ok(new_mask)
    }

    fn from_chunks_with_ndv(
        chunks: &[(&[i64], &[i64])],
        ndv_hint: Option<usize>,
        device: u32,
    ) -> BoltResult<Self> {
        let est_rows: usize = chunks.iter().map(|(ks, _)| ks.len()).sum();
        if est_rows == 0 {
            return Ok(Self {
                seed: 0,
                mask: 0,
                keys: Vec::new(),
                slots: Vec::new(),
                values: Vec::new(),
            });
        }
        if est_rows > u32::MAX as usize {
            return Err(BoltError::OutOfMemory {
                device,
                requested: est_rows.saturating_mul(size_of::<i64>()),
                available: 0,
            });
        }
        let initial_ndv = match ndv_hint {
            Some(cap) => cap.min(est_rows),
            None if est_rows > HLL_CAPACITY_THRESHOLD => {
                let mut regs = [0u8; HLL_M];
                for (ks, _) in chunks {
                    hll_fill_registers(ks, &mut regs);
                }
                hll_capacity(hll_cardinality(&regs), est_rows)
            }
            None => est_rows,
        };
        let cap = flat_table_cap(initial_ndv);
        if u32::try_from(cap - 1).is_err() {
            return Err(BoltError::OutOfMemory {
                device,
                requested: cap.saturating_mul(size_of::<i64>() + size_of::<(u32, u32)>()),
                available: 0,
            });
        }
        let seed = RandomState::new().hash_one(0u64);
        let mut mask = cap - 1;
        let mut keys = try_alloc_zeroed::<i64>(cap, device)?;
        let mut slots = try_alloc_zeroed::<(u32, u32)>(cap, device)?;
        let mut distinct = 0usize;

        // Pass 1: count values per distinct key, growing if HLL underestimated NDV.
        for (ks, _) in chunks {
            for &k in *ks {
                if distinct.saturating_mul(2) >= keys.len() {
                    mask = Self::grow_table(seed, &mut keys, &mut slots, device)?;
                }
                let mut idx = fast_i64_hash(k, seed) & mask;
                loop {
                    if slots[idx].1 == 0 {
                        keys[idx] = k;
                        slots[idx].1 = 1;
                        distinct += 1;
                        break;
                    }
                    if keys[idx] == k {
                        slots[idx].1 += 1;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }
        if distinct == 0 {
            return Ok(Self {
                seed,
                mask: 0,
                keys: Vec::new(),
                slots: Vec::new(),
                values: Vec::new(),
            });
        }

        // Prefix sums: store `start + 1` in `slot.0` so `0` uniquely denotes empty slots.
        let mut cursor = 0u32;
        for slot in &mut slots {
            if slot.1 != 0 {
                slot.0 = cursor + 1;
                let count = slot.1;
                cursor = cursor.checked_add(count).ok_or(BoltError::OutOfMemory {
                    device,
                    requested: usize::MAX,
                    available: 0,
                })?;
                slot.1 = 0;
            }
        }

        // Pass 2: scatter values contiguously into `values`.
        let mut values = try_alloc_zeroed_values(cursor as usize, device)?;
        for (ks, vs) in chunks {
            for (&k, &v) in ks.iter().zip(vs.iter()) {
                let mut idx = fast_i64_hash(k, seed) & mask;
                loop {
                    if keys[idx] == k && slots[idx].0 != 0 {
                        let start = slots[idx].0 - 1;
                        values[(start + slots[idx].1) as usize] = v;
                        slots[idx].1 += 1;
                        break;
                    }
                    idx = (idx + 1) & mask;
                }
            }
        }

        Ok(Self {
            seed,
            mask,
            keys,
            slots,
            values,
        })
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    fn get(&self, key: i64) -> &[i64] {
        if self.slots.is_empty() {
            return &[];
        }
        let mut idx = fast_i64_hash(key, self.seed) & self.mask;
        loop {
            let (start_plus_one, len) = self.slots[idx];
            if start_plus_one == 0 {
                return &[];
            }
            if self.keys[idx] == key {
                let s = (start_plus_one - 1) as usize;
                return &self.values[s..s + len as usize];
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn join_oom_error(device: u32, rows: usize) -> BoltError {
    BoltError::OutOfMemory {
        device,
        requested: rows.saturating_mul(size_of::<JoinRow>()),
        available: MAX_JOIN_OUTPUT_ROWS.saturating_mul(size_of::<JoinRow>()),
    }
}

const EMIT_FLUSH_BATCH: usize = 4096;

fn flush_join_emitted(
    device: u32,
    emitted: &AtomicUsize,
    out_len: usize,
    reported: &mut usize,
) -> BoltResult<()> {
    let unflushed = out_len - *reported;
    if unflushed > 0 {
        let new_total = emitted
            .fetch_add(unflushed, Ordering::Relaxed)
            .saturating_add(unflushed);
        *reported = out_len;
        if new_total > MAX_JOIN_OUTPUT_ROWS {
            return Err(join_oom_error(device, new_total));
        }
    }
    Ok(())
}

fn emit_join_matches(
    device: u32,
    emitted: &AtomicUsize,
    out: &mut Vec<JoinRow>,
    reported: &mut usize,
    key: i64,
    probe_val: i64,
    matches: &[i64],
) -> BoltResult<()> {
    if matches.is_empty() {
        return Ok(());
    }
    let unflushed = out.len().saturating_sub(*reported);
    let pending = unflushed.saturating_add(matches.len());
    // Reserve the batch atomically before `out.reserve` so concurrent workers hitting a
    // skewed key cannot each allocate up to MAX_JOIN_OUTPUT_ROWS before tripping OOM.
    // shortcut: pending < EMIT_FLUSH_BATCH (4096) checks via load, permitting bounded transient overshoot per worker before OOM; use fetch_add if strict hard caps are required.
    let pre_reserved = pending >= EMIT_FLUSH_BATCH;
    let projected = if pre_reserved {
        emitted
            .fetch_add(pending, Ordering::Relaxed)
            .saturating_add(pending)
    } else {
        emitted.load(Ordering::Relaxed).saturating_add(pending)
    };
    if projected > MAX_JOIN_OUTPUT_ROWS {
        return Err(join_oom_error(device, projected));
    }
    out.try_reserve(matches.len())
        .map_err(|_| join_oom_error(device, projected))?;
    for &bval in matches {
        out.push(JoinRow {
            key,
            build_val: bval,
            probe_val,
        });
    }
    if pre_reserved {
        *reported = out.len();
    }
    Ok(())
}

fn merge_join_batches(mut batches: Vec<Vec<JoinRow>>, device: u32) -> BoltResult<Vec<JoinRow>> {
    batches.retain(|b| !b.is_empty());
    let total_len: usize = batches.iter().map(Vec::len).sum();
    if total_len > MAX_JOIN_OUTPUT_ROWS {
        return Err(join_oom_error(device, total_len));
    }
    if batches.len() <= 1 {
        return Ok(batches.pop().unwrap_or_default());
    }
    // Reuse the largest batch's allocation so skewed joins do not duplicate their output Vec.
    let max_idx = batches
        .iter()
        .enumerate()
        .max_by_key(|(_, b)| b.len())
        .map_or(0, |(i, _)| i);
    let mut out = batches.swap_remove(max_idx);
    out.try_reserve_exact(total_len - out.len())
        .map_err(|_| join_oom_error(device, total_len))?;
    for batch in batches {
        out.extend(batch);
    }
    Ok(out)
}

fn hash_join_broadcast(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build: (&[i64], &[i64]),
    probe: (&[i64], &[i64]),
    morsel_rows: usize,
    build_ndv_hint: Option<usize>,
) -> BoltResult<Vec<JoinRow>> {
    let abort = AtomicBool::new(false);
    hash_join_broadcast_with_abort(
        topology,
        scheduler,
        build,
        probe,
        morsel_rows,
        build_ndv_hint,
        &abort,
    )
}

fn hash_join_broadcast_with_abort(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build: (&[i64], &[i64]),
    probe: (&[i64], &[i64]),
    morsel_rows: usize,
    build_ndv_hint: Option<usize>,
    abort: &AtomicBool,
) -> BoltResult<Vec<JoinRow>> {
    if abort.load(Ordering::Acquire) {
        return Ok(Vec::new());
    }
    let root = &scheduler.devices()[0];
    let root_dev = root.device();
    let root_build_k = GpuVec::from_slice(root, build.0)?;
    let root_build_v = GpuVec::from_slice(root, build.1)?;
    validate_kernel_view_context(root_build_k.ctx_id(), root.id(), None)?;
    validate_kernel_view_context(root_build_v.ctx_id(), root.id(), None)?;

    // Validate peer transfer / topology reachability for every active scheduler GPU, then
    // build the flat CSR hash table ONCE and share it read-only via Arc across all workers.
    let step = morsel_rows.max(1);
    let total_morsels = probe.0.len().div_ceil(step);
    let active_workers = scheduler.devices().len().min(total_morsels);
    let (bk, bv) = load_broadcast_build(
        &root_build_k,
        &root_build_v,
        root_dev,
        &scheduler.devices()[1..active_workers],
        topology,
    )?;
    let ndv_hint = match build_ndv_hint {
        Some(cap) => Some(cap),
        None if bk.len() >= HLL_PARALLEL_THRESHOLD => Some(hll_capacity(
            hll_estimate_distinct_parallel(scheduler, &bk)?,
            bk.len(),
        )),
        None => None,
    };
    let shared_table = Arc::new(FlatBuildTable::from_chunks_with_ndv(
        &[(&bk, &bv)],
        ndv_hint,
        root_dev.0,
    )?);
    let next_morsel = AtomicUsize::new(0);
    let emitted = AtomicUsize::new(0);

    // One output accumulator per active worker avoids allocating `total_morsels` batch
    // headers when `morsel_rows = 1`.
    let batches: Vec<Vec<JoinRow>> = scheduler.run_per_worker_abortable_limited(
        active_workers,
        abort,
        |_worker_idx, ctx, _stream| {
            let dev = ctx.device().0;
            let mut out = Vec::new();
            let mut reported = 0usize;
            loop {
                if abort.load(Ordering::Acquire) {
                    return Ok(Vec::new());
                }
                let idx = next_morsel.fetch_add(1, Ordering::Relaxed);
                if idx >= total_morsels {
                    break;
                }
                let start = idx * step;
                let end = start.saturating_add(step).min(probe.0.len());
                for (&pk, &pv) in probe.0[start..end].iter().zip(&probe.1[start..end]) {
                    if abort.load(Ordering::Acquire) {
                        return Ok(Vec::new());
                    }
                    emit_join_matches(
                        dev,
                        &emitted,
                        &mut out,
                        &mut reported,
                        pk,
                        pv,
                        shared_table.get(pk),
                    )?;
                }
            }
            flush_join_emitted(dev, &emitted, out.len(), &mut reported)?;
            Ok(out)
        },
    )?;

    merge_join_batches(batches, root.device().0)
}

fn hash_join_radix(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build: (&[i64], &[i64]),
    probe: (&[i64], &[i64]),
    morsel_rows: usize,
) -> BoltResult<Vec<JoinRow>> {
    let num_workers = scheduler.num_workers();

    let build_parts = scatter_relation(scheduler, build.0, build.1, morsel_rows, num_workers)?;
    let probe_parts = scatter_relation(scheduler, probe.0, probe.1, morsel_rows, num_workers)?;
    run_radix_join_parts(topology, scheduler, &build_parts, &probe_parts)
}

type PartitionSlot = Option<(DeviceId, GpuVec<i64>, GpuVec<i64>)>;

fn run_radix_join_parts(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build_parts: &[Vec<PartitionSlot>],
    probe_parts: &[Vec<PartitionSlot>],
) -> BoltResult<Vec<JoinRow>> {
    let abort = AtomicBool::new(false);
    let emitted = AtomicUsize::new(0);
    run_radix_join_parts_with_abort(
        topology,
        scheduler,
        build_parts,
        probe_parts,
        &abort,
        &emitted,
    )
}

fn run_radix_join_parts_with_abort(
    topology: &TopologyMatrix,
    scheduler: &MorselScheduler,
    build_parts: &[Vec<PartitionSlot>],
    probe_parts: &[Vec<PartitionSlot>],
    abort: &AtomicBool,
    emitted: &AtomicUsize,
) -> BoltResult<Vec<JoinRow>> {
    // Execute per-GPU partition build & probe in parallel on the persistent worker pool.
    let part_results: Vec<Vec<JoinRow>> =
        scheduler.run_per_worker_abortable(abort, |part_idx, dst_ctx, _stream| {
            let mut owned_build = Vec::new();
            for worker_buckets in build_parts {
                if abort.load(Ordering::Acquire) {
                    return Ok(Vec::new());
                }
                if let Some((src_dev, gk, gv)) = &worker_buckets[part_idx] {
                    let bk = read_vec_on_device(gk, *src_dev, dst_ctx, topology)?;
                    let bv = read_vec_on_device(gv, *src_dev, dst_ctx, topology)?;
                    owned_build.push((bk, bv));
                }
            }
            let build_slices: Vec<(&[i64], &[i64])> = owned_build
                .iter()
                .map(|(k, v)| (k.as_ref(), v.as_ref()))
                .collect();
            let dev = dst_ctx.device().0;
            let table = FlatBuildTable::from_chunks(&build_slices, dev)?;
            let mut local_out = Vec::new();
            if table.is_empty() {
                // Still validate peer edges/contexts on probe buckets destined for this partition.
                for worker_buckets in probe_parts {
                    if abort.load(Ordering::Acquire) {
                        return Ok(Vec::new());
                    }
                    if let Some((src_dev, gk, gv)) = &worker_buckets[part_idx] {
                        validate_peer_access(gk, *src_dev, dst_ctx, topology)?;
                        validate_peer_access(gv, *src_dev, dst_ctx, topology)?;
                    }
                }
                return Ok(local_out);
            }
            let mut reported = 0usize;
            for worker_buckets in probe_parts {
                if abort.load(Ordering::Acquire) {
                    return Ok(Vec::new());
                }
                if let Some((src_dev, gk, gv)) = &worker_buckets[part_idx] {
                    let pk = read_vec_on_device(gk, *src_dev, dst_ctx, topology)?;
                    let pv = read_vec_on_device(gv, *src_dev, dst_ctx, topology)?;
                    for (&k, &pval) in pk.iter().zip(pv.iter()) {
                        if abort.load(Ordering::Acquire) {
                            return Ok(Vec::new());
                        }
                        emit_join_matches(
                            dev,
                            emitted,
                            &mut local_out,
                            &mut reported,
                            k,
                            pval,
                            table.get(k),
                        )?;
                    }
                    flush_join_emitted(dev, emitted, local_out.len(), &mut reported)?;
                }
            }
            Ok(local_out)
        })?;

    merge_join_batches(part_results, scheduler.devices()[0].device().0)
}

fn scatter_relation(
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
    num_gpus: usize,
) -> BoltResult<Vec<Vec<PartitionSlot>>> {
    let abort = AtomicBool::new(false);
    scatter_relation_with_abort(scheduler, keys, values, morsel_rows, num_gpus, &abort)
}

fn scatter_relation_with_abort(
    scheduler: &MorselScheduler,
    keys: &[i64],
    values: &[i64],
    morsel_rows: usize,
    num_gpus: usize,
    abort: &AtomicBool,
) -> BoltResult<Vec<Vec<PartitionSlot>>> {
    if keys.is_empty() {
        return Ok(Vec::new());
    }
    let step = morsel_rows.max(1);
    let total_morsels = keys.len().div_ceil(step);
    let next_morsel = AtomicUsize::new(0);

    // Accumulate partitioned rows into one reusable bucket set per worker instead of
    // allocating 2 * num_gpus temporary Vecs and GpuVecs per morsel, capping active workers
    // to `total_morsels` so idle GPUs are not woken or stream-synced.
    let active_workers = scheduler.num_workers().min(total_morsels);
    scheduler.run_per_worker_abortable_limited(
        active_workers,
        abort,
        |_worker_idx, ctx, _stream| {
            let mut buckets_k: Vec<Vec<i64>> = Vec::new();
            let mut buckets_v: Vec<Vec<i64>> = Vec::new();
            loop {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                let idx = next_morsel.fetch_add(1, Ordering::Relaxed);
                if idx >= total_morsels {
                    break;
                }
                let start = idx * step;
                let end = start.saturating_add(step).min(keys.len());
                let ks = &keys[start..end];
                let vs = &values[start..end];
                if buckets_k.is_empty() {
                    let device = ctx.device().0;
                    let est = (ks.len() / num_gpus).max(1);
                    buckets_k = try_vec_with_capacity(num_gpus, device)?;
                    buckets_v = try_vec_with_capacity(num_gpus, device)?;
                    for _ in 0..num_gpus {
                        buckets_k.push(try_vec_with_capacity(est, device)?);
                        buckets_v.push(try_vec_with_capacity(est, device)?);
                    }
                }
                for (&k, &v) in ks.iter().zip(vs) {
                    let p = radix_partition(k, num_gpus);
                    buckets_k[p].push(k);
                    buckets_v[p].push(v);
                }
            }
            let mut gpu_buckets = Vec::with_capacity(num_gpus);
            if buckets_k.is_empty() || abort.load(Ordering::Acquire) {
                gpu_buckets.resize_with(num_gpus, || None);
                return Ok(gpu_buckets);
            }
            for (bk, bv) in buckets_k.into_iter().zip(buckets_v) {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                if bk.is_empty() {
                    gpu_buckets.push(None);
                    continue;
                }
                let gk = GpuVec::from_slice(ctx, &bk)?;
                let gv = GpuVec::from_slice(ctx, &bv)?;
                gpu_buckets.push(Some((ctx.device(), gk, gv)));
            }
            gpu_buckets.resize_with(num_gpus, || None);
            Ok(gpu_buckets)
        },
    )
}

/// Returns `Ok(true)` for zero-copy local/P2P access, `Ok(false)` for HostBounce.
fn validate_peer_access(
    src_vec: &GpuVec<i64>,
    src_dev: DeviceId,
    dst_ctx: &DeviceContext,
    topology: &TopologyMatrix,
) -> BoltResult<bool> {
    let dst_dev = dst_ctx.device();
    let src_ctx_id = src_vec.ctx_id();
    if src_dev == dst_dev {
        validate_kernel_view_context(src_ctx_id, dst_ctx.id(), None)?;
        return Ok(true);
    }
    if let Some(tok) = topology.peer_token(src_dev, dst_dev) {
        validate_kernel_view_context(src_ctx_id, dst_ctx.id(), Some(tok))?;
        return Ok(true);
    }
    if topology.edge(src_dev, dst_dev).is_none() {
        return Err(BoltError::InvalidArgument(format!(
            "no topology edge from {:?} to {:?}",
            src_dev, dst_dev
        )));
    }
    let Some(src_ctx) = topology.context(src_dev) else {
        return Err(BoltError::InvalidArgument(format!(
            "source device {:?} not found in topology",
            src_dev
        )));
    };
    validate_kernel_view_context(src_ctx_id, src_ctx.id(), None)?;
    Ok(false)
}

type BroadcastBuildSlices<'a> = (Cow<'a, [i64]>, Cow<'a, [i64]>);

fn load_broadcast_build<'a>(
    root_build_k: &'a GpuVec<i64>,
    root_build_v: &'a GpuVec<i64>,
    root_dev: DeviceId,
    peers: &[Arc<DeviceContext>],
    topology: &TopologyMatrix,
) -> BoltResult<BroadcastBuildSlices<'a>> {
    let mut needs_host_bounce = false;
    for dev_ctx in peers {
        let p2p_k = validate_peer_access(root_build_k, root_dev, dev_ctx, topology)?;
        let p2p_v = validate_peer_access(root_build_v, root_dev, dev_ctx, topology)?;
        if !(p2p_k && p2p_v) {
            needs_host_bounce = true;
        }
    }
    if needs_host_bounce {
        #[cfg(feature = "cuda-stub")]
        {
            // Explicit host staging copy when any active peer lacks P2P access so native
            // CUDA wiring never assumes direct peer pointers into root's device buffers.
            Ok((
                Cow::Owned(root_build_k.try_copy_to_vec()?),
                Cow::Owned(root_build_v.try_copy_to_vec()?),
            ))
        }
        #[cfg(not(feature = "cuda-stub"))]
        {
            Err(BoltError::Unsupported(
                "HostBounce broadcast staging requires cuda-stub; native CUDA backend not linked"
                    .into(),
            ))
        }
    } else {
        Ok((
            Cow::Borrowed(view_slice(&root_build_k.try_view()?)?),
            Cow::Borrowed(view_slice(&root_build_v.try_view()?)?),
        ))
    }
}

fn read_vec_on_device<'a>(
    src_vec: &'a GpuVec<i64>,
    src_dev: DeviceId,
    dst_ctx: &DeviceContext,
    topology: &TopologyMatrix,
) -> BoltResult<Cow<'a, [i64]>> {
    if validate_peer_access(src_vec, src_dev, dst_ctx, topology)? {
        Ok(Cow::Borrowed(view_slice(&src_vec.try_view()?)?))
    } else {
        #[cfg(feature = "cuda-stub")]
        {
            // HostBounce path: no P2P token; edge verified above, copy to host without a throwaway GpuVec.
            Ok(Cow::Owned(src_vec.try_copy_to_vec()?))
        }
        #[cfg(not(feature = "cuda-stub"))]
        {
            Err(BoltError::Unsupported(
                "HostBounce peer transfer requires cuda-stub; native CUDA backend not linked"
                    .into(),
            ))
        }
    }
}

fn view_slice<'a>(view: &GpuView<'a, i64>) -> BoltResult<&'a [i64]> {
    #[cfg(feature = "cuda-stub")]
    {
        Ok(view.as_slice_stub())
    }
    #[cfg(not(feature = "cuda-stub"))]
    {
        let _ = view;
        Err(BoltError::Unsupported(
            "native CUDA kernel backend not linked".into(),
        ))
    }
}

fn exceeds_distinct_threshold(keys: &[i64], threshold: usize) -> bool {
    if threshold == 0 {
        return true;
    }
    if threshold == usize::MAX || keys.len() < threshold {
        return false;
    }
    let mut seen = HashSet::new();
    for &k in keys {
        seen.insert(k);
        if seen.len() >= threshold {
            return true;
        }
    }
    false
}

/// Compact HyperLogLog (p=14, 16 KiB registers, ~0.81% std error).
fn hll_fill_registers(keys: &[i64], regs: &mut [u8; HLL_M]) {
    const MAX_ZEROS: u32 = 64 - HLL_P;
    for &k in keys {
        let h = mix_hash(k);
        let idx = (h >> (64 - HLL_P)) as usize;
        let rank = ((h << HLL_P).leading_zeros().min(MAX_ZEROS) as u8) + 1;
        if rank > regs[idx] {
            regs[idx] = rank;
        }
    }
}

fn hll_cardinality(regs: &[u8; HLL_M]) -> f64 {
    let alpha_m = 0.7213 / (1.0 + 1.079 / HLL_M as f64);
    let mut sum = 0.0f64;
    let mut zeros = 0usize;
    for &r in regs {
        sum += ((1u64 << r) as f64).recip();
        if r == 0 {
            zeros += 1;
        }
    }
    let raw = alpha_m * ((HLL_M * HLL_M) as f64) / sum;
    if raw <= 2.5 * HLL_M as f64 && zeros > 0 {
        HLL_M as f64 * (HLL_M as f64 / zeros as f64).ln()
    } else {
        raw
    }
}

fn hll_capacity(est_ndv: f64, est_rows: usize) -> usize {
    if est_rows == 0 {
        return 0;
    }
    if !est_ndv.is_finite() || est_ndv <= 0.0 {
        return est_rows;
    }
    ((est_ndv * 1.15).ceil() as usize).clamp(1, est_rows)
}

fn hll_estimate_distinct(keys: &[i64]) -> f64 {
    let mut regs = [0u8; HLL_M];
    hll_fill_registers(keys, &mut regs);
    hll_cardinality(&regs)
}

/// Parallelize HyperLogLog register filling across scheduler workers for large inputs,
/// merging each worker's 16 KiB max-register array at the end.
fn hll_estimate_distinct_parallel(scheduler: &MorselScheduler, keys: &[i64]) -> BoltResult<f64> {
    let num_workers = scheduler.num_workers();
    if keys.len() < HLL_PARALLEL_THRESHOLD || num_workers <= 1 {
        return Ok(hll_estimate_distinct(keys));
    }
    let chunk_size = keys.len().div_ceil(num_workers);
    let per_worker_regs = scheduler.run_host_per_worker(|worker_idx| {
        let mut regs: Box<[u8; HLL_M]> = vec![0u8; HLL_M]
            .into_boxed_slice()
            .try_into()
            .expect("vec length equals HLL_M");
        let start = worker_idx.saturating_mul(chunk_size);
        if start < keys.len() {
            let end = start.saturating_add(chunk_size).min(keys.len());
            hll_fill_registers(&keys[start..end], &mut regs);
        }
        Ok(regs)
    })?;
    let mut merged = [0u8; HLL_M];
    for regs in per_worker_regs {
        for (dst, src) in merged.iter_mut().zip(regs.iter()) {
            if *src > *dst {
                *dst = *src;
            }
        }
    }
    Ok(hll_cardinality(&merged))
}

#[inline]
fn radix_partition(key: i64, num_gpus: usize) -> usize {
    let h = mix_hash(key) as usize;
    if num_gpus.is_power_of_two() {
        h & (num_gpus - 1)
    } else {
        h % num_gpus
    }
}

fn mix_hash(key: i64) -> u64 {
    let mut x = key as u64;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bolt_core_spi::StreamPriority;

    #[test]
    fn flat_build_table_caps_capacity_on_low_ndv_duplicate_input() {
        let n = 100_000usize;
        let keys: Vec<i64> = (0..n).map(|i| (i % 2) as i64).collect();
        let vals: Vec<i64> = (0..n).map(|i| i as i64).collect();
        let table = FlatBuildTable::from_chunks(&[(&keys, &vals)], 0).unwrap();
        let distinct = table.slots.iter().filter(|s| s.0 != 0).count();
        assert_eq!(distinct, 2);
        assert!(
            table.slots.len() <= 64,
            "expected HLL-capped table capacity, got {}",
            table.slots.len()
        );
        assert_eq!(table.get(0).len(), n / 2);
        assert_eq!(table.get(1).len(), n / 2);
    }

    #[test]
    fn flat_build_table_reservation_helpers_map_overflow_to_oom() {
        let idx_err = try_alloc_zeroed::<i64>(usize::MAX, 3).unwrap_err();
        assert!(matches!(
            idx_err,
            BoltError::OutOfMemory {
                device: 3,
                available: 0,
                ..
            }
        ));
        let val_err = try_alloc_zeroed_values(usize::MAX, 3).unwrap_err();
        assert!(matches!(
            val_err,
            BoltError::OutOfMemory {
                device: 3,
                available: 0,
                ..
            }
        ));
        assert_eq!(try_alloc_zeroed_values(4, 3).unwrap(), vec![0i64; 4]);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn parallel_hll_matches_single_threaded_estimate() {
        let devs: Vec<_> = (0..4)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
        let keys: Vec<i64> = (0..200_000i64).map(|i| i % 10_000).collect();
        let seq = hll_estimate_distinct(&keys);
        let par = hll_estimate_distinct_parallel(&sched, &keys).unwrap();
        assert!((seq - par).abs() < 1e-9, "seq={seq} par={par}");
        assert!((par - 10_000.0).abs() / 10_000.0 < 0.05);
    }

    #[test]
    fn emit_join_matches_reserves_budget_before_allocating() {
        let emitted = AtomicUsize::new(MAX_JOIN_OUTPUT_ROWS - EMIT_FLUSH_BATCH + 1);
        let matches = vec![7i64; EMIT_FLUSH_BATCH];
        let mut out = Vec::new();
        let mut reported = 0usize;

        let err =
            emit_join_matches(0, &emitted, &mut out, &mut reported, 1, 2, &matches).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }));
        assert_eq!(
            out.capacity(),
            0,
            "must reject OOM before calling out.reserve"
        );
        assert!(out.is_empty());
        assert_eq!(reported, 0);
        // Atomic reservation occurred so concurrent workers also observe the overflow.
        assert!(emitted.load(Ordering::Relaxed) > MAX_JOIN_OUTPUT_ROWS);
    }

    #[test]
    fn emit_join_matches_updates_reported_when_pre_reserved() {
        let emitted = AtomicUsize::new(0);
        let matches = vec![42i64; EMIT_FLUSH_BATCH];
        let mut out = Vec::new();
        let mut reported = 0usize;

        emit_join_matches(0, &emitted, &mut out, &mut reported, 1, 2, &matches).unwrap();
        assert_eq!(out.len(), EMIT_FLUSH_BATCH);
        assert_eq!(reported, EMIT_FLUSH_BATCH);
        assert_eq!(emitted.load(Ordering::Relaxed), EMIT_FLUSH_BATCH);

        // Subsequent flush must be a no-op (no double counting).
        flush_join_emitted(0, &emitted, out.len(), &mut reported).unwrap();
        assert_eq!(emitted.load(Ordering::Relaxed), EMIT_FLUSH_BATCH);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn hash_join_empty_probe_short_circuits_before_hll_scan() {
        let devs: Vec<_> = (0..2)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let topo = TopologyMatrix::discover(devs.clone()).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        // Build exceeds both broadcast_threshold_bytes (1024) and HLL_PARALLEL_THRESHOLD,
        // with low NDV (2 <= 2 workers) that HLL would have routed to Broadcast.
        let build_k: Vec<i64> = (0..HLL_PARALLEL_THRESHOLD)
            .map(|i| (i % 2) as i64)
            .collect();
        let build_v: Vec<i64> = vec![1; HLL_PARALLEL_THRESHOLD];
        let res = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&[], &[]),
            16_384,
            1024,
        )
        .unwrap();
        assert_eq!(res.strategy, JoinStrategy::PartitionedRadix);
        assert!(res.rows.is_empty());
        for d in &devs {
            assert_eq!(d.pool().alloc_count(), 0);
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn read_vec_on_device_propagates_stream_sync_fault() {
        use bolt_core_spi::DeviceBackend;
        use std::sync::atomic::AtomicBool;

        #[derive(Debug)]
        struct FaultOnSyncBackend {
            fault: AtomicBool,
        }

        impl DeviceBackend for FaultOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if self.fault.load(Ordering::Acquire) {
                    return Err(BoltError::Internal("simulated stream sync fault".into()));
                }
                Ok(())
            }
        }

        let backend = Arc::new(FaultOnSyncBackend {
            fault: AtomicBool::new(false),
        });
        let dev0 = DeviceContext::with_backend(
            DeviceId(0),
            1024 * 1024,
            "sm_90",
            Arc::clone(&backend) as _,
        );
        let dev1 = DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90");
        let topo = TopologyMatrix::with_interconnect(vec![dev0.clone(), dev1.clone()], |_, _| {
            crate::topology::InterconnectKind::HostBounce
        })
        .unwrap();

        let mut vec0 = GpuVec::from_slice(&dev0, &[10i64, 20, 30]).unwrap();
        let ev = dev0.create_stream(StreamPriority::Normal).record_event();
        backend.fault.store(true, Ordering::Release);
        vec0.try_view_mut().unwrap().try_bind_event(ev).unwrap();

        // Local zero-copy path (try_view) must propagate the sync error.
        let local_err = read_vec_on_device(&vec0, DeviceId(0), &dev0, &topo).unwrap_err();
        assert!(
            matches!(local_err, BoltError::Internal(ref msg) if msg.contains("simulated stream sync fault")),
            "expected sync fault on local path, got {local_err:?}"
        );

        // HostBounce path (try_copy_to_vec) must also propagate the sync error.
        let bounce_err = read_vec_on_device(&vec0, DeviceId(0), &dev1, &topo).unwrap_err();
        assert!(
            matches!(bounce_err, BoltError::Internal(ref msg) if msg.contains("simulated stream sync fault")),
            "expected sync fault on HostBounce path, got {bounce_err:?}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn validate_peer_access_checks_src_context_on_host_bounce() {
        let dev0 = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
        let dev1 = DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90");
        let spoof_dev0 = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
        let topo = TopologyMatrix::with_interconnect(vec![dev0.clone(), dev1.clone()], |_, _| {
            crate::topology::InterconnectKind::HostBounce
        })
        .unwrap();

        let valid_vec = GpuVec::from_slice(&dev0, &[1i64, 2]).unwrap();
        assert!(!validate_peer_access(&valid_vec, DeviceId(0), &dev1, &topo).unwrap());

        let spoof_vec = GpuVec::from_slice(&spoof_dev0, &[3i64, 4]).unwrap();
        let err = validate_peer_access(&spoof_vec, DeviceId(0), &dev1, &topo).unwrap_err();
        assert!(
            matches!(err, BoltError::ContextMismatch { expected, actual } if expected == dev0.id() && actual == spoof_dev0.id()),
            "expected ContextMismatch on spoofed HostBounce src_vec, got {err:?}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn hash_join_radix_validates_probe_peer_edges_when_build_partition_is_empty() {
        let devs: Vec<_> = (0..3)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let mut topo = TopologyMatrix::discover(devs.clone()).unwrap();
        // Remove only the edge (0 -> 2). Partition 2 has an empty build table, and probe
        // bucket (worker 0 -> partition 2) is placed explicitly on GPU 0 so the test is
        // 100% deterministic regardless of work-stealing order.
        topo.remove_edge(DeviceId(0), DeviceId(2));
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let build_parts = vec![
            vec![None, None, None],
            vec![None, None, None],
            vec![None, None, None],
        ];
        let probe_k = GpuVec::from_slice(&devs[0], &[42i64]).unwrap();
        let probe_v = GpuVec::from_slice(&devs[0], &[200i64]).unwrap();
        let probe_parts = vec![
            vec![None, None, Some((DeviceId(0), probe_k, probe_v))],
            vec![None, None, None],
            vec![None, None, None],
        ];

        let err = run_radix_join_parts(&topo, &sched, &build_parts, &probe_parts).unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(ref msg) if msg.contains("no topology edge") && msg.contains("DeviceId(2)")),
            "expected missing topology edge error targeting DeviceId(2) on empty build partition, got {err:?}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn scatter_relation_observes_abort_and_sets_abort_on_alloc_failure() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct FailOnAllocBackend;

        impl DeviceBackend for FailOnAllocBackend {
            fn alloc(&self, device: DeviceId, bytes: usize) -> BoltResult<u64> {
                Err(BoltError::OutOfMemory {
                    device: device.0,
                    requested: bytes,
                    available: 0,
                })
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90"),
        ];
        let sched = MorselScheduler::new(devs.clone(), StreamPriority::Normal).unwrap();
        let keys: Vec<i64> = (0..16).collect();
        let vals: Vec<i64> = (0..16).collect();

        // Pre-set abort prevents pulling morsels or allocating any GpuVecs.
        let pre_abort = AtomicBool::new(true);
        let slots = scatter_relation_with_abort(&sched, &keys, &vals, 1, 2, &pre_abort).unwrap();
        assert!(slots.iter().flatten().all(Option::is_none));
        for d in &devs {
            assert_eq!(d.pool().alloc_count(), 0);
        }

        // A worker alloc failure returns OOM and sets abort for siblings.
        let fail_devs = vec![
            DeviceContext::with_backend(
                DeviceId(0),
                1024 * 1024,
                "sm_90",
                Arc::new(FailOnAllocBackend),
            ),
            DeviceContext::with_backend(
                DeviceId(1),
                1024 * 1024,
                "sm_90",
                Arc::new(FailOnAllocBackend),
            ),
        ];
        let fail_sched = MorselScheduler::new(fail_devs, StreamPriority::Normal).unwrap();
        let fail_abort = AtomicBool::new(false);
        let err =
            scatter_relation_with_abort(&fail_sched, &keys, &vals, 1, 2, &fail_abort).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }));
        assert!(fail_abort.load(Ordering::Acquire));
    }

    #[test]
    fn group_by_needs_radix_handles_single_gpu_ndv_one_hll_overshoot() {
        let dev = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
        let sched = MorselScheduler::new(vec![dev], StreamPriority::Normal).unwrap();
        let keys = vec![42i64; HLL_PARALLEL_THRESHOLD];
        assert!(
            !group_by_needs_radix(&sched, &keys, 1).unwrap(),
            "ndv=1 with num_workers=1, threshold=1 must stay on low-cardinality peer reduce"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn group_by_needs_radix_has_no_discontinuity_at_hll_threshold() {
        let devs: Vec<_> = (0..4)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
        let mut keys: Vec<i64> = (0..(HLL_PARALLEL_THRESHOLD - 1))
            .map(|i| (i % 2) as i64)
            .collect();
        let below = group_by_needs_radix(&sched, &keys, 2).unwrap();
        keys.push(0);
        let at = group_by_needs_radix(&sched, &keys, 2).unwrap();
        assert_eq!(
            below, at,
            "adding 1 identical row at HLL_PARALLEL_THRESHOLD must not flip group_by strategy"
        );
        assert!(!below);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn hash_join_low_ndv_equal_to_workers_takes_broadcast() {
        let devs: Vec<_> = (0..2)
            .map(|i| DeviceContext::new(DeviceId(i), 4 * 1024 * 1024, "sm_90"))
            .collect();
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        // Build exceeds broadcast_threshold_bytes (1024) and hits HLL_PARALLEL_THRESHOLD,
        // with ndv == num_workers (2). HLL linear counting slightly overshoots 2.0.
        let build_k: Vec<i64> = (0..HLL_PARALLEL_THRESHOLD)
            .map(|i| (i % 2) as i64)
            .collect();
        let build_v: Vec<i64> = vec![1; HLL_PARALLEL_THRESHOLD];
        let probe_k = vec![0i64, 1i64];
        let probe_v = vec![10i64, 20i64];

        let res = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&probe_k, &probe_v),
            16_384,
            1024,
        )
        .unwrap();
        assert_eq!(res.strategy, JoinStrategy::Broadcast);
        assert_eq!(res.rows.len(), HLL_PARALLEL_THRESHOLD);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn group_by_peer_reduce_uploads_once_per_worker_with_many_small_morsels() {
        let devs: Vec<_> = (0..2)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let topo = TopologyMatrix::discover(devs.clone()).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let keys: Vec<i64> = (0..64i64).map(|i| i % 4).collect();
        let vals: Vec<i64> = (1..=64i64).collect();
        let res = multi_gpu_group_by_sum(&topo, &sched, &keys, &vals, 1).unwrap();
        assert_eq!(res.strategy, GroupByStrategy::LowCardinalityPeerReduce);

        let mut expected: HashMap<i64, i128> = HashMap::new();
        for (&k, &v) in keys.iter().zip(&vals) {
            *expected.entry(k).or_insert(0) += v as i128;
        }
        assert_eq!(res.totals, expected);

        let total_allocs: u64 = devs.iter().map(|d| d.pool().alloc_count()).sum();
        let max_allocs = (3 * sched.num_workers()) as u64;
        assert!(
            total_allocs <= max_allocs,
            "expected at most {max_allocs} GpuVec allocations (3 per active worker), got {total_allocs}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn load_broadcast_build_stages_via_host_on_host_bounce_edge() {
        use crate::topology::InterconnectKind;

        let devs: Vec<_> = (0..3)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let bk = GpuVec::from_slice(&devs[0], &[1i64, 2, 3]).unwrap();
        let bv = GpuVec::from_slice(&devs[0], &[10i64, 20, 30]).unwrap();

        // Full P2P topology borrows device views without host staging copy.
        let p2p_topo = TopologyMatrix::discover(devs.clone()).unwrap();
        let (k, v) = load_broadcast_build(&bk, &bv, DeviceId(0), &devs[1..], &p2p_topo).unwrap();
        assert!(matches!(k, Cow::Borrowed(_)));
        assert!(matches!(v, Cow::Borrowed(_)));
        assert_eq!(&*k, &[1, 2, 3]);
        assert_eq!(&*v, &[10, 20, 30]);

        // Mixed topology where only (0 -> 2) is HostBounce still forces explicit host staging.
        let mixed_topo = TopologyMatrix::with_interconnect(devs.clone(), |src, dst| {
            if src == DeviceId(0) && dst == DeviceId(2) {
                InterconnectKind::HostBounce
            } else {
                InterconnectKind::NvLink
            }
        })
        .unwrap();
        let (k, v) = load_broadcast_build(&bk, &bv, DeviceId(0), &devs[1..], &mixed_topo).unwrap();
        assert!(matches!(k, Cow::Owned(_)));
        assert!(matches!(v, Cow::Owned(_)));
        assert_eq!(&*k, &[1, 2, 3]);
        assert_eq!(&*v, &[10, 20, 30]);

        // End-to-end broadcast hash join on HostBounce produces exact matches.
        let sched = MorselScheduler::from_topology(&mixed_topo, StreamPriority::Normal).unwrap();
        let mut res = multi_gpu_hash_join(
            &mixed_topo,
            &sched,
            (&[1, 2, 3], &[10, 20, 30]),
            (&[2, 3, 4], &[200, 300, 400]),
            1,
        )
        .unwrap();
        res.rows.sort();
        assert_eq!(res.strategy, JoinStrategy::Broadcast);
        assert_eq!(
            res.rows,
            vec![
                JoinRow {
                    key: 2,
                    build_val: 20,
                    probe_val: 200
                },
                JoinRow {
                    key: 3,
                    build_val: 30,
                    probe_val: 300
                },
            ]
        );
    }

    #[test]
    fn join_output_limit_and_batch_merge_fast_paths() {
        // Below-EMIT_FLUSH_BATCH check rejects cleanly before any allocation.
        let emitted = AtomicUsize::new(MAX_JOIN_OUTPUT_ROWS - 1);
        let mut out = Vec::new();
        let mut reported = 0usize;
        let err =
            emit_join_matches(0, &emitted, &mut out, &mut reported, 1, 2, &[10, 20]).unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }));
        assert_eq!(out.capacity(), 0);

        // flush_join_emitted rejects crossing MAX_JOIN_OUTPUT_ROWS cleanly.
        let emitted_flush = AtomicUsize::new(MAX_JOIN_OUTPUT_ROWS - 2);
        let mut reported_flush = 0usize;
        let err_flush = flush_join_emitted(0, &emitted_flush, 3, &mut reported_flush).unwrap_err();
        assert!(matches!(err_flush, BoltError::OutOfMemory { .. }));

        // Single non-empty batch is moved directly without reallocating/copying.
        let single = vec![JoinRow {
            key: 1,
            build_val: 2,
            probe_val: 3,
        }];
        let expected_ptr = single.as_ptr();
        let merged_single = merge_join_batches(vec![Vec::new(), single, Vec::new()], 0).unwrap();
        assert_eq!(merged_single.as_ptr(), expected_ptr);

        // Multiple non-empty batches reuse the largest batch's buffer.
        let small = vec![JoinRow {
            key: 9,
            build_val: 9,
            probe_val: 9,
        }];
        let mut large = Vec::with_capacity(4);
        large.push(JoinRow {
            key: 1,
            build_val: 1,
            probe_val: 1,
        });
        large.push(JoinRow {
            key: 2,
            build_val: 2,
            probe_val: 2,
        });
        let large_ptr = large.as_ptr();
        let merged_multi = merge_join_batches(vec![small, large], 0).unwrap();
        assert_eq!(merged_multi.len(), 3);
        assert_eq!(merged_multi.as_ptr(), large_ptr);
    }

    #[cfg(not(feature = "cuda-stub"))]
    #[test]
    fn host_bounce_fails_closed_without_cuda_stub() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct NoopBackend;
        impl DeviceBackend for NoopBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(1)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let dev0 =
            DeviceContext::with_backend(DeviceId(0), 1024 * 1024, "sm_90", Arc::new(NoopBackend));
        let dev1 =
            DeviceContext::with_backend(DeviceId(1), 1024 * 1024, "sm_90", Arc::new(NoopBackend));
        let topo = TopologyMatrix::with_interconnect(vec![dev0.clone(), dev1.clone()], |_, _| {
            crate::topology::InterconnectKind::HostBounce
        })
        .unwrap();
        let v = GpuVec::<i64>::from_slice(&dev0, &[1, 2]).unwrap();
        assert!(matches!(
            read_vec_on_device(&v, DeviceId(0), &dev1, &topo),
            Err(BoltError::Unsupported(_))
        ));
        assert!(matches!(
            load_broadcast_build(&v, &v, DeviceId(0), &[dev1], &topo),
            Err(BoltError::Unsupported(_))
        ));
    }

    #[test]
    fn hll_estimate_distinct_parallel_triggers_zero_stream_syncs() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug, Default)]
        struct CountingSyncBackend {
            syncs: AtomicUsize,
        }
        impl DeviceBackend for CountingSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.syncs.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }

        let backend = Arc::new(CountingSyncBackend::default());
        let devs: Vec<_> = (0..4)
            .map(|i| {
                DeviceContext::with_backend(
                    DeviceId(i),
                    1024 * 1024,
                    "sm_90",
                    Arc::clone(&backend) as _,
                )
            })
            .collect();
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
        let keys: Vec<i64> = (0..HLL_PARALLEL_THRESHOLD)
            .map(|i| (i % 512) as i64)
            .collect();
        let seq = hll_estimate_distinct(&keys);
        let par = hll_estimate_distinct_parallel(&sched, &keys).unwrap();
        assert!((seq - par).abs() < 1e-9, "seq={seq} par={par}");
        assert_eq!(backend.syncs.load(Ordering::Acquire), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn group_by_peer_reduce_and_scatter_cap_active_workers_to_morsel_count() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct PerDevSyncBackend {
            syncs: Arc<[AtomicUsize; 4]>,
        }
        impl DeviceBackend for PerDevSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.syncs[device.0 as usize].fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        }

        let syncs = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let backend = Arc::new(PerDevSyncBackend {
            syncs: Arc::clone(&syncs),
        });
        let devs: Vec<_> = (0..4)
            .map(|i| {
                DeviceContext::with_backend(
                    DeviceId(i),
                    1024 * 1024,
                    "sm_90",
                    Arc::clone(&backend) as _,
                )
            })
            .collect();
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        // 1 morsel in group_by_peer_reduce: only GPU 0 should sync.
        let keys = vec![1i64, 2, 1, 3];
        let vals = vec![10i64, 20, 30, 40];
        let gb = multi_gpu_group_by_sum(&topo, &sched, &keys, &vals, 16).unwrap();
        assert_eq!(gb.totals.get(&1), Some(&40));
        assert_eq!(syncs[0].load(Ordering::Acquire), 1);
        for dev in 1..4 {
            assert_eq!(
                syncs[dev].load(Ordering::Acquire),
                0,
                "idle GPU {dev} must not sync for 1-morsel group_by_peer_reduce"
            );
        }

        // 2 morsels in scatter_relation_with_abort: only GPUs 0 and 1 should sync.
        for s in syncs.iter() {
            s.store(0, Ordering::Release);
        }
        let abort = AtomicBool::new(false);
        let scattered = scatter_relation_with_abort(&sched, &keys, &vals, 2, 4, &abort).unwrap();
        assert_eq!(scattered.len(), 2);
        assert_eq!(syncs[0].load(Ordering::Acquire), 1);
        assert_eq!(syncs[1].load(Ordering::Acquire), 1);
        assert_eq!(syncs[2].load(Ordering::Acquire), 0);
        assert_eq!(syncs[3].load(Ordering::Acquire), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn hash_join_low_ndv_skew_consistent_across_hll_threshold() {
        let devs: Vec<_> = (0..4)
            .map(|i| DeviceContext::new(DeviceId(i), 8 * 1024 * 1024, "sm_90"))
            .collect();
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let probe_k = vec![0i64, 1];
        let probe_v = vec![10i64, 20];

        // Below HLL_PARALLEL_THRESHOLD with 2 distinct keys (<= 4 workers) and small
        // broadcast_threshold_bytes -> Broadcast, matching >= HLL_PARALLEL_THRESHOLD.
        let mut build_k: Vec<i64> = (0..(HLL_PARALLEL_THRESHOLD - 1))
            .map(|i| (i % 2) as i64)
            .collect();
        let mut build_v = vec![1i64; build_k.len()];
        let below = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&probe_k, &probe_v),
            16_384,
            1024,
        )
        .unwrap();
        assert_eq!(below.strategy, JoinStrategy::Broadcast);

        build_k.push(0);
        build_v.push(1);
        let at = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&probe_k, &probe_v),
            16_384,
            1024,
        )
        .unwrap();
        assert_eq!(at.strategy, JoinStrategy::Broadcast);

        // With num_workers + 1 distinct keys (5 > 4) below HLL_PARALLEL_THRESHOLD -> PartitionedRadix.
        let non_skew_k: Vec<i64> = (0..256).map(|i| (i % 5) as i64).collect();
        let non_skew_v = vec![1i64; non_skew_k.len()];
        let radix = multi_gpu_hash_join_with_threshold(
            &topo,
            &sched,
            (&non_skew_k, &non_skew_v),
            (&probe_k, &probe_v),
            64,
            1024,
        )
        .unwrap();
        assert_eq!(radix.strategy, JoinStrategy::PartitionedRadix);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn radix_join_sets_abort_on_skewed_oom_and_short_circuits_siblings() {
        let devs: Vec<_> = (0..2)
            .map(|i| DeviceContext::new(DeviceId(i), 1024 * 1024, "sm_90"))
            .collect();
        let mut topo = TopologyMatrix::discover(devs.clone()).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let bk0 = GpuVec::from_slice(&devs[0], &[7i64, 7]).unwrap();
        let bv0 = GpuVec::from_slice(&devs[0], &[1i64, 2]).unwrap();
        let pk0 = GpuVec::from_slice(&devs[0], &[7i64]).unwrap();
        let pv0 = GpuVec::from_slice(&devs[0], &[10i64]).unwrap();
        let bk1 = GpuVec::from_slice(&devs[1], &[9i64]).unwrap();
        let bv1 = GpuVec::from_slice(&devs[1], &[3i64]).unwrap();
        let pk1 = GpuVec::from_slice(&devs[1], &[9i64]).unwrap();
        let pv1 = GpuVec::from_slice(&devs[1], &[20i64]).unwrap();

        let build_parts = vec![vec![
            Some((DeviceId(0), bk0, bv0)),
            Some((DeviceId(1), bk1, bv1)),
        ]];
        let probe_parts = vec![vec![
            Some((DeviceId(0), pk0, pv0)),
            Some((DeviceId(1), pk1, pv1)),
        ]];

        let abort = AtomicBool::new(false);
        let emitted = AtomicUsize::new(MAX_JOIN_OUTPUT_ROWS - 1);
        let err = run_radix_join_parts_with_abort(
            &topo,
            &sched,
            &build_parts,
            &probe_parts,
            &abort,
            &emitted,
        )
        .unwrap_err();
        assert!(matches!(err, BoltError::OutOfMemory { .. }), "got {err:?}");
        assert!(abort.load(Ordering::Acquire), "OOM must signal abort");

        // Pre-set abort short-circuits sibling partitions before peer validation/reads.
        topo.remove_edge(DeviceId(0), DeviceId(1));
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();
        let probe_k = GpuVec::from_slice(&devs[0], &[9i64]).unwrap();
        let probe_v = GpuVec::from_slice(&devs[0], &[20i64]).unwrap();
        let empty_build = vec![vec![None, None]];
        let cross_probe = vec![vec![None, Some((DeviceId(0), probe_k, probe_v))]];
        let pre_aborted = AtomicBool::new(true);
        let rows = run_radix_join_parts_with_abort(
            &topo,
            &sched,
            &empty_build,
            &cross_probe,
            &pre_aborted,
            &AtomicUsize::new(0),
        )
        .unwrap();
        assert!(rows.is_empty());
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn hash_join_broadcast_morsel_rows_one_and_early_abort() {
        let devs = vec![
            DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 64 * 1024 * 1024, "sm_90"),
        ];
        let topo = TopologyMatrix::discover(devs).unwrap();
        let sched = MorselScheduler::from_topology(&topo, StreamPriority::Normal).unwrap();

        let build_k = [1i64, 2, 3];
        let build_v = [10i64, 20, 30];
        let probe_k: Vec<i64> = (0..64).map(|i| (i % 4) + 1).collect();
        let probe_v: Vec<i64> = (0..64).map(|i| i * 100).collect();

        // morsel_rows = 1 exercises the per-worker accumulator path across 64 morsels.
        let mut rows = hash_join_broadcast(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&probe_k, &probe_v),
            1,
            None,
        )
        .unwrap();
        rows.sort();
        let mut expected = Vec::new();
        for (&pk, &pv) in probe_k.iter().zip(&probe_v) {
            if let Some(pos) = build_k.iter().position(|&bk| bk == pk) {
                expected.push(JoinRow {
                    key: pk,
                    build_val: build_v[pos],
                    probe_val: pv,
                });
            }
        }
        expected.sort();
        assert_eq!(rows, expected);

        // Pre-set abort short-circuits before loading build/probing.
        let pre_aborted = AtomicBool::new(true);
        let aborted_rows = hash_join_broadcast_with_abort(
            &topo,
            &sched,
            (&build_k, &build_v),
            (&probe_k, &probe_v),
            1,
            None,
            &pre_aborted,
        )
        .unwrap();
        assert!(aborted_rows.is_empty());
    }
}
