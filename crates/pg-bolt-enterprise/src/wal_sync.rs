// SPDX-License-Identifier: BUSL-1.1

//! WAL delta bitmap sync, compaction, and Read-Your-LSN replica synchronization.

use bolt_core_spi::{BoltError, BoltResult, ExecutionTier, FastHashMap, FastHashSet};
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tracing::debug;

/// PostgreSQL write-ahead log sequence number (`XLogRecPtr`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize,
)]
pub struct Lsn(pub u64);

impl Lsn {
    pub fn as_u64(self) -> u64 {
        self.0
    }
}

/// PostgreSQL physical heap tuple identifier (`ItemPointerData`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Ctid {
    pub block: u32,
    pub offset: u16,
}

impl Ctid {
    pub fn new(block: u32, offset: u16) -> Self {
        Self { block, offset }
    }
}

/// Logical/physical WAL delta operation applied in VRAM without a full heap reload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum WalDeltaOp {
    Insert {
        ctid: Ctid,
        row_id: u64,
        values: Vec<i64>,
    },
    Update {
        old_ctid: Ctid,
        new_ctid: Ctid,
        new_row_id: u64,
        values: Vec<i64>,
    },
    Delete {
        ctid: Ctid,
    },
}

impl WalDeltaOp {
    fn row_id(&self) -> Option<u64> {
        match self {
            Self::Insert { row_id, .. } => Some(*row_id),
            Self::Update { new_row_id, .. } => Some(*new_row_id),
            Self::Delete { .. } => None,
        }
    }
}

type BatchFingerprint = [u8; 32];

/// Deterministic length-prefixed SHA-256 fingerprint over the WAL contents of a batch.
///
/// Leaves `row_id`s out: the replica assigns them, so a redelivered commit may carry new ones.
fn batch_fingerprint(ops: &[WalDeltaOp]) -> BatchFingerprint {
    let mut hasher = Sha256::new();
    hasher.update((ops.len() as u64).to_le_bytes());
    for op in ops {
        match op {
            WalDeltaOp::Insert { ctid, values, .. } => {
                hasher.update(b"I");
                hasher.update(ctid.block.to_le_bytes());
                hasher.update(ctid.offset.to_le_bytes());
                hasher.update((values.len() as u64).to_le_bytes());
                for value in values {
                    hasher.update(value.to_le_bytes());
                }
            }
            WalDeltaOp::Update {
                old_ctid,
                new_ctid,
                values,
                ..
            } => {
                hasher.update(b"U");
                hasher.update(old_ctid.block.to_le_bytes());
                hasher.update(old_ctid.offset.to_le_bytes());
                hasher.update(new_ctid.block.to_le_bytes());
                hasher.update(new_ctid.offset.to_le_bytes());
                hasher.update((values.len() as u64).to_le_bytes());
                for value in values {
                    hasher.update(value.to_le_bytes());
                }
            }
            WalDeltaOp::Delete { ctid } => {
                hasher.update(b"D");
                hasher.update(ctid.block.to_le_bytes());
                hasher.update(ctid.offset.to_le_bytes());
            }
        }
    }
    hasher.finalize().into()
}

/// Exclusive upper bound on dense `row_id`s (`0..MAX_BITMAP_ROW_ID`) permitted in
/// [`DeletionBitmap`] to prevent OOM aborts on sparse IDs.
const MAX_BITMAP_ROW_ID: u64 = 16 * 1024 * 1024;

/// Packed 64-bit deletion bitmap paired with a bijective live `ctid <-> row_id` index.
#[derive(Debug, Clone, Default)]
pub struct DeletionBitmap {
    ctid_to_row: FastHashMap<Ctid, u64>,
    row_to_ctid: FastHashMap<u64, Ctid>,
    words: Vec<u64>,
    deleted_count: u64,
}

impl DeletionBitmap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Map a live `ctid` to its dense `row_id`, enforcing `MAX_BITMAP_ROW_ID` and
    /// rejecting `row_id` aliasing against a different live `ctid`.
    ///
    /// Returns `Ok(true)` if a new mapping was registered, or `Ok(false)` if `(ctid, row_id)`
    /// was already live (idempotent duplicate).
    pub fn register_row(&mut self, ctid: Ctid, row_id: u64) -> BoltResult<bool> {
        if let Some(&existing_ctid) = self.row_to_ctid.get(&row_id) {
            if existing_ctid == ctid {
                return Ok(false);
            }
            return Err(BoltError::Conflict(format!(
                "row_id {row_id} is already live at ctid {existing_ctid:?}; cannot alias to {ctid:?}"
            )));
        }
        if let Some(prev) = self.ctid_to_row.get(&ctid).copied() {
            if prev != row_id {
                self.ensure_word(prev)?;
            }
        }
        self.ensure_word(row_id)?;
        let word_idx = (row_id / 64) as usize;
        let bit_idx = row_id % 64;
        let mask = 1u64 << bit_idx;
        if (self.words[word_idx] & mask) != 0 {
            self.words[word_idx] &= !mask;
            self.deleted_count -= 1;
        }
        if let Some(prev_row_id) = self.ctid_to_row.insert(ctid, row_id) {
            if prev_row_id != row_id {
                self.row_to_ctid.remove(&prev_row_id);
                self.set_deleted_bit(prev_row_id)?;
            }
        }
        self.row_to_ctid.insert(row_id, ctid);
        Ok(true)
    }

    pub fn row_id_for(&self, ctid: Ctid) -> Option<u64> {
        self.ctid_to_row.get(&ctid).copied()
    }

    pub fn ctid_for(&self, row_id: u64) -> Option<Ctid> {
        self.row_to_ctid.get(&row_id).copied()
    }

    /// Set the deleted bit for `row_id` directly, enforcing `MAX_BITMAP_ROW_ID`.
    pub fn mark_deleted_by_row_id(&mut self, row_id: u64) -> BoltResult<()> {
        self.set_deleted_bit(row_id)?;
        if let Some(ctid) = self.row_to_ctid.remove(&row_id) {
            self.ctid_to_row.remove(&ctid);
        }
        Ok(())
    }

    fn set_deleted_bit(&mut self, row_id: u64) -> BoltResult<()> {
        self.ensure_word(row_id)?;
        let word_idx = (row_id / 64) as usize;
        let bit_idx = row_id % 64;
        let mask = 1u64 << bit_idx;
        if (self.words[word_idx] & mask) == 0 {
            self.words[word_idx] |= mask;
            self.deleted_count += 1;
        }
        Ok(())
    }

    /// Look up `ctid`, set its deleted bit, and remove its live mapping only if setting the bit succeeds.
    /// Returns `Ok(true)` if a live mapping existed.
    pub fn mark_deleted_by_ctid(&mut self, ctid: Ctid) -> BoltResult<bool> {
        let Some(&row_id) = self.ctid_to_row.get(&ctid) else {
            return Ok(false);
        };
        self.set_deleted_bit(row_id)?;
        self.ctid_to_row.remove(&ctid);
        self.row_to_ctid.remove(&row_id);
        Ok(true)
    }

    pub fn is_deleted(&self, row_id: u64) -> bool {
        let Ok(word_idx) = usize::try_from(row_id / 64) else {
            return false;
        };
        let bit_idx = row_id % 64;
        self.words
            .get(word_idx)
            .is_some_and(|&w| (w & (1u64 << bit_idx)) != 0)
    }

    pub fn deleted_count(&self) -> u64 {
        self.deleted_count
    }

    pub fn active_mappings(&self) -> usize {
        self.ctid_to_row.len()
    }

    pub fn words(&self) -> &[u64] {
        &self.words
    }

    /// Skip contiguous deleted bits starting at `row_id` using word-level `trailing_ones()`.
    fn skip_deleted_from(&self, mut row_id: u64, cap: u64) -> u64 {
        while row_id < cap {
            let word_idx = (row_id / 64) as usize;
            let Some(&word) = self.words.get(word_idx) else {
                break;
            };
            let bit_idx = (row_id % 64) as u32;
            let shifted = word >> bit_idx;
            let run = shifted.trailing_ones();
            if run == 0 {
                break;
            }
            row_id = row_id.saturating_add(u64::from(run));
        }
        row_id.min(cap)
    }

    pub fn clear(&mut self) {
        self.ctid_to_row.clear();
        self.row_to_ctid.clear();
        self.words.clear();
        self.deleted_count = 0;
    }

    /// Replace all mappings with `ctids[i] -> row_ids[i]`; `row_ids` must be strictly increasing.
    fn rebuild(&mut self, ctids: &[Ctid], row_ids: &[u64]) {
        let len = ctids.len();
        let word_len = row_ids.last().map_or(0, |&id| (id / 64) as usize + 1);
        self.ctid_to_row.clear();
        self.row_to_ctid.clear();
        self.words.clear();
        self.deleted_count = 0;
        if self.ctid_to_row.capacity() > len.saturating_mul(4).max(1024) {
            self.ctid_to_row.shrink_to(len);
            self.row_to_ctid.shrink_to(len);
        }
        if self.words.capacity() > word_len.saturating_mul(4).max(16) {
            self.words.shrink_to(word_len);
        }
        self.ctid_to_row.reserve(len);
        self.row_to_ctid.reserve(len);
        // Compacted rows have no tombstones, so zero-filled words suffice.
        self.words.resize(word_len, 0);
        for (&ctid, &row_id) in ctids.iter().zip(row_ids) {
            self.ctid_to_row.insert(ctid, row_id);
            self.row_to_ctid.insert(row_id, ctid);
        }
    }

    fn ensure_word(&mut self, row_id: u64) -> BoltResult<()> {
        if row_id >= MAX_BITMAP_ROW_ID {
            return Err(BoltError::InvalidArgument(format!(
                "row_id {row_id} reaches or exceeds dense DeletionBitmap cap {MAX_BITMAP_ROW_ID}"
            )));
        }
        let needed = (row_id / 64) as usize + 1;
        if self.words.len() < needed {
            self.words.resize(needed, 0);
        }
        Ok(())
    }
}

/// Stored row entry inside the base column store or delta append buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowEntry {
    pub ctid: Ctid,
    pub row_id: u64,
    pub values: Vec<i64>,
}

/// Contiguous, zero-per-row-allocation snapshot of currently live rows.
///
/// Row `i` spans `&values[offsets[i]..offsets[i + 1]]` with metadata `ctids[i]`
/// and `row_ids[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveRowView {
    values: Vec<i64>,
    offsets: Vec<usize>,
    ctids: Vec<Ctid>,
    row_ids: Vec<u64>,
}

impl LiveRowView {
    fn empty() -> Self {
        Self {
            values: Vec::new(),
            offsets: vec![0],
            ctids: Vec::new(),
            row_ids: Vec::new(),
        }
    }

    /// Number of live rows in this view.
    pub fn len(&self) -> usize {
        self.ctids.len()
    }

    /// Returns `true` if this view contains no live rows.
    pub fn is_empty(&self) -> bool {
        self.ctids.is_empty()
    }

    /// Column values slice for row `idx`, or `None` if out of bounds.
    pub fn row(&self, idx: usize) -> Option<&[i64]> {
        if idx < self.ctids.len() {
            Some(&self.values[self.offsets[idx]..self.offsets[idx + 1]])
        } else {
            None
        }
    }

    /// Physical [`Ctid`] for row `idx`, or `None` if out of bounds.
    pub fn ctid(&self, idx: usize) -> Option<Ctid> {
        self.ctids.get(idx).copied()
    }

    /// Dense `row_id` for row `idx`, or `None` if out of bounds.
    pub fn row_id(&self, idx: usize) -> Option<u64> {
        self.row_ids.get(idx).copied()
    }

    /// Flat contiguous slice of all column values across all live rows.
    pub fn values(&self) -> &[i64] {
        &self.values
    }

    /// Iterate over `(ctid, row_id, values)` for every live row in order.
    pub fn iter(&self) -> impl Iterator<Item = (Ctid, u64, &[i64])> {
        self.ctids
            .iter()
            .zip(&self.row_ids)
            .zip(self.offsets.windows(2))
            .map(|((&ctid, &row_id), w)| (ctid, row_id, &self.values[w[0]..w[1]]))
    }
}

/// Contiguous structure-of-arrays (SoA) row buffer eliminating per-row `Vec<i64>` allocations.
#[derive(Debug, Clone)]
struct RowStore {
    ctids: Vec<Ctid>,
    row_ids: Vec<u64>,
    generations: Vec<u64>,
    values: Vec<i64>,
    /// Prefix-sum value offsets; `offsets.len() == ctids.len() + 1` and row `i` is
    /// `&values[offsets[i]..offsets[i + 1]]`.
    offsets: Vec<usize>,
}

impl Default for RowStore {
    fn default() -> Self {
        Self::new()
    }
}

impl RowStore {
    fn new() -> Self {
        Self {
            ctids: Vec::new(),
            row_ids: Vec::new(),
            generations: Vec::new(),
            values: Vec::new(),
            offsets: vec![0],
        }
    }

    fn with_capacity(row_cap: usize, value_cap: usize) -> Self {
        let mut offsets = Vec::with_capacity(row_cap.saturating_add(1));
        offsets.push(0);
        Self {
            ctids: Vec::with_capacity(row_cap),
            row_ids: Vec::with_capacity(row_cap),
            generations: Vec::with_capacity(row_cap),
            values: Vec::with_capacity(value_cap),
            offsets,
        }
    }

    fn len(&self) -> usize {
        self.ctids.len()
    }

    fn is_empty(&self) -> bool {
        self.ctids.is_empty()
    }

    fn push(&mut self, ctid: Ctid, row_id: u64, generation: u64, values: &[i64]) {
        self.ctids.push(ctid);
        self.row_ids.push(row_id);
        self.generations.push(generation);
        self.values.extend_from_slice(values);
        self.offsets.push(self.values.len());
    }

    fn row_values(&self, idx: usize) -> &[i64] {
        &self.values[self.offsets[idx]..self.offsets[idx + 1]]
    }

    fn is_live(
        &self,
        idx: usize,
        deletions: &DeletionBitmap,
        live_generations: &LiveRowIndex,
    ) -> bool {
        let row_id = self.row_ids[idx];
        !deletions.is_deleted(row_id)
            && deletions.row_id_for(self.ctids[idx]) == Some(row_id)
            && live_generations.get(row_id).map(|m| m.generation) == Some(self.generations[idx])
    }
}

/// Exclusive upper bound for dense `Vec` indexing in [`LiveRowIndex`]; larger sparse
/// `row_id`s spill into the overflow `HashMap` so memory stays bounded.
const DENSE_GEN_CAP: usize = 1 << 18;

#[derive(Debug, Clone, Default)]
struct LiveRowIndex {
    dense: Vec<Option<LiveRowMeta>>,
    sparse: FastHashMap<u64, LiveRowMeta>,
    len: usize,
}

impl LiveRowIndex {
    fn with_capacity(cap: usize) -> Self {
        Self {
            dense: Vec::with_capacity(cap.min(DENSE_GEN_CAP)),
            sparse: FastHashMap::default(),
            len: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, row_id: u64) -> Option<&LiveRowMeta> {
        if let Ok(idx) = usize::try_from(row_id) {
            if idx < DENSE_GEN_CAP {
                return self.dense.get(idx)?.as_ref();
            }
        }
        self.sparse.get(&row_id)
    }

    #[inline]
    fn insert(&mut self, row_id: u64, meta: LiveRowMeta) {
        if let Ok(idx) = usize::try_from(row_id) {
            if idx < DENSE_GEN_CAP {
                if idx >= self.dense.len() {
                    self.dense.resize(idx + 1, None);
                }
                if self.dense[idx].replace(meta).is_none() {
                    self.len += 1;
                }
                return;
            }
        }
        if self.sparse.insert(row_id, meta).is_none() {
            self.len += 1;
        }
    }

    #[inline]
    fn remove(&mut self, row_id: u64) {
        if let Ok(idx) = usize::try_from(row_id) {
            if idx < DENSE_GEN_CAP {
                if let Some(slot) = self.dense.get_mut(idx) {
                    if slot.take().is_some() {
                        self.len -= 1;
                    }
                }
                return;
            }
        }
        if self.sparse.remove(&row_id).is_some() {
            self.len -= 1;
        }
    }

    fn reset_for_compacted(&mut self, max_rows: usize) {
        self.dense.clear();
        self.sparse.clear();
        self.len = 0;
        let dense_cap = max_rows.min(DENSE_GEN_CAP);
        if self.dense.capacity() > dense_cap.saturating_mul(4).max(1024) {
            self.dense.shrink_to(dense_cap);
        }
        if self.sparse.capacity() > 1024 {
            self.sparse.shrink_to(0);
        }
        if dense_cap > 0 {
            self.dense.reserve(dense_cap);
        }
    }
}

#[derive(Debug, Default)]
struct ValidateScratch {
    ctid_overrides: FastHashMap<Ctid, Option<u64>>,
    row_overrides: FastHashMap<u64, Option<Ctid>>,
    value_overrides: FastHashMap<u64, Option<usize>>,
}

impl ValidateScratch {
    fn prepare(&mut self, cap: usize) {
        self.ctid_overrides.clear();
        self.row_overrides.clear();
        self.value_overrides.clear();
        self.ctid_overrides.reserve(cap);
        self.row_overrides.reserve(cap);
        self.value_overrides.reserve(cap);
    }

    fn shrink_excess(&mut self, cap: usize) {
        let keep = cap.max(4096);
        if self.ctid_overrides.capacity() > keep {
            self.ctid_overrides.clear();
            self.ctid_overrides.shrink_to(cap);
        }
        if self.row_overrides.capacity() > keep {
            self.row_overrides.clear();
            self.row_overrides.shrink_to(cap);
        }
        if self.value_overrides.capacity() > keep {
            self.value_overrides.clear();
            self.value_overrides.shrink_to(cap);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct LiveRowMeta {
    generation: u64,
    in_delta: bool,
    idx: usize,
}

#[derive(Debug)]
struct LsnState {
    replayed_lsn: Lsn,
}

#[derive(Debug)]
struct TailerData {
    /// Fingerprint of the non-empty batch applied at `replayed_lsn`; `None` when an empty
    /// batch or a snapshot set that LSN.
    replayed_batch: Option<BatchFingerprint>,
    schema_width: Option<usize>,
    base_rows: RowStore,
    delta_buffer: RowStore,
    deletions: DeletionBitmap,
    live_generations: LiveRowIndex,
    validate_scratch: ValidateScratch,
    next_generation: u64,
    next_row_id: u64,
    /// Ids handed out by `allocate_row_id` whose batch has not been applied or released yet.
    reserved_row_ids: FastHashSet<u64>,
    full_reloads: u64,
    applied_ops: u64,
    compactions: u64,
}

impl TailerData {
    fn alloc_generation(&mut self) -> BoltResult<u64> {
        let next = checked_next_generation(self.next_generation)?;
        self.next_generation = next;
        Ok(next)
    }

    fn release_applied_row_ids(&mut self, ops: &[WalDeltaOp]) {
        if self.reserved_row_ids.is_empty() {
            return;
        }
        for row_id in ops.iter().filter_map(WalDeltaOp::row_id) {
            self.reserved_row_ids.remove(&row_id);
        }
    }

    fn rewind_free_next_row_id(&mut self) {
        while let Some(prev) = self.next_row_id.checked_sub(1) {
            if self.deletions.is_deleted(prev)
                || self.deletions.ctid_for(prev).is_some()
                || self.reserved_row_ids.contains(&prev)
            {
                break;
            }
            self.next_row_id = prev;
        }
    }

    fn for_each_live_row<F: FnMut(Ctid, u64, &[i64])>(&self, mut f: F) {
        let total = self.base_rows.len().saturating_add(self.delta_buffer.len());
        let all_live = self.live_generations.len() == total;
        for store in [&self.base_rows, &self.delta_buffer] {
            for idx in 0..store.len() {
                if all_live || store.is_live(idx, &self.deletions, &self.live_generations) {
                    f(store.ctids[idx], store.row_ids[idx], store.row_values(idx));
                }
            }
        }
    }
}

struct SnapshotState {
    rows: RowStore,
    deletions: DeletionBitmap,
    live_generations: LiveRowIndex,
    next_generation: u64,
    next_row_id: u64,
}

fn check_compact_row_id_bound(
    live_count: usize,
    reserved: &FastHashSet<u64>,
    cap: u64,
) -> BoltResult<u64> {
    let live = u64::try_from(live_count).unwrap_or(u64::MAX);
    let end = if reserved.is_empty() {
        live
    } else {
        let mut sorted: Vec<u64> = reserved.iter().copied().filter(|&id| id < cap).collect();
        sorted.sort_unstable();
        let mut cursor = live;
        for r in sorted {
            if r < cursor {
                cursor = cursor.saturating_add(1);
            } else {
                break;
            }
        }
        cursor
    };
    if end > cap {
        return Err(BoltError::InvalidArgument(format!(
            "compaction requires row_id {} reaching or exceeding dense DeletionBitmap cap {cap}",
            end - 1
        )));
    }
    Ok(end)
}

fn checked_next_generation(current: u64) -> BoltResult<u64> {
    current
        .checked_add(1)
        .ok_or_else(|| BoltError::Internal("row generation exhausted".to_string()))
}

fn validate_row_id_bound(row_id: u64) -> BoltResult<()> {
    if row_id >= MAX_BITMAP_ROW_ID {
        return Err(BoltError::InvalidArgument(format!(
            "row_id {row_id} reaches or exceeds dense DeletionBitmap cap {MAX_BITMAP_ROW_ID}"
        )));
    }
    Ok(())
}

fn validate_row_width(expected: Option<usize>, values: &[i64], row_id: u64) -> BoltResult<()> {
    if let Some(cols) = expected {
        if values.len() != cols {
            return Err(BoltError::InvalidArgument(format!(
                "schema width mismatch for row_id {row_id}: expected {cols} columns, got {}",
                values.len()
            )));
        }
    }
    Ok(())
}

fn build_snapshot_state(
    base_rows: Vec<(Ctid, u64, Vec<i64>)>,
    schema_width: Option<usize>,
    start_generation: u64,
) -> BoltResult<SnapshotState> {
    let mut deletions = DeletionBitmap::new();
    let mut live_generations = LiveRowIndex::with_capacity(base_rows.len());
    let mut next_generation = start_generation;
    let mut next_row_id = 0u64;
    let value_cap = base_rows.iter().fold(0usize, |acc, (_, _, values)| {
        acc.saturating_add(values.len())
    });
    let mut rows = RowStore::with_capacity(base_rows.len(), value_cap);
    for (ctid, row_id, values) in base_rows {
        validate_row_width(schema_width, &values, row_id)?;
        if let Some(prev_row_id) = deletions.row_id_for(ctid) {
            if prev_row_id != row_id {
                return Err(BoltError::Conflict(format!(
                    "conflicting duplicate snapshot row for {ctid:?}: row_id {prev_row_id} vs {row_id}"
                )));
            }
        }
        if deletions.register_row(ctid, row_id)? {
            next_generation = checked_next_generation(next_generation)?;
            next_row_id = next_row_id.max(row_id.saturating_add(1));
            let idx = rows.len();
            live_generations.insert(
                row_id,
                LiveRowMeta {
                    generation: next_generation,
                    in_delta: false,
                    idx,
                },
            );
            rows.push(ctid, row_id, next_generation, &values);
        } else if let Some(meta) = live_generations.get(row_id) {
            if rows.row_values(meta.idx) != values.as_slice() {
                return Err(BoltError::Conflict(format!(
                    "conflicting duplicate snapshot row for ({ctid:?}, row_id={row_id})"
                )));
            }
        }
    }
    Ok(SnapshotState {
        rows,
        deletions,
        live_generations,
        next_generation,
        next_row_id,
    })
}

/// Streaming read-replica WAL tailer applying MVCC delta vectors in VRAM
/// and enforcing Read-Your-LSN consistency with CPU fallback on timeout.
///
/// ```
/// use pg_bolt_enterprise::{Ctid, Lsn, ReplicaWalTailer, WalDeltaOp};
///
/// let tailer = ReplicaWalTailer::new(Lsn(1), vec![])
///     .unwrap()
///     .with_schema_width(2);
/// tailer
///     .apply_deltas(
///         Lsn(2),
///         &[WalDeltaOp::Insert {
///             ctid: Ctid::new(0, 1),
///             row_id: 0,
///             values: vec![10, 20],
///         }],
///     )
///     .unwrap();
/// assert_eq!(tailer.replayed_lsn(), Lsn(2));
/// assert_eq!(tailer.compact().unwrap(), 1);
/// assert_eq!(tailer.live_rows()[0].values, vec![10, 20]);
/// ```
///
/// Lock ordering invariant: always acquire `data` before `lsn`. Never acquire `data`
/// while holding `lsn` (`replayed_lsn` and `wait_for_lsn` touch only `lsn`).
#[derive(Debug)]
pub struct ReplicaWalTailer {
    data: RwLock<TailerData>,
    lsn: Mutex<LsnState>,
    lsn_cv: Condvar,
}

impl ReplicaWalTailer {
    pub fn new(initial_lsn: Lsn, base_rows: Vec<(Ctid, u64, Vec<i64>)>) -> BoltResult<Self> {
        let snap = build_snapshot_state(base_rows, None, 0)?;
        Ok(Self {
            data: RwLock::new(TailerData {
                replayed_batch: None,
                schema_width: None,
                base_rows: snap.rows,
                delta_buffer: RowStore::new(),
                deletions: snap.deletions,
                live_generations: snap.live_generations,
                validate_scratch: ValidateScratch::default(),
                next_generation: snap.next_generation,
                next_row_id: snap.next_row_id,
                reserved_row_ids: FastHashSet::default(),
                full_reloads: 0,
                applied_ops: 0,
                compactions: 0,
            }),
            lsn: Mutex::new(LsnState {
                replayed_lsn: initial_lsn,
            }),
            lsn_cv: Condvar::new(),
        })
    }

    /// Configure a fixed column width enforced on subsequent [`load_snapshot`](Self::load_snapshot)
    /// and [`apply_deltas`](Self::apply_deltas) calls before mutating state or advancing `replayed_lsn`.
    ///
    /// Does not retroactively validate pre-loaded `base_rows`; use
    /// [`try_with_schema_width`](Self::try_with_schema_width) to validate existing live rows as well.
    pub fn with_schema_width(mut self, cols: usize) -> Self {
        self.data.get_mut().schema_width = Some(cols);
        self
    }

    /// Validate all currently live rows against `cols` and configure it as the fixed schema width.
    pub fn try_with_schema_width(mut self, cols: usize) -> BoltResult<Self> {
        let data = self.data.get_mut();
        for store in [&data.base_rows, &data.delta_buffer] {
            for idx in 0..store.len() {
                if store.is_live(idx, &data.deletions, &data.live_generations) {
                    validate_row_width(Some(cols), store.row_values(idx), store.row_ids[idx])?;
                }
            }
        }
        data.schema_width = Some(cols);
        Ok(self)
    }

    /// Atomically replace base and delta state with a full snapshot at `lsn`.
    ///
    /// Validates `lsn`, configured schema width, `row_id` bounds/aliasing, and
    /// generation headroom before mutating state or advancing `replayed_lsn`.
    ///
    /// The next non-empty batch at `lsn` is applied on top of the snapshot, even if a batch
    /// was already applied at that LSN before.
    pub fn load_snapshot(&self, lsn: Lsn, base_rows: Vec<(Ctid, u64, Vec<i64>)>) -> BoltResult<()> {
        let evicted = {
            let mut data = self.data.write();
            let current_lsn = self.lsn.lock().replayed_lsn;
            if lsn < current_lsn {
                return Err(BoltError::InvalidArgument(format!(
                    "WAL LSN regression: current {:?}, received {:?}",
                    current_lsn, lsn
                )));
            }
            let snap = build_snapshot_state(base_rows, data.schema_width, data.next_generation)?;
            data.replayed_batch = None;
            let old_base = std::mem::replace(&mut data.base_rows, snap.rows);
            let old_delta = std::mem::take(&mut data.delta_buffer);
            let old_deletions = std::mem::replace(&mut data.deletions, snap.deletions);
            let old_live_generations =
                std::mem::replace(&mut data.live_generations, snap.live_generations);
            let TailerData {
                reserved_row_ids,
                deletions,
                ..
            } = &mut *data;
            reserved_row_ids.retain(|&id| deletions.ctid_for(id).is_none());
            data.next_generation = snap.next_generation;
            data.next_row_id = snap.next_row_id;
            data.full_reloads = data.full_reloads.saturating_add(1);
            // Publish new LSN while holding data.write() so waiters observe the committed snapshot.
            self.lsn.lock().replayed_lsn = lsn;
            debug!(
                lsn = lsn.0,
                rows = data.base_rows.len(),
                "loaded WAL snapshot"
            );
            (old_base, old_delta, old_deletions, old_live_generations)
        };
        self.lsn_cv.notify_all();
        drop(evicted);
        Ok(())
    }

    pub fn replayed_lsn(&self) -> Lsn {
        self.lsn.lock().replayed_lsn
    }

    pub fn full_reloads(&self) -> u64 {
        self.data.read().full_reloads
    }

    pub fn applied_ops(&self) -> u64 {
        self.data.read().applied_ops
    }

    pub fn compactions(&self) -> u64 {
        self.data.read().compactions
    }

    pub fn base_len(&self) -> usize {
        self.data.read().base_rows.len()
    }

    pub fn delta_len(&self) -> usize {
        self.data.read().delta_buffer.len()
    }

    pub fn deletion_bitmap_words(&self) -> Vec<u64> {
        self.data.read().deletions.words().to_vec()
    }

    pub fn is_row_deleted(&self, row_id: u64) -> bool {
        self.data.read().deletions.is_deleted(row_id)
    }

    pub fn row_id_for_ctid(&self, ctid: Ctid) -> Option<u64> {
        self.data.read().deletions.row_id_for(ctid)
    }

    /// Apply incremental WAL delta ops at `lsn` without triggering a full reload.
    ///
    /// Each LSN takes one non-empty batch, so a commit must arrive whole:
    /// - Repeating the last batch at its LSN is a no-op. `row_id`s are not compared, so a
    ///   redelivered commit may carry newly allocated ones; the first ones stay in effect.
    /// - A different batch at that LSN returns [`BoltError::Conflict`].
    /// - An LSN below [`replayed_lsn`](Self::replayed_lsn) returns
    ///   [`BoltError::InvalidArgument`], even for a repeat.
    ///
    /// A failed batch changes nothing and may be retried, corrected or not, at the same LSN.
    pub fn apply_deltas(&self, lsn: Lsn, ops: &[WalDeltaOp]) -> BoltResult<()> {
        // Unlocked monotonic pre-check avoids hashing stale batches before acquiring data.write().
        let pre_lsn = self.lsn.lock().replayed_lsn;
        if lsn < pre_lsn {
            return Err(BoltError::InvalidArgument(format!(
                "WAL LSN regression: current {:?}, received {:?}",
                pre_lsn, lsn
            )));
        }
        let fingerprint = (!ops.is_empty()).then(|| batch_fingerprint(ops));
        {
            let mut data = self.data.write();
            let current_lsn = self.lsn.lock().replayed_lsn;
            if lsn < current_lsn {
                return Err(BoltError::InvalidArgument(format!(
                    "WAL LSN regression: current {:?}, received {:?}",
                    current_lsn, lsn
                )));
            }
            if ops.is_empty() {
                if lsn == current_lsn {
                    return Ok(());
                }
                data.replayed_batch = None;
                self.lsn.lock().replayed_lsn = lsn;
                debug!(lsn = lsn.0, ops = 0, "applied empty WAL delta batch");
            } else {
                if lsn == current_lsn && data.replayed_batch.is_some() {
                    if data.replayed_batch != fingerprint {
                        return Err(BoltError::Conflict(format!(
                            "a different WAL batch was already applied at {lsn:?}; one batch per LSN is required"
                        )));
                    }
                    data.release_applied_row_ids(ops);
                    data.rewind_free_next_row_id();
                    return Ok(());
                }
                // Pre-validate every op in the batch (bounds, schema width, row_id aliasing,
                // duplicate value mismatch, generation headroom) before mutating state so a
                // mid-batch error never leaves partial WAL deltas applied.
                validate_delta_batch(&mut data, ops)?;
                let mut applied: u64 = 0;
                for op in ops {
                    match op {
                        WalDeltaOp::Insert {
                            ctid,
                            row_id,
                            values,
                        } => {
                            let prev = data.deletions.row_id_for(*ctid);
                            if data.deletions.register_row(*ctid, *row_id)? {
                                if let Some(prev_row_id) = prev.filter(|&p| p != *row_id) {
                                    data.live_generations.remove(prev_row_id);
                                }
                                let generation = data.alloc_generation()?;
                                data.next_row_id = data.next_row_id.max(row_id.saturating_add(1));
                                let idx = data.delta_buffer.len();
                                data.live_generations.insert(
                                    *row_id,
                                    LiveRowMeta {
                                        generation,
                                        in_delta: true,
                                        idx,
                                    },
                                );
                                data.delta_buffer.push(*ctid, *row_id, generation, values);
                                applied += 1;
                            }
                        }
                        WalDeltaOp::Update {
                            old_ctid,
                            new_ctid,
                            new_row_id,
                            values,
                        } => {
                            let old_row = data.deletions.row_id_for(*old_ctid);
                            let deleted = data.deletions.mark_deleted_by_ctid(*old_ctid)?;
                            if let Some(old_row_id) = old_row {
                                data.live_generations.remove(old_row_id);
                            }
                            let prev = data.deletions.row_id_for(*new_ctid);
                            let registered = data.deletions.register_row(*new_ctid, *new_row_id)?;
                            if registered {
                                if let Some(prev_row_id) = prev.filter(|&p| p != *new_row_id) {
                                    data.live_generations.remove(prev_row_id);
                                }
                                let generation = data.alloc_generation()?;
                                data.next_row_id =
                                    data.next_row_id.max(new_row_id.saturating_add(1));
                                let idx = data.delta_buffer.len();
                                data.live_generations.insert(
                                    *new_row_id,
                                    LiveRowMeta {
                                        generation,
                                        in_delta: true,
                                        idx,
                                    },
                                );
                                data.delta_buffer
                                    .push(*new_ctid, *new_row_id, generation, values);
                            }
                            if deleted || registered {
                                applied += 1;
                            }
                        }
                        WalDeltaOp::Delete { ctid } => {
                            if let Some(old_row_id) = data.deletions.row_id_for(*ctid) {
                                data.deletions.mark_deleted_by_ctid(*ctid)?;
                                data.live_generations.remove(old_row_id);
                                applied += 1;
                            }
                        }
                    }
                }
                data.replayed_batch = fingerprint;
                data.release_applied_row_ids(ops);
                data.applied_ops = data.applied_ops.saturating_add(applied);
                // Publish new LSN while holding data.write() so waiters observe all applied ops.
                self.lsn.lock().replayed_lsn = lsn;
                debug!(lsn = lsn.0, ops = applied, "applied WAL delta batch");
            }
        }
        self.lsn_cv.notify_all();
        Ok(())
    }

    /// Merge live rows from the delta append buffer into the base rows and
    /// repack `row_id`s from `0` up, leaving out ids that [`allocate_row_id`](Self::allocate_row_id)
    /// handed out and no batch has used yet. Never performs a full reload.
    ///
    /// Fails cleanly without mutating state or dropping tombstones if live rows plus
    /// reserved IDs would push `next_row_id` past `MAX_BITMAP_ROW_ID` (assigning a
    /// `row_id >= MAX_BITMAP_ROW_ID`).
    pub fn compact(&self) -> BoltResult<usize> {
        self.compact_with_cap(MAX_BITMAP_ROW_ID)
    }

    fn compact_with_cap(&self, max_row_id: u64) -> BoltResult<usize> {
        let (live_count, old_base, old_delta) = {
            let mut data = self.data.write();
            let live_hint = data.live_generations.len();
            check_compact_row_id_bound(live_hint, &data.reserved_row_ids, max_row_id)?;
            let total_rows = data.base_rows.len().saturating_add(data.delta_buffer.len());
            let total_values = data
                .base_rows
                .values
                .len()
                .saturating_add(data.delta_buffer.values.len());
            let value_hint = if live_hint == 0 || total_rows == 0 {
                0
            } else if live_hint == total_rows {
                total_values
            } else {
                (total_values / total_rows).saturating_mul(live_hint)
            };
            let mut compacted = RowStore::with_capacity(live_hint, value_hint);
            let old_base = std::mem::take(&mut data.base_rows);
            let old_delta = std::mem::take(&mut data.delta_buffer);
            let mut next_row_id = 0u64;

            let all_live = live_hint == total_rows;
            for store in [&old_base, &old_delta] {
                for idx in 0..store.len() {
                    if all_live || store.is_live(idx, &data.deletions, &data.live_generations) {
                        while data.reserved_row_ids.contains(&next_row_id) {
                            next_row_id += 1;
                        }
                        compacted.push(
                            store.ctids[idx],
                            next_row_id,
                            store.generations[idx],
                            store.row_values(idx),
                        );
                        next_row_id += 1;
                    }
                }
            }

            data.deletions.rebuild(&compacted.ctids, &compacted.row_ids);
            data.live_generations.reset_for_compacted(compacted.len());
            data.validate_scratch.shrink_excess(compacted.len());
            for (idx, (&row_id, &generation)) in compacted
                .row_ids
                .iter()
                .zip(&compacted.generations)
                .enumerate()
            {
                data.live_generations.insert(
                    row_id,
                    LiveRowMeta {
                        generation,
                        in_delta: false,
                        idx,
                    },
                );
            }

            let live_count = compacted.len();
            data.base_rows = compacted;
            data.next_row_id = next_row_id;
            data.compactions = data.compactions.saturating_add(1);
            (live_count, old_base, old_delta)
        };
        drop((old_base, old_delta));
        Ok(live_count)
    }

    /// Release unused row IDs previously returned by [`allocate_row_id`](Self::allocate_row_id)
    /// (for example, when a caller abandons a batch).
    ///
    /// Safe and idempotent: IDs that are already live/committed or not reserved are ignored.
    pub fn release_row_ids(&self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let mut data = self.data.write();
        if data.reserved_row_ids.is_empty() {
            return;
        }
        for &id in ids {
            let row_id = u64::from(id);
            if data.deletions.ctid_for(row_id).is_none() {
                data.reserved_row_ids.remove(&row_id);
            }
        }
        data.rewind_free_next_row_id();
    }

    /// Returns `true` when the delta append buffer or tombstone ratio warrants calling [`compact`](Self::compact).
    ///
    /// Note: a finite negative `max_tombstone_ratio` triggers compaction whenever any tombstone is present;
    /// non-finite values (`NaN`, `±inf`) disable the tombstone-ratio trigger.
    pub fn should_compact(&self, max_delta_ops: usize, max_tombstone_ratio: f64) -> bool {
        let data = self.data.read();
        if !data.delta_buffer.is_empty() && data.delta_buffer.len() >= max_delta_ops {
            return true;
        }
        if data.next_row_id >= MAX_BITMAP_ROW_ID
            && (data.live_generations.len() as u64)
                .saturating_add(data.reserved_row_ids.len() as u64)
                < MAX_BITMAP_ROW_ID
        {
            return true;
        }
        let deleted = data.deletions.deleted_count() as usize;
        if deleted == 0 || !max_tombstone_ratio.is_finite() {
            return false;
        }
        let total = data.live_generations.len().saturating_add(deleted);
        total > 0 && (deleted as f64 / total as f64) >= max_tombstone_ratio
    }

    /// Allocates the next unused row ID strictly below `MAX_BITMAP_ROW_ID`, failing cleanly if
    /// the row-ID space is exhausted until [`compact`](Self::compact) runs.
    ///
    /// The ID stays reserved, across compactions and snapshots, until a batch using it succeeds
    /// or [`release_row_ids`](Self::release_row_ids) releases it.
    ///
    /// Note: scans linearly from `next_row_id` over contiguous occupied/deleted slots
    /// (bounded by `MAX_BITMAP_ROW_ID`).
    pub fn allocate_row_id(&self) -> BoltResult<u32> {
        let mut data = self.data.write();
        let mut candidate = data.next_row_id;
        while candidate < MAX_BITMAP_ROW_ID {
            let skipped = data
                .deletions
                .skip_deleted_from(candidate, MAX_BITMAP_ROW_ID);
            if skipped != candidate {
                candidate = skipped;
                continue;
            }
            if data.deletions.ctid_for(candidate).is_some()
                || data.reserved_row_ids.contains(&candidate)
            {
                candidate = candidate.saturating_add(1);
                continue;
            }
            break;
        }
        if candidate >= MAX_BITMAP_ROW_ID {
            return Err(BoltError::Conflict(format!(
                "WAL row_id space exhausted at cap {MAX_BITMAP_ROW_ID}; compact required"
            )));
        }
        let allocated = u32::try_from(candidate)
            .map_err(|_| BoltError::Conflict("WAL row_id exceeds u32::MAX".to_string()))?;
        data.next_row_id = candidate + 1;
        data.reserved_row_ids.insert(candidate);
        Ok(allocated)
    }

    /// Visit all currently visible rows in place without cloning row vectors.
    ///
    /// A read lock is held for the duration of `f`; callers must not call back
    /// into mutating methods on `self` from inside the callback.
    pub fn for_each_live_row<F: FnMut(Ctid, u64, &[i64])>(&self, f: F) {
        let data = self.data.read();
        data.for_each_live_row(f);
    }

    /// Return all currently visible rows in column-major order for uniform-width tables.
    ///
    /// Returns an empty `Vec` when there are no live rows or when every live row has 0 columns.
    /// Returns [`BoltError::InvalidArgument`] if live rows have inconsistent column counts.
    pub fn live_columns(&self) -> BoltResult<Vec<Vec<i64>>> {
        let data = self.data.read();
        let row_count = data.live_generations.len();
        if row_count == 0 {
            return Ok(Vec::new());
        }
        let mut width: Option<usize> = None;
        let mut cols: Vec<Vec<i64>> = Vec::new();
        let all_live = row_count == data.base_rows.len().saturating_add(data.delta_buffer.len());
        for store in [&data.base_rows, &data.delta_buffer] {
            for idx in 0..store.len() {
                if !all_live && !store.is_live(idx, &data.deletions, &data.live_generations) {
                    continue;
                }
                let values = store.row_values(idx);
                match width {
                    None => {
                        width = Some(values.len());
                        cols = (0..values.len())
                            .map(|_| Vec::with_capacity(row_count))
                            .collect();
                    }
                    Some(expected) if values.len() != expected => {
                        return Err(BoltError::InvalidArgument(format!(
                            "inconsistent column count for live row_id {}: expected {expected}, got {}",
                            store.row_ids[idx],
                            values.len()
                        )));
                    }
                    Some(_) => {}
                }
                for (col, &val) in cols.iter_mut().zip(values.iter()) {
                    col.push(val);
                }
            }
        }
        Ok(cols)
    }

    /// Return all currently visible rows (`base_rows ∪ delta_buffer` filtered
    /// by `NOT deletion_bitmap[row_id]` and current row generation).
    pub fn live_rows(&self) -> Vec<RowEntry> {
        let data = self.data.read();
        let mut rows = Vec::with_capacity(data.live_generations.len());
        data.for_each_live_row(|ctid, row_id, values| {
            rows.push(RowEntry {
                ctid,
                row_id,
                values: values.to_vec(),
            });
        });
        rows
    }

    /// Return all currently visible rows in a contiguous [`LiveRowView`] without
    /// allocating a separate `Vec<i64>` per row.
    ///
    /// Fast-paths when all stored rows are live by cloning the flat `RowStore`
    /// buffers directly without per-row bitmap or generation lookups.
    pub fn live_rows_flat(&self) -> LiveRowView {
        let data = self.data.read();
        let live_count = data.live_generations.len();
        if live_count == 0 {
            return LiveRowView::empty();
        }
        let base_len = data.base_rows.len();
        let delta_len = data.delta_buffer.len();
        let total_rows = base_len.saturating_add(delta_len);

        if live_count == total_rows {
            if delta_len == 0 {
                return LiveRowView {
                    values: data.base_rows.values.clone(),
                    offsets: data.base_rows.offsets.clone(),
                    ctids: data.base_rows.ctids.clone(),
                    row_ids: data.base_rows.row_ids.clone(),
                };
            }
            if base_len == 0 {
                return LiveRowView {
                    values: data.delta_buffer.values.clone(),
                    offsets: data.delta_buffer.offsets.clone(),
                    ctids: data.delta_buffer.ctids.clone(),
                    row_ids: data.delta_buffer.row_ids.clone(),
                };
            }
            let base_val_len = data.base_rows.values.len();
            let total_values = base_val_len.saturating_add(data.delta_buffer.values.len());
            let mut values = Vec::with_capacity(total_values);
            values.extend_from_slice(&data.base_rows.values);
            values.extend_from_slice(&data.delta_buffer.values);

            let mut ctids = Vec::with_capacity(total_rows);
            ctids.extend_from_slice(&data.base_rows.ctids);
            ctids.extend_from_slice(&data.delta_buffer.ctids);

            let mut row_ids = Vec::with_capacity(total_rows);
            row_ids.extend_from_slice(&data.base_rows.row_ids);
            row_ids.extend_from_slice(&data.delta_buffer.row_ids);

            let mut offsets = Vec::with_capacity(total_rows.saturating_add(1));
            offsets.extend_from_slice(&data.base_rows.offsets);
            for &off in &data.delta_buffer.offsets[1..] {
                offsets.push(base_val_len + off);
            }

            return LiveRowView {
                values,
                offsets,
                ctids,
                row_ids,
            };
        }

        let total_values = data
            .base_rows
            .values
            .len()
            .saturating_add(data.delta_buffer.values.len());
        let value_hint = total_values
            .checked_div(total_rows)
            .unwrap_or(0)
            .saturating_mul(live_count);
        let mut values = Vec::with_capacity(value_hint);
        let mut offsets = Vec::with_capacity(live_count.saturating_add(1));
        offsets.push(0);
        let mut ctids = Vec::with_capacity(live_count);
        let mut row_ids = Vec::with_capacity(live_count);

        data.for_each_live_row(|ctid, row_id, row_values| {
            ctids.push(ctid);
            row_ids.push(row_id);
            values.extend_from_slice(row_values);
            offsets.push(values.len());
        });

        LiveRowView {
            values,
            offsets,
            ctids,
            row_ids,
        }
    }

    /// Block until `replayed_lsn >= target_lsn` or `timeout` expires.
    ///
    /// Returns [`ExecutionTier::Gpu`] when caught up and falls back to
    /// [`ExecutionTier::Host`] if the replica sync timeout elapses.
    pub fn wait_for_lsn(&self, target_lsn: Lsn, timeout: Duration) -> BoltResult<ExecutionTier> {
        let mut lsn = self.lsn.lock();
        if lsn.replayed_lsn >= target_lsn {
            return Ok(ExecutionTier::Gpu);
        }
        if timeout.is_zero() {
            return Ok(ExecutionTier::Host);
        }
        let Some(deadline) = Instant::now().checked_add(timeout) else {
            // Unbounded wait requested; wait until LSN advances.
            while lsn.replayed_lsn < target_lsn {
                self.lsn_cv.wait(&mut lsn);
            }
            return Ok(ExecutionTier::Gpu);
        };
        loop {
            let wait = self.lsn_cv.wait_until(&mut lsn, deadline);
            if lsn.replayed_lsn >= target_lsn {
                return Ok(ExecutionTier::Gpu);
            }
            if wait.timed_out() {
                return Ok(ExecutionTier::Host);
            }
        }
    }
}

fn validate_single_op<'a>(
    deletions: &DeletionBitmap,
    schema_width: Option<usize>,
    current_gen: u64,
    lookup_values: impl Fn(u64) -> Option<&'a [i64]>,
    op: &WalDeltaOp,
) -> BoltResult<()> {
    match op {
        WalDeltaOp::Delete { .. } => Ok(()),
        WalDeltaOp::Insert {
            ctid,
            row_id,
            values,
        } => {
            validate_row_width(schema_width, values, *row_id)?;
            validate_row_id_bound(*row_id)?;
            if let Some(existing_ctid) = deletions.ctid_for(*row_id) {
                if existing_ctid != *ctid {
                    return Err(BoltError::Conflict(format!(
                        "row_id {row_id} is already live at ctid {existing_ctid:?}; cannot alias to {ctid:?}"
                    )));
                }
                if lookup_values(*row_id) != Some(values.as_slice()) {
                    return Err(BoltError::Conflict(format!(
                        "row_id {row_id} is already live at ctid {ctid:?} with different values"
                    )));
                }
                return Ok(());
            }
            checked_next_generation(current_gen)?;
            Ok(())
        }
        WalDeltaOp::Update {
            old_ctid,
            new_ctid,
            new_row_id,
            values,
        } => {
            validate_row_width(schema_width, values, *new_row_id)?;
            validate_row_id_bound(*new_row_id)?;
            if let Some(existing_ctid) = deletions.ctid_for(*new_row_id) {
                if existing_ctid != *old_ctid {
                    if deletions.row_id_for(*old_ctid).is_some() || existing_ctid != *new_ctid {
                        return Err(BoltError::Conflict(format!(
                            "row_id {new_row_id} is already live at ctid {existing_ctid:?}; cannot alias to {new_ctid:?}"
                        )));
                    }
                    if lookup_values(*new_row_id) != Some(values.as_slice()) {
                        return Err(BoltError::Conflict(format!(
                            "row_id {new_row_id} is already live at ctid {new_ctid:?} with different values"
                        )));
                    }
                }
            }
            let will_register = deletions.ctid_for(*new_row_id) != Some(*new_ctid)
                || deletions.row_id_for(*old_ctid) == Some(*new_row_id);
            if will_register {
                checked_next_generation(current_gen)?;
            }
            Ok(())
        }
    }
}

fn validate_delta_batch(data: &mut TailerData, ops: &[WalDeltaOp]) -> BoltResult<()> {
    let TailerData {
        deletions,
        schema_width,
        next_generation,
        live_generations,
        base_rows,
        delta_buffer,
        validate_scratch,
        ..
    } = data;
    let base_rows = &*base_rows;
    let delta_buffer = &*delta_buffer;
    let live_generations = &*live_generations;
    let lookup_live_values = |row_id: u64| -> Option<&[i64]> {
        let meta = live_generations.get(row_id)?;
        let store = if meta.in_delta {
            delta_buffer
        } else {
            base_rows
        };
        Some(store.row_values(meta.idx))
    };
    validate_delta_batch_inner(
        deletions,
        *schema_width,
        *next_generation,
        lookup_live_values,
        validate_scratch,
        ops,
    )
}

fn op_values(op: &WalDeltaOp) -> Option<&[i64]> {
    match op {
        WalDeltaOp::Insert { values, .. } | WalDeltaOp::Update { values, .. } => {
            Some(values.as_slice())
        }
        WalDeltaOp::Delete { .. } => None,
    }
}

fn validate_delta_batch_inner<'a>(
    deletions: &DeletionBitmap,
    schema_width: Option<usize>,
    current_gen: u64,
    lookup_live_values: impl Fn(u64) -> Option<&'a [i64]>,
    scratch: &mut ValidateScratch,
    ops: &[WalDeltaOp],
) -> BoltResult<()> {
    match ops {
        [] => return Ok(()),
        [op] => {
            return validate_single_op(deletions, schema_width, current_gen, lookup_live_values, op)
        }
        _ => {}
    }

    scratch.prepare(ops.len());
    let ctid_overrides = &mut scratch.ctid_overrides;
    let row_overrides = &mut scratch.row_overrides;
    let value_overrides = &mut scratch.value_overrides;
    let mut next_gen = current_gen;

    let lookup_ctid = |c: Ctid, co: &FastHashMap<Ctid, Option<u64>>| -> Option<u64> {
        co.get(&c)
            .copied()
            .unwrap_or_else(|| deletions.row_id_for(c))
    };
    let lookup_row = |r: u64, ro: &FastHashMap<u64, Option<Ctid>>| -> Option<Ctid> {
        ro.get(&r).copied().unwrap_or_else(|| deletions.ctid_for(r))
    };
    let values_match = |r: u64, vo: &FastHashMap<u64, Option<usize>>, expected: &[i64]| -> bool {
        match vo.get(&r) {
            Some(&Some(idx)) => op_values(&ops[idx]) == Some(expected),
            Some(&None) => false,
            None => lookup_live_values(r) == Some(expected),
        }
    };

    for (op_idx, op) in ops.iter().enumerate() {
        match op {
            WalDeltaOp::Delete { ctid } => {
                if let Some(old_row) = lookup_ctid(*ctid, ctid_overrides) {
                    ctid_overrides.insert(*ctid, None);
                    row_overrides.insert(old_row, None);
                    value_overrides.insert(old_row, None);
                }
            }
            WalDeltaOp::Insert {
                ctid,
                row_id,
                values,
            } => {
                validate_row_width(schema_width, values, *row_id)?;
                validate_row_id_bound(*row_id)?;
                if let Some(existing_ctid) = lookup_row(*row_id, row_overrides) {
                    if existing_ctid != *ctid {
                        return Err(BoltError::Conflict(format!(
                            "row_id {row_id} is already live at ctid {existing_ctid:?}; cannot alias to {ctid:?}"
                        )));
                    }
                    if !values_match(*row_id, value_overrides, values.as_slice()) {
                        return Err(BoltError::Conflict(format!(
                            "row_id {row_id} is already live at ctid {ctid:?} with different values"
                        )));
                    }
                    continue;
                }
                next_gen = checked_next_generation(next_gen)?;
                if let Some(prev_row) = lookup_ctid(*ctid, ctid_overrides) {
                    row_overrides.insert(prev_row, None);
                    value_overrides.insert(prev_row, None);
                }
                ctid_overrides.insert(*ctid, Some(*row_id));
                row_overrides.insert(*row_id, Some(*ctid));
                value_overrides.insert(*row_id, Some(op_idx));
            }
            WalDeltaOp::Update {
                old_ctid,
                new_ctid,
                new_row_id,
                values,
            } => {
                validate_row_width(schema_width, values, *new_row_id)?;
                validate_row_id_bound(*new_row_id)?;
                let old_row = lookup_ctid(*old_ctid, ctid_overrides);
                let old_was_live = old_row.is_some();
                if let Some(old_row) = old_row {
                    ctid_overrides.insert(*old_ctid, None);
                    row_overrides.insert(old_row, None);
                    value_overrides.insert(old_row, None);
                }
                if let Some(existing_ctid) = lookup_row(*new_row_id, row_overrides) {
                    if existing_ctid != *new_ctid || old_was_live {
                        return Err(BoltError::Conflict(format!(
                            "row_id {new_row_id} is already live at ctid {existing_ctid:?}; cannot alias to {new_ctid:?}"
                        )));
                    }
                    if !values_match(*new_row_id, value_overrides, values.as_slice()) {
                        return Err(BoltError::Conflict(format!(
                            "row_id {new_row_id} is already live at ctid {new_ctid:?} with different values"
                        )));
                    }
                    continue;
                }
                next_gen = checked_next_generation(next_gen)?;
                if let Some(prev_row) = lookup_ctid(*new_ctid, ctid_overrides) {
                    row_overrides.insert(prev_row, None);
                    value_overrides.insert(prev_row, None);
                }
                ctid_overrides.insert(*new_ctid, Some(*new_row_id));
                row_overrides.insert(*new_row_id, Some(*new_ctid));
                value_overrides.insert(*new_row_id, Some(op_idx));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_ids_used_by_a_batch_are_free_again_after_compaction() {
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![]).expect("init");
        let ops: Vec<_> = (0..4u16)
            .map(|i| WalDeltaOp::Insert {
                ctid: Ctid::new(0, i + 1),
                row_id: u64::from(tailer.allocate_row_id().unwrap()),
                values: vec![1],
            })
            .collect();
        tailer.apply_deltas(Lsn(2), &ops).unwrap();
        let deletes: Vec<_> = (1..4u16)
            .map(|i| WalDeltaOp::Delete {
                ctid: Ctid::new(0, i),
            })
            .collect();
        tailer.apply_deltas(Lsn(3), &deletes).unwrap();
        assert_eq!(tailer.compact().unwrap(), 1);
        assert_eq!(tailer.allocate_row_id().unwrap(), 1);
    }

    #[test]
    fn should_compact_signals_on_delta_and_tombstone_thresholds() {
        let tailer = ReplicaWalTailer::new(
            Lsn(1),
            vec![
                (Ctid::new(0, 1), 0, vec![10]),
                (Ctid::new(0, 2), 1, vec![20]),
                (Ctid::new(0, 3), 2, vec![30]),
                (Ctid::new(0, 4), 3, vec![40]),
            ],
        )
        .expect("init");

        assert!(!tailer.should_compact(2, 0.5));

        // 1 delta op below max_delta_ops=2 -> false.
        let r4 = tailer.allocate_row_id().unwrap();
        assert_eq!(r4, 4);
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 5),
                    row_id: u64::from(r4),
                    values: vec![50],
                }],
            )
            .unwrap();
        assert!(!tailer.should_compact(2, 0.5));

        // 2 delta ops hits max_delta_ops=2 -> true.
        let r5 = tailer.allocate_row_id().unwrap();
        assert_eq!(r5, 5);
        tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 6),
                    row_id: u64::from(r5),
                    values: vec![60],
                }],
            )
            .unwrap();
        assert!(tailer.should_compact(2, 0.5));

        // Compact clears delta buffer and repacks row IDs.
        assert_eq!(tailer.compact().unwrap(), 6);
        assert!(!tailer.should_compact(2, 0.5));

        // Deleting 3 of 6 rows hits tombstone ratio 0.5 -> true.
        tailer
            .apply_deltas(
                Lsn(4),
                &[
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 1),
                    },
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 2),
                    },
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 3),
                    },
                ],
            )
            .unwrap();
        assert!(tailer.should_compact(100, 0.5));
        assert!(!tailer.should_compact(100, 0.75));
        // Non-finite thresholds disable the tombstone-ratio trigger; finite negatives trigger on any tombstone.
        assert!(!tailer.should_compact(100, f64::NEG_INFINITY));
        assert!(!tailer.should_compact(100, f64::INFINITY));
        assert!(!tailer.should_compact(100, f64::NAN));
        assert!(tailer.should_compact(100, -0.1));
    }

    #[test]
    fn allocate_row_id_is_monotonic_collision_free_and_fails_when_exhausted() {
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 2, vec![1])]).unwrap();

        // Starts above highest existing base row_id (2 -> 3).
        let id0 = tailer.allocate_row_id().unwrap();
        let id1 = tailer.allocate_row_id().unwrap();
        assert_eq!(id0, 3);
        assert_eq!(id1, 4);

        // Manually inserted higher row_id advances allocator past it so no collisions occur.
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 2),
                    row_id: 10,
                    values: vec![2],
                }],
            )
            .unwrap();
        assert_eq!(tailer.allocate_row_id().unwrap(), 11);

        // Compact repacks 2 live rows into 0..2, so allocator resumes at 2.
        assert_eq!(tailer.compact().unwrap(), 2);
        assert_eq!(tailer.allocate_row_id().unwrap(), 2);

        // Exhaustion at MAX_BITMAP_ROW_ID fails cleanly.
        tailer.data.write().next_row_id = MAX_BITMAP_ROW_ID;
        let err = tailer
            .allocate_row_id()
            .expect_err("must fail when row_id space exhausted");
        assert!(matches!(err, BoltError::Conflict(_)));
    }

    #[test]
    fn max_bitmap_row_id_exclusive_boundary_is_consistent() {
        let mut bitmap = DeletionBitmap::new();
        let err = bitmap
            .register_row(Ctid::new(0, 1), MAX_BITMAP_ROW_ID)
            .expect_err("row_id == MAX_BITMAP_ROW_ID must be rejected");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        let err_del = bitmap
            .mark_deleted_by_row_id(MAX_BITMAP_ROW_ID)
            .expect_err("mark_deleted_by_row_id(MAX_BITMAP_ROW_ID) must be rejected");
        assert!(matches!(err_del, BoltError::InvalidArgument(_)));

        let tailer = ReplicaWalTailer::new(Lsn(1), vec![]).expect("init");
        let err_ins = tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 1),
                    row_id: MAX_BITMAP_ROW_ID,
                    values: vec![1],
                }],
            )
            .expect_err("insert at MAX_BITMAP_ROW_ID must be rejected");
        assert!(matches!(err_ins, BoltError::InvalidArgument(_)));

        // Last valid ID (MAX_BITMAP_ROW_ID - 1) is accepted by both allocate_row_id and apply_deltas.
        tailer.data.write().next_row_id = MAX_BITMAP_ROW_ID - 1;
        let last = tailer
            .allocate_row_id()
            .expect("MAX_BITMAP_ROW_ID - 1 allowed");
        assert_eq!(u64::from(last), MAX_BITMAP_ROW_ID - 1);
        assert!(tailer.allocate_row_id().is_err());
        tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 2),
                    row_id: u64::from(last),
                    values: vec![42],
                }],
            )
            .expect("insert at MAX_BITMAP_ROW_ID - 1 allowed");
        assert_eq!(
            tailer.row_id_for_ctid(Ctid::new(0, 2)),
            Some(MAX_BITMAP_ROW_ID - 1)
        );
    }

    #[test]
    fn single_op_fast_path_validates_insert_update_delete_and_duplicate_row_id() {
        let tailer = ReplicaWalTailer::new(
            Lsn(1),
            vec![
                (Ctid::new(0, 1), 0, vec![10]),
                (Ctid::new(0, 2), 1, vec![20]),
            ],
        )
        .unwrap();

        // Single-op Insert succeeds.
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 3),
                    row_id: 2,
                    values: vec![30],
                }],
            )
            .unwrap();
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 3)), Some(2));

        // Duplicate row_id at a different ctid is rejected without mutating LSN.
        let dup_err = tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 4),
                    row_id: 2,
                    values: vec![99],
                }],
            )
            .expect_err("duplicate live row_id must fail");
        assert!(matches!(dup_err, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(2));

        // Single-op Update rejecting aliasing another live row_id.
        let alias_err = tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(0, 5),
                    new_row_id: 1,
                    values: vec![11],
                }],
            )
            .expect_err("update aliasing another live row_id must fail");
        assert!(matches!(alias_err, BoltError::Conflict(_)));

        // Single-op Update reusing old_ctid's own row_id succeeds.
        tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(0, 5),
                    new_row_id: 0,
                    values: vec![15],
                }],
            )
            .unwrap();
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 1)), None);
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 5)), Some(0));

        // Single-op Delete succeeds.
        tailer
            .apply_deltas(
                Lsn(4),
                &[WalDeltaOp::Delete {
                    ctid: Ctid::new(0, 2),
                }],
            )
            .unwrap();
        assert!(tailer.is_row_deleted(1));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 2)), None);
    }

    #[test]
    fn for_each_live_row_reflects_load_deltas_and_compaction() {
        let tailer = ReplicaWalTailer::new(
            Lsn(10),
            vec![
                (Ctid::new(0, 1), 0, vec![1, 10]),
                (Ctid::new(0, 2), 1, vec![2, 20]),
                (Ctid::new(0, 3), 2, vec![3, 30]),
            ],
        )
        .unwrap();

        let collect = |t: &ReplicaWalTailer| {
            let mut out = Vec::new();
            t.for_each_live_row(|ctid, row_id, vals| {
                out.push((ctid, row_id, vals.to_vec()));
            });
            out
        };

        assert_eq!(
            collect(&tailer),
            vec![
                (Ctid::new(0, 1), 0, vec![1, 10]),
                (Ctid::new(0, 2), 1, vec![2, 20]),
                (Ctid::new(0, 3), 2, vec![3, 30]),
            ]
        );

        tailer
            .apply_deltas(
                Lsn(11),
                &[
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(1, 1),
                        row_id: 3,
                        values: vec![4, 40],
                    },
                    WalDeltaOp::Update {
                        old_ctid: Ctid::new(0, 2),
                        new_ctid: Ctid::new(1, 2),
                        new_row_id: 4,
                        values: vec![2, 200],
                    },
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 1),
                    },
                ],
            )
            .unwrap();

        assert_eq!(
            collect(&tailer),
            vec![
                (Ctid::new(0, 3), 2, vec![3, 30]),
                (Ctid::new(1, 1), 3, vec![4, 40]),
                (Ctid::new(1, 2), 4, vec![2, 200]),
            ]
        );

        // Zero-allocation slice inspection: sum columns directly without cloning Vec<i64>.
        let mut col0_sum = 0i64;
        let mut col1_sum = 0i64;
        let mut count = 0usize;
        tailer.for_each_live_row(|_, _, vals| {
            col0_sum += vals[0];
            col1_sum += vals[1];
            count += 1;
        });
        assert_eq!((count, col0_sum, col1_sum), (3, 9, 270));

        assert_eq!(tailer.compact().unwrap(), 3);
        assert_eq!(tailer.base_len(), 3);
        assert_eq!(tailer.delta_len(), 0);
        assert_eq!(
            collect(&tailer),
            vec![
                (Ctid::new(0, 3), 0, vec![3, 30]),
                (Ctid::new(1, 1), 1, vec![4, 40]),
                (Ctid::new(1, 2), 2, vec![2, 200]),
            ]
        );
    }

    #[test]
    fn live_columns_handles_uniform_empty_zero_width_and_ragged_rows() {
        // Empty table.
        let empty = ReplicaWalTailer::new(Lsn(1), vec![]).unwrap();
        assert_eq!(empty.live_columns().unwrap(), Vec::<Vec<i64>>::new());

        // Zero-column live rows.
        let zero_col = ReplicaWalTailer::new(
            Lsn(1),
            vec![(Ctid::new(0, 1), 0, vec![]), (Ctid::new(0, 2), 1, vec![])],
        )
        .unwrap();
        assert_eq!(zero_col.live_columns().unwrap(), Vec::<Vec<i64>>::new());

        // Multi-column uniform table through deltas and compaction.
        let tailer = ReplicaWalTailer::new(
            Lsn(1),
            vec![
                (Ctid::new(0, 1), 0, vec![1, 10, 100]),
                (Ctid::new(0, 2), 1, vec![2, 20, 200]),
                (Ctid::new(0, 3), 2, vec![3, 30, 300]),
            ],
        )
        .unwrap();
        assert_eq!(
            tailer.live_columns().unwrap(),
            vec![vec![1, 2, 3], vec![10, 20, 30], vec![100, 200, 300]]
        );

        tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 1),
                    },
                    WalDeltaOp::Update {
                        old_ctid: Ctid::new(0, 2),
                        new_ctid: Ctid::new(1, 1),
                        new_row_id: 3,
                        values: vec![2, 22, 222],
                    },
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(1, 2),
                        row_id: 4,
                        values: vec![4, 40, 400],
                    },
                ],
            )
            .unwrap();
        let expected = vec![vec![3, 2, 4], vec![30, 22, 40], vec![300, 222, 400]];
        assert_eq!(tailer.live_columns().unwrap(), expected);

        assert_eq!(tailer.compact().unwrap(), 3);
        assert_eq!(tailer.live_columns().unwrap(), expected);

        // Ragged live row is rejected with InvalidArgument.
        tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(2, 1),
                    row_id: 5,
                    values: vec![9, 99],
                }],
            )
            .unwrap();
        let err = tailer
            .live_columns()
            .expect_err("ragged live rows must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        // Deleting the ragged row restores uniform live_columns.
        tailer
            .apply_deltas(
                Lsn(4),
                &[WalDeltaOp::Delete {
                    ctid: Ctid::new(2, 1),
                }],
            )
            .unwrap();
        assert_eq!(tailer.live_columns().unwrap(), expected);

        // Deleting every row yields empty Vec.
        tailer
            .apply_deltas(
                Lsn(5),
                &[
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(0, 3),
                    },
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(1, 1),
                    },
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(1, 2),
                    },
                ],
            )
            .unwrap();
        assert_eq!(tailer.live_columns().unwrap(), Vec::<Vec<i64>>::new());

        // Mixing 0-column and non-empty live row is also rejected.
        let mixed = ReplicaWalTailer::new(
            Lsn(1),
            vec![(Ctid::new(0, 1), 0, vec![]), (Ctid::new(0, 2), 1, vec![7])],
        )
        .unwrap();
        assert!(matches!(
            mixed.live_columns(),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn bulk_10k_rows_update_delete_compact_soa_integrity() {
        const N: usize = 10_000;
        let tailer = ReplicaWalTailer::new(Lsn(0), vec![]).unwrap();

        let inserts: Vec<WalDeltaOp> = (0..N)
            .map(|i| WalDeltaOp::Insert {
                ctid: Ctid::new((i / 256) as u32, (i % 256) as u16),
                row_id: i as u64,
                values: vec![i as i64, (i * 3) as i64, -(i as i64)],
            })
            .collect();
        tailer.apply_deltas(Lsn(1), &inserts).unwrap();
        assert_eq!(tailer.delta_len(), N);

        // Delete every 4th row (i % 4 == 0); update every row with i % 4 == 1.
        let mut ops = Vec::with_capacity(N / 2);
        let mut next_rid = N as u64;
        for i in 0..N {
            let old_ctid = Ctid::new((i / 256) as u32, (i % 256) as u16);
            if i % 4 == 0 {
                ops.push(WalDeltaOp::Delete { ctid: old_ctid });
            } else if i % 4 == 1 {
                let new_ctid = Ctid::new(100 + (i / 256) as u32, (i % 256) as u16);
                ops.push(WalDeltaOp::Update {
                    old_ctid,
                    new_ctid,
                    new_row_id: next_rid,
                    values: vec![i as i64, (i * 3) as i64 + 10, -(i as i64) - 1],
                });
                next_rid += 1;
            }
        }
        tailer.apply_deltas(Lsn(2), &ops).unwrap();

        let expected_live = N - N / 4;
        let verify = |t: &ReplicaWalTailer, check_dense_ids: bool| {
            let mut seen = 0usize;
            let mut sum0 = 0i64;
            let mut sum1 = 0i64;
            let mut sum2 = 0i64;
            t.for_each_live_row(|_, row_id, vals| {
                assert_eq!(vals.len(), 3);
                if check_dense_ids {
                    assert_eq!(row_id, seen as u64);
                }
                sum0 += vals[0];
                sum1 += vals[1];
                sum2 += vals[2];
                seen += 1;
            });
            assert_eq!(seen, expected_live);

            let cols = t.live_columns().unwrap();
            assert_eq!(cols.len(), 3);
            assert_eq!(cols[0].len(), expected_live);
            assert_eq!(cols[1].len(), expected_live);
            assert_eq!(cols[2].len(), expected_live);
            assert_eq!(cols[0].iter().sum::<i64>(), sum0);
            assert_eq!(cols[1].iter().sum::<i64>(), sum1);
            assert_eq!(cols[2].iter().sum::<i64>(), sum2);
            (sum0, sum1, sum2)
        };

        let before = verify(&tailer, false);
        assert_eq!(tailer.compact().unwrap(), expected_live);
        assert_eq!(tailer.base_len(), expected_live);
        assert_eq!(tailer.delta_len(), 0);

        // Verify SoA buffer layout invariants directly after compaction.
        {
            let data = tailer.data.read();
            assert_eq!(data.base_rows.len(), expected_live);
            assert_eq!(data.base_rows.offsets.len(), expected_live + 1);
            assert_eq!(data.base_rows.values.len(), expected_live * 3);
            assert_eq!(data.delta_buffer.len(), 0);
            assert_eq!(data.delta_buffer.offsets, vec![0]);
            assert!(data.delta_buffer.values.is_empty());
        }

        let after = verify(&tailer, true);
        assert_eq!(after, before);
        assert_eq!(tailer.live_rows().len(), expected_live);

        // Exact analytical check against input distribution.
        let mut exp_s0 = 0i64;
        let mut exp_s1 = 0i64;
        let mut exp_s2 = 0i64;
        for i in 0..N {
            match i % 4 {
                0 => {}
                1 => {
                    exp_s0 += i as i64;
                    exp_s1 += (i * 3) as i64 + 10;
                    exp_s2 += -(i as i64) - 1;
                }
                _ => {
                    exp_s0 += i as i64;
                    exp_s1 += (i * 3) as i64;
                    exp_s2 += -(i as i64);
                }
            }
        }
        assert_eq!(after, (exp_s0, exp_s1, exp_s2));
    }

    #[test]
    fn update_rejects_aliasing_different_live_ctid_and_row_id() {
        let c1 = Ctid::new(0, 1);
        let c2 = Ctid::new(0, 2);
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![10]), (c2, 1, vec![20])])
            .expect("init");

        // Single-op Update from live c1 onto live (c2, row_id 1) must fail instead of
        // deleting c1 and silently dropping the new values.
        let err = tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Update {
                    old_ctid: c1,
                    new_ctid: c2,
                    new_row_id: 1,
                    values: vec![999],
                }],
            )
            .expect_err("must reject aliasing a different live row");
        assert!(matches!(err, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.row_id_for_ctid(c1), Some(0));
        assert_eq!(tailer.row_id_for_ctid(c2), Some(1));

        // Same bug in multi-op batch must also fail atomically without applying earlier ops.
        let c3 = Ctid::new(0, 3);
        let batch_err = tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Insert {
                        ctid: c3,
                        row_id: 2,
                        values: vec![30],
                    },
                    WalDeltaOp::Update {
                        old_ctid: c1,
                        new_ctid: c2,
                        new_row_id: 1,
                        values: vec![999],
                    },
                ],
            )
            .expect_err("multi-op batch must reject aliasing a different live row");
        assert!(matches!(batch_err, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.row_id_for_ctid(c3), None);

        // Deleting c2 first in the same batch makes reusing (c2, row_id 1) valid.
        tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Delete { ctid: c2 },
                    WalDeltaOp::Update {
                        old_ctid: c1,
                        new_ctid: c2,
                        new_row_id: 1,
                        values: vec![999],
                    },
                ],
            )
            .expect("delete then update into freed (c2, row_id 1) succeeds");
        let live = tailer.live_rows();
        assert_eq!(live.len(), 1);
        assert_eq!(live[0].ctid, c2);
        assert_eq!(live[0].values, vec![999]);

        // Replaying the same Update after c1 is no longer live remains an idempotent no-op.
        tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Update {
                    old_ctid: c1,
                    new_ctid: c2,
                    new_row_id: 1,
                    values: vec![999],
                }],
            )
            .expect("idempotent replay when old_ctid is gone");
        assert_eq!(tailer.live_rows().len(), 1);
        assert_eq!(tailer.live_rows()[0].values, vec![999]);
    }

    #[test]
    fn schema_width_validates_snapshot_and_deltas_atomically() {
        let tailer = ReplicaWalTailer::new(Lsn(10), vec![])
            .expect("init")
            .with_schema_width(2);

        // Valid 2-column snapshot succeeds.
        tailer
            .load_snapshot(
                Lsn(15),
                vec![
                    (Ctid::new(0, 1), 0, vec![1, 10]),
                    (Ctid::new(0, 2), 1, vec![2, 20]),
                ],
            )
            .expect("valid snapshot width");
        assert_eq!(tailer.replayed_lsn(), Lsn(15));
        assert_eq!(tailer.base_len(), 2);
        assert_eq!(tailer.full_reloads(), 1);

        // Ragged snapshot is rejected without mutating rows, LSN, or reload counter.
        let snap_err = tailer
            .load_snapshot(
                Lsn(20),
                vec![
                    (Ctid::new(0, 3), 0, vec![3, 30]),
                    (Ctid::new(0, 4), 1, vec![4]),
                ],
            )
            .expect_err("ragged snapshot must fail");
        assert!(matches!(snap_err, BoltError::InvalidArgument(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(15));
        assert_eq!(tailer.full_reloads(), 1);
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 1)), Some(0));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 3)), None);

        // Valid 2-column delta succeeds.
        tailer
            .apply_deltas(
                Lsn(16),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 3),
                    row_id: 2,
                    values: vec![3, 30],
                }],
            )
            .expect("valid delta width");
        assert_eq!(tailer.replayed_lsn(), Lsn(16));

        // Single-op ragged delta fails leaving replayed_lsn and state unchanged.
        let single_err = tailer
            .apply_deltas(
                Lsn(17),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 4),
                    row_id: 3,
                    values: vec![4, 40, 400],
                }],
            )
            .expect_err("ragged single-op delta must fail");
        assert!(matches!(single_err, BoltError::InvalidArgument(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(16));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 4)), None);

        // Multi-op batch with a ragged Update after a valid Insert fails atomically.
        let batch_err = tailer
            .apply_deltas(
                Lsn(18),
                &[
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(0, 4),
                        row_id: 3,
                        values: vec![4, 40],
                    },
                    WalDeltaOp::Update {
                        old_ctid: Ctid::new(0, 1),
                        new_ctid: Ctid::new(1, 1),
                        new_row_id: 4,
                        values: vec![1],
                    },
                ],
            )
            .expect_err("ragged multi-op delta must fail");
        assert!(matches!(batch_err, BoltError::InvalidArgument(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(16));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 4)), None);
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 1)), Some(0));
    }

    #[test]
    fn alloc_generation_exhaustion_returns_internal_error() {
        let c1 = Ctid::new(0, 1);
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![10])]).expect("init");
        tailer.data.write().next_generation = u64::MAX;

        // Direct allocator check.
        let direct_err = tailer
            .data
            .write()
            .alloc_generation()
            .expect_err("u64::MAX must fail");
        assert!(matches!(
            direct_err,
            BoltError::Internal(ref msg) if msg == "row generation exhausted"
        ));

        // Insert fails atomically without mutating deletions or replayed_lsn.
        let c2 = Ctid::new(0, 2);
        let ins_err = tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: c2,
                    row_id: 1,
                    values: vec![20],
                }],
            )
            .expect_err("insert must fail when generation exhausted");
        assert!(matches!(
            ins_err,
            BoltError::Internal(ref msg) if msg == "row generation exhausted"
        ));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.row_id_for_ctid(c2), None);

        // Update fails atomically without deleting c1 or advancing replayed_lsn.
        let upd_err = tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Update {
                    old_ctid: c1,
                    new_ctid: c2,
                    new_row_id: 1,
                    values: vec![20],
                }],
            )
            .expect_err("update must fail when generation exhausted");
        assert!(matches!(
            upd_err,
            BoltError::Internal(ref msg) if msg == "row generation exhausted"
        ));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.row_id_for_ctid(c1), Some(0));
        assert_eq!(tailer.row_id_for_ctid(c2), None);

        // load_snapshot fails cleanly without mutating state.
        let snap_err = tailer
            .load_snapshot(Lsn(3), vec![(c2, 0, vec![30])])
            .expect_err("snapshot must fail when generation exhausted");
        assert!(matches!(
            snap_err,
            BoltError::Internal(ref msg) if msg == "row generation exhausted"
        ));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.row_id_for_ctid(c1), Some(0));

        // Idempotent duplicate Insert and Delete still succeed at u64::MAX.
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: c1,
                    row_id: 0,
                    values: vec![10],
                }],
            )
            .expect("duplicate insert allocates no generation");
        tailer
            .apply_deltas(Lsn(3), &[WalDeltaOp::Delete { ctid: c1 }])
            .expect("delete allocates no generation");
        assert!(tailer.is_row_deleted(0));
    }

    fn assert_flat_matches_live_rows(tailer: &ReplicaWalTailer) {
        let expected = tailer.live_rows();
        let flat = tailer.live_rows_flat();
        assert_eq!(flat.len(), expected.len());
        assert_eq!(flat.is_empty(), expected.is_empty());
        assert_eq!(flat.row(expected.len()), None);
        assert_eq!(flat.ctid(expected.len()), None);
        assert_eq!(flat.row_id(expected.len()), None);

        let expected_values: Vec<i64> = expected
            .iter()
            .flat_map(|r| r.values.iter().copied())
            .collect();
        assert_eq!(flat.values(), expected_values.as_slice());

        for (idx, exp) in expected.iter().enumerate() {
            assert_eq!(flat.ctid(idx), Some(exp.ctid));
            assert_eq!(flat.row_id(idx), Some(exp.row_id));
            assert_eq!(flat.row(idx), Some(exp.values.as_slice()));
        }

        let iterated: Vec<RowEntry> = flat
            .iter()
            .map(|(ctid, row_id, values)| RowEntry {
                ctid,
                row_id,
                values: values.to_vec(),
            })
            .collect();
        assert_eq!(iterated, expected);
    }

    #[test]
    fn live_rows_flat_matches_live_rows_across_empty_uncompacted_and_compacted() {
        // 1. Empty tailer.
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![]).expect("init empty");
        assert_flat_matches_live_rows(&tailer);

        // 2. Delta-only pure inserts (base empty, zero deletes fast-path).
        tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(0, 1),
                        row_id: 0,
                        values: vec![1, 2, 3],
                    },
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(0, 2),
                        row_id: 1,
                        values: vec![],
                    },
                ],
            )
            .expect("delta-only inserts");
        assert_flat_matches_live_rows(&tailer);

        // 3. Base-only snapshot (delta empty, zero deletes fast-path).
        tailer
            .load_snapshot(
                Lsn(5),
                vec![
                    (Ctid::new(1, 1), 0, vec![10, 20]),
                    (Ctid::new(1, 2), 1, vec![30, 40]),
                    (Ctid::new(1, 3), 2, vec![50, 60]),
                ],
            )
            .expect("snapshot");
        assert_flat_matches_live_rows(&tailer);

        // 4. Base + delta pure inserts (both non-empty, zero deletes fast-path).
        tailer
            .apply_deltas(
                Lsn(6),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 4),
                    row_id: 3,
                    values: vec![70, 80],
                }],
            )
            .expect("pure insert");
        assert_flat_matches_live_rows(&tailer);

        // 5. Uncompacted with tombstones and updates (filtered path).
        tailer
            .apply_deltas(
                Lsn(7),
                &[
                    WalDeltaOp::Delete {
                        ctid: Ctid::new(1, 2),
                    },
                    WalDeltaOp::Update {
                        old_ctid: Ctid::new(1, 1),
                        new_ctid: Ctid::new(2, 1),
                        new_row_id: 4,
                        values: vec![11, 22],
                    },
                ],
            )
            .expect("delete + update");
        assert_flat_matches_live_rows(&tailer);

        // 6. Stale generation with zero deleted bits (row_id 0 and 1 re-inserted at new ctids).
        tailer
            .apply_deltas(
                Lsn(8),
                &[
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(3, 1),
                        row_id: 0,
                        values: vec![100, 200],
                    },
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(3, 2),
                        row_id: 1,
                        values: vec![300, 400],
                    },
                ],
            )
            .expect("reuse previously deleted row_ids");
        assert_eq!(tailer.data.read().deletions.deleted_count(), 0);
        assert_flat_matches_live_rows(&tailer);

        // 7. Compacted state (base-only fast-path again).
        let compacted = tailer.compact().unwrap();
        assert_eq!(compacted, 5);
        assert_flat_matches_live_rows(&tailer);
    }

    #[test]
    fn single_op_and_multi_op_validation_match_on_boundary_inputs() {
        let mut deletions = DeletionBitmap::new();
        deletions.register_row(Ctid::new(0, 1), 0).unwrap();
        deletions.register_row(Ctid::new(0, 2), 1).unwrap();
        let noop_delete = WalDeltaOp::Delete {
            ctid: Ctid::new(999, 1),
        };

        let cases = [
            // (schema_width, current_gen, op)
            (
                Some(1),
                10,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 1),
                    row_id: MAX_BITMAP_ROW_ID - 1,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 1),
                    row_id: MAX_BITMAP_ROW_ID,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 1),
                    row_id: u64::MAX,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(1, 2),
                    new_row_id: MAX_BITMAP_ROW_ID - 1,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(1, 2),
                    new_row_id: MAX_BITMAP_ROW_ID,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(1, 2),
                    new_row_id: u64::MAX,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 3),
                    row_id: 1,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(0, 2),
                    new_row_id: 1,
                    values: vec![1],
                },
            ),
            (
                Some(2),
                10,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 4),
                    row_id: 5,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                u64::MAX,
                WalDeltaOp::Insert {
                    ctid: Ctid::new(1, 5),
                    row_id: 6,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                u64::MAX,
                WalDeltaOp::Update {
                    old_ctid: Ctid::new(0, 1),
                    new_ctid: Ctid::new(1, 6),
                    new_row_id: 7,
                    values: vec![1],
                },
            ),
            (
                Some(1),
                10,
                WalDeltaOp::Delete {
                    ctid: Ctid::new(0, 2),
                },
            ),
        ];

        for (width, cur_gen, op) in cases {
            let single = validate_single_op(&deletions, width, cur_gen, |_| None, &op)
                .map_err(|e| (std::mem::discriminant(&e), e.to_string()));
            let multi = validate_delta_batch_inner(
                &deletions,
                width,
                cur_gen,
                |_| None,
                &mut ValidateScratch::default(),
                &[op, noop_delete.clone()],
            )
            .map_err(|e| (std::mem::discriminant(&e), e.to_string()));
            assert_eq!(single, multi);
        }
    }

    #[test]
    fn apply_deltas_empty_at_current_lsn_does_not_spuriously_wake_waiters() {
        use std::sync::Arc;

        let tailer = Arc::new(ReplicaWalTailer::new(Lsn(10), vec![]).expect("tailer"));
        let ready = Arc::new(std::sync::Barrier::new(2));
        let t_wait = Arc::clone(&tailer);
        let r_wait = Arc::clone(&ready);
        let waiter = std::thread::spawn(move || {
            let mut guard = t_wait.lsn.lock();
            r_wait.wait();
            t_wait
                .lsn_cv
                .wait_for(&mut guard, Duration::from_millis(120))
                .timed_out()
        });

        ready.wait();
        // Give waiter a moment to enter `wait_for` after releasing `state` lock.
        std::thread::sleep(Duration::from_millis(20));
        tailer
            .apply_deltas(Lsn(10), &[])
            .expect("empty at current lsn");

        assert!(
            waiter.join().expect("waiter join"),
            "empty apply_deltas at current LSN must not wake waiters"
        );
    }

    #[test]
    fn update_onto_live_ctid_and_same_batch_evicted_row_id_reuse() {
        let c1 = Ctid::new(0, 1);
        let c2 = Ctid::new(0, 2);
        let c3 = Ctid::new(0, 3);
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![10]), (c2, 1, vec![20])])
            .expect("init");

        // Failing op after Update + evicted row_id reuse must roll back atomically.
        let err = tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Update {
                        old_ctid: c1,
                        new_ctid: c2,
                        new_row_id: 2,
                        values: vec![100],
                    },
                    WalDeltaOp::Insert {
                        ctid: c3,
                        row_id: 1,
                        values: vec![200],
                    },
                    WalDeltaOp::Insert {
                        ctid: Ctid::new(0, 4),
                        row_id: 2,
                        values: vec![999],
                    },
                ],
            )
            .expect_err("trailing aliasing insert must fail batch atomically");
        assert!(matches!(err, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(1));
        assert_eq!(tailer.data.read().deletions.deleted_count(), 0);
        assert_eq!(
            tailer.live_rows(),
            vec![
                RowEntry {
                    ctid: c1,
                    row_id: 0,
                    values: vec![10],
                },
                RowEntry {
                    ctid: c2,
                    row_id: 1,
                    values: vec![20],
                },
            ]
        );

        // Valid batch: Update moves c1 onto live c2 (evicting row_id 1), then Insert reuses row_id 1 at c3.
        tailer
            .apply_deltas(
                Lsn(2),
                &[
                    WalDeltaOp::Update {
                        old_ctid: c1,
                        new_ctid: c2,
                        new_row_id: 2,
                        values: vec![100],
                    },
                    WalDeltaOp::Insert {
                        ctid: c3,
                        row_id: 1,
                        values: vec![200],
                    },
                ],
            )
            .expect("update onto live ctid followed by evicted row_id reuse succeeds");

        assert_eq!(tailer.replayed_lsn(), Lsn(2));
        assert!(tailer.is_row_deleted(0));
        assert!(!tailer.is_row_deleted(1));
        assert!(!tailer.is_row_deleted(2));
        assert_eq!(tailer.data.read().deletions.deleted_count(), 1);
        assert_eq!(
            tailer.live_rows(),
            vec![
                RowEntry {
                    ctid: c2,
                    row_id: 2,
                    values: vec![100],
                },
                RowEntry {
                    ctid: c3,
                    row_id: 1,
                    values: vec![200],
                },
            ]
        );
        assert_eq!(tailer.compact().unwrap(), 2);
        assert_eq!(tailer.data.read().deletions.deleted_count(), 0);
    }

    #[test]
    fn duplicate_ctid_row_id_with_different_values_returns_conflict() {
        let c1 = Ctid::new(0, 1);
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![10, 20])]).expect("init");

        // Exact duplicate values remain idempotent.
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: c1,
                    row_id: 0,
                    values: vec![10, 20],
                }],
            )
            .expect("identical duplicate is ok");
        assert_eq!(tailer.replayed_lsn(), Lsn(2));

        // Same (ctid, row_id) with different values must return Conflict without advancing LSN.
        let err = tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Insert {
                    ctid: c1,
                    row_id: 0,
                    values: vec![10, 99],
                }],
            )
            .expect_err("conflicting duplicate insert must fail");
        assert!(matches!(err, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(2));
        assert_eq!(tailer.live_rows()[0].values, vec![10, 20]);

        // Duplicate Update (with absent old_ctid) targeting live (c1, 0) with different values also conflicts.
        let err_upd = tailer
            .apply_deltas(
                Lsn(3),
                &[WalDeltaOp::Update {
                    old_ctid: Ctid::new(9, 9),
                    new_ctid: c1,
                    new_row_id: 0,
                    values: vec![99, 20],
                }],
            )
            .expect_err("conflicting duplicate update must fail");
        assert!(matches!(err_upd, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(2));
        assert_eq!(tailer.live_rows()[0].values, vec![10, 20]);

        // Within-batch conflicting duplicate inserts also fail without advancing LSN.
        let c2 = Ctid::new(0, 2);
        let err_batch = tailer
            .apply_deltas(
                Lsn(3),
                &[
                    WalDeltaOp::Insert {
                        ctid: c2,
                        row_id: 1,
                        values: vec![1, 2],
                    },
                    WalDeltaOp::Insert {
                        ctid: c2,
                        row_id: 1,
                        values: vec![1, 3],
                    },
                ],
            )
            .expect_err("within-batch conflicting duplicate must fail");
        assert!(matches!(err_batch, BoltError::Conflict(_)));
        assert_eq!(tailer.replayed_lsn(), Lsn(2));
        assert_eq!(tailer.row_id_for_ctid(c2), None);
    }

    #[test]
    fn compact_exceeding_cap_with_reserved_ids_fails_without_dropping_tombstones() {
        let c1 = Ctid::new(0, 1);
        let c2 = Ctid::new(0, 2);
        let c3 = Ctid::new(0, 3);
        let tailer = ReplicaWalTailer::new(
            Lsn(1),
            vec![(c1, 0, vec![10]), (c2, 1, vec![20]), (c3, 2, vec![30])],
        )
        .expect("init");
        // Leave 2 live rows and 1 tombstone (row_id 0).
        tailer
            .apply_deltas(Lsn(2), &[WalDeltaOp::Delete { ctid: c1 }])
            .expect("delete");
        assert!(tailer.is_row_deleted(0));

        // Reserve IDs 0..3 so compacting 2 live rows pushes next_row_id to 5 >= cap 4.
        {
            let mut data = tailer.data.write();
            data.reserved_row_ids.extend([0u64, 1, 2]);
        }
        let err = tailer
            .compact_with_cap(4)
            .expect_err("compact must fail when live + reserved exceeds cap");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        // Tombstone and state must be completely intact.
        assert!(tailer.is_row_deleted(0));
        assert_eq!(tailer.data.read().deletions.deleted_count(), 1);
        assert_eq!(tailer.compactions(), 0);
        assert_eq!(tailer.live_rows().len(), 2);

        // Exactly `cap` live rows (0..cap -> next_row_id == cap) compact cleanly,
        // while `cap + 1` (next_row_id > cap) fails.
        assert_eq!(tailer.compact_with_cap(5).expect("end == cap allowed"), 2);
        assert_eq!(tailer.compactions(), 1);
        assert_eq!(tailer.data.read().next_row_id, 5);

        // Also check real MAX_BITMAP_ROW_ID boundary via helper.
        let empty = FastHashSet::default();
        assert_eq!(
            check_compact_row_id_bound(MAX_BITMAP_ROW_ID as usize, &empty, MAX_BITMAP_ROW_ID)
                .unwrap(),
            MAX_BITMAP_ROW_ID
        );
        assert!(check_compact_row_id_bound(
            (MAX_BITMAP_ROW_ID + 1) as usize,
            &empty,
            MAX_BITMAP_ROW_ID
        )
        .is_err());

        let mut r = FastHashSet::default();
        r.insert(0u64);
        assert_eq!(
            check_compact_row_id_bound((MAX_BITMAP_ROW_ID - 1) as usize, &r, MAX_BITMAP_ROW_ID)
                .unwrap(),
            MAX_BITMAP_ROW_ID
        );
        assert!(
            check_compact_row_id_bound(MAX_BITMAP_ROW_ID as usize, &r, MAX_BITMAP_ROW_ID).is_err()
        );
    }

    #[test]
    fn release_row_ids_frees_abandoned_and_ignores_live_ids() {
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 0, vec![10])]).unwrap();
        let r1 = tailer.allocate_row_id().unwrap();
        let r2 = tailer.allocate_row_id().unwrap();
        assert_eq!((r1, r2), (1, 2));

        // Commit r1, abandon r2.
        tailer
            .apply_deltas(
                Lsn(2),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 2),
                    row_id: u64::from(r1),
                    values: vec![20],
                }],
            )
            .unwrap();

        // Insert live id into reserved_row_ids artificially to ensure release_row_ids ignores live IDs.
        tailer.data.write().reserved_row_ids.insert(0);
        tailer.release_row_ids(&[0, r1, r2, r2, 999]);
        assert!(tailer.data.read().reserved_row_ids.contains(&0));
        assert!(!tailer.data.read().reserved_row_ids.contains(&u64::from(r2)));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 1)), Some(0));
        assert_eq!(tailer.row_id_for_ctid(Ctid::new(0, 2)), Some(1));

        // After compacting, the released id r2 does not force a hole.
        assert_eq!(tailer.compact().unwrap(), 2);
    }

    #[test]
    fn try_with_schema_width_validates_existing_base_rows() {
        let err = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 0, vec![1, 2, 3])])
            .unwrap()
            .try_with_schema_width(2)
            .expect_err("mismatched existing base row must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        let ok = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 0, vec![1, 2])])
            .unwrap()
            .try_with_schema_width(2)
            .expect("matching existing base row succeeds");
        assert_eq!(ok.live_rows()[0].values, vec![1, 2]);
    }

    #[test]
    fn mark_deleted_by_ctid_preserves_mapping_on_error() {
        let mut bm = DeletionBitmap::new();
        let c = Ctid::new(0, 1);
        bm.ctid_to_row.insert(c, MAX_BITMAP_ROW_ID);
        bm.row_to_ctid.insert(MAX_BITMAP_ROW_ID, c);

        let err = bm
            .mark_deleted_by_ctid(c)
            .expect_err("out-of-range row_id must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert_eq!(bm.row_id_for(c), Some(MAX_BITMAP_ROW_ID));
        assert_eq!(bm.ctid_for(MAX_BITMAP_ROW_ID), Some(c));
    }

    #[test]
    fn concurrent_apply_compact_read_flat_and_wait_for_lsn() {
        use std::sync::Arc;
        let tailer = Arc::new(ReplicaWalTailer::new(Lsn(0), vec![]).expect("init"));
        let batches = 40u64;

        let t_wait = Arc::clone(&tailer);
        let waiter = std::thread::spawn(move || {
            t_wait
                .wait_for_lsn(Lsn(batches), Duration::from_secs(5))
                .expect("wait_for_lsn")
        });

        let t_compact = Arc::clone(&tailer);
        let compactor = std::thread::spawn(move || {
            while t_compact.replayed_lsn() < Lsn(batches) {
                t_compact.compact().expect("compact");
                std::thread::yield_now();
            }
        });

        let t_reader = Arc::clone(&tailer);
        let reader = std::thread::spawn(move || {
            while t_reader.replayed_lsn() < Lsn(batches) {
                let view = t_reader.live_rows_flat();
                for (_, _, vals) in view.iter() {
                    assert_eq!(vals.len(), 2);
                }
                std::thread::yield_now();
            }
            t_reader.live_rows_flat().len()
        });

        for i in 1..=batches {
            let rid = u64::from(tailer.allocate_row_id().expect("alloc"));
            tailer
                .apply_deltas(
                    Lsn(i),
                    &[WalDeltaOp::Insert {
                        ctid: Ctid::new(0, i as u16),
                        row_id: rid,
                        values: vec![i as i64, (i * 10) as i64],
                    }],
                )
                .expect("apply");
        }

        assert_eq!(waiter.join().expect("waiter"), ExecutionTier::Gpu);
        compactor.join().expect("compactor");
        let final_seen = reader.join().expect("reader");
        assert_eq!(final_seen, batches as usize);
        assert_eq!(tailer.live_rows_flat().len(), batches as usize);
    }

    #[test]
    fn load_snapshot_rejects_conflicting_duplicate_rows_and_allows_identical() {
        let c1 = Ctid::new(0, 1);
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![10])]).unwrap();
        // Identical duplicate is idempotent.
        tailer
            .load_snapshot(Lsn(2), vec![(c1, 0, vec![10]), (c1, 0, vec![10])])
            .expect("identical duplicate must succeed");
        // Conflicting duplicate must fail with Conflict instead of silently dropping [99].
        let err = tailer
            .load_snapshot(Lsn(3), vec![(c1, 0, vec![10]), (c1, 0, vec![99])])
            .expect_err("conflicting duplicate must fail");
        assert!(matches!(err, BoltError::Conflict(_)), "got {err:?}");
    }

    #[test]
    fn snapshot_rejects_duplicate_ctid_with_distinct_row_ids() {
        let c1 = Ctid::new(0, 1);
        for rows in [
            vec![(c1, 0, vec![10]), (c1, 1, vec![99])],
            vec![(c1, 0, vec![10]), (c1, 1, vec![10])],
        ] {
            let err = ReplicaWalTailer::new(Lsn(1), rows.clone())
                .expect_err("new must reject duplicate ctid with distinct row_ids");
            assert!(matches!(err, BoltError::Conflict(_)), "got {err:?}");

            let tailer = ReplicaWalTailer::new(Lsn(1), vec![(c1, 0, vec![7])]).unwrap();
            let err = tailer
                .load_snapshot(Lsn(2), rows)
                .expect_err("load_snapshot must reject duplicate ctid with distinct row_ids");
            assert!(matches!(err, BoltError::Conflict(_)), "got {err:?}");
            assert_eq!(tailer.replayed_lsn(), Lsn(1));
            assert_eq!(tailer.row_id_for_ctid(c1), Some(0));
            assert_eq!(tailer.live_rows()[0].values, vec![7]);
        }
    }

    #[test]
    fn release_and_idempotent_replay_rewind_next_row_id() {
        let tailer = ReplicaWalTailer::new(Lsn(0), vec![]).unwrap();
        let r0 = tailer.allocate_row_id().expect("alloc r0");
        assert_eq!(r0, 0);
        tailer.release_row_ids(&[r0]);
        assert_eq!(tailer.allocate_row_id().expect("reuse r0"), 0);

        let c1 = Ctid::new(0, 1);
        tailer
            .apply_deltas(
                Lsn(1),
                &[WalDeltaOp::Insert {
                    ctid: c1,
                    row_id: 0,
                    values: vec![42],
                }],
            )
            .expect("apply Lsn(1)");

        // Idempotent redelivery with a newly allocated trailing row_id releases and rewinds it.
        let r1 = tailer.allocate_row_id().expect("alloc r1");
        assert_eq!(r1, 1);
        tailer
            .apply_deltas(
                Lsn(1),
                &[WalDeltaOp::Insert {
                    ctid: c1,
                    row_id: u64::from(r1),
                    values: vec![42],
                }],
            )
            .expect("idempotent redelivery");
        assert_eq!(tailer.allocate_row_id().expect("reuse r1"), 1);
    }

    #[test]
    fn sparse_snapshot_at_cap_triggers_should_compact_and_recovers() {
        let c1 = Ctid::new(0, 1);
        let tailer =
            ReplicaWalTailer::new(Lsn(1), vec![(c1, MAX_BITMAP_ROW_ID - 1, vec![123])]).unwrap();
        let err = tailer
            .allocate_row_id()
            .expect_err("exhausted next_row_id must fail before compact");
        assert!(matches!(err, BoltError::Conflict(_)), "got {err:?}");
        assert!(tailer.should_compact(100, 0.5));

        assert_eq!(tailer.compact().expect("compact"), 1);
        assert_eq!(tailer.allocate_row_id().expect("alloc after compact"), 1);
        assert!(!tailer.should_compact(100, 0.5));
    }

    #[test]
    fn register_row_out_of_range_prev_leaves_zero_partial_mutation() {
        let mut bitmap = DeletionBitmap::new();
        let c1 = Ctid::new(1, 1);
        let oor_prev = MAX_BITMAP_ROW_ID;
        bitmap.ctid_to_row.insert(c1, oor_prev);
        bitmap.row_to_ctid.insert(oor_prev, c1);
        // Mark target row_id 0 as deleted so we also verify its tombstone bit is not cleared.
        bitmap.mark_deleted_by_row_id(0).unwrap();
        let words_before = bitmap.words.clone();
        let deleted_before = bitmap.deleted_count;

        let err = bitmap
            .register_row(c1, 0)
            .expect_err("out-of-range prev_row_id must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)), "got {err:?}");
        assert_eq!(bitmap.words, words_before);
        assert_eq!(bitmap.deleted_count, deleted_before);
        assert_eq!(bitmap.row_id_for(c1), Some(oor_prev));
        assert_eq!(bitmap.ctid_for(oor_prev), Some(c1));
        assert_eq!(bitmap.ctid_for(0), None);
        assert!(bitmap.is_deleted(0));
    }

    #[test]
    fn compact_shrinks_excess_validate_scratch_capacity() {
        let tailer = ReplicaWalTailer::new(Lsn(1), vec![(Ctid::new(0, 1), 0, vec![10])]).unwrap();
        {
            let mut data = tailer.data.write();
            data.validate_scratch.prepare(10_000);
            data.validate_scratch
                .ctid_overrides
                .insert(Ctid::new(0, 1), Some(0));
            data.validate_scratch
                .row_overrides
                .insert(0, Some(Ctid::new(0, 1)));
            data.validate_scratch.value_overrides.insert(0, Some(0));
            assert!(data.validate_scratch.ctid_overrides.capacity() > 4096);
            assert!(data.validate_scratch.row_overrides.capacity() > 4096);
            assert!(data.validate_scratch.value_overrides.capacity() > 4096);
        }

        assert_eq!(tailer.compact().expect("compact"), 1);
        {
            let data = tailer.data.read();
            assert!(data.validate_scratch.ctid_overrides.capacity() <= 4096);
            assert!(data.validate_scratch.row_overrides.capacity() <= 4096);
            assert!(data.validate_scratch.value_overrides.capacity() <= 4096);
        }

        // Small scratch capacities (<= 4096) are preserved across compaction.
        let (ctid_cap, row_cap, val_cap) = {
            let mut data = tailer.data.write();
            data.validate_scratch.prepare(64);
            (
                data.validate_scratch.ctid_overrides.capacity(),
                data.validate_scratch.row_overrides.capacity(),
                data.validate_scratch.value_overrides.capacity(),
            )
        };
        assert_eq!(tailer.compact().expect("compact small"), 1);
        let data = tailer.data.read();
        assert_eq!(data.validate_scratch.ctid_overrides.capacity(), ctid_cap);
        assert_eq!(data.validate_scratch.row_overrides.capacity(), row_cap);
        assert_eq!(data.validate_scratch.value_overrides.capacity(), val_cap);
    }

    #[test]
    fn apply_deltas_rejects_stale_lsn_without_state_change() {
        let tailer = ReplicaWalTailer::new(Lsn(5), vec![(Ctid::new(0, 1), 0, vec![42])]).unwrap();
        let err = tailer
            .apply_deltas(
                Lsn(4),
                &[WalDeltaOp::Insert {
                    ctid: Ctid::new(0, 2),
                    row_id: 1,
                    values: vec![99],
                }],
            )
            .expect_err("stale LSN must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)), "got {err:?}");
        assert_eq!(tailer.replayed_lsn(), Lsn(5));
        assert_eq!(tailer.applied_ops(), 0);
        assert_eq!(tailer.live_rows().len(), 1);
    }
}
