// SPDX-License-Identifier: BUSL-1.1

//! 3-tier spill hierarchy: VRAM (Tier 0), Pinned Host RAM (Tier 1), and
//! encrypted NVMe spill storage (Tier 2: 4 KiB sector-aligned slab files for
//! small blocks `< nvme_alignment` and standalone files padded to the same sector size
//! for large blocks).
//!
//! Standalone Tier 2 files use Linux `O_DIRECT` unbuffered I/O when compiled
//! with `--features linux-direct-io` on Linux (falling back transparently to
//! buffered I/O if the backing filesystem rejects `O_DIRECT` with `EINVAL`,
//! such as `tmpfs`), and portable buffered I/O everywhere else.

pub mod cipher;
mod io;
pub mod reap;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Error as IoError, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use bolt_core_spi::{BoltError, BoltResult, FastHashMap, FastHashSet};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

pub use cipher::{Aes256GcmSpillCipher, BlockCipherHook, MAX_GCM_INVOCATIONS};
#[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
use io::{is_direct_io_unsupported, read_framed_aligned, write_framed_aligned};
use io::{
    open_standalone_read, open_standalone_write, read_exact_at, read_framed_into_at, write_all_at,
    write_framed_buffered, write_slab_payload_coalesced, NvmePayload, HEADER_LEN,
    PLAIN_TRAILER_LEN, SLAB_SECTOR_ALIGNMENT,
};
pub use reap::reap_orphaned_spill_dirs;
use reap::write_owner_file;

/// Default size from which a spill block gets its own file (4 MiB per blueprint Section 5.1).
pub const NVME_ALIGNMENT: usize = 4 * 1024 * 1024;

const MAX_CACHED_SLAB_FDS: usize = 32;
const MAX_RECYCLED_STANDALONE_FILES: usize = 8;
const MAX_COMPACT_BATCH_BYTES: usize = 1024 * 1024;
const LAZY_COMPACT_MIN_DEAD_RATIO: f64 = 0.5;

struct RecycledStandaloneFile {
    path: PathBuf,
    file: File,
    allocated_bytes: usize,
    written_end: u64,
    direct_io: bool,
}

#[derive(Default)]
struct BackingCleanup {
    slab: Option<(u64, PathBuf)>,
    standalone: Vec<(Option<File>, PathBuf)>,
}

/// Zero stale bytes left past the end of a newly written buffered frame when reusing
/// a recycled standalone spill file whose previous frame was longer.
fn zero_stale_tail(
    file: &mut File,
    payload: &NvmePayload<'_>,
    prev_written_end: usize,
) -> std::io::Result<()> {
    use std::io::Write;
    let payload_len = match payload {
        NvmePayload::Encrypted(ct) => ct.len(),
        NvmePayload::Plain { data, .. } => data.len().saturating_add(PLAIN_TRAILER_LEN),
    };
    let new_end = HEADER_LEN.saturating_add(payload_len);
    if new_end >= prev_written_end {
        return Ok(());
    }
    let zeros = [0u8; 65_536];
    let mut remaining = prev_written_end - new_end;
    while remaining > 0 {
        let n = remaining.min(zeros.len());
        file.write_all(&zeros[..n])?;
        remaining -= n;
    }
    Ok(())
}

/// Disk bytes used by a framed block: slab slots and standalone files alike are padded to the
/// 4 KiB sector that `O_DIRECT` needs. `None` on overflow.
fn sector_padded_len(raw_len: usize) -> Option<usize> {
    raw_len.checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
}

/// Minimum accounting weight of 1 byte so 0-byte spills cannot bypass `pinned_host_budget_bytes`.
fn pinned_entry_weight(len: usize) -> usize {
    len.max(1)
}

#[cfg(unix)]
fn current_euid() -> u32 {
    #[cfg(target_os = "linux")]
    // SAFETY: `geteuid` takes no arguments and always succeeds.
    unsafe {
        libc::geteuid()
    }
    #[cfg(not(target_os = "linux"))]
    {
        extern "C" {
            fn geteuid() -> u32;
        }
        // SAFETY: POSIX `geteuid` takes no arguments and always succeeds.
        unsafe { geteuid() }
    }
}

#[cfg(unix)]
fn verify_default_spill_root_meta(dir: &Path, meta: &fs::Metadata) -> BoltResult<()> {
    use std::os::unix::fs::MetadataExt;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(BoltError::SecurityViolation(format!(
            "default spill root {} is not a regular directory",
            dir.display()
        )));
    }
    let euid = current_euid();
    if meta.uid() != euid {
        return Err(BoltError::SecurityViolation(format!(
            "default spill root {} is owned by uid {}, expected {euid}",
            dir.display(),
            meta.uid()
        )));
    }
    if meta.mode() & 0o022 != 0 {
        return Err(BoltError::SecurityViolation(format!(
            "default spill root {} has unsafe group/world-writable mode {:o}",
            dir.display(),
            meta.mode() & 0o777
        )));
    }
    Ok(())
}

/// Lexically normalize `.` and `..` path components without touching the filesystem or
/// following symlinks.
#[cfg(any(unix, test))]
fn normalize_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir) => {}
                _ => out.push(comp),
            },
            c => out.push(c),
        }
    }
    out
}

#[cfg(any(unix, test))]
fn is_default_spill_root(dir: &Path) -> bool {
    normalize_lexical(dir)
        == normalize_lexical(&std::env::temp_dir().join("bolt-out-of-core-spill"))
}

/// If `dir` is the shared default spill root (`$TMPDIR/bolt-out-of-core-spill`) and exists,
/// verify it is not a symlink, is owned by the current effective UID, and is not group- or
/// world-writable. Returns `Ok(true)` if the existing default root passed verification.
pub(crate) fn verify_existing_default_spill_root(dir: &Path) -> BoltResult<bool> {
    #[cfg(unix)]
    {
        if !is_default_spill_root(dir) {
            return Ok(false);
        }
        let meta = match fs::symlink_metadata(dir) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        };
        verify_default_spill_root_meta(dir, &meta)?;
        Ok(true)
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(false)
    }
}

/// Ensure the spill root directory exists, creating it with `0o700` on Unix.
///
/// For the shared default root (`$TMPDIR/bolt-out-of-core-spill`), verifies it is not a
/// symlink, is owned by the current effective UID, and is not group- or world-writable.
fn ensure_spill_root_dir(dir: &Path) -> BoltResult<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;

        let is_default_root = is_default_spill_root(dir);
        if !is_default_root {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
            return Ok(());
        }
        if verify_existing_default_spill_root(dir)? {
            return Ok(());
        }
        if let Some(parent) = dir.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        match fs::DirBuilder::new().mode(0o700).create(dir) {
            Ok(()) => {}
            Err(ce) if ce.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(ce) => return Err(ce.into()),
        }
        let meta = fs::symlink_metadata(dir)?;
        verify_default_spill_root_meta(dir, &meta)
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)?;
        Ok(())
    }
}

#[derive(Default)]
struct SlabFdCache {
    entries: FastHashMap<u64, (Arc<File>, u64)>,
    order: BTreeSet<(u64, u64)>,
    seq: u64,
}

impl SlabFdCache {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn get(&mut self, slab_id: u64) -> Option<Arc<File>> {
        let (file, old_seq) = {
            let entry = self.entries.get(&slab_id)?;
            (Arc::clone(&entry.0), entry.1)
        };
        if old_seq == self.seq {
            return Some(file);
        }
        let new_seq = self.next_seq();
        let entry = self.entries.get_mut(&slab_id)?;
        self.order.remove(&(old_seq, slab_id));
        entry.1 = new_seq;
        self.order.insert((new_seq, slab_id));
        Some(file)
    }

    fn insert(&mut self, slab_id: u64, file: Arc<File>) -> Arc<File> {
        if let Some(existing) = self.get(slab_id) {
            return existing;
        }
        while self.entries.len() >= MAX_CACHED_SLAB_FDS {
            let Some((_, evict_id)) = self.order.pop_first() else {
                break;
            };
            self.entries.remove(&evict_id);
        }
        let seq = self.next_seq();
        self.order.insert((seq, slab_id));
        self.entries.insert(slab_id, (Arc::clone(&file), seq));
        file
    }

    fn remove(&mut self, slab_id: u64) {
        if let Some((_, old_seq)) = self.entries.remove(&slab_id) {
            self.order.remove(&(old_seq, slab_id));
        }
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
    }
}

static NEXT_MANAGER_ID: AtomicU64 = AtomicU64::new(1);

/// Tier of the out-of-core memory hierarchy holding a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpillTier {
    Vram,
    PinnedHost,
    Nvme,
}

/// File I/O mode used for standalone Tier 2 NVMe spill files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpillIoMode {
    /// Portable OS page-cache buffered I/O.
    Buffered,
    /// Linux `O_DIRECT` unbuffered I/O (`feature = "linux-direct-io"` on Linux).
    DirectIo,
}

/// Configuration for [`SpillManager`].
#[derive(Debug, Clone)]
pub struct SpillConfig {
    /// Maximum Tier 1 pinned host RAM budget in bytes before spilling overflows to NVMe.
    pub pinned_host_budget_bytes: usize,
    /// Maximum Tier 2 NVMe disk budget in bytes (including sector padding and headers).
    pub nvme_budget_bytes: usize,
    /// Root directory under which each manager creates a private `mgr-<pid>-*` subdirectory.
    pub nvme_dir: PathBuf,
    /// Size threshold in bytes (and slab file capacity) separating slab-packed small blocks
    /// (`< nvme_alignment`) from standalone files (`>= nvme_alignment`). Both kinds are padded
    /// to 4 KiB sectors only.
    ///
    /// Must be a non-zero multiple of 4096.
    pub nvme_alignment: usize,
}

impl Default for SpillConfig {
    fn default() -> Self {
        Self {
            pinned_host_budget_bytes: 256 * 1024 * 1024,
            nvme_budget_bytes: 16 * 1024 * 1024 * 1024,
            nvme_dir: std::env::temp_dir().join("bolt-out-of-core-spill"),
            nvme_alignment: NVME_ALIGNMENT,
        }
    }
}

/// Opaque handle referencing a spilled block managed by [`SpillManager`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpillHandle {
    instance_id: [u8; 8],
    id: u64,
    tier: SpillTier,
    logical_bytes: usize,
    stored_bytes: usize,
    encrypted: bool,
}

impl SpillHandle {
    pub fn id(&self) -> u64 {
        self.id
    }

    pub fn tier(&self) -> SpillTier {
        self.tier
    }

    pub fn logical_bytes(&self) -> usize {
        self.logical_bytes
    }

    pub fn stored_bytes(&self) -> usize {
        self.stored_bytes
    }

    pub fn is_encrypted(&self) -> bool {
        self.encrypted
    }
}

/// Snapshot of spill hierarchy usage and counters.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpillStats {
    pub pinned_used_bytes: usize,
    pub nvme_used_bytes: usize,
    pub total_spilled_bytes: u64,
    pub total_restored_bytes: u64,
    pub spill_ops: u64,
    /// Number of live NVMe-backed spill blocks (multiple small blocks may share one slab file;
    /// see [`SpillManager::active_slab_files`] for the open slab file count).
    pub nvme_spill_files: usize,
}

/// Atomic spill-space reservation returned by [`SpillManager::reserve_spill_budget`].
///
/// External callers cannot copy or forge a non-zero reservation:
///
/// ```compile_fail
/// use bolt_out_of_core::SpillBudgetReservation;
/// let forged = SpillBudgetReservation { pinned_bytes: 1, nvme_bytes: 0 };
/// let _ = forged;
/// ```
#[must_use]
#[derive(Debug, Default, PartialEq, Eq)]
pub struct SpillBudgetReservation {
    pub(crate) instance_id: [u8; 8],
    pub(crate) pinned_bytes: usize,
    pub(crate) nvme_bytes: usize,
}

impl SpillBudgetReservation {
    pub(crate) fn new(instance_id: [u8; 8], pinned_bytes: usize, nvme_bytes: usize) -> Self {
        if pinned_bytes == 0 && nvme_bytes == 0 {
            Self::default()
        } else {
            Self {
                instance_id,
                pinned_bytes,
                nvme_bytes,
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.pinned_bytes == 0 && self.nvme_bytes == 0
    }

    /// Bytes reserved in Tier 1 pinned host RAM.
    pub fn pinned_bytes(&self) -> usize {
        self.pinned_bytes
    }

    /// Bytes reserved in Tier 2 NVMe storage (including framing and sector padding).
    pub fn nvme_bytes(&self) -> usize {
        self.nvme_bytes
    }
}

enum SpillEntry {
    PinnedHost {
        data: Arc<[u8]>,
    },
    /// In-flight Tier 1 -> Tier 2 demotion so concurrent reads stay valid and
    /// concurrent discards prevent zombie resurrection.
    Evicting {
        data: Arc<[u8]>,
        discarded: bool,
    },
    Nvme {
        path: PathBuf,
        slab_id: Option<u64>,
        standalone_file: Option<(Arc<File>, bool)>,
        offset: u64,
        logical_bytes: usize,
        stored_bytes: usize,
        encrypted: bool,
        key_id: Option<u64>,
        readers: usize,
        pending_discard: bool,
    },
    /// In-flight Tier 2 restore preventing concurrent double-restore and unsafe discard.
    Restoring {
        path: PathBuf,
        slab_id: Option<u64>,
        standalone_file: Option<(Arc<File>, bool)>,
        offset: u64,
        logical_bytes: usize,
        stored_bytes: usize,
        encrypted: bool,
        key_id: Option<u64>,
        readers: usize,
        discarded: bool,
        restore_done: bool,
    },
}

struct SlabMeta {
    path: PathBuf,
    live_blocks: usize,
    live_bytes: usize,
    allocated_bytes: usize,
    /// Highest byte offset flushed to disk for this slab, avoiding `fs::metadata()` per read.
    flushed_len: u64,
    /// Compaction failed on this slab; do not let it trigger pressure compaction again.
    compact_failed: bool,
    /// Live spill entry IDs residing in this slab for O(slab blocks) compaction scanning.
    entry_ids: FastHashSet<u64>,
}

#[derive(Default)]
struct SpillState {
    next_id: u64,
    next_slab_id: u64,
    pinned_used: usize,
    nvme_used: usize,
    reserved_pinned: usize,
    reserved_nvme: usize,
    total_spilled: u64,
    total_restored: u64,
    spill_ops: u64,
    nvme_files: usize,
    entries: BTreeMap<u64, SpillEntry>,
    pinned_ids: BTreeSet<u64>,
    slabs: BTreeMap<u64, SlabMeta>,
    /// Currently open slab accepting sequential small blocks: `(slab_id, path, next_offset)`.
    active_slab: Option<(u64, PathBuf, u64)>,
    /// Bounded pool of open, pre-allocated standalone NVMe files awaiting reuse.
    recycled_standalone: Vec<RecycledStandaloneFile>,
    /// Reference counts of encryption `key_id`s currently used by in-flight spills.
    inflight_key_ids: BTreeMap<u64, usize>,
    /// Reference counts of encryption `key_id`s currently held by live `Nvme`/`Restoring` blocks.
    live_key_ids: BTreeMap<u64, usize>,
    /// IDs of encrypted standalone NVMe blocks (so compaction skips scanning all `entries`).
    keyed_standalone_ids: FastHashSet<u64>,
}

impl SpillState {
    fn alloc_id(&mut self) -> BoltResult<u64> {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or_else(|| BoltError::Internal("spill entry id exhausted".into()))?;
        Ok(id)
    }

    fn take_dead_evicting(&mut self, id: u64, data_len: usize) -> bool {
        if matches!(
            self.entries.get(&id),
            Some(SpillEntry::Evicting {
                discarded: true,
                ..
            }) | None
        ) {
            self.entries.remove(&id);
            self.pinned_used = self
                .pinned_used
                .saturating_sub(pinned_entry_weight(data_len));
            true
        } else {
            false
        }
    }

    fn inc_inflight_key(&mut self, key_id: u64) {
        *self.inflight_key_ids.entry(key_id).or_insert(0) += 1;
    }

    fn dec_inflight_key(&mut self, key_id: u64) {
        if let Some(count) = self.inflight_key_ids.get_mut(&key_id) {
            *count -= 1;
            if *count == 0 {
                self.inflight_key_ids.remove(&key_id);
            }
        }
    }

    fn inc_live_key(&mut self, key_id: Option<u64>) {
        if let Some(k) = key_id {
            *self.live_key_ids.entry(k).or_insert(0) += 1;
        }
    }

    fn dec_live_key(&mut self, key_id: Option<u64>) {
        if let Some(k) = key_id {
            if let Some(count) = self.live_key_ids.get_mut(&k) {
                *count -= 1;
                if *count == 0 {
                    self.live_key_ids.remove(&k);
                }
            }
        }
    }

    fn register_nvme_indices(
        &mut self,
        id: u64,
        slab_id: Option<u64>,
        encrypted: bool,
        key_id: Option<u64>,
    ) {
        self.inc_live_key(key_id);
        match slab_id {
            Some(sid) => {
                if let Some(slab) = self.slabs.get_mut(&sid) {
                    slab.entry_ids.insert(id);
                }
            }
            None if encrypted => {
                self.keyed_standalone_ids.insert(id);
            }
            None => {}
        }
    }

    fn unregister_nvme_indices(&mut self, id: u64, slab_id: Option<u64>, key_id: Option<u64>) {
        self.dec_live_key(key_id);
        match slab_id {
            Some(sid) => {
                if let Some(slab) = self.slabs.get_mut(&sid) {
                    slab.entry_ids.remove(&id);
                }
            }
            None => {
                self.keyed_standalone_ids.remove(&id);
            }
        }
    }

    fn recycled_standalone_bytes(&self) -> usize {
        self.recycled_standalone
            .iter()
            .fold(0usize, |acc, r| acc.saturating_add(r.allocated_bytes))
    }

    /// Prune oldest recycled standalone files so `nvme_used + recycled_bytes <= budget`.
    fn prune_recycled_to_budget(&mut self, budget: usize) -> Vec<(Option<File>, PathBuf)> {
        let mut to_unlink = Vec::new();
        let mut recycled_bytes = self.recycled_standalone_bytes();
        while !self.recycled_standalone.is_empty()
            && self.nvme_used.saturating_add(recycled_bytes) > budget
        {
            let evicted = self.recycled_standalone.remove(0);
            recycled_bytes = recycled_bytes.saturating_sub(evicted.allocated_bytes);
            to_unlink.push((Some(evicted.file), evicted.path));
        }
        to_unlink
    }

    /// Atomically consume up to `consume_reserved` from `reserved_nvme` and charge `bytes`
    /// to `nvme_used` if `nvme_used + bytes + effective_reserved <= budget`.
    fn reserve_nvme_bytes(
        &mut self,
        bytes: usize,
        consume_reserved: usize,
        budget: usize,
    ) -> BoltResult<()> {
        let effective_reserved = self.reserved_nvme.saturating_sub(consume_reserved);
        let avail = budget
            .saturating_sub(self.nvme_used)
            .saturating_sub(effective_reserved);
        let Some(next_used) = self.nvme_used.checked_add(bytes) else {
            return Err(BoltError::OutOfMemory {
                device: u32::MAX,
                requested: bytes,
                available: avail,
            });
        };
        let Some(total_committed) = next_used.checked_add(effective_reserved) else {
            return Err(BoltError::OutOfMemory {
                device: u32::MAX,
                requested: bytes,
                available: avail,
            });
        };
        if total_committed > budget {
            return Err(BoltError::OutOfMemory {
                device: u32::MAX,
                requested: bytes,
                available: avail,
            });
        }
        self.reserved_nvme = effective_reserved;
        self.nvme_used = next_used;
        Ok(())
    }

    /// Point a block at its new backing and return the old one. `Err` gives the new backing back
    /// when the block was discarded, restored, or pinned by another reader meanwhile. The caller
    /// holds a reader pin and the compaction lock, so nothing else moves the block.
    fn swap_backing(
        &mut self,
        id: u64,
        new: NvmeBackingLocation,
        new_stored_bytes: usize,
        new_key_id: Option<u64>,
    ) -> Result<NvmeBackingLocation, NvmeBackingLocation> {
        let (old, old_key_id, encrypted) = match self.entries.get_mut(&id) {
            Some(SpillEntry::Nvme {
                path,
                slab_id,
                standalone_file,
                offset,
                stored_bytes,
                encrypted,
                key_id,
                readers: 1,
                pending_discard: false,
                ..
            }) => {
                *stored_bytes = new_stored_bytes;
                let old_key = std::mem::replace(key_id, new_key_id);
                let old = NvmeBackingLocation {
                    path: std::mem::replace(path, new.path),
                    slab_id: std::mem::replace(slab_id, new.slab_id),
                    standalone_file: std::mem::replace(standalone_file, new.standalone_file),
                    offset: std::mem::replace(offset, new.offset),
                };
                (old, old_key, *encrypted)
            }
            _ => return Err(new),
        };
        let new_slab_id = match self.entries.get(&id) {
            Some(SpillEntry::Nvme { slab_id, .. }) => *slab_id,
            _ => None,
        };
        self.unregister_nvme_indices(id, old.slab_id, old_key_id);
        self.register_nvme_indices(id, new_slab_id, encrypted, new_key_id);
        Ok(old)
    }

    /// Pop a recycled standalone file, preferring the most-recently-used exact size match.
    fn pop_recycled_standalone(&mut self, desired_bytes: usize) -> Option<RecycledStandaloneFile> {
        if let Some(pos) = self
            .recycled_standalone
            .iter()
            .rposition(|r| r.allocated_bytes == desired_bytes)
        {
            return Some(self.recycled_standalone.remove(pos));
        }
        self.recycled_standalone.pop()
    }
}

fn alloc_slab_slot(
    st: &mut SpillState,
    instance_dir: &Path,
    slab_cap: usize,
    stored_bytes: usize,
) -> BoltResult<(u64, PathBuf, u64)> {
    if let Some((sid, path, next_off)) = st.active_slab.as_mut() {
        if let Some(new_off) = next_off.checked_add(stored_bytes as u64) {
            if new_off <= slab_cap as u64 {
                let off = *next_off;
                *next_off = new_off;
                if let Some(slab) = st.slabs.get_mut(sid) {
                    slab.live_blocks = slab.live_blocks.saturating_add(1);
                    slab.live_bytes = slab.live_bytes.saturating_add(stored_bytes);
                    slab.allocated_bytes = slab.allocated_bytes.saturating_add(stored_bytes);
                }
                return Ok((*sid, path.clone(), off));
            }
        }
    }
    let sid = st.next_slab_id;
    st.next_slab_id = st
        .next_slab_id
        .checked_add(1)
        .ok_or_else(|| BoltError::Internal("spill slab id exhausted".into()))?;
    let path = instance_dir.join(format!("slab-{sid:016x}.bolt"));
    st.slabs.insert(
        sid,
        SlabMeta {
            path: path.clone(),
            live_blocks: 1,
            live_bytes: stored_bytes,
            allocated_bytes: stored_bytes,
            flushed_len: 0,
            compact_failed: false,
            entry_ids: FastHashSet::default(),
        },
    );
    st.active_slab = Some((sid, path.clone(), stored_bytes as u64));
    Ok((sid, path, 0))
}

fn release_slab_ref(st: &mut SpillState, sid: u64, stored_bytes: usize) -> Option<PathBuf> {
    let should_remove = if let Some(slab) = st.slabs.get_mut(&sid) {
        slab.live_blocks = slab.live_blocks.saturating_sub(1);
        slab.live_bytes = slab.live_bytes.saturating_sub(stored_bytes);
        slab.live_blocks == 0
    } else {
        false
    };
    if should_remove {
        let slab = st.slabs.remove(&sid);
        if st
            .active_slab
            .as_ref()
            .is_some_and(|(aid, _, _)| *aid == sid)
        {
            st.active_slab = None;
        }
        slab.map(|s| s.path)
    } else {
        None
    }
}

fn release_nvme_backing(
    st: &mut SpillState,
    path: PathBuf,
    slab_id: Option<u64>,
    standalone_file: Option<(Arc<File>, bool)>,
    stored_bytes: usize,
    nvme_budget_bytes: usize,
) -> BackingCleanup {
    st.nvme_used = st.nvme_used.saturating_sub(stored_bytes);
    st.nvme_files = st.nvme_files.saturating_sub(1);
    let mut cleanup = BackingCleanup::default();
    match slab_id {
        None => {
            if let Some((arc_file, direct_io)) = standalone_file {
                if let Ok(file) = Arc::try_unwrap(arc_file) {
                    if st.nvme_used.saturating_add(stored_bytes) <= nvme_budget_bytes {
                        let mut recycled_bytes = st.recycled_standalone_bytes();
                        while !st.recycled_standalone.is_empty()
                            && (st.recycled_standalone.len() >= MAX_RECYCLED_STANDALONE_FILES
                                || st
                                    .nvme_used
                                    .saturating_add(recycled_bytes)
                                    .saturating_add(stored_bytes)
                                    > nvme_budget_bytes)
                        {
                            let evicted = st.recycled_standalone.remove(0);
                            recycled_bytes = recycled_bytes.saturating_sub(evicted.allocated_bytes);
                            cleanup.standalone.push((Some(evicted.file), evicted.path));
                        }
                        if st.recycled_standalone.len() < MAX_RECYCLED_STANDALONE_FILES
                            && st
                                .nvme_used
                                .saturating_add(recycled_bytes)
                                .saturating_add(stored_bytes)
                                <= nvme_budget_bytes
                        {
                            st.recycled_standalone.push(RecycledStandaloneFile {
                                path,
                                file,
                                allocated_bytes: stored_bytes,
                                written_end: stored_bytes as u64,
                                direct_io,
                            });
                            return cleanup;
                        }
                    }
                    cleanup.standalone.push((Some(file), path));
                    return cleanup;
                }
            }
            cleanup.standalone.push((None, path));
        }
        Some(sid) => {
            cleanup.slab = release_slab_ref(st, sid, stored_bytes).map(|p| (sid, p));
        }
    }
    cleanup
}

/// Framed length (header plus payload) of the block in `slot`, which ends early when the slab file
/// does.
fn framed_len(slot: &[u8]) -> BoltResult<usize> {
    let Some((header, payload)) = slot.split_first_chunk::<HEADER_LEN>() else {
        return Err(BoltError::Internal(
            "truncated slab block header during compaction".into(),
        ));
    };
    usize::try_from(u64::from_le_bytes(*header))
        .ok()
        .filter(|&len| len <= payload.len())
        .map(|len| HEADER_LEN + len)
        .ok_or_else(|| {
            BoltError::Internal("corrupted slab block payload length during compaction".into())
        })
}

enum PreparedRead<'a> {
    Pinned(Arc<[u8]>),
    Nvme(NvmeReadSpec, NvmeReadGuard<'a>),
}

struct NvmeReadSpec {
    path: PathBuf,
    slab_id: Option<u64>,
    standalone_file: Option<(Arc<File>, bool)>,
    offset: u64,
    logical_bytes: usize,
    stored_bytes: usize,
    encrypted: bool,
    slab_flushed_len: u64,
}

struct NvmeBackingLocation {
    path: PathBuf,
    slab_id: Option<u64>,
    standalone_file: Option<(Arc<File>, bool)>,
    offset: u64,
}

struct NvmeWriteSpec {
    id: u64,
    logical_bytes: usize,
    encrypted: bool,
    key_id: Option<u64>,
    stored_len: usize,
    use_slab: bool,
    nvme_reservation: usize,
}

struct CompactBlock {
    id: u64,
    slab_id: u64,
    path: PathBuf,
    offset: u64,
    stored_bytes: usize,
    logical_bytes: usize,
    key_id: Option<u64>,
    needs_reencrypt: bool,
}

struct StandaloneReencrypt {
    id: u64,
    path: PathBuf,
    standalone_file: Option<(Arc<File>, bool)>,
    offset: u64,
    logical_bytes: usize,
    stored_bytes: usize,
}

/// Results of one compaction pass; emptied slab files are unlinked on drop at the latest.
struct CompactRun<'a> {
    manager: &'a SpillManager,
    unlink: Vec<(Option<u64>, PathBuf)>,
    reclaimed_slabs: FastHashSet<u64>,
    failure: Option<BoltError>,
}

impl CompactRun<'_> {
    /// Release the backing that a [`SpillState::swap_backing`] left unused. Returns its file when
    /// it is a standalone one, for the caller to clean up without the state lock.
    fn release_unused(
        &mut self,
        st: &mut SpillState,
        swapped: Result<NvmeBackingLocation, NvmeBackingLocation>,
        stored_bytes: usize,
    ) -> Option<(Option<File>, PathBuf)> {
        let moved = swapped.is_ok();
        let unused = swapped.unwrap_or_else(|new| new);
        let Some(sid) = unused.slab_id else {
            let file = unused
                .standalone_file
                .and_then(|(f, _)| Arc::try_unwrap(f).ok());
            return Some((file, unused.path));
        };
        if let Some(path) = release_slab_ref(st, sid, stored_bytes) {
            if moved {
                self.reclaimed_slabs.insert(sid);
            }
            self.unlink.push((Some(sid), path));
        }
        None
    }

    fn unlink_reclaimed(&mut self) {
        for item in self.unlink.drain(..) {
            self.manager.unlink_nvme_backing(Some(item));
        }
    }
}

impl Drop for CompactRun<'_> {
    fn drop(&mut self) {
        self.unlink_reclaimed();
    }
}

/// Panic-safe guard keeping an in-flight encryption `key_id` pinned in
/// `SpillState::inflight_key_ids` until the spill entry is committed or aborted.
struct InflightKeyGuard<'a> {
    manager: &'a SpillManager,
    key_id: Option<u64>,
}

impl<'a> InflightKeyGuard<'a> {
    fn begin(manager: &'a SpillManager) -> Self {
        let key_id = match &manager.cipher {
            Some(cipher) => {
                let mut st = manager.state.lock();
                let kid = cipher.current_key_id();
                if let Some(k) = kid {
                    st.inc_inflight_key(k);
                }
                kid
            }
            None => None,
        };
        Self { manager, key_id }
    }

    fn replace(&mut self, new_key_id: Option<u64>) {
        if self.key_id == new_key_id {
            return;
        }
        let mut st = self.manager.state.lock();
        if let Some(old) = self.key_id.take() {
            st.dec_inflight_key(old);
        }
        if let Some(new_kid) = new_key_id {
            st.inc_inflight_key(new_kid);
            self.key_id = Some(new_kid);
        }
    }

    fn release_in(&mut self, st: &mut SpillState) {
        if let Some(kid) = self.key_id.take() {
            st.dec_inflight_key(kid);
        }
    }
}

impl Drop for InflightKeyGuard<'_> {
    fn drop(&mut self) {
        if let Some(kid) = self.key_id.take() {
            self.manager.state.lock().dec_inflight_key(kid);
        }
    }
}

/// Pinned-budget charge of a Tier 1 block being copied without the state lock. Dropping it
/// releases the charge (and restores any consumed pinned reservation); [`Self::publish`] hands
/// the charge over to the new entry.
struct PinnedCopy<'a> {
    manager: &'a SpillManager,
    weight: usize,
    restore_reserved: usize,
}

impl PinnedCopy<'_> {
    fn publish(self, id: u64, data: Arc<[u8]>) {
        let mut st = self.manager.state.lock();
        st.total_spilled = st.total_spilled.saturating_add(data.len() as u64);
        st.spill_ops = st.spill_ops.saturating_add(1);
        st.entries.insert(id, SpillEntry::PinnedHost { data });
        st.pinned_ids.insert(id);
        drop(st);
        std::mem::forget(self);
    }
}

impl Drop for PinnedCopy<'_> {
    fn drop(&mut self) {
        let mut st = self.manager.state.lock();
        st.pinned_used = st.pinned_used.saturating_sub(self.weight);
        st.reserved_pinned = st.reserved_pinned.saturating_add(self.restore_reserved);
    }
}

/// Panic-safe guard decrementing active NVMe reader count and performing deferred unlink
/// if `discard()` or `restore()` completed while the read was in flight.
struct NvmeReadGuard<'a> {
    manager: &'a SpillManager,
    id: u64,
}

impl Drop for NvmeReadGuard<'_> {
    fn drop(&mut self) {
        let cleanup = {
            let mut st = self.manager.state.lock();
            let finalize = match st.entries.get_mut(&self.id) {
                Some(SpillEntry::Nvme {
                    readers,
                    pending_discard,
                    ..
                }) => {
                    *readers = readers.saturating_sub(1);
                    *readers == 0 && *pending_discard
                }
                Some(SpillEntry::Restoring {
                    readers,
                    restore_done,
                    ..
                }) => {
                    *readers = readers.saturating_sub(1);
                    *readers == 0 && *restore_done
                }
                _ => false,
            };
            if finalize {
                match st.entries.remove(&self.id) {
                    Some(
                        SpillEntry::Nvme {
                            path,
                            slab_id,
                            standalone_file,
                            stored_bytes,
                            key_id,
                            ..
                        }
                        | SpillEntry::Restoring {
                            path,
                            slab_id,
                            standalone_file,
                            stored_bytes,
                            key_id,
                            ..
                        },
                    ) => {
                        st.unregister_nvme_indices(self.id, slab_id, key_id);
                        release_nvme_backing(
                            &mut st,
                            path,
                            slab_id,
                            standalone_file,
                            stored_bytes,
                            self.manager.config.nvme_budget_bytes,
                        )
                    }
                    _ => BackingCleanup::default(),
                }
            } else {
                BackingCleanup::default()
            }
        };
        self.manager.cleanup_nvme_backing(cleanup);
    }
}

/// Manages Tier 1 (pinned host RAM ring budget) and Tier 2 (NVMe spill storage).
///
/// Small blocks (`< nvme_alignment`) are packed into 4 KiB sector-aligned slab files,
/// while larger blocks (`>= nvme_alignment`, default 4 MiB) are written as standalone
/// sector-aligned files. All Tier 2 files are deleted from this manager's private subdirectory
/// on drop.
///
/// # Example
/// ```
/// # fn main() -> bolt_core_spi::BoltResult<()> {
/// use std::sync::Arc;
/// use bolt_out_of_core::spill::{Aes256GcmSpillCipher, SpillConfig, SpillManager, SpillTier};
///
/// let dir = tempfile::tempdir()?;
/// let cipher = Arc::new(Aes256GcmSpillCipher::new([0x11u8; 32]));
/// let mgr = SpillManager::new(
///     SpillConfig {
///         pinned_host_budget_bytes: 64,
///         nvme_budget_bytes: 1024 * 1024,
///         nvme_dir: dir.path().to_path_buf(),
///         nvme_alignment: 8192,
///     },
///     Some(cipher),
/// )?;
///
/// let h1 = mgr.spill(b"small-pinned")?;
/// assert_eq!(h1.tier(), SpillTier::PinnedHost);
///
/// let h2 = mgr.spill(&vec![0xAAu8; 128])?;
/// assert_eq!(h2.tier(), SpillTier::Nvme);
/// assert!(h2.is_encrypted());
///
/// assert_eq!(mgr.restore(&h1)?, b"small-pinned");
/// assert_eq!(mgr.restore(&h2)?, vec![0xAAu8; 128]);
/// # Ok(())
/// # }
/// ```
pub struct SpillManager {
    config: SpillConfig,
    cipher: Option<Arc<dyn BlockCipherHook>>,
    sync_on_write: bool,
    direct_io_enabled: AtomicBool,
    instance_dir: PathBuf,
    /// Held open and locked for the manager's lifetime so other processes never reap this dir.
    owner_lock: Option<File>,
    instance_id: [u8; 8],
    compact_lock: Mutex<()>,
    state: Mutex<SpillState>,
    slab_fds: Mutex<SlabFdCache>,
}

impl fmt::Debug for SpillManager {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpillManager")
            .field("instance_dir", &self.instance_dir)
            .field("encrypted", &self.cipher.is_some())
            .field("sync_on_write", &self.sync_on_write)
            .field("io_mode", &self.io_mode())
            .finish()
    }
}

impl SpillManager {
    /// Remove orphaned `mgr-<pid>-*` spill directories left behind by dead processes.
    pub fn reap_orphaned_spill_dirs(nvme_dir: &Path) -> BoltResult<usize> {
        reap_orphaned_spill_dirs(nvme_dir)
    }

    /// Reap orphaned dead-PID directories under `config.nvme_dir` after validating
    /// alignment and verifying the spill root directory, then construct a new manager.
    pub fn new_and_reap(
        config: SpillConfig,
        cipher: Option<Arc<dyn BlockCipherHook>>,
    ) -> BoltResult<Self> {
        Self::new_with_reap(config, cipher, true)
    }

    pub fn new(config: SpillConfig, cipher: Option<Arc<dyn BlockCipherHook>>) -> BoltResult<Self> {
        Self::new_with_reap(config, cipher, false)
    }

    fn new_with_reap(
        config: SpillConfig,
        cipher: Option<Arc<dyn BlockCipherHook>>,
        reap: bool,
    ) -> BoltResult<Self> {
        if config.nvme_alignment == 0 {
            return Err(BoltError::InvalidArgument(
                "nvme_alignment must be > 0".into(),
            ));
        }
        if config.nvme_alignment % SLAB_SECTOR_ALIGNMENT != 0 {
            return Err(BoltError::InvalidArgument(format!(
                "nvme_alignment must be a multiple of {SLAB_SECTOR_ALIGNMENT}, got {}",
                config.nvme_alignment
            )));
        }
        let mgr_id = NEXT_MANAGER_ID.fetch_add(1, Ordering::Relaxed);
        let mut rand_suffix = [0u8; 8];
        getrandom::fill(&mut rand_suffix).map_err(|e| {
            BoltError::Internal(format!("CSPRNG failure generating spill dir: {e}"))
        })?;
        let mut instance_id = [0u8; 8];
        getrandom::fill(&mut instance_id).map_err(|e| {
            BoltError::Internal(format!("CSPRNG failure generating spill instance id: {e}"))
        })?;
        let suffix = u64::from_le_bytes(rand_suffix);
        let dir_name = format!("mgr-{}-{mgr_id}-{suffix:016x}", std::process::id());
        let instance_dir = config.nvme_dir.join(&dir_name);
        // A reaper in another PID namespace deletes a `mgr-*` directory that has no owner file yet,
        // so the directory gets that name only once its owner file is locked.
        // shortcut: Windows cannot rename a directory holding an open file, so the window stays
        // there; close it if Windows containers ever share a spill root.
        let staging_dir = if cfg!(unix) {
            config.nvme_dir.join(format!(".new-{dir_name}"))
        } else {
            instance_dir.clone()
        };
        // Validate and verify the root directory before reaping so an unsafe default root
        // (symlink, wrong UID, or writable mode) cannot cause `read_dir`/`remove_dir_all`
        // inside an attacker-controlled directory.
        ensure_spill_root_dir(&config.nvme_dir)?;
        if reap {
            let _ = reap_orphaned_spill_dirs(&config.nvme_dir)?;
        }
        // Atomic leaf creation with 0o700 prevents adopting a pre-existing dir/symlink
        // and avoids a TOCTOU window with looser umask-derived permissions.
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new().mode(0o700).create(&staging_dir)?;
        }
        #[cfg(not(unix))]
        fs::DirBuilder::new().create(&staging_dir)?;
        let owned = write_owner_file(&staging_dir).and_then(|file| {
            if cfg!(unix) {
                fs::rename(&staging_dir, &instance_dir)?;
            }
            Ok(file)
        });
        let owner_lock = match owned {
            Ok(file) => file,
            Err(err) => {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(err.into());
            }
        };
        Ok(Self {
            owner_lock: Some(owner_lock),
            config,
            cipher,
            sync_on_write: false,
            direct_io_enabled: AtomicBool::new(cfg!(all(
                target_os = "linux",
                feature = "linux-direct-io"
            ))),
            instance_dir,
            instance_id,
            compact_lock: Mutex::new(()),
            state: Mutex::new(SpillState {
                next_id: 1,
                next_slab_id: 1,
                ..SpillState::default()
            }),
            slab_fds: Mutex::new(SlabFdCache::default()),
        })
    }

    /// Enable or disable `File::sync_data()` on every Tier 2 NVMe write (default `false`
    /// for ephemeral scratch spills).
    pub fn with_sync_on_write(mut self, sync: bool) -> Self {
        self.sync_on_write = sync;
        self
    }

    /// Return whether `File::sync_data()` is invoked on Tier 2 NVMe writes.
    pub fn sync_on_write(&self) -> bool {
        self.sync_on_write
    }

    /// Return whether Tier 2 NVMe spill blocks are encrypted with a configured cipher.
    pub fn is_encrypted(&self) -> bool {
        self.cipher.is_some()
    }

    /// Return the active file I/O mode for standalone Tier 2 NVMe spill files.
    ///
    /// On Linux with `linux-direct-io`, this starts as [`SpillIoMode::DirectIo`] and
    /// transitions transparently to [`SpillIoMode::Buffered`] if the filesystem rejects
    /// `O_DIRECT` with `EINVAL`.
    pub fn io_mode(&self) -> SpillIoMode {
        if self.direct_io_enabled.load(Ordering::Acquire) {
            SpillIoMode::DirectIo
        } else {
            SpillIoMode::Buffered
        }
    }

    fn get_or_open_slab_fd(
        &self,
        slab_id: u64,
        path: &Path,
        create: bool,
    ) -> Result<Arc<File>, IoError> {
        if let Some(file) = self.slab_fds.lock().get(slab_id) {
            return Ok(file);
        }
        let file = Arc::new(
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(create)
                .truncate(false)
                .open(path)?,
        );
        Ok(self.slab_fds.lock().insert(slab_id, file))
    }

    fn evict_slab_fd(&self, slab_id: u64) {
        self.slab_fds.lock().remove(slab_id);
    }

    fn unlink_nvme_backing(&self, remove: Option<(Option<u64>, PathBuf)>) {
        if let Some((slab_id, path)) = remove {
            if let Some(sid) = slab_id {
                self.evict_slab_fd(sid);
            }
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    tracing::debug!(path = %path.display(), %err, "failed to unlink spill file");
                }
            }
        }
    }

    fn cleanup_nvme_backing(&self, cleanup: BackingCleanup) {
        if let Some((sid, path)) = cleanup.slab {
            self.evict_slab_fd(sid);
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    tracing::debug!(path = %path.display(), %err, "failed to unlink spill slab");
                }
            }
        }
        for (file, path) in cleanup.standalone {
            // Drop open OS handle before unlinking so Windows never fails with sharing violation.
            drop(file);
            if let Err(err) = fs::remove_file(&path) {
                if err.kind() != std::io::ErrorKind::NotFound {
                    tracing::debug!(path = %path.display(), %err, "failed to unlink standalone spill file");
                }
            }
        }
    }

    /// Build per-block AAD binding ciphertext to this manager instance and block ID.
    ///
    /// shortcut: `SpillManager` is tenant-agnostic and omits `tenant_id` from AAD;
    /// callers sharing a cipher across tenants must isolate each tenant in its own
    /// `SpillManager` (`WatermarkedAllocator` enforces tenant ownership on permits/allocations).
    fn block_aad(&self, id: u64) -> [u8; 16] {
        let mut aad = [0u8; 16];
        aad[..8].copy_from_slice(&self.instance_id);
        aad[8..].copy_from_slice(&id.to_le_bytes());
        aad
    }

    pub fn config(&self) -> &SpillConfig {
        &self.config
    }

    /// Remaining logical capacity across Tier 1 and Tier 2, net of active reservations.
    pub fn available_spill_bytes(&self) -> usize {
        let st = self.state.lock();
        let pinned_free = self
            .config
            .pinned_host_budget_bytes
            .saturating_sub(st.pinned_used)
            .saturating_sub(st.reserved_pinned);
        let nvme_free = self
            .config
            .nvme_budget_bytes
            .saturating_sub(st.nvme_used)
            .saturating_sub(st.reserved_nvme);
        pinned_free.saturating_add(nvme_free)
    }

    /// Atomically reserve spill space across Tier 1 or sector-aligned Tier 2 NVMe.
    ///
    /// A `logical_bytes == 0` reservation is intentionally a no-op returning zero bytes
    /// (whereas [`Self::spill`] charges a 1-byte floor weight in Tier 1 so zero-byte spills
    /// cannot allocate unbounded metadata entries past `pinned_host_budget_bytes`).
    pub fn reserve_spill_budget(&self, logical_bytes: usize) -> BoltResult<SpillBudgetReservation> {
        if logical_bytes == 0 {
            return Ok(SpillBudgetReservation::default());
        }
        let mut st = self.state.lock();
        let pinned_avail = self
            .config
            .pinned_host_budget_bytes
            .saturating_sub(st.pinned_used)
            .saturating_sub(st.reserved_pinned);
        let nvme_avail = self
            .config
            .nvme_budget_bytes
            .saturating_sub(st.nvme_used)
            .saturating_sub(st.reserved_nvme);

        if logical_bytes <= pinned_avail {
            if let Some(new_res) = st.reserved_pinned.checked_add(logical_bytes) {
                st.reserved_pinned = new_res;
                return Ok(SpillBudgetReservation::new(
                    self.instance_id,
                    logical_bytes,
                    0,
                ));
            }
        }

        let overhead = HEADER_LEN
            + if self.cipher.is_some() {
                cipher::KEY_ID_LEN + cipher::NONCE_LEN + cipher::TAG_LEN
            } else {
                PLAIN_TRAILER_LEN
            };
        let raw_len =
            logical_bytes
                .checked_add(overhead)
                .ok_or_else(|| BoltError::OutOfMemory {
                    device: u32::MAX,
                    requested: logical_bytes,
                    available: pinned_avail.saturating_add(nvme_avail),
                })?;
        let aligned_needed = sector_padded_len(raw_len).ok_or_else(|| BoltError::OutOfMemory {
            device: u32::MAX,
            requested: logical_bytes,
            available: pinned_avail.saturating_add(nvme_avail),
        })?;

        if aligned_needed <= nvme_avail {
            if let Some(new_res) = st.reserved_nvme.checked_add(aligned_needed) {
                st.reserved_nvme = new_res;
                return Ok(SpillBudgetReservation::new(
                    self.instance_id,
                    0,
                    aligned_needed,
                ));
            }
        }

        Err(BoltError::OutOfMemory {
            device: u32::MAX,
            requested: aligned_needed,
            available: pinned_avail.saturating_add(nvme_avail),
        })
    }

    /// Release a spill budget reservation previously acquired with [`Self::reserve_spill_budget`].
    pub fn release_spill_budget(&self, reservation: SpillBudgetReservation) {
        if reservation.is_empty() {
            return;
        }
        if reservation.instance_id != self.instance_id {
            tracing::warn!(
                "ignoring release_spill_budget for reservation from a different SpillManager instance"
            );
            return;
        }
        let mut st = self.state.lock();
        st.reserved_pinned = st.reserved_pinned.saturating_sub(reservation.pinned_bytes);
        st.reserved_nvme = st.reserved_nvme.saturating_sub(reservation.nvme_bytes);
    }

    /// Spill bytes to Tier 1 if budget permits, otherwise fall through to Tier 2 NVMe.
    pub fn spill(&self, data: &[u8]) -> BoltResult<SpillHandle> {
        self.spill_consuming_reservation(data, SpillBudgetReservation::default())
            .map(|(handle, _)| handle)
    }

    /// Charge a Tier 1 block to the pinned budget and allocate its id, or return `None` when
    /// it does not fit.
    fn reserve_pinned_entry(
        &self,
        logical_bytes: usize,
        consume_reserved: usize,
    ) -> BoltResult<Option<u64>> {
        let weight = pinned_entry_weight(logical_bytes);
        let mut st = self.state.lock();
        let effective_reserved = st.reserved_pinned.saturating_sub(consume_reserved);
        let fits = st
            .pinned_used
            .checked_add(effective_reserved)
            .and_then(|used| used.checked_add(weight))
            .is_some_and(|total| total <= self.config.pinned_host_budget_bytes);
        if !fits {
            return Ok(None);
        }
        let id = st.alloc_id()?;
        st.reserved_pinned = effective_reserved;
        st.pinned_used = st.pinned_used.saturating_add(weight);
        Ok(Some(id))
    }

    /// Spill bytes while atomically converting up to `reservation` into actual Tier 1/2 usage,
    /// returning the handle and any unconsumed portion of `reservation`.
    pub fn spill_consuming_reservation(
        &self,
        data: &[u8],
        reservation: SpillBudgetReservation,
    ) -> BoltResult<(SpillHandle, SpillBudgetReservation)> {
        if !reservation.is_empty() && reservation.instance_id != self.instance_id {
            return Err(BoltError::InvalidArgument(
                "spill budget reservation belongs to a different SpillManager instance".into(),
            ));
        }
        let logical_bytes = data.len();
        let consume_pinned = reservation
            .pinned_bytes
            .min(pinned_entry_weight(logical_bytes));
        if let Some(id) = self.reserve_pinned_entry(logical_bytes, consume_pinned)? {
            // Copy outside the lock; `id` is unpublished, so nothing can evict or discard it yet.
            let copy = PinnedCopy {
                manager: self,
                weight: pinned_entry_weight(logical_bytes),
                restore_reserved: consume_pinned,
            };
            let shared: Arc<[u8]> = Arc::from(data);
            copy.publish(id, shared);
            return Ok((
                SpillHandle {
                    instance_id: self.instance_id,
                    id,
                    tier: SpillTier::PinnedHost,
                    logical_bytes,
                    stored_bytes: logical_bytes,
                    encrypted: false,
                },
                SpillBudgetReservation::new(
                    self.instance_id,
                    reservation.pinned_bytes - consume_pinned,
                    reservation.nvme_bytes,
                ),
            ));
        }
        let id = self.state.lock().alloc_id()?;
        let (payload, encrypted, key_id, stored_len, use_slab, key_guard) =
            self.prepare_nvme_payload(id, data)?;
        let (handle, consumed_nvme) = self.commit_nvme_payload(
            NvmeWriteSpec {
                id,
                logical_bytes,
                encrypted,
                key_id,
                stored_len,
                use_slab,
                nvme_reservation: reservation.nvme_bytes,
            },
            payload,
            key_guard,
        )?;
        Ok((
            handle,
            SpillBudgetReservation::new(
                self.instance_id,
                reservation.pinned_bytes,
                reservation.nvme_bytes - consumed_nvme,
            ),
        ))
    }

    /// Force spilling directly to Tier 2 NVMe storage (4 KiB slab-packed for small blocks
    /// or sector-aligned standalone files for large blocks, encrypted if configured).
    ///
    /// Uses buffered I/O unless `linux-direct-io` is enabled on Linux (which requires
    /// `nvme_alignment` to be a multiple of 4096 and falls back to buffered I/O on `EINVAL`).
    pub fn spill_to_nvme(&self, data: &[u8]) -> BoltResult<SpillHandle> {
        let id = self.state.lock().alloc_id()?;
        let (payload, encrypted, key_id, stored_len, use_slab, key_guard) =
            self.prepare_nvme_payload(id, data)?;
        self.commit_nvme_payload(
            NvmeWriteSpec {
                id,
                logical_bytes: data.len(),
                encrypted,
                key_id,
                stored_len,
                use_slab,
                nvme_reservation: 0,
            },
            payload,
            key_guard,
        )
        .map(|(handle, _)| handle)
    }

    /// Write an already-budgeted NVMe block to either its reserved slab slot or a standalone file,
    /// releasing the slab slot on I/O failure. The caller gives back the budget
    /// ([`Self::refund_nvme`]).
    fn write_nvme_backing(
        &self,
        id: u64,
        payload: &NvmePayload<'_>,
        stored_len: usize,
        slab_slot: Option<(u64, PathBuf, u64)>,
        recycled: Option<RecycledStandaloneFile>,
    ) -> BoltResult<NvmeBackingLocation> {
        match slab_slot {
            Some((sid, slab_path, off)) => {
                if let Err(err) = self.write_nvme_payload_slab(sid, &slab_path, off, payload) {
                    let emptied = release_slab_ref(&mut self.state.lock(), sid, stored_len);
                    self.unlink_nvme_backing(emptied.map(|p| (Some(sid), p)));
                    return Err(err);
                }
                Ok(NvmeBackingLocation {
                    path: slab_path,
                    slab_id: Some(sid),
                    standalone_file: None,
                    offset: off,
                })
            }
            None => {
                let (path, file, used_direct) =
                    self.write_nvme_payload_file(id, payload, stored_len, recycled)?;
                Ok(NvmeBackingLocation {
                    path,
                    slab_id: None,
                    standalone_file: Some((file, used_direct)),
                    offset: 0,
                })
            }
        }
    }

    /// Undo a budget charge whose write failed, returning `reserved` bytes to the reservation.
    fn refund_nvme(&self, used: usize, reserved: usize) {
        let mut st = self.state.lock();
        st.nvme_used = st.nvme_used.saturating_sub(used);
        st.reserved_nvme = st.reserved_nvme.saturating_add(reserved);
    }

    /// Whether live plus dead bytes near the NVMe budget make slab compaction worthwhile.
    fn needs_pressure_compaction(&self, st: &SpillState) -> bool {
        let near_budget =
            |bytes: usize| (bytes as u128) * 4 >= (self.config.nvme_budget_bytes as u128) * 3;
        // The slab-count bound skips the scan while disk use cannot be near the budget.
        let slab_cap_bytes = st.slabs.len().saturating_mul(self.config.nvme_alignment);
        if !near_budget(st.nvme_used.saturating_add(slab_cap_bytes)) {
            return false;
        }
        // Dead slab slots still occupy disk, so they count on top of `nvme_used`.
        let mut dead_total = 0usize;
        let mut worthwhile = false;
        for m in st.slabs.values() {
            let dead = m.allocated_bytes.saturating_sub(m.live_bytes);
            dead_total = dead_total.saturating_add(dead);
            worthwhile |=
                !m.compact_failed && dead > 0 && (dead as u128) * 2 >= m.allocated_bytes as u128;
        }
        worthwhile && near_budget(st.nvme_used.saturating_add(dead_total))
    }

    fn commit_nvme_payload(
        &self,
        spec: NvmeWriteSpec,
        payload: NvmePayload<'_>,
        mut key_guard: InflightKeyGuard<'_>,
    ) -> BoltResult<(SpillHandle, usize)> {
        let NvmeWriteSpec {
            id,
            logical_bytes,
            encrypted,
            key_id,
            stored_len,
            use_slab,
            nvme_reservation,
        } = spec;
        // Reserve NVMe budget (and slab slot if small) BEFORE touching disk so concurrent writers cannot oversubscribe.
        let (slab_slot, recycled, pruned, consume_nvme, pressure_compact) = {
            let mut st = self.state.lock();
            let consume_nvme = nvme_reservation.min(stored_len);
            st.reserve_nvme_bytes(stored_len, consume_nvme, self.config.nvme_budget_bytes)?;
            let pressure_compact = self.needs_pressure_compaction(&st);
            let (slot, recycled) = if use_slab {
                match alloc_slab_slot(
                    &mut st,
                    &self.instance_dir,
                    self.config.nvme_alignment,
                    stored_len,
                ) {
                    Ok(s) => (Some(s), None),
                    Err(err) => {
                        st.nvme_used = st.nvme_used.saturating_sub(stored_len);
                        st.reserved_nvme = st.reserved_nvme.saturating_add(consume_nvme);
                        return Err(err);
                    }
                }
            } else {
                (None, st.pop_recycled_standalone(stored_len))
            };
            let pruned = st.prune_recycled_to_budget(self.config.nvme_budget_bytes);
            (slot, recycled, pruned, consume_nvme, pressure_compact)
        };
        if !pruned.is_empty() {
            self.cleanup_nvme_backing(BackingCleanup {
                slab: None,
                standalone: pruned,
            });
        }

        let NvmeBackingLocation {
            path,
            slab_id,
            standalone_file,
            offset,
        } = self
            .write_nvme_backing(id, &payload, stored_len, slab_slot, recycled)
            .inspect_err(|_| self.refund_nvme(stored_len, consume_nvme))?;

        {
            let mut st = self.state.lock();
            st.nvme_files = st.nvme_files.saturating_add(1);
            st.total_spilled = st.total_spilled.saturating_add(logical_bytes as u64);
            st.spill_ops = st.spill_ops.saturating_add(1);
            st.register_nvme_indices(id, slab_id, encrypted, key_id);
            st.entries.insert(
                id,
                SpillEntry::Nvme {
                    path,
                    slab_id,
                    standalone_file,
                    offset,
                    logical_bytes,
                    stored_bytes: stored_len,
                    encrypted,
                    key_id,
                    readers: 0,
                    pending_discard: false,
                },
            );
            key_guard.release_in(&mut st);
        }
        // Trigger pressure compaction only after the new block is written and registered
        // so it is compacted alongside other live blocks instead of stranded in a retired slab.
        if pressure_compact {
            // `compact_slabs` logs each failure; the spill itself has succeeded.
            let _ = self.maybe_compact_slabs(LAZY_COMPACT_MIN_DEAD_RATIO);
        }

        tracing::debug!(
            spill_id = id,
            logical_bytes,
            stored_bytes = stored_len,
            slab_packed = use_slab,
            encrypted,
            "spilled block to NVMe"
        );

        Ok((
            SpillHandle {
                instance_id: self.instance_id,
                id,
                tier: SpillTier::Nvme,
                logical_bytes,
                stored_bytes: stored_len,
                encrypted,
            },
            consume_nvme,
        ))
    }

    fn prepare_read(&self, handle: &SpillHandle) -> BoltResult<PreparedRead<'_>> {
        if handle.instance_id != self.instance_id {
            return Err(BoltError::NotFound(format!(
                "spill handle {} belongs to a different SpillManager instance",
                handle.id
            )));
        }
        let nvme_info = {
            let mut st = self.state.lock();
            let slab_id_opt = match st.entries.get_mut(&handle.id) {
                Some(SpillEntry::PinnedHost { data }) => {
                    return Ok(PreparedRead::Pinned(Arc::clone(data)));
                }
                Some(SpillEntry::Evicting {
                    data,
                    discarded: false,
                }) => return Ok(PreparedRead::Pinned(Arc::clone(data))),
                Some(SpillEntry::Nvme {
                    slab_id,
                    readers,
                    pending_discard: false,
                    ..
                }) => {
                    *readers = readers.saturating_add(1);
                    *slab_id
                }
                Some(SpillEntry::Nvme {
                    pending_discard: true,
                    ..
                })
                | Some(SpillEntry::Evicting {
                    discarded: true, ..
                })
                | Some(SpillEntry::Restoring { .. })
                | None => {
                    return Err(BoltError::NotFound(format!(
                        "spill handle {} not found",
                        handle.id
                    )));
                }
            };
            let slab_flushed_len = slab_id_opt
                .and_then(|sid| st.slabs.get(&sid))
                .map_or(0, |m| m.flushed_len);
            let Some(SpillEntry::Nvme {
                path,
                slab_id,
                standalone_file,
                offset,
                logical_bytes,
                stored_bytes,
                encrypted,
                ..
            }) = st.entries.get(&handle.id)
            else {
                unreachable!()
            };
            NvmeReadSpec {
                path: path.clone(),
                slab_id: *slab_id,
                standalone_file: standalone_file
                    .as_ref()
                    .map(|(f, direct)| (Arc::clone(f), *direct)),
                offset: *offset,
                logical_bytes: *logical_bytes,
                stored_bytes: *stored_bytes,
                encrypted: *encrypted,
                slab_flushed_len,
            }
        };
        Ok(PreparedRead::Nvme(
            nvme_info,
            NvmeReadGuard {
                manager: self,
                id: handle.id,
            },
        ))
    }

    /// Read a spilled block without removing it.
    pub fn read(&self, handle: &SpillHandle) -> BoltResult<Vec<u8>> {
        let mut out = Vec::new();
        self.read_into(handle, &mut out)?;
        Ok(out)
    }

    /// Read a spilled block into `dst`, reusing `dst`'s allocation across calls on
    /// Tier 1 (`PinnedHost`) and unencrypted Tier 2 (`Nvme`) reads.
    pub fn read_into(&self, handle: &SpillHandle, dst: &mut Vec<u8>) -> BoltResult<()> {
        dst.clear();
        match self.prepare_read(handle)? {
            PreparedRead::Pinned(data) => {
                dst.extend_from_slice(&data);
                Ok(())
            }
            PreparedRead::Nvme(spec, _guard) => self.read_nvme_file_into(handle.id, spec, dst),
        }
    }

    /// Read a spilled block without removing it, returning a shared `Arc<[u8]>`.
    ///
    /// For Tier 1 (`PinnedHost`) blocks this clones the backing `Arc` with zero copy;
    /// for Tier 2 (`Nvme`) blocks it delegates to the NVMe read path and wraps the bytes.
    pub fn read_shared(&self, handle: &SpillHandle) -> BoltResult<Arc<[u8]>> {
        match self.prepare_read(handle)? {
            PreparedRead::Pinned(data) => Ok(data),
            PreparedRead::Nvme(spec, _guard) => self.read_nvme_file(handle.id, spec).map(Arc::from),
        }
    }

    /// Read a spilled block and immediately release its Tier 1/2 storage.
    pub fn restore(&self, handle: &SpillHandle) -> BoltResult<Vec<u8>> {
        let mut out = Vec::new();
        self.restore_into(handle, &mut out)?;
        Ok(out)
    }

    /// Read a spilled block into `dst` and immediately release its Tier 1/2 storage,
    /// reusing `dst`'s allocation across calls when possible.
    pub fn restore_into(&self, handle: &SpillHandle, dst: &mut Vec<u8>) -> BoltResult<()> {
        dst.clear();
        if handle.instance_id != self.instance_id {
            return Err(BoltError::NotFound(format!(
                "spill handle {} belongs to a different SpillManager instance",
                handle.id
            )));
        }
        struct RestoringGuard<'a> {
            manager: &'a SpillManager,
            id: u64,
            armed: bool,
        }
        impl Drop for RestoringGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.manager.rollback_restoring(self.id);
                }
            }
        }

        let nvme_info = {
            let mut st = self.state.lock();
            if let Some(SpillEntry::Evicting { data, discarded }) = st.entries.get_mut(&handle.id) {
                if *discarded {
                    return Err(BoltError::NotFound(format!(
                        "spill handle {} not found",
                        handle.id
                    )));
                }
                // The evicting thread releases the pinned charge once it sees `discarded`.
                *discarded = true;
                let data = Arc::clone(data);
                st.total_restored = st.total_restored.saturating_add(data.len() as u64);
                drop(st);
                dst.extend_from_slice(&data);
                return Ok(());
            }
            match st.entries.get(&handle.id) {
                Some(SpillEntry::PinnedHost { .. }) => {
                    let Some(SpillEntry::PinnedHost { data }) = st.entries.remove(&handle.id)
                    else {
                        unreachable!()
                    };
                    st.pinned_ids.remove(&handle.id);
                    st.total_restored = st.total_restored.saturating_add(data.len() as u64);
                    drop(st);
                    // Copy outside the lock, keeping the block charged until its memory is freed.
                    let _charge = PinnedCopy {
                        manager: self,
                        weight: pinned_entry_weight(data.len()),
                        restore_reserved: 0,
                    };
                    dst.extend_from_slice(&data);
                    drop(data);
                    return Ok(());
                }
                Some(SpillEntry::Nvme {
                    pending_discard: false,
                    ..
                }) => {
                    let Some(SpillEntry::Nvme {
                        path,
                        slab_id,
                        standalone_file,
                        offset,
                        logical_bytes,
                        stored_bytes,
                        encrypted,
                        key_id,
                        readers,
                        ..
                    }) = st.entries.remove(&handle.id)
                    else {
                        unreachable!()
                    };
                    let slab_flushed_len = slab_id
                        .and_then(|sid| st.slabs.get(&sid))
                        .map_or(0, |m| m.flushed_len);
                    let spec_file = standalone_file
                        .as_ref()
                        .map(|(f, direct)| (Arc::clone(f), *direct));
                    st.entries.insert(
                        handle.id,
                        SpillEntry::Restoring {
                            path: path.clone(),
                            slab_id,
                            standalone_file,
                            offset,
                            logical_bytes,
                            stored_bytes,
                            encrypted,
                            key_id,
                            readers,
                            discarded: false,
                            restore_done: false,
                        },
                    );
                    NvmeReadSpec {
                        path,
                        slab_id,
                        standalone_file: spec_file,
                        offset,
                        logical_bytes,
                        stored_bytes,
                        encrypted,
                        slab_flushed_len,
                    }
                }
                Some(SpillEntry::Nvme {
                    pending_discard: true,
                    ..
                })
                | Some(SpillEntry::Evicting { .. })
                | Some(SpillEntry::Restoring { .. })
                | None => {
                    return Err(BoltError::NotFound(format!(
                        "spill handle {} not found",
                        handle.id
                    )));
                }
            }
        };

        // Read outside lock while entry is marked Restoring to prevent double-restore or early unlink;
        // guard rolls back to Nvme (or finalizes concurrent discard) even if read/decrypt panics.
        let mut guard = RestoringGuard {
            manager: self,
            id: handle.id,
            armed: true,
        };
        self.read_nvme_file_into(handle.id, nvme_info, dst)?;
        guard.armed = false;
        let cleanup = {
            let mut st = self.state.lock();
            let (restored_bytes, defer) = match st.entries.get_mut(&handle.id) {
                Some(SpillEntry::Restoring {
                    logical_bytes,
                    readers,
                    restore_done,
                    ..
                }) => {
                    let bytes = *logical_bytes as u64;
                    if *readers > 0 {
                        *restore_done = true;
                        (bytes, true)
                    } else {
                        (bytes, false)
                    }
                }
                _ => (0, true),
            };
            st.total_restored = st.total_restored.saturating_add(restored_bytes);
            if defer {
                BackingCleanup::default()
            } else if let Some(SpillEntry::Restoring {
                path,
                slab_id,
                standalone_file,
                stored_bytes,
                key_id,
                ..
            }) = st.entries.remove(&handle.id)
            {
                st.unregister_nvme_indices(handle.id, slab_id, key_id);
                release_nvme_backing(
                    &mut st,
                    path,
                    slab_id,
                    standalone_file,
                    stored_bytes,
                    self.config.nvme_budget_bytes,
                )
            } else {
                BackingCleanup::default()
            }
        };
        self.cleanup_nvme_backing(cleanup);
        Ok(())
    }

    fn rollback_restoring(&self, id: u64) {
        // Transient read/checksum error or panic preserves the entry unless concurrently discarded.
        let cleanup = {
            let mut st = self.state.lock();
            let defer_discard = matches!(
                st.entries.get(&id),
                Some(SpillEntry::Restoring {
                    readers,
                    discarded: true,
                    ..
                }) if *readers > 0
            );
            if defer_discard {
                if let Some(SpillEntry::Restoring { restore_done, .. }) = st.entries.get_mut(&id) {
                    *restore_done = true;
                }
                BackingCleanup::default()
            } else {
                match st.entries.remove(&id) {
                    Some(SpillEntry::Restoring {
                        path,
                        slab_id,
                        standalone_file,
                        stored_bytes,
                        key_id,
                        discarded: true,
                        ..
                    }) => {
                        st.unregister_nvme_indices(id, slab_id, key_id);
                        release_nvme_backing(
                            &mut st,
                            path,
                            slab_id,
                            standalone_file,
                            stored_bytes,
                            self.config.nvme_budget_bytes,
                        )
                    }
                    Some(SpillEntry::Restoring {
                        path,
                        slab_id,
                        standalone_file,
                        offset,
                        logical_bytes,
                        stored_bytes,
                        encrypted,
                        key_id,
                        readers,
                        discarded: false,
                        ..
                    }) => {
                        st.entries.insert(
                            id,
                            SpillEntry::Nvme {
                                path,
                                slab_id,
                                standalone_file,
                                offset,
                                logical_bytes,
                                stored_bytes,
                                encrypted,
                                key_id,
                                readers,
                                pending_discard: false,
                            },
                        );
                        BackingCleanup::default()
                    }
                    other => {
                        if let Some(entry) = other {
                            st.entries.insert(id, entry);
                        }
                        BackingCleanup::default()
                    }
                }
            }
        };
        self.cleanup_nvme_backing(cleanup);
    }

    /// Release a spilled block without reading it back.
    pub fn discard(&self, handle: &SpillHandle) -> BoltResult<()> {
        if handle.instance_id != self.instance_id {
            tracing::warn!(
                spill_id = handle.id,
                "ignoring discard of spill handle from a different SpillManager instance"
            );
            return Ok(());
        }
        let cleanup = {
            let mut st = self.state.lock();
            if let Some(
                SpillEntry::Evicting { discarded, .. } | SpillEntry::Restoring { discarded, .. },
            ) = st.entries.get_mut(&handle.id)
            {
                *discarded = true;
                return Ok(());
            }
            if let Some(SpillEntry::Nvme {
                readers,
                pending_discard,
                ..
            }) = st.entries.get_mut(&handle.id)
            {
                if *readers > 0 || *pending_discard {
                    *pending_discard = true;
                    return Ok(());
                }
            }
            let Some(entry) = st.entries.remove(&handle.id) else {
                return Ok(());
            };
            match entry {
                SpillEntry::PinnedHost { data } => {
                    st.pinned_ids.remove(&handle.id);
                    st.pinned_used = st
                        .pinned_used
                        .saturating_sub(pinned_entry_weight(data.len()));
                    BackingCleanup::default()
                }
                SpillEntry::Nvme {
                    path,
                    slab_id,
                    standalone_file,
                    stored_bytes,
                    key_id,
                    ..
                } => {
                    st.unregister_nvme_indices(handle.id, slab_id, key_id);
                    release_nvme_backing(
                        &mut st,
                        path,
                        slab_id,
                        standalone_file,
                        stored_bytes,
                        self.config.nvme_budget_bytes,
                    )
                }
                SpillEntry::Evicting { .. } | SpillEntry::Restoring { .. } => {
                    BackingCleanup::default()
                }
            }
        };
        self.cleanup_nvme_backing(cleanup);
        Ok(())
    }

    /// Demote oldest Tier 1 pinned entries to Tier 2 NVMe until `target_bytes` of
    /// pinned-budget weight are selected (empty entries count as a 1-byte floor weight),
    /// returning the total logical payload bytes moved to NVMe (excluding that floor).
    pub fn evict_pinned_to_nvme(&self, target_bytes: usize) -> BoltResult<usize> {
        let mut candidates: Vec<(u64, Arc<[u8]>)> = Vec::new();
        let mut freed = 0usize;
        {
            let mut st = self.state.lock();
            while freed < target_bytes {
                let Some(id) = st.pinned_ids.pop_first() else {
                    break;
                };
                if let Some(SpillEntry::PinnedHost { data }) = st.entries.remove(&id) {
                    let weight = pinned_entry_weight(data.len());
                    freed = freed.saturating_add(weight);
                    // Keep `pinned_used` charged until NVMe commit so rollback never overshoots budget.
                    st.entries.insert(
                        id,
                        SpillEntry::Evicting {
                            data: Arc::clone(&data),
                            discarded: false,
                        },
                    );
                    candidates.push((id, data));
                }
            }
        }

        struct EvictRollbackGuard<'a> {
            manager: &'a SpillManager,
            current: Option<(u64, Arc<[u8]>)>,
            pending: VecDeque<(u64, Arc<[u8]>)>,
        }
        impl Drop for EvictRollbackGuard<'_> {
            fn drop(&mut self) {
                if let Some((id, data)) = self.current.take() {
                    self.manager
                        .rollback_eviction(id, data, std::mem::take(&mut self.pending));
                } else if let Some((id, data)) = self.pending.pop_front() {
                    self.manager
                        .rollback_eviction(id, data, std::mem::take(&mut self.pending));
                }
            }
        }

        let mut guard = EvictRollbackGuard {
            manager: self,
            current: None,
            pending: VecDeque::from(candidates),
        };
        let mut moved = 0usize;
        while let Some((id, data)) = guard.pending.pop_front() {
            let data_len = data.len();
            guard.current = Some((id, data));
            if self.state.lock().take_dead_evicting(id, data_len) {
                guard.current = None;
                continue;
            }
            let (payload, encrypted, key_id, stored_len, use_slab, mut key_guard) = {
                let (cur_id, cur_data) = guard.current.as_ref().expect("current set");
                self.prepare_nvme_payload(*cur_id, cur_data)?
            };

            // Pre-reserve NVMe budget (and slab slot if small) BEFORE touching disk.
            let mut retried_compact = false;
            let Some((slab_slot, recycled, pruned)) = (loop {
                let outcome = {
                    let mut st = self.state.lock();
                    if st.take_dead_evicting(id, data_len) {
                        break None;
                    }
                    match st.reserve_nvme_bytes(stored_len, 0, self.config.nvme_budget_bytes) {
                        Err(err) => Err(err),
                        Ok(()) => {
                            let slot_res = if use_slab {
                                alloc_slab_slot(
                                    &mut st,
                                    &self.instance_dir,
                                    self.config.nvme_alignment,
                                    stored_len,
                                )
                                .map(|s| (Some(s), None))
                            } else {
                                Ok((None, st.pop_recycled_standalone(stored_len)))
                            };
                            match slot_res {
                                Ok((slot, recycled)) => {
                                    let pruned =
                                        st.prune_recycled_to_budget(self.config.nvme_budget_bytes);
                                    Ok((slot, recycled, pruned))
                                }
                                Err(err) => {
                                    st.nvme_used = st.nvme_used.saturating_sub(stored_len);
                                    Err(err)
                                }
                            }
                        }
                    }
                };
                match outcome {
                    Ok(reserved) => break Some(reserved),
                    Err(BoltError::OutOfMemory { .. }) if !retried_compact => {
                        retried_compact = true;
                        let _ = self.maybe_compact_slabs(LAZY_COMPACT_MIN_DEAD_RATIO);
                    }
                    Err(err) => return Err(err),
                }
            }) else {
                drop(payload);
                guard.current = None;
                continue;
            };
            if !pruned.is_empty() {
                self.cleanup_nvme_backing(BackingCleanup {
                    slab: None,
                    standalone: pruned,
                });
            }

            let NvmeBackingLocation {
                path,
                slab_id,
                standalone_file,
                offset,
            } = self
                .write_nvme_backing(id, &payload, stored_len, slab_slot, recycled)
                .inspect_err(|_| self.refund_nvme(stored_len, 0))?;

            let (_, data) = guard.current.take().expect("current set");
            let cleanup = {
                let mut st = self.state.lock();
                st.pinned_used = st
                    .pinned_used
                    .saturating_sub(pinned_entry_weight(data.len()));
                let cleanup = if matches!(
                    st.entries.get(&id),
                    Some(SpillEntry::Evicting {
                        discarded: true,
                        ..
                    }) | None
                ) {
                    st.entries.remove(&id);
                    st.nvme_used = st.nvme_used.saturating_sub(stored_len);
                    match slab_id {
                        None => BackingCleanup {
                            slab: None,
                            standalone: vec![(
                                standalone_file.and_then(|(f, _)| Arc::try_unwrap(f).ok()),
                                path,
                            )],
                        },
                        Some(sid) => BackingCleanup {
                            slab: release_slab_ref(&mut st, sid, stored_len).map(|p| (sid, p)),
                            standalone: Vec::new(),
                        },
                    }
                } else {
                    let moved_len = data.len();
                    st.nvme_files = st.nvme_files.saturating_add(1);
                    st.register_nvme_indices(id, slab_id, encrypted, key_id);
                    st.entries.insert(
                        id,
                        SpillEntry::Nvme {
                            path,
                            slab_id,
                            standalone_file,
                            offset,
                            logical_bytes: moved_len,
                            stored_bytes: stored_len,
                            encrypted,
                            key_id,
                            readers: 0,
                            pending_discard: false,
                        },
                    );
                    moved = moved.saturating_add(moved_len);
                    BackingCleanup::default()
                };
                key_guard.release_in(&mut st);
                cleanup
            };
            self.cleanup_nvme_backing(cleanup);
            if self.needs_pressure_compaction(&self.state.lock()) {
                // `compact_slabs` logs each failure; the eviction itself has succeeded.
                let _ = self.maybe_compact_slabs(LAZY_COMPACT_MIN_DEAD_RATIO);
            }
        }
        Ok(moved)
    }

    fn rollback_eviction(&self, id: u64, data: Arc<[u8]>, pending: VecDeque<(u64, Arc<[u8]>)>) {
        let mut st = self.state.lock();
        if !matches!(
            st.entries.get(&id),
            Some(SpillEntry::Evicting {
                discarded: true,
                ..
            }) | None
        ) {
            st.entries.insert(id, SpillEntry::PinnedHost { data });
            st.pinned_ids.insert(id);
        } else {
            st.entries.remove(&id);
            st.pinned_used = st
                .pinned_used
                .saturating_sub(pinned_entry_weight(data.len()));
        }
        for (rem_id, rem_data) in pending {
            if !matches!(
                st.entries.get(&rem_id),
                Some(SpillEntry::Evicting {
                    discarded: true,
                    ..
                }) | None
            ) {
                st.entries
                    .insert(rem_id, SpillEntry::PinnedHost { data: rem_data });
                st.pinned_ids.insert(rem_id);
            } else {
                st.entries.remove(&rem_id);
                st.pinned_used = st
                    .pinned_used
                    .saturating_sub(pinned_entry_weight(rem_data.len()));
            }
        }
    }

    /// Run [`Self::compact_slabs`] only when at least one non-busy slab has dead
    /// bytes meeting `min_dead_ratio`, avoiding lock churn and I/O otherwise.
    pub fn maybe_compact_slabs(&self, min_dead_ratio: f64) -> BoltResult<usize> {
        if !min_dead_ratio.is_finite() || !(0.0..=1.0).contains(&min_dead_ratio) {
            return Err(BoltError::InvalidArgument(format!(
                "min_dead_ratio must be in [0.0, 1.0], got {min_dead_ratio}"
            )));
        }
        let needs_compaction = {
            let st = self.state.lock();
            st.slabs.values().any(|meta| {
                let dead = meta.allocated_bytes.saturating_sub(meta.live_bytes);
                if meta.compact_failed
                    || dead == 0
                    || meta.allocated_bytes == 0
                    || (dead as f64 / meta.allocated_bytes as f64) < min_dead_ratio
                    || meta.live_blocks > meta.entry_ids.len()
                {
                    return false;
                }
                !meta.entry_ids.iter().any(|id| match st.entries.get(id) {
                    Some(SpillEntry::Nvme {
                        readers,
                        pending_discard,
                        ..
                    }) => *readers > 0 || *pending_discard,
                    Some(SpillEntry::Restoring { .. }) => true,
                    _ => false,
                })
            })
        };
        if needs_compaction {
            self.compact_slabs(min_dead_ratio)
        } else {
            Ok(0)
        }
    }

    /// Rewrite live blocks out of fragmented slabs whose dead-byte ratio is
    /// `>= min_dead_ratio` (and have `> 0` dead bytes) — or slabs and standalone
    /// files carrying blocks encrypted under a rotated-out key — into fresh files,
    /// batching adjacent unchanged live slab slots into contiguous reads/writes,
    /// lazily re-encrypting rotated-key blocks under the cipher's active key,
    /// updating metadata atomically, and unlinking the reclaimed old files.
    ///
    /// Serialized via an internal lock so concurrent compaction calls cannot overshoot
    /// physical `nvme_budget_bytes`. Returns the number of old slabs reclaimed and
    /// standalone files re-encrypted.
    ///
    /// A slab or standalone file that fails (e.g. a damaged block) is logged and left as it
    /// is; the others are still processed, and then the first failure is returned.
    pub fn compact_slabs(&self, min_dead_ratio: f64) -> BoltResult<usize> {
        if !min_dead_ratio.is_finite() || !(0.0..=1.0).contains(&min_dead_ratio) {
            return Err(BoltError::InvalidArgument(format!(
                "min_dead_ratio must be in [0.0, 1.0], got {min_dead_ratio}"
            )));
        }

        let _compact_guard = self.compact_lock.lock();
        // Reclaim any idle recycled standalone files so compaction frees all unused NVMe disk space.
        let recycled_to_unlink: Vec<(Option<File>, PathBuf)> = {
            let mut st = self.state.lock();
            st.recycled_standalone
                .drain(..)
                .map(|r| (Some(r.file), r.path))
                .collect()
        };
        if !recycled_to_unlink.is_empty() {
            self.cleanup_nvme_backing(BackingCleanup {
                slab: None,
                standalone: recycled_to_unlink,
            });
        }
        let active_key_id = self.cipher.as_ref().and_then(|c| c.current_key_id());

        // Identify fragmented or stale-key slabs (and stale-key standalone files)
        // without active readers/restores and pin live blocks.
        let (mut blocks_to_move, standalone_to_reencrypt): (
            Vec<CompactBlock>,
            Vec<StandaloneReencrypt>,
        ) = {
            let mut st = self.state.lock();
            let candidate_slabs: Vec<u64> = st
                .slabs
                .iter()
                .filter_map(|(&sid, meta)| {
                    if meta.allocated_bytes == 0 || meta.live_blocks > meta.entry_ids.len() {
                        return None;
                    }
                    let mut busy = false;
                    let mut has_stale = false;
                    for id in &meta.entry_ids {
                        match st.entries.get(id) {
                            Some(SpillEntry::Nvme {
                                readers,
                                pending_discard,
                                encrypted,
                                key_id,
                                ..
                            }) => {
                                if *readers > 0 || *pending_discard {
                                    busy = true;
                                    break;
                                }
                                if *encrypted && active_key_id.is_some() && *key_id != active_key_id
                                {
                                    has_stale = true;
                                }
                            }
                            Some(SpillEntry::Restoring { .. }) => {
                                busy = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if busy {
                        return None;
                    }
                    if has_stale {
                        return Some(sid);
                    }
                    let dead_bytes = meta.allocated_bytes.saturating_sub(meta.live_bytes);
                    if dead_bytes == 0 {
                        return None;
                    }
                    let dead_ratio = dead_bytes as f64 / meta.allocated_bytes as f64;
                    (dead_ratio >= min_dead_ratio).then_some(sid)
                })
                .collect();

            if st
                .active_slab
                .as_ref()
                .is_some_and(|(aid, _, _)| candidate_slabs.contains(aid))
            {
                st.active_slab = None;
            }

            let mut to_move = Vec::new();
            for sid in candidate_slabs {
                let ids: Vec<u64> = st
                    .slabs
                    .get(&sid)
                    .map(|m| m.entry_ids.iter().copied().collect())
                    .unwrap_or_default();
                for id in ids {
                    if let Some(SpillEntry::Nvme {
                        path,
                        slab_id: Some(entry_sid),
                        offset,
                        logical_bytes,
                        stored_bytes,
                        encrypted,
                        key_id,
                        readers,
                        pending_discard: false,
                        ..
                    }) = st.entries.get_mut(&id)
                    {
                        *readers = readers.saturating_add(1);
                        let needs_reencrypt =
                            *encrypted && active_key_id.is_some() && *key_id != active_key_id;
                        to_move.push(CompactBlock {
                            id,
                            slab_id: *entry_sid,
                            path: path.clone(),
                            offset: *offset,
                            stored_bytes: *stored_bytes,
                            logical_bytes: *logical_bytes,
                            key_id: *key_id,
                            needs_reencrypt,
                        });
                    }
                }
            }

            let mut standalone_reenc = Vec::new();
            if active_key_id.is_some() {
                let standalone_ids: Vec<u64> = st.keyed_standalone_ids.iter().copied().collect();
                for id in standalone_ids {
                    if let Some(SpillEntry::Nvme {
                        path,
                        slab_id: None,
                        standalone_file,
                        offset,
                        logical_bytes,
                        stored_bytes,
                        encrypted: true,
                        key_id,
                        readers,
                        pending_discard: false,
                    }) = st.entries.get_mut(&id)
                    {
                        if *key_id != active_key_id && *readers == 0 {
                            *readers = readers.saturating_add(1);
                            standalone_reenc.push(StandaloneReencrypt {
                                id,
                                path: path.clone(),
                                standalone_file: standalone_file
                                    .as_ref()
                                    .map(|(f, direct)| (Arc::clone(f), *direct)),
                                offset: *offset,
                                logical_bytes: *logical_bytes,
                                stored_bytes: *stored_bytes,
                            });
                        }
                    }
                }
            }
            (to_move, standalone_reenc)
        };

        if blocks_to_move.is_empty() && standalone_to_reencrypt.is_empty() {
            return Ok(0);
        }
        // Sort by (slab_id, offset) so adjacent live slots can be read/written in batches.
        blocks_to_move.sort_by_key(|b| (b.slab_id, b.offset));

        // Declared BEFORE the read guards so Rust drops the guards first (releasing reader
        // pins) and still unlinks reclaimed slabs on an early exit.
        let mut run = CompactRun {
            manager: self,
            unlink: Vec::new(),
            reclaimed_slabs: FastHashSet::default(),
            failure: None,
        };

        // Guard ensures pinned reader counts are released even on early I/O error.
        let mut guards: Vec<Option<NvmeReadGuard<'_>>> = blocks_to_move
            .iter()
            .map(|b| {
                Some(NvmeReadGuard {
                    manager: self,
                    id: b.id,
                })
            })
            .collect();
        let standalone_guards: Vec<NvmeReadGuard<'_>> = standalone_to_reencrypt
            .iter()
            .map(|s| NvmeReadGuard {
                manager: self,
                id: s.id,
            })
            .collect();

        let max_batch_bytes = self.config.nvme_alignment.min(MAX_COMPACT_BATCH_BYTES);
        let mut start = 0usize;
        let mut batch_buf: Vec<u8> = Vec::new();

        while start < blocks_to_move.len() {
            let old_sid = blocks_to_move[start].slab_id;
            let run_start_off = blocks_to_move[start].offset;
            let mut end = start + 1;
            let mut prev_end_off =
                run_start_off.saturating_add(blocks_to_move[start].stored_bytes as u64);
            if !blocks_to_move[start].needs_reencrypt {
                while end < blocks_to_move.len() {
                    let b = &blocks_to_move[end];
                    let batch_span = b
                        .offset
                        .saturating_add(b.stored_bytes as u64)
                        .saturating_sub(run_start_off);
                    if b.needs_reencrypt
                        || b.slab_id != old_sid
                        || b.offset != prev_end_off
                        || batch_span > max_batch_bytes as u64
                    {
                        break;
                    }
                    prev_end_off = b.offset.saturating_add(b.stored_bytes as u64);
                    end += 1;
                }
            }

            let batch = &blocks_to_move[start..end];
            if let Err(err) = self.compact_batch(batch, &mut run, &mut batch_buf) {
                tracing::warn!(slab_id = old_sid, error = %err, "slab compaction failed; skipping slab");
                if let Some(meta) = self.state.lock().slabs.get_mut(&old_sid) {
                    meta.compact_failed = true;
                }
                run.failure.get_or_insert(err);
                while blocks_to_move
                    .get(end)
                    .is_some_and(|b| b.slab_id == old_sid)
                {
                    end += 1;
                }
            }
            for guard in &mut guards[start..end] {
                drop(guard.take());
            }

            start = end;
        }
        drop(guards);
        run.unlink_reclaimed();

        let mut reencrypted_standalone = 0usize;
        for (block, read_guard) in standalone_to_reencrypt.into_iter().zip(standalone_guards) {
            let id = block.id;
            match self.reencrypt_standalone(block, &mut run) {
                Ok(done) => reencrypted_standalone += usize::from(done),
                Err(err) => {
                    tracing::warn!(spill_id = id, error = %err, "standalone spill re-encryption failed; skipping file");
                    run.failure.get_or_insert(err);
                }
            }
            drop(read_guard);
        }

        match run.failure.take() {
            Some(err) => Err(err),
            None => Ok(run.reclaimed_slabs.len() + reencrypted_standalone),
        }
    }

    /// Move one run of adjacent live blocks of a single slab into fresh slabs. The caller
    /// holds a reader pin on every block.
    fn compact_batch(
        &self,
        batch: &[CompactBlock],
        run: &mut CompactRun<'_>,
        buf: &mut Vec<u8>,
    ) -> BoltResult<()> {
        let raw_lens = self.read_compact_batch(batch, buf)?;
        if batch[0].needs_reencrypt {
            let (rel, raw_len) = raw_lens[0];
            let ciphertext = &buf[rel + HEADER_LEN..rel + raw_len];
            return self.reencrypt_slab_block(&batch[0], ciphertext, run);
        }

        // Allocate destination slots for the batch.
        let dests: Vec<(u64, PathBuf, u64)> = {
            let mut st = self.state.lock();
            let mut out = Vec::with_capacity(batch.len());
            for b in batch {
                match alloc_slab_slot(
                    &mut st,
                    &self.instance_dir,
                    self.config.nvme_alignment,
                    b.stored_bytes,
                ) {
                    Ok(slot) => out.push(slot),
                    Err(err) => {
                        for (prev_b, (sid, _, _)) in batch.iter().zip(out) {
                            let _ = release_slab_ref(&mut st, sid, prev_b.stored_bytes);
                        }
                        return Err(err);
                    }
                }
            }
            out
        };

        let write_res = self.write_compact_batch(&dests, buf, &raw_lens);
        let mut st = self.state.lock();
        for (b, (sid, path, offset)) in batch.iter().zip(dests) {
            let new = NvmeBackingLocation {
                path,
                slab_id: Some(sid),
                standalone_file: None,
                offset,
            };
            let swapped = if write_res.is_ok() {
                st.swap_backing(b.id, new, b.stored_bytes, b.key_id)
            } else {
                Err(new)
            };
            run.release_unused(&mut st, swapped, b.stored_bytes);
        }
        write_res
    }

    /// Write a batch into its destination slots, one write per target slab: slots that
    /// [`alloc_slab_slot`] hands out in a row are adjacent there, and so are they in `buf`.
    fn write_compact_batch(
        &self,
        dests: &[(u64, PathBuf, u64)],
        buf: &[u8],
        raw_lens: &[(usize, usize)],
    ) -> BoltResult<()> {
        let mut first = 0usize;
        for slots in dests.chunk_by(|a, b| a.0 == b.0) {
            let (sid, path, offset) = &slots[0];
            let next = first + slots.len();
            let (last_rel, last_len) = raw_lens[next - 1];
            let bytes = &buf[raw_lens[first].0..last_rel + last_len];
            let file = self.get_or_open_slab_fd(*sid, path, true)?;
            write_all_at(&file, bytes, *offset)?;
            if self.sync_on_write {
                file.sync_data()?;
            }
            if let Some(meta) = self.state.lock().slabs.get_mut(sid) {
                meta.flushed_len = meta.flushed_len.max(offset + bytes.len() as u64);
            }
            first = next;
        }
        Ok(())
    }

    /// Read a batch from its slab into reusable `buf`, returning each block's validated
    /// `(offset, framed length)` with trailing slot slack zeroed.
    fn read_compact_batch(
        &self,
        batch: &[CompactBlock],
        buf: &mut Vec<u8>,
    ) -> BoltResult<Vec<(usize, usize)>> {
        let old_sid = batch[0].slab_id;
        let run_start_off = batch[0].offset;
        let last = &batch[batch.len() - 1];
        let prev_end_off = last.offset.saturating_add(last.stored_bytes as u64);
        let old_file = self.get_or_open_slab_fd(old_sid, &batch[0].path, false)?;
        let old_file_len = self
            .state
            .lock()
            .slabs
            .get(&old_sid)
            .map_or(0, |m| m.flushed_len);
        let span_bytes = usize::try_from(
            prev_end_off
                .saturating_sub(run_start_off)
                .min(old_file_len.saturating_sub(run_start_off)),
        )
        .map_err(|_| BoltError::Internal("slab compaction batch size overflow".into()))?;
        buf.clear();
        buf.resize(span_bytes, 0);
        if span_bytes > 0 {
            read_exact_at(&old_file, buf, run_start_off)?;
        }
        drop(old_file);

        let mut raw_lens = Vec::with_capacity(batch.len());
        for b in batch {
            let rel = (b.offset - run_start_off) as usize;
            let slot_end = rel.saturating_add(b.stored_bytes).min(buf.len());
            let slot = buf.get_mut(rel..slot_end).unwrap_or_default();
            let raw_len = framed_len(slot)?;
            slot[raw_len..].fill(0);
            raw_lens.push((rel, raw_len));
        }
        Ok(raw_lens)
    }

    /// Re-encrypt one slab block under the active key into a fresh slab slot, or into a
    /// standalone file when it outgrew the slab limit.
    fn reencrypt_slab_block(
        &self,
        b: &CompactBlock,
        ciphertext: &[u8],
        run: &mut CompactRun<'_>,
    ) -> BoltResult<()> {
        let cipher = self.cipher.as_ref().ok_or_else(|| {
            BoltError::SecurityViolation(
                "encrypted spill block cannot be re-encrypted without cipher".into(),
            )
        })?;
        let plaintext = zeroize::Zeroizing::new(cipher.decrypt(ciphertext, &self.block_aad(b.id))?);
        if plaintext.len() != b.logical_bytes {
            return Err(BoltError::Internal(format!(
                "spill size mismatch during compaction re-encrypt: expected {}, got {}",
                b.logical_bytes,
                plaintext.len()
            )));
        }
        self.rewrite_block(b.id, b.stored_bytes, &plaintext, run)?;
        Ok(())
    }

    /// Re-encrypt one standalone file under the active key. Returns `false` when the block was
    /// discarded or restored meanwhile.
    fn reencrypt_standalone(
        &self,
        s: StandaloneReencrypt,
        run: &mut CompactRun<'_>,
    ) -> BoltResult<bool> {
        let plaintext = zeroize::Zeroizing::new(self.read_nvme_file(
            s.id,
            NvmeReadSpec {
                path: s.path,
                slab_id: None,
                standalone_file: s.standalone_file,
                offset: s.offset,
                logical_bytes: s.logical_bytes,
                stored_bytes: s.stored_bytes,
                encrypted: true,
                slab_flushed_len: 0,
            },
        )?);
        self.rewrite_block(s.id, s.stored_bytes, &plaintext, run)
    }

    /// Encrypt a pinned block under the active key into a fresh backing and move the block there.
    /// Only the growth over `old_stored` is charged to the budget. Returns `false` when the block
    /// was discarded or restored meanwhile.
    fn rewrite_block(
        &self,
        id: u64,
        old_stored: usize,
        plaintext: &[u8],
        run: &mut CompactRun<'_>,
    ) -> BoltResult<bool> {
        let (payload, _, key_id, stored_len, use_slab, mut key_guard) =
            self.prepare_nvme_payload(id, plaintext)?;
        let growth = stored_len.saturating_sub(old_stored);
        let budget = self.config.nvme_budget_bytes;
        let (file_tag, slab_slot, pruned) = {
            let mut st = self.state.lock();
            let tag = st.alloc_id()?;
            st.reserve_nvme_bytes(growth, 0, budget)?;
            let slot = if use_slab {
                let slab_cap = self.config.nvme_alignment;
                match alloc_slab_slot(&mut st, &self.instance_dir, slab_cap, stored_len) {
                    Ok(s) => Some(s),
                    Err(err) => {
                        st.nvme_used = st.nvme_used.saturating_sub(growth);
                        return Err(err);
                    }
                }
            } else {
                None
            };
            (tag, slot, st.prune_recycled_to_budget(budget))
        };
        self.cleanup_nvme_backing(BackingCleanup {
            slab: None,
            standalone: pruned,
        });
        let new = self
            .write_nvme_backing(file_tag, &payload, stored_len, slab_slot, None)
            .inspect_err(|_| self.refund_nvme(growth, 0))?;

        let mut st = self.state.lock();
        let swapped = st.swap_backing(id, new, stored_len, key_id);
        let moved = swapped.is_ok();
        let (unused_stored, freed) = if moved {
            (old_stored, old_stored.saturating_sub(stored_len))
        } else {
            (stored_len, growth)
        };
        st.nvme_used = st.nvme_used.saturating_sub(freed);
        let unused_file = run.release_unused(&mut st, swapped, unused_stored);
        key_guard.release_in(&mut st);
        drop(st);
        self.cleanup_nvme_backing(BackingCleanup {
            slab: None,
            standalone: unused_file.into_iter().collect(),
        });
        Ok(moved)
    }

    /// Return the lowest encryption `key_id` currently referenced by any live NVMe block
    /// or in-flight encryption, or `None` if no live or in-flight block carries a key ID.
    pub fn min_live_key_id(&self) -> Option<u64> {
        let st = self.state.lock();
        let entry_min = st.live_key_ids.keys().next().copied();
        let inflight_min = st.inflight_key_ids.keys().next().copied();
        match (entry_min, inflight_min) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// Return the number of active slab files currently tracked by this manager.
    pub fn active_slab_files(&self) -> usize {
        self.state.lock().slabs.len()
    }

    /// Return the backing NVMe file path if the handle currently resides on Tier 2.
    pub fn nvme_file_path(&self, handle: &SpillHandle) -> Option<PathBuf> {
        if handle.instance_id != self.instance_id {
            return None;
        }
        let st = self.state.lock();
        match st.entries.get(&handle.id) {
            Some(SpillEntry::Nvme {
                path,
                pending_discard: false,
                ..
            }) => Some(path.clone()),
            _ => None,
        }
    }

    pub fn stats(&self) -> SpillStats {
        let st = self.state.lock();
        SpillStats {
            pinned_used_bytes: st.pinned_used,
            nvme_used_bytes: st.nvme_used,
            total_spilled_bytes: st.total_spilled,
            total_restored_bytes: st.total_restored,
            spill_ops: st.spill_ops,
            nvme_spill_files: st.nvme_files,
        }
    }

    fn prepare_nvme_payload<'a>(
        &self,
        id: u64,
        data: &'a [u8],
    ) -> BoltResult<(
        NvmePayload<'a>,
        bool,
        Option<u64>,
        usize,
        bool,
        InflightKeyGuard<'_>,
    )> {
        let mut key_guard = InflightKeyGuard::begin(self);
        let aad = self.block_aad(id);
        let (payload, encrypted, key_id, payload_len) = match &self.cipher {
            Some(cipher) => {
                let (ct, key_id) = cipher.encrypt_with_key_id(data, &aad)?;
                key_guard.replace(key_id);
                let len = ct.len();
                (NvmePayload::Encrypted(ct), true, key_id, len)
            }
            None => {
                let len = data
                    .len()
                    .checked_add(PLAIN_TRAILER_LEN)
                    .ok_or_else(|| BoltError::Internal("spill block size overflow".into()))?;
                (
                    NvmePayload::Plain {
                        data,
                        checksum: bolt_core_spi::crc32c(data),
                    },
                    false,
                    None,
                    len,
                )
            }
        };

        let raw_len = HEADER_LEN
            .checked_add(payload_len)
            .ok_or_else(|| BoltError::Internal("spill block size overflow".into()))?;
        let use_slab = raw_len < self.config.nvme_alignment;
        let stored_len = sector_padded_len(raw_len)
            .ok_or_else(|| BoltError::Internal("spill block alignment overflow".into()))?;
        Ok((payload, encrypted, key_id, stored_len, use_slab, key_guard))
    }

    fn write_nvme_payload_slab(
        &self,
        slab_id: u64,
        path: &Path,
        offset: u64,
        payload: &NvmePayload<'_>,
    ) -> BoltResult<()> {
        let file = self.get_or_open_slab_fd(slab_id, path, true)?;
        let written = write_slab_payload_coalesced(&file, offset, payload)?;
        if self.sync_on_write {
            file.sync_data()?;
        }
        let end_off = offset.saturating_add(written);
        if let Some(meta) = self.state.lock().slabs.get_mut(&slab_id) {
            meta.flushed_len = meta.flushed_len.max(end_off);
        }
        Ok(())
    }

    fn write_nvme_payload_file(
        &self,
        id: u64,
        payload: &NvmePayload<'_>,
        aligned_len: usize,
        recycled: Option<RecycledStandaloneFile>,
    ) -> BoltResult<(PathBuf, Arc<File>, bool)> {
        let want_direct = self.direct_io_enabled.load(Ordering::Acquire);
        let (path, reused) = match recycled {
            Some(r) => (
                r.path,
                Some((r.file, r.allocated_bytes, r.written_end, r.direct_io)),
            ),
            None => (
                self.instance_dir.join(format!("spill-{id:016x}.bolt")),
                None,
            ),
        };
        let write_res = (|| -> std::io::Result<(File, bool)> {
            let (mut file, mut used_direct, prev_written_end) = match reused {
                Some((mut f, prev_len, written_end, prev_direct)) if prev_direct == want_direct => {
                    let prev_end = if !prev_direct {
                        usize::try_from(written_end.max(prev_len as u64))
                            .unwrap_or(aligned_len)
                            .min(aligned_len)
                    } else {
                        0
                    };
                    f.seek(SeekFrom::Start(0))?;
                    if prev_len != aligned_len {
                        f.set_len(aligned_len as u64)?;
                    }
                    (f, prev_direct, prev_end)
                }
                other => {
                    drop(other);
                    let (f, used_direct) = open_standalone_write(&path, want_direct)?;
                    if want_direct && !used_direct {
                        self.direct_io_enabled.store(false, Ordering::Release);
                    }
                    // Pre-allocate full aligned extent before writing to avoid double extent growth.
                    f.set_len(aligned_len as u64)?;
                    (f, used_direct, 0)
                }
            };
            #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
            if used_direct {
                if let Err(err) = write_framed_aligned(&mut file, payload, aligned_len) {
                    if is_direct_io_unsupported(&err) {
                        tracing::warn!(
                            path = %path.display(),
                            "O_DIRECT write unsupported on spill filesystem (EINVAL); falling back to buffered I/O"
                        );
                        self.direct_io_enabled.store(false, Ordering::Release);
                        drop(file);
                        let (mut buffered, _) = open_standalone_write(&path, false)?;
                        buffered.set_len(aligned_len as u64)?;
                        write_framed_buffered(&mut buffered, payload)?;
                        file = buffered;
                        used_direct = false;
                    } else {
                        return Err(err);
                    }
                }
            } else {
                write_framed_buffered(&mut file, payload)?;
                zero_stale_tail(&mut file, payload, prev_written_end)?;
            }
            #[cfg(not(all(target_os = "linux", feature = "linux-direct-io")))]
            {
                let _ = used_direct;
                write_framed_buffered(&mut file, payload)?;
                zero_stale_tail(&mut file, payload, prev_written_end)?;
                used_direct = false;
            }
            if self.sync_on_write {
                file.sync_data()?;
            }
            Ok((file, used_direct))
        })();
        match write_res {
            Ok((file, used_direct)) => Ok((path, Arc::new(file), used_direct)),
            Err(err) => {
                let _ = fs::remove_file(&path);
                Err(err.into())
            }
        }
    }

    fn read_nvme_file(&self, id: u64, spec: NvmeReadSpec) -> BoltResult<Vec<u8>> {
        let mut out = Vec::new();
        self.read_nvme_file_into(id, spec, &mut out)?;
        Ok(out)
    }

    fn read_nvme_file_into(
        &self,
        id: u64,
        spec: NvmeReadSpec,
        dst: &mut Vec<u8>,
    ) -> BoltResult<()> {
        dst.clear();
        let res = (|| -> BoltResult<()> {
            match spec.slab_id {
                Some(sid) => {
                    let file = self.get_or_open_slab_fd(sid, &spec.path, false)?;
                    let max_slot_payload = spec.stored_bytes.saturating_sub(HEADER_LEN) as u64;
                    read_framed_into_at(
                        &file,
                        spec.offset,
                        max_slot_payload,
                        spec.slab_flushed_len,
                        dst,
                    )?;
                }
                None => {
                    let (opened_file, used_direct) = match &spec.standalone_file {
                        Some((_, direct)) => (None, *direct),
                        None => {
                            let want_direct = self.direct_io_enabled.load(Ordering::Acquire);
                            let (f, used_direct) = open_standalone_read(&spec.path, want_direct)?;
                            if want_direct && !used_direct {
                                self.direct_io_enabled.store(false, Ordering::Release);
                            }
                            (Some(f), used_direct)
                        }
                    };
                    let file: &File = match (&spec.standalone_file, &opened_file) {
                        (Some((f, _)), _) => f.as_ref(),
                        (None, Some(f)) => f,
                        (None, None) => unreachable!(),
                    };
                    let file_len = file.metadata()?.len();
                    let max_slot_payload = spec.stored_bytes.saturating_sub(HEADER_LEN) as u64;
                    #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
                    let res = if used_direct {
                        match read_framed_aligned(
                            file,
                            spec.offset,
                            max_slot_payload,
                            file_len,
                            dst,
                        ) {
                            Ok(()) => Ok(()),
                            Err(BoltError::Io(ref err)) if is_direct_io_unsupported(err) => {
                                tracing::warn!(
                                    path = %spec.path.display(),
                                    "O_DIRECT read unsupported on spill filesystem (EINVAL); falling back to buffered I/O"
                                );
                                self.direct_io_enabled.store(false, Ordering::Release);
                                let (fallback, _) = open_standalone_read(&spec.path, false)?;
                                let out = read_framed_into_at(
                                    &fallback,
                                    spec.offset,
                                    max_slot_payload,
                                    file_len,
                                    dst,
                                );
                                // Do not cache the read-only fallback fd in `standalone_file`,
                                // or `release_nvme_backing` would recycle it and fail writes with EBADF.
                                let old_cached = {
                                    let mut st = self.state.lock();
                                    match st.entries.get_mut(&id) {
                                        Some(
                                            SpillEntry::Nvme {
                                                path,
                                                slab_id: None,
                                                standalone_file,
                                                ..
                                            }
                                            | SpillEntry::Restoring {
                                                path,
                                                slab_id: None,
                                                standalone_file,
                                                ..
                                            },
                                        ) if *path == spec.path => standalone_file.take(),
                                        _ => None,
                                    }
                                };
                                drop(old_cached);
                                drop(fallback);
                                out
                            }
                            Err(err) => Err(err),
                        }
                    } else {
                        read_framed_into_at(file, spec.offset, max_slot_payload, file_len, dst)
                    };
                    #[cfg(not(all(target_os = "linux", feature = "linux-direct-io")))]
                    let res = {
                        let _ = used_direct;
                        read_framed_into_at(file, spec.offset, max_slot_payload, file_len, dst)
                    };
                    res?;
                }
            }

            if spec.encrypted {
                let cipher = self.cipher.as_ref().ok_or_else(|| {
                    BoltError::SecurityViolation(
                        "encrypted spill block cannot be read without cipher".into(),
                    )
                })?;
                let plaintext = cipher.decrypt(dst, &self.block_aad(id))?;
                *dst = plaintext;
            } else {
                if dst.len() < PLAIN_TRAILER_LEN {
                    return Err(BoltError::Internal(
                        "corrupted unencrypted spill checksum".into(),
                    ));
                }
                let body_len = dst.len() - PLAIN_TRAILER_LEN;
                let stored =
                    u32::from_le_bytes(dst[body_len..].try_into().expect("4-byte checksum"));
                if bolt_core_spi::crc32c(&dst[..body_len]) != stored {
                    return Err(BoltError::Internal(
                        "unencrypted spill block checksum mismatch".into(),
                    ));
                }
                dst.truncate(body_len);
            }

            if dst.len() != spec.logical_bytes {
                let got = dst.len();
                return Err(BoltError::Internal(format!(
                    "spill size mismatch: expected {}, got {got}",
                    spec.logical_bytes
                )));
            }
            Ok(())
        })();
        res.inspect_err(|_| dst.clear())
    }
}

impl Drop for SpillManager {
    fn drop(&mut self) {
        // Close all cached slab handles before unlinking files/dir on Windows.
        self.slab_fds.lock().clear();
        let (entries, slabs, recycled) = {
            let mut st = self.state.lock();
            (
                std::mem::take(&mut st.entries),
                std::mem::take(&mut st.slabs),
                std::mem::take(&mut st.recycled_standalone),
            )
        };
        for (_, entry) in entries {
            if let SpillEntry::Nvme {
                path,
                slab_id: None,
                standalone_file,
                ..
            }
            | SpillEntry::Restoring {
                path,
                slab_id: None,
                standalone_file,
                ..
            } = entry
            {
                drop(standalone_file);
                let _ = fs::remove_file(path);
            }
        }
        for r in recycled {
            drop(r.file);
            let _ = fs::remove_file(r.path);
        }
        for (_, slab) in slabs {
            let _ = fs::remove_file(slab.path);
        }
        // Windows cannot delete `owner.json` while it is held open.
        drop(self.owner_lock.take());
        let _ = fs::remove_dir_all(&self.instance_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::io::{read_framed_aligned, write_framed_aligned, AlignedDirectBuffer};
    use super::*;

    #[test]
    fn zero_byte_spill_respects_pinned_budget_floor() {
        let dir = tempfile::tempdir().unwrap();
        let zero_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 0,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();
        assert!(matches!(
            zero_mgr.spill(&[]),
            Err(BoltError::OutOfMemory { .. })
        ));

        let tiny_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 1,
                nvme_budget_bytes: 0,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();
        let h = tiny_mgr.spill(&[]).unwrap();
        assert_eq!(h.tier(), SpillTier::PinnedHost);
        assert_eq!(h.logical_bytes(), 0);
        assert_eq!(tiny_mgr.stats().pinned_used_bytes, 1);
        assert!(matches!(
            tiny_mgr.spill(&[]),
            Err(BoltError::OutOfMemory { .. })
        ));
        assert!(tiny_mgr.restore(&h).unwrap().is_empty());
        assert_eq!(tiny_mgr.stats().pinned_used_bytes, 0);
    }

    #[test]
    fn key_id_rotation_keeps_old_blocks_readable_and_encrypts_new_with_new_key() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x11u8; 32]));
        assert_eq!(cipher.active_key_id(), 0);

        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 16 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 64 * 1024,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let payload0 = b"block-encrypted-under-key-0";
        let h0 = mgr.spill(payload0).unwrap();

        let new_id = cipher.rotate_key([0x22u8; 32]);
        assert_eq!(new_id, 1);
        assert_eq!(cipher.active_key_id(), 1);

        let payload1 = b"block-encrypted-under-key-1";
        let h1 = mgr.spill(payload1).unwrap();

        let ct1 = cipher.encrypt(payload1, b"test-aad").unwrap();
        assert_eq!(u32::from_le_bytes(ct1[..4].try_into().unwrap()), 1);
        assert_eq!(cipher.decrypt(&ct1, b"test-aad").unwrap(), payload1);

        assert_eq!(mgr.read(&h0).unwrap(), payload0);
        assert_eq!(mgr.read(&h1).unwrap(), payload1);
        assert_eq!(mgr.restore(&h0).unwrap(), payload0);
        assert_eq!(mgr.restore(&h1).unwrap(), payload1);
    }

    #[test]
    fn compact_slabs_lazily_reencrypts_rotated_blocks_with_fresh_nonce() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x12u8; 32]));
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 16 * 1024,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let payload = b"v1-block-must-reencrypt-to-v2-on-compact".to_vec();
        let h0 = mgr.spill(&payload).unwrap();
        let old_path = mgr.nvme_file_path(&h0).unwrap();
        let old_raw = fs::read(&old_path).unwrap();
        let old_key_id =
            u32::from_le_bytes(old_raw[HEADER_LEN..HEADER_LEN + 4].try_into().unwrap());
        let old_nonce: [u8; 12] = old_raw[HEADER_LEN + 4..HEADER_LEN + 16].try_into().unwrap();
        assert_eq!(old_key_id, 0);
        assert_eq!(mgr.min_live_key_id(), Some(0));

        // Rotate to key v1 (id = 1): v0 block remains readable before compaction.
        let v1_id = cipher.rotate_key([0x34u8; 32]);
        assert_eq!(v1_id, 1);
        assert_eq!(mgr.read(&h0).unwrap(), payload);
        assert_eq!(mgr.min_live_key_id(), Some(0));

        // Rotate to key v2 (id = 2) and compact: block is lazily re-encrypted to key 2 with fresh nonce.
        let v2_id = cipher.rotate_key([0x56u8; 32]);
        assert_eq!(v2_id, 2);
        let reclaimed = mgr.compact_slabs(0.5).unwrap();
        assert_eq!(reclaimed, 1);
        assert_eq!(mgr.min_live_key_id(), Some(2));

        let new_path = mgr.nvme_file_path(&h0).unwrap();
        let new_raw = fs::read(&new_path).unwrap();
        let new_key_id =
            u32::from_le_bytes(new_raw[HEADER_LEN..HEADER_LEN + 4].try_into().unwrap());
        let new_nonce: [u8; 12] = new_raw[HEADER_LEN + 4..HEADER_LEN + 16].try_into().unwrap();
        assert_eq!(new_key_id, 2);
        assert_ne!(new_nonce, old_nonce);

        // Pruning old keys v0 & v1 must leave h0 completely readable.
        assert_eq!(cipher.prune_keys_before(2), 2);
        assert_eq!(mgr.restore(&h0).unwrap(), payload);
        assert_eq!(mgr.min_live_key_id(), None);
    }

    #[test]
    fn compact_slabs_reclaims_dead_space_and_preserves_live_blocks() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x33u8; 32]));
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 16 * 1024,
            },
            Some(cipher as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let mut handles = Vec::new();
        for i in 0..8u8 {
            let data = vec![i; 1024];
            handles.push((mgr.spill(&data).unwrap(), data));
        }

        let slab_files_and_bytes = || -> (usize, u64) {
            let mut count = 0usize;
            let mut bytes = 0u64;
            for entry in fs::read_dir(&mgr.instance_dir).unwrap() {
                let entry = entry.unwrap();
                let name = entry.file_name();
                if name.to_string_lossy().starts_with("slab-") {
                    count += 1;
                    bytes += fs::read(entry.path()).unwrap().len() as u64;
                }
            }
            (count, bytes)
        };

        let (before_count, before_bytes) = slab_files_and_bytes();
        assert_eq!(before_count, 2);

        for idx in [0, 1, 2, 4, 5, 6] {
            mgr.discard(&handles[idx].0).unwrap();
        }
        assert_eq!(slab_files_and_bytes().0, 2);

        let reclaimed = mgr.compact_slabs(0.5).unwrap();
        assert_eq!(reclaimed, 2);

        let (after_count, after_bytes) = slab_files_and_bytes();
        assert_eq!(after_count, 1, "2 fragmented slabs should compact into 1");
        assert!(
            after_bytes < before_bytes,
            "compacted disk usage ({after_bytes}) should be less than before ({before_bytes})"
        );

        for idx in [3, 7] {
            assert_eq!(mgr.read(&handles[idx].0).unwrap(), handles[idx].1);
        }
    }

    #[test]
    fn compact_slabs_concurrent_read_never_unlinks_in_use_slab_and_cleans_on_error() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 1024 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 8 * 1024,
                },
                None,
            )
            .unwrap(),
        );

        // owner.json must be written inside the private instance dir.
        assert!(mgr.instance_dir.join(reap::OWNER_FILE_NAME).is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&mgr.instance_dir)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o700);
        }

        for round in 0..8u8 {
            let p0 = vec![round; 512];
            let p1 = vec![round.wrapping_add(1); 512];
            let h0 = mgr.spill(&p0).unwrap();
            let h1 = mgr.spill(&p1).unwrap();
            mgr.discard(&h0).unwrap();

            let barrier = Arc::new(std::sync::Barrier::new(4));
            let mut threads = Vec::new();
            for i in 0..4 {
                let m = Arc::clone(&mgr);
                let h = h1.clone();
                let b = Arc::clone(&barrier);
                let expected = p1.clone();
                threads.push(std::thread::spawn(move || {
                    b.wait();
                    if i == 0 {
                        let _ = m.compact_slabs(0.5).unwrap();
                    } else {
                        assert_eq!(m.read(&h).unwrap(), expected);
                    }
                }));
            }
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(mgr.restore(&h1).unwrap(), p1);
        }

        // Concurrent compact_slabs calls are serialized cleanly without data loss.
        let mut live = Vec::new();
        for i in 0..6u8 {
            let a = mgr.spill(&vec![i; 512]).unwrap();
            let b = mgr.spill(&vec![i + 100; 512]).unwrap();
            mgr.discard(&a).unwrap();
            live.push((b, vec![i + 100; 512]));
        }
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let mut threads = Vec::new();
        for _ in 0..4 {
            let m = Arc::clone(&mgr);
            let b = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                b.wait();
                m.compact_slabs(0.5).unwrap()
            }));
        }
        let total_reclaimed: usize = threads.into_iter().map(|t| t.join().unwrap()).sum();
        assert_eq!(total_reclaimed, 6);
        for (h, expected) in live {
            assert_eq!(mgr.restore(&h).unwrap(), expected);
        }

        let s1_a = mgr.spill(&vec![1u8; 512]).unwrap();
        let s1_b = mgr.spill(&vec![2u8; 512]).unwrap();
        let s2_a = mgr.spill(&vec![3u8; 512]).unwrap();
        let s2_b = mgr.spill(&vec![4u8; 512]).unwrap();
        let s1_path = mgr.nvme_file_path(&s1_b).unwrap();
        let s2_path = mgr.nvme_file_path(&s2_b).unwrap();
        assert_ne!(s1_path, s2_path);
        mgr.discard(&s1_a).unwrap();
        mgr.discard(&s2_a).unwrap();

        let mut s2_raw = fs::read(&s2_path).unwrap();
        s2_raw[4096..4104].copy_from_slice(&99_999u64.to_le_bytes());
        fs::write(&s2_path, &s2_raw).unwrap();

        let err = mgr.compact_slabs(0.5);
        assert!(err.is_err());
        let s1_tracked = {
            let st = mgr.state.lock();
            st.slabs.values().any(|m| m.path == s1_path)
        };
        if !s1_tracked {
            assert!(
                !s1_path.exists(),
                "reclaimed slab leaked on disk after mid-compaction error"
            );
        }
        mgr.discard(&s1_b).unwrap();
        mgr.discard(&s2_b).unwrap();
    }

    #[test]
    fn sync_on_write_flag_and_io_mode_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let make_cfg = || SpillConfig {
            pinned_host_budget_bytes: 0,
            nvme_budget_bytes: 4 * 1024 * 1024,
            nvme_dir: dir.path().to_path_buf(),
            nvme_alignment: 16 * 1024,
        };

        for sync in [false, true] {
            let mgr = SpillManager::new(make_cfg(), None)
                .unwrap()
                .with_sync_on_write(sync);
            assert_eq!(mgr.sync_on_write(), sync);

            #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
            assert_eq!(mgr.io_mode(), SpillIoMode::DirectIo);
            #[cfg(not(all(target_os = "linux", feature = "linux-direct-io")))]
            assert_eq!(mgr.io_mode(), SpillIoMode::Buffered);

            let small = vec![0x5Au8; 1024];
            let large = vec![0xA5u8; 20 * 1024];
            let h_small = mgr.spill(&small).unwrap();
            let h_large = mgr.spill(&large).unwrap();
            assert_eq!(mgr.restore(&h_small).unwrap(), small);
            assert_eq!(mgr.restore(&h_large).unwrap(), large);
        }
    }

    #[test]
    fn aligned_direct_buffer_alignment_framing_roundtrip_and_truncation() {
        let mut buf = AlignedDirectBuffer::new_zeroed(HEADER_LEN + 5000).unwrap();
        assert_eq!(buf.page_count(), 2);
        assert_eq!(buf.byte_len(), 2 * SLAB_SECTOR_ALIGNMENT);
        assert!(buf.is_page_aligned());
        for page in &buf.pages {
            assert_eq!(page.0.as_ptr() as usize % SLAB_SECTOR_ALIGNMENT, 0);
        }

        let sample: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
        buf.write_at(HEADER_LEN, &sample);
        let mut out = vec![0u8; sample.len()];
        buf.copy_out(HEADER_LEN, &mut out);
        assert_eq!(out, sample);
        let tail_start = HEADER_LEN + sample.len();
        let mut tail = vec![0xFFu8; buf.byte_len() - tail_start];
        buf.copy_out(tail_start, &mut tail);
        assert!(tail.iter().all(|&b| b == 0));

        let dir = tempfile::tempdir().unwrap();
        let plain_path = dir.path().join("plain-direct.bolt");
        let plain_data: Vec<u8> = (0..10_000).map(|i| ((i * 13) % 256) as u8).collect();
        let aligned_len = (HEADER_LEN + plain_data.len() + PLAIN_TRAILER_LEN)
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        let checksum = bolt_core_spi::crc32c(&plain_data);
        {
            let (mut f, _) = open_standalone_write(&plain_path, false).unwrap();
            write_framed_aligned(
                &mut f,
                &NvmePayload::Plain {
                    data: &plain_data,
                    checksum,
                },
                aligned_len,
            )
            .unwrap();
        }
        assert_eq!(fs::metadata(&plain_path).unwrap().len(), aligned_len as u64);
        {
            let (f, _) = open_standalone_read(&plain_path, false).unwrap();
            let mut raw = Vec::new();
            read_framed_aligned(
                &f,
                0,
                (aligned_len - HEADER_LEN) as u64,
                aligned_len as u64,
                &mut raw,
            )
            .unwrap();
            assert_eq!(raw.len(), plain_data.len() + PLAIN_TRAILER_LEN);
            assert_eq!(&raw[..plain_data.len()], plain_data.as_slice());
            assert_eq!(
                u32::from_le_bytes(raw[plain_data.len()..].try_into().unwrap()),
                checksum
            );
        }

        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x77u8; 32]));
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 4 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 8192,
            },
            Some(cipher),
        )
        .unwrap();
        let enc_data: Vec<u8> = (0..12_345).map(|i| (i % 199) as u8).collect();
        let h_enc = mgr.spill_to_nvme(&enc_data).unwrap();
        let enc_path = mgr.nvme_file_path(&h_enc).unwrap();
        assert_eq!(mgr.read(&h_enc).unwrap(), enc_data);

        let raw_enc = fs::read(&enc_path).unwrap();
        fs::write(&enc_path, &raw_enc[..4096]).unwrap();
        assert!(mgr.read(&h_enc).is_err());
        fs::write(&enc_path, &raw_enc[..4]).unwrap();
        assert!(mgr.read(&h_enc).is_err());
        mgr.discard(&h_enc).unwrap();
    }

    #[test]
    fn reap_orphaned_spill_dirs_removes_only_dead_pid_mgr_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        let missing = root.join("does-not-exist");
        assert_eq!(reap_orphaned_spill_dirs(&missing).unwrap(), 0);

        let live_dir = root.join(format!("mgr-{}-1-0000000000000001", std::process::id()));
        fs::create_dir(&live_dir).unwrap();
        fs::write(live_dir.join("slab-1.bolt"), b"live").unwrap();

        let unrelated = root.join("other-dir");
        let bad_pid = root.join("mgr-notapid-1-0000000000000002");
        let zero_pid = root.join("mgr-0-1-0000000000000003");
        let no_suffix = root.join("mgr-99999999");
        for d in [&unrelated, &bad_pid, &zero_pid, &no_suffix] {
            fs::create_dir(d).unwrap();
        }
        let regular_file = root.join("mgr-99999999-1-file");
        fs::write(&regular_file, b"not-a-dir").unwrap();

        let dead_dir = root.join("mgr-99999999-1-deadbeefdeadbeef");
        fs::create_dir(&dead_dir).unwrap();
        fs::write(dead_dir.join("spill-1.bolt"), b"orphan").unwrap();

        let reaped = reap_orphaned_spill_dirs(root).unwrap();
        assert_eq!(reaped, 1);
        assert!(!dead_dir.exists());
        assert!(live_dir.exists());
        assert!(unrelated.exists());
        assert!(bad_pid.exists());
        assert!(zero_pid.exists());
        assert!(no_suffix.exists());
        assert!(regular_file.exists());

        let dead_dir_2 = root.join("mgr-99999998-2-cafebabecafebabe");
        fs::create_dir(&dead_dir_2).unwrap();
        let mgr = SpillManager::new_and_reap(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 4096,
                nvme_dir: root.to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();
        assert!(!dead_dir_2.exists());
        assert!(live_dir.exists());
        assert!(mgr.instance_dir.exists());
        assert!(mgr.instance_dir.join(reap::OWNER_FILE_NAME).is_file());
    }

    #[test]
    fn key_pruning_active_slab_files_and_batched_lazy_compaction() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x10u8; 32]));
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 16 * 1024,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        assert_eq!(mgr.min_live_key_id(), None);
        assert_eq!(mgr.active_slab_files(), 0);

        let h0 = mgr.spill(b"k0-data").unwrap();
        assert_eq!(mgr.min_live_key_id(), Some(0));
        assert_eq!(mgr.active_slab_files(), 1);

        let k1 = cipher.rotate_key([0x20u8; 32]);
        assert_eq!(k1, 1);
        let h1 = mgr.spill(b"k1-data").unwrap();
        let k2 = cipher.rotate_key([0x30u8; 32]);
        assert_eq!(k2, 2);
        let h2 = mgr.spill(b"k2-data").unwrap();

        assert_eq!(mgr.min_live_key_id(), Some(0));
        assert_eq!(cipher.prune_keys_before(0), 0);
        mgr.discard(&h0).unwrap();
        assert_eq!(mgr.min_live_key_id(), Some(1));
        assert_eq!(cipher.prune_keys_before(1), 1);
        assert_eq!(cipher.prune_keys_before(1), 0);
        assert_eq!(cipher.prune_keys_before(u64::MAX), 1);
        assert_eq!(mgr.read(&h2).unwrap(), b"k2-data");
        assert!(matches!(
            mgr.read(&h1),
            Err(BoltError::SecurityViolation(_))
        ));
        mgr.discard(&h1).unwrap();
        mgr.discard(&h2).unwrap();
        assert_eq!(mgr.min_live_key_id(), None);
        assert_eq!(mgr.active_slab_files(), 0);

        let mut batch = Vec::new();
        for i in 0..8u8 {
            let data = vec![i + 10; 1024];
            batch.push((mgr.spill(&data).unwrap(), data));
        }
        assert_eq!(mgr.active_slab_files(), 2);
        assert_eq!(mgr.stats().nvme_spill_files, 8);
        assert_eq!(mgr.maybe_compact_slabs(0.5).unwrap(), 0);

        for idx in [0, 3, 4, 7] {
            mgr.discard(&batch[idx].0).unwrap();
        }
        assert_eq!(mgr.active_slab_files(), 2);
        assert_eq!(mgr.maybe_compact_slabs(0.5).unwrap(), 2);
        assert_eq!(mgr.active_slab_files(), 1);
        for idx in [1, 2, 5, 6] {
            assert_eq!(mgr.restore(&batch[idx].0).unwrap(), batch[idx].1);
        }
        assert_eq!(mgr.active_slab_files(), 0);
    }

    #[test]
    fn read_shared_shares_arc_pointer_for_tier1_and_reads_tier2() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 1024,
                nvme_budget_bytes: 16 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 64 * 1024,
            },
            None,
        )
        .unwrap();

        let payload = b"tier1-zero-copy-shared-read".to_vec();
        let h_tier1 = mgr.spill(&payload).unwrap();
        assert_eq!(h_tier1.tier(), SpillTier::PinnedHost);
        let a = mgr.read_shared(&h_tier1).unwrap();
        let b = mgr.read_shared(&h_tier1).unwrap();
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(a.as_ref(), payload.as_slice());

        let nvme_payload = vec![0x4Du8; 2048];
        let h_tier2 = mgr.spill_to_nvme(&nvme_payload).unwrap();
        assert_eq!(h_tier2.tier(), SpillTier::Nvme);
        let c = mgr.read_shared(&h_tier2).unwrap();
        assert_eq!(c.as_ref(), nvme_payload.as_slice());

        mgr.discard(&h_tier1).unwrap();
        assert!(matches!(
            mgr.read_shared(&h_tier1),
            Err(BoltError::NotFound(_))
        ));
        mgr.discard(&h_tier2).unwrap();
    }

    #[test]
    fn standalone_four_mib_nvme_roundtrip_plain_and_encrypted_with_tamper_detection() {
        let dir = tempfile::tempdir().unwrap();
        let size = 4 * 1024 * 1024 + 123;
        let data: Vec<u8> = (0..size).map(|i| ((i * 29 + 7) & 0xFF) as u8).collect();

        let plain_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: NVME_ALIGNMENT,
            },
            None,
        )
        .unwrap();
        let h_plain = plain_mgr.spill_to_nvme(&data).unwrap();
        let plain_path = plain_mgr.nvme_file_path(&h_plain).unwrap();
        assert_eq!(plain_mgr.read(&h_plain).unwrap(), data);
        assert_eq!(
            plain_mgr.read_shared(&h_plain).unwrap().as_ref(),
            data.as_slice()
        );

        let mut raw = fs::read(&plain_path).unwrap();
        raw[HEADER_LEN + 1024] ^= 0x55;
        fs::write(&plain_path, &raw).unwrap();
        assert!(plain_mgr.read(&h_plain).is_err());
        plain_mgr.discard(&h_plain).unwrap();

        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x99u8; 32]));
        let enc_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: NVME_ALIGNMENT,
            },
            Some(cipher),
        )
        .unwrap();
        let h_enc = enc_mgr.spill_to_nvme(&data).unwrap();
        let enc_path = enc_mgr.nvme_file_path(&h_enc).unwrap();
        assert_eq!(enc_mgr.read(&h_enc).unwrap(), data);

        let mut enc_raw = fs::read(&enc_path).unwrap();
        enc_raw[HEADER_LEN + 64] ^= 0xAA;
        fs::write(&enc_path, &enc_raw).unwrap();
        assert!(matches!(
            enc_mgr.read(&h_enc),
            Err(BoltError::SecurityViolation(_))
        ));
        enc_mgr.discard(&h_enc).unwrap();
    }

    #[test]
    fn read_framed_aligned_multipage_roundtrip_and_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let payload_len = 300 * 1024;
        let data: Vec<u8> = (0..payload_len)
            .map(|i| ((i * 17 + 3) % 251) as u8)
            .collect();
        let checksum = bolt_core_spi::crc32c(&data);
        let aligned_len = (HEADER_LEN + data.len() + PLAIN_TRAILER_LEN)
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        let path = dir.path().join("multipage.bolt");
        {
            let (mut f, _) = open_standalone_write(&path, false).unwrap();
            write_framed_aligned(
                &mut f,
                &NvmePayload::Plain {
                    data: &data,
                    checksum,
                },
                aligned_len,
            )
            .unwrap();
        }
        {
            let (f, _) = open_standalone_read(&path, false).unwrap();
            let mut raw = Vec::with_capacity(data.len() + PLAIN_TRAILER_LEN);
            let ptr = raw.as_ptr();
            read_framed_aligned(
                &f,
                0,
                (aligned_len - HEADER_LEN) as u64,
                aligned_len as u64,
                &mut raw,
            )
            .unwrap();
            assert_eq!(raw.as_ptr(), ptr);
            assert_eq!(raw.len(), data.len() + PLAIN_TRAILER_LEN);
            assert_eq!(&raw[..data.len()], data.as_slice());
            assert_eq!(
                u32::from_le_bytes(raw[data.len()..].try_into().unwrap()),
                checksum
            );
        }

        let trunc_len = (260 * 1024) as u64;
        let raw_all = fs::read(&path).unwrap();
        fs::write(&path, &raw_all[..trunc_len as usize]).unwrap();
        {
            let (f, _) = open_standalone_read(&path, false).unwrap();
            let mut raw = Vec::new();
            assert!(read_framed_aligned(
                &f,
                0,
                (aligned_len - HEADER_LEN) as u64,
                trunc_len,
                &mut raw
            )
            .is_err());
        }

        let mut bad_hdr = raw_all;
        bad_hdr[..HEADER_LEN].copy_from_slice(&((aligned_len * 2) as u64).to_le_bytes());
        fs::write(&path, &bad_hdr).unwrap();
        {
            let (f, _) = open_standalone_read(&path, false).unwrap();
            let mut raw = Vec::new();
            assert!(read_framed_aligned(
                &f,
                0,
                (aligned_len - HEADER_LEN) as u64,
                aligned_len as u64,
                &mut raw
            )
            .is_err());
        }
    }

    #[test]
    fn pressure_compaction_compacts_newly_committed_block_without_stranding_slab() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 48 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 24 * 1024,
            },
            None,
        )
        .unwrap();

        let filler = mgr.spill_to_nvme(&vec![0x11u8; 24 * 1024]).unwrap();
        let h0 = mgr.spill_to_nvme(&vec![0u8; 512]).unwrap();
        let h1 = mgr.spill_to_nvme(&vec![1u8; 512]).unwrap();
        let h2 = mgr.spill_to_nvme(&vec![2u8; 512]).unwrap();
        mgr.discard(&h0).unwrap();
        mgr.discard(&h1).unwrap();
        let old_slab_path = mgr.nvme_file_path(&h2).unwrap();

        let h3 = mgr.spill_to_nvme(&vec![3u8; 512]).unwrap();
        assert_eq!(mgr.active_slab_files(), 1);
        assert!(
            !old_slab_path.exists(),
            "old slab should be unlinked without stranding h3"
        );
        assert_eq!(mgr.nvme_file_path(&h2), mgr.nvme_file_path(&h3));
        assert_eq!(mgr.restore(&h2).unwrap(), vec![2u8; 512]);
        assert_eq!(mgr.restore(&h3).unwrap(), vec![3u8; 512]);
        mgr.discard(&filler).unwrap();
    }

    #[test]
    fn aes_gcm_cipher_enforces_max_invocation_limit() {
        let cipher = Aes256GcmSpillCipher::new([0x55u8; 32]);
        cipher.set_encrypt_count_for_test(0, MAX_GCM_INVOCATIONS - 1);

        let ct = cipher.encrypt(b"last-ok", b"aad").unwrap();
        assert_eq!(cipher.decrypt(&ct, b"aad").unwrap(), b"last-ok");

        assert!(matches!(
            cipher.encrypt(b"must-fail", b"aad"),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[test]
    fn standalone_file_recycling_reuses_files_enforces_bounds_and_cleans_on_drop() {
        let dir = tempfile::tempdir().unwrap();
        let align = 16 * 1024;
        let payload_a = vec![0x11u8; align];
        let payload_b = vec![0x22u8; align];
        let payload_larger = vec![0x33u8; align * 2];

        let recycled_paths: Vec<PathBuf>;
        let instance_dir: PathBuf;
        {
            let mgr = SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 2 * 1024 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: align,
                },
                None,
            )
            .unwrap();
            instance_dir = mgr.instance_dir.clone();

            // 1. Discard recycles standalone file; next same-size spill reuses exact same path.
            let h1 = mgr.spill_to_nvme(&payload_a).unwrap();
            let path1 = mgr.nvme_file_path(&h1).unwrap();
            assert_eq!(mgr.read(&h1).unwrap(), payload_a);
            mgr.discard(&h1).unwrap();
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
            assert_eq!(mgr.stats().nvme_spill_files, 0);
            assert_eq!(mgr.state.lock().recycled_standalone.len(), 1);

            let h2 = mgr.spill_to_nvme(&payload_b).unwrap();
            let path2 = mgr.nvme_file_path(&h2).unwrap();
            assert_eq!(
                path2, path1,
                "next standalone spill should reuse recycled file"
            );
            assert_eq!(mgr.restore(&h2).unwrap(), payload_b);
            assert_eq!(mgr.state.lock().recycled_standalone.len(), 1);

            // 2. Resizing a recycled file to a larger size adjusts file length cleanly.
            let h3 = mgr.spill_to_nvme(&payload_larger).unwrap();
            assert_eq!(mgr.nvme_file_path(&h3).unwrap(), path1);
            assert_eq!(mgr.restore(&h3).unwrap(), payload_larger);

            // 3. Pool is strictly bounded by MAX_RECYCLED_STANDALONE_FILES; overflow is unlinked.
            let mut handles = Vec::new();
            let mut all_paths = Vec::new();
            for i in 0..(MAX_RECYCLED_STANDALONE_FILES + 3) {
                let data = vec![i as u8; align];
                let h = mgr.spill_to_nvme(&data).unwrap();
                all_paths.push(mgr.nvme_file_path(&h).unwrap());
                handles.push(h);
            }
            for h in &handles {
                mgr.discard(h).unwrap();
            }
            assert_eq!(
                mgr.state.lock().recycled_standalone.len(),
                MAX_RECYCLED_STANDALONE_FILES
            );
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
            for evicted in &all_paths[..3] {
                assert!(
                    !evicted.exists(),
                    "evicted overflow recycled file should be unlinked"
                );
            }

            // 4. compact_slabs drains recycled standalone files.
            assert_eq!(mgr.compact_slabs(0.5).unwrap(), 0);
            assert!(mgr.state.lock().recycled_standalone.is_empty());
            for p in &all_paths {
                assert!(!p.exists(), "compact_slabs must unlink recycled files");
            }

            // 5. Leave recycled files in pool and verify Drop unlinks them cleanly.
            let h_drop = mgr.spill_to_nvme(&payload_a).unwrap();
            let p_drop = mgr.nvme_file_path(&h_drop).unwrap();
            mgr.discard(&h_drop).unwrap();
            assert!(p_drop.exists());
            recycled_paths = vec![p_drop];
        }

        for p in &recycled_paths {
            assert!(
                !p.exists(),
                "Drop must unlink all recycled standalone files"
            );
        }
        assert!(!instance_dir.exists(), "Drop must remove instance_dir");
    }

    #[test]
    fn recycled_standalone_buffered_reuse_zeroes_stale_tail_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let align = 16 * 1024;
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: align,
            },
            None,
        )
        .unwrap();

        let big = vec![0xDEu8; 30 * 1024];
        let small = vec![0x11u8; 17 * 1024];
        let h1 = mgr.spill_to_nvme(&big).unwrap();
        let path1 = mgr.nvme_file_path(&h1).unwrap();
        mgr.discard(&h1).unwrap();

        let h2 = mgr.spill_to_nvme(&small).unwrap();
        let path2 = mgr.nvme_file_path(&h2).unwrap();
        assert_eq!(path1, path2, "expected recycled standalone file reuse");
        assert_eq!(mgr.read(&h2).unwrap(), small);

        // No stale 0xDE bytes from the discarded payload may remain in the tail on disk.
        let disk = fs::read(&path2).unwrap();
        let new_end = HEADER_LEN + small.len() + PLAIN_TRAILER_LEN;
        assert!(
            disk[new_end..].iter().all(|&b| b == 0),
            "stale tail bytes remained on disk after reusing recycled standalone file"
        );
        mgr.discard(&h2).unwrap();
    }

    #[test]
    fn restore_and_evict_panic_roll_back_state_cleanly() {
        struct PanickingCipher {
            fail_decrypt: AtomicBool,
            fail_encrypt: AtomicBool,
        }
        impl BlockCipherHook for PanickingCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                if self.fail_encrypt.load(Ordering::Relaxed) {
                    panic!("simulated encrypt panic");
                }
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                if self.fail_decrypt.load(Ordering::Relaxed) {
                    panic!("simulated decrypt panic");
                }
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(PanickingCipher {
            fail_decrypt: AtomicBool::new(false),
            fail_encrypt: AtomicBool::new(false),
        });
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 64,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 8192,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        // 1. Panic during restore() rolls Restoring back to Nvme so subsequent restore succeeds.
        let payload = b"survives-restore-panic".to_vec();
        let h_nvme = mgr.spill_to_nvme(&payload).unwrap();
        cipher.fail_decrypt.store(true, Ordering::Relaxed);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| mgr.restore(&h_nvme)));
        assert!(res.is_err());
        cipher.fail_decrypt.store(false, Ordering::Relaxed);
        assert_eq!(mgr.restore(&h_nvme).unwrap(), payload);
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
        assert_eq!(mgr.stats().nvme_spill_files, 0);

        // 2. Panic during evict_pinned_to_nvme() rolls Evicting back to PinnedHost.
        let p_data = b"survives-evict-panic".to_vec();
        let h_pin = mgr.spill(&p_data).unwrap();
        assert_eq!(h_pin.tier(), SpillTier::PinnedHost);
        cipher.fail_encrypt.store(true, Ordering::Relaxed);
        let res2 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mgr.evict_pinned_to_nvme(p_data.len())
        }));
        assert!(res2.is_err());
        cipher.fail_encrypt.store(false, Ordering::Relaxed);
        assert_eq!(mgr.stats().pinned_used_bytes, p_data.len());
        assert_eq!(mgr.restore(&h_pin).unwrap(), p_data);
        assert_eq!(mgr.stats().pinned_used_bytes, 0);
    }

    #[test]
    fn compact_slabs_reencrypts_large_standalone_encrypted_files() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x11u8; 32]));
        let align = 16 * 1024;
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: align,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let payload: Vec<u8> = (0..(align + 1024)).map(|i| (i % 251) as u8).collect();
        let h = mgr.spill_to_nvme(&payload).unwrap();
        let old_path = mgr.nvme_file_path(&h).unwrap();
        assert!(old_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("spill-"));
        assert_eq!(mgr.min_live_key_id(), Some(0));

        let k1 = cipher.rotate_key([0x22u8; 32]);
        assert_eq!(k1, 1);
        let k2 = cipher.rotate_key([0x33u8; 32]);
        assert_eq!(k2, 2);

        let reclaimed = mgr.compact_slabs(0.5).unwrap();
        assert_eq!(reclaimed, 1);
        assert_eq!(mgr.min_live_key_id(), Some(2));
        let new_path = mgr.nvme_file_path(&h).unwrap();
        assert_ne!(new_path, old_path);
        assert!(!old_path.exists());
        assert!(new_path.exists());

        assert_eq!(cipher.prune_keys_before(2), 2);
        assert_eq!(mgr.restore(&h).unwrap(), payload);
        assert_eq!(mgr.min_live_key_id(), None);
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
        assert_eq!(mgr.stats().nvme_spill_files, 0);
        drop(mgr);
        assert!(!new_path.exists());
    }

    #[test]
    fn nvme_alignment_rejects_non_sector_multiple_and_caps_slab_blocks() {
        let dir = tempfile::tempdir().unwrap();
        assert!(matches!(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 6000,
                },
                None,
            ),
            Err(BoltError::InvalidArgument(_))
        ));

        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 8192,
            },
            None,
        )
        .unwrap();
        // raw_len = 8 + 5000 + 8 = 5016 < 8192; stored_bytes must never exceed nvme_alignment.
        let h = mgr.spill_to_nvme(&vec![0x5Au8; 5000]).unwrap();
        assert!(h.stored_bytes() <= 8192);
        assert_eq!(mgr.restore(&h).unwrap().len(), 5000);
    }

    #[test]
    fn read_framed_aligned_stale_len_truncated_non_aligned_errors_cleanly() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trunc_direct.bolt");
        let payload_len = 300 * 1024;
        let data: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
        let checksum = bolt_core_spi::crc32c(&data);
        let aligned_len = (HEADER_LEN + data.len() + PLAIN_TRAILER_LEN)
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        {
            let (mut f, _) = open_standalone_write(&path, false).unwrap();
            write_framed_aligned(
                &mut f,
                &NvmePayload::Plain {
                    data: &data,
                    checksum,
                },
                aligned_len,
            )
            .unwrap();
        }
        // Truncate to a non-4KiB-multiple in the first chunk AND in a subsequent chunk
        // simulating concurrent truncation after metadata().len().
        let raw_all = fs::read(&path).unwrap();
        fs::write(&path, &raw_all[..(260 * 1024 + 123)]).unwrap();
        let (f, _) = open_standalone_read(&path, false).unwrap();
        let mut raw = Vec::new();
        let err = read_framed_aligned(
            &f,
            0,
            (aligned_len - HEADER_LEN) as u64,
            aligned_len as u64,
            &mut raw,
        )
        .expect_err("truncated file with stale length must error");
        assert!(err.to_string().contains("truncated"));

        // Truncate in the second chunk (payload is 300 KiB, first chunk is 256 KiB).
        let big_len = 600 * 1024;
        let big_data: Vec<u8> = (0..big_len).map(|i| (i % 251) as u8).collect();
        let big_checksum = bolt_core_spi::crc32c(&big_data);
        let big_aligned = (HEADER_LEN + big_data.len() + PLAIN_TRAILER_LEN)
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        let big_path = dir.path().join("trunc_direct_chunk2.bolt");
        {
            let (mut f, _) = open_standalone_write(&big_path, false).unwrap();
            write_framed_aligned(
                &mut f,
                &NvmePayload::Plain {
                    data: &big_data,
                    checksum: big_checksum,
                },
                big_aligned,
            )
            .unwrap();
        }
        let big_raw = fs::read(&big_path).unwrap();
        fs::write(&big_path, &big_raw[..(300 * 1024 + 77)]).unwrap();
        let (f2, _) = open_standalone_read(&big_path, false).unwrap();
        let err2 = read_framed_aligned(
            &f2,
            0,
            (big_aligned - HEADER_LEN) as u64,
            big_aligned as u64,
            &mut raw,
        )
        .expect_err("mid-second-chunk truncation with stale length must error");
        assert!(err2.to_string().contains("truncated"));
    }

    #[test]
    fn compact_slabs_error_releases_standalone_reencrypt_reader_pins() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x11u8; 32]));
        let align = 8 * 1024;
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: align,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        // 1. Error during slab compaction must still release reader pins on queued standalone files.
        let s_dead = mgr.spill_to_nvme(&vec![1u8; 512]).unwrap();
        let s_live = mgr.spill_to_nvme(&vec![2u8; 512]).unwrap();
        let slab_path = mgr.nvme_file_path(&s_live).unwrap();
        mgr.discard(&s_dead).unwrap();

        let big_payload = vec![0xAAu8; align + 128];
        let big1 = mgr.spill_to_nvme(&big_payload).unwrap();
        let big2 = mgr.spill_to_nvme(&big_payload).unwrap();

        cipher.rotate_key([0x22u8; 32]);
        let mut slab_raw = fs::read(&slab_path).unwrap();
        slab_raw[4096..4104].copy_from_slice(&99_999u64.to_le_bytes());
        fs::write(&slab_path, &slab_raw).unwrap();

        assert!(mgr.compact_slabs(0.5).is_err());
        for h in [&big1, &big2] {
            let st = mgr.state.lock();
            assert!(
                matches!(
                    st.entries.get(&h.id),
                    Some(SpillEntry::Nvme { readers: 0, .. })
                ),
                "standalone block {} leaked reader pin after slab compaction error",
                h.id
            );
        }
        mgr.discard(&s_live).unwrap();

        // The damaged slab did not stop the standalone files from moving to the new key.
        assert_eq!(mgr.min_live_key_id(), Some(1));

        // 2. Error on the first standalone re-encryption must release pins on subsequent ones.
        cipher.rotate_key([0x33u8; 32]);
        cipher.set_encrypt_count_for_test(2, MAX_GCM_INVOCATIONS);
        assert!(mgr.compact_slabs(0.5).is_err());
        for h in [&big1, &big2] {
            let st = mgr.state.lock();
            assert!(
                matches!(
                    st.entries.get(&h.id),
                    Some(SpillEntry::Nvme { readers: 0, .. })
                ),
                "standalone block {} leaked reader pin after standalone re-encrypt error",
                h.id
            );
        }
        mgr.discard(&big1).unwrap();
        mgr.discard(&big2).unwrap();
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
        assert_eq!(mgr.stats().nvme_spill_files, 0);
    }

    #[test]
    fn is_encrypted_reflects_cipher_and_inflight_key_blocks_premature_pruning() {
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let plain_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 8192,
            },
            None,
        )
        .unwrap();
        assert!(!plain_mgr.is_encrypted());

        struct RotatingBlockingCipher {
            active: AtomicU64,
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
            fail: AtomicBool,
        }
        impl BlockCipherHook for RotatingBlockingCipher {
            fn current_key_id(&self) -> Option<u64> {
                Some(self.active.load(Ordering::Relaxed))
            }
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn encrypt_with_key_id(
                &self,
                plaintext: &[u8],
                _aad: &[u8],
            ) -> BoltResult<(Vec<u8>, Option<u64>)> {
                let used_key = self.active.load(Ordering::Relaxed);
                if let Some(tx) = self.entered.lock().take() {
                    let _ = tx.send(());
                    let _ = self.release.lock().recv();
                }
                if self.fail.load(Ordering::Relaxed) {
                    return Err(BoltError::Internal("simulated encrypt error".into()));
                }
                Ok((plaintext.to_vec(), Some(used_key)))
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(RotatingBlockingCipher {
            active: AtomicU64::new(0),
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
            fail: AtomicBool::new(false),
        });
        let enc_mgr = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 8192,
                },
                Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
            )
            .unwrap(),
        );
        assert!(enc_mgr.is_encrypted());
        assert_eq!(enc_mgr.min_live_key_id(), None);

        let mgr_t = Arc::clone(&enc_mgr);
        let thread = std::thread::spawn(move || mgr_t.spill_to_nvme(b"inflight-key-0"));
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("entered encrypt_with_key_id");

        // Key rotates to 1 while thread is still encrypting under key 0.
        cipher.active.store(1, Ordering::Relaxed);
        assert_eq!(
            enc_mgr.min_live_key_id(),
            Some(0),
            "in-flight spill key 0 must stay visible in min_live_key_id()"
        );

        release_tx.send(()).unwrap();
        let h = thread.join().unwrap().unwrap();
        assert_eq!(enc_mgr.min_live_key_id(), Some(0));
        enc_mgr.discard(&h).unwrap();
        assert_eq!(enc_mgr.min_live_key_id(), None);
        assert!(enc_mgr.state.lock().inflight_key_ids.is_empty());

        // Failed encryption releases inflight key tracking cleanly.
        cipher.fail.store(true, Ordering::Relaxed);
        assert!(enc_mgr.spill_to_nvme(b"will-fail").is_err());
        assert_eq!(enc_mgr.min_live_key_id(), None);
        assert!(enc_mgr.state.lock().inflight_key_ids.is_empty());
    }

    #[test]
    fn compact_slabs_reencrypt_pins_inflight_key_id_for_slab_and_standalone() {
        use std::sync::mpsc;
        use std::time::Duration;

        struct NonMonotonicBlockingCipher {
            active: AtomicU64,
            pause_on_reencrypt: AtomicBool,
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl BlockCipherHook for NonMonotonicBlockingCipher {
            fn current_key_id(&self) -> Option<u64> {
                Some(self.active.load(Ordering::Relaxed))
            }
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn encrypt_with_key_id(
                &self,
                plaintext: &[u8],
                _aad: &[u8],
            ) -> BoltResult<(Vec<u8>, Option<u64>)> {
                let used_key = self.active.load(Ordering::Relaxed);
                if self.pause_on_reencrypt.swap(false, Ordering::Relaxed) {
                    if let Some(tx) = self.entered.lock().take() {
                        let _ = tx.send(());
                        let _ = self.release.lock().recv();
                    }
                }
                Ok((plaintext.to_vec(), Some(used_key)))
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let align = 8 * 1024;
        for (label, payload_len) in [("slab", 512usize), ("standalone", align + 128)] {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let cipher = Arc::new(NonMonotonicBlockingCipher {
                active: AtomicU64::new(2),
                pause_on_reencrypt: AtomicBool::new(false),
                entered: Mutex::new(Some(entered_tx)),
                release: Mutex::new(release_rx),
            });
            let mgr = Arc::new(
                SpillManager::new(
                    SpillConfig {
                        pinned_host_budget_bytes: 0,
                        nvme_budget_bytes: 1024 * 1024,
                        nvme_dir: dir.path().to_path_buf(),
                        nvme_alignment: align,
                    },
                    Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
                )
                .unwrap(),
            );
            let h = mgr.spill_to_nvme(&vec![0x3Cu8; payload_len]).unwrap();
            assert_eq!(mgr.min_live_key_id(), Some(2), "{label}: initial key_id=2");

            // Switch to a lower key_id (1) and pause inside compact_slabs re-encryption.
            cipher.active.store(1, Ordering::Relaxed);
            cipher.pause_on_reencrypt.store(true, Ordering::Relaxed);
            let mgr_t = Arc::clone(&mgr);
            let t = std::thread::spawn(move || mgr_t.compact_slabs(0.5));
            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("entered compact_slabs re-encryption");

            assert_eq!(
                mgr.min_live_key_id(),
                Some(1),
                "{label}: compact_slabs must pin in-flight re-encryption key 1"
            );

            release_tx.send(()).unwrap();
            assert_eq!(t.join().unwrap().unwrap(), 1);
            assert_eq!(mgr.min_live_key_id(), Some(1));
            assert!(mgr.state.lock().inflight_key_ids.is_empty());
            assert_eq!(mgr.restore(&h).unwrap(), vec![0x3Cu8; payload_len]);
        }
    }

    #[test]
    fn compact_slabs_reencrypt_prunes_recycled_standalone_to_budget() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc;
        use std::time::Duration;

        struct GrowingBlockingCipher {
            active: AtomicU64,
            grow_by: AtomicUsize,
            pause_on_reencrypt: AtomicBool,
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl BlockCipherHook for GrowingBlockingCipher {
            fn current_key_id(&self) -> Option<u64> {
                Some(self.active.load(Ordering::Relaxed))
            }
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn encrypt_with_key_id(
                &self,
                plaintext: &[u8],
                _aad: &[u8],
            ) -> BoltResult<(Vec<u8>, Option<u64>)> {
                let used_key = self.active.load(Ordering::Relaxed);
                let extra = self.grow_by.load(Ordering::Relaxed);
                if self.pause_on_reencrypt.swap(false, Ordering::Relaxed) {
                    if let Some(tx) = self.entered.lock().take() {
                        let _ = tx.send(());
                        let _ = self.release.lock().recv();
                    }
                }
                let mut out = Vec::with_capacity(4 + plaintext.len() + extra);
                out.extend_from_slice(&(plaintext.len() as u32).to_le_bytes());
                out.extend_from_slice(plaintext);
                out.resize(4 + plaintext.len() + extra, 0x5Au8);
                Ok((out, Some(used_key)))
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let orig_len = u32::from_le_bytes(ciphertext[..4].try_into().unwrap()) as usize;
                Ok(ciphertext[4..4 + orig_len].to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let align = 8 * 1024;
        let cases = [
            // (label, target_len, other_len, budget, grow_by)
            // `other` is a standalone file of align + one sector (12288).
            // Slab: h_target=4096 -> sum=16384 == budget.
            // Discard other -> 12288 recycled. Target grows by 4096 -> nvme_used=8192 + recycled=12288 > 16384.
            ("slab", 100usize, align, align + 2 * 4096, 4096usize),
            // Standalone: h_target=12288 -> sum=24576 == budget.
            // Discard other -> 12288 recycled. Target grows by align -> nvme_used=20480 + recycled=12288 > 24576.
            ("standalone", align, align, 2 * (align + 4096), align),
        ];

        for (label, target_len, other_len, budget, grow_by) in cases {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let cipher = Arc::new(GrowingBlockingCipher {
                active: AtomicU64::new(1),
                grow_by: AtomicUsize::new(0),
                pause_on_reencrypt: AtomicBool::new(false),
                entered: Mutex::new(Some(entered_tx)),
                release: Mutex::new(release_rx),
            });
            let mgr = Arc::new(
                SpillManager::new(
                    SpillConfig {
                        pinned_host_budget_bytes: 0,
                        nvme_budget_bytes: budget,
                        nvme_dir: dir.path().to_path_buf(),
                        nvme_alignment: align,
                    },
                    Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
                )
                .unwrap(),
            );

            let h_target = mgr.spill_to_nvme(&vec![0x11u8; target_len]).unwrap();
            cipher.active.store(2, Ordering::Relaxed);
            let h_other = mgr.spill_to_nvme(&vec![0x22u8; other_len]).unwrap();

            // Rotate cipher so re-encrypting h_target grows its stored size, and pause during re-encrypt.
            cipher.grow_by.store(grow_by, Ordering::Relaxed);
            cipher.pause_on_reencrypt.store(true, Ordering::Relaxed);

            let mgr_t = Arc::clone(&mgr);
            let compact_thread = std::thread::spawn(move || mgr_t.compact_slabs(0.5));
            entered_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("entered compact_slabs re-encryption");

            // Interleave standalone discard AFTER compact_slabs drained recycled_standalone at entry.
            mgr.discard(&h_other).unwrap();
            let recycled_paths: Vec<PathBuf> = mgr
                .state
                .lock()
                .recycled_standalone
                .iter()
                .map(|r| r.path.clone())
                .collect();
            assert_eq!(
                recycled_paths.len(),
                1,
                "{label}: expected interleaved discard to populate recycled_standalone"
            );

            release_tx.send(()).unwrap();
            let reclaimed = compact_thread.join().unwrap().unwrap();
            assert!(reclaimed >= 1, "{label}: expected re-encrypt to commit");

            let (nvme_used, recycled_bytes) = {
                let st = mgr.state.lock();
                (st.nvme_used, st.recycled_standalone_bytes())
            };
            assert!(
                nvme_used.saturating_add(recycled_bytes) <= budget,
                "{label}: nvme_used ({nvme_used}) + recycled ({recycled_bytes}) exceeded budget ({budget})"
            );
            for p in recycled_paths {
                assert!(
                    !p.exists(),
                    "{label}: pruned recycled standalone file should be unlinked: {}",
                    p.display()
                );
            }
            // Note: restore decrypts with grow_by still set, matching the grown ciphertext.
            assert_eq!(mgr.restore(&h_target).unwrap(), vec![0x11u8; target_len]);
        }
    }

    #[test]
    fn foreign_manager_handle_cannot_read_restore_discard_or_inspect_block() {
        let dir = tempfile::tempdir().unwrap();
        let make_mgr = || {
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 64,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 8192,
                },
                None,
            )
            .unwrap()
        };
        let mgr_a = make_mgr();
        let mgr_b = make_mgr();

        // Both managers assign id = 1 to their first handle, yet handles must stay isolated.
        let h_a_pin = mgr_a.spill(b"tenant-a-pinned").unwrap();
        let h_b_pin = mgr_b.spill(b"tenant-b-pinned").unwrap();
        assert_eq!(h_a_pin.id(), h_b_pin.id());
        assert_ne!(h_a_pin, h_b_pin);

        assert!(matches!(mgr_b.read(&h_a_pin), Err(BoltError::NotFound(_))));
        assert!(matches!(
            mgr_b.read_shared(&h_a_pin),
            Err(BoltError::NotFound(_))
        ));
        assert!(matches!(
            mgr_b.restore(&h_a_pin),
            Err(BoltError::NotFound(_))
        ));
        mgr_b.discard(&h_a_pin).unwrap();
        assert_eq!(mgr_b.read(&h_b_pin).unwrap(), b"tenant-b-pinned");

        let h_a_nvme = mgr_a.spill_to_nvme(&vec![0xAAu8; 256]).unwrap();
        let h_b_nvme = mgr_b.spill_to_nvme(&vec![0xBBu8; 256]).unwrap();
        assert_eq!(h_a_nvme.id(), h_b_nvme.id());
        assert_eq!(mgr_b.nvme_file_path(&h_a_nvme), None);
        assert!(matches!(mgr_b.read(&h_a_nvme), Err(BoltError::NotFound(_))));
        assert!(matches!(
            mgr_b.restore(&h_a_nvme),
            Err(BoltError::NotFound(_))
        ));
        mgr_b.discard(&h_a_nvme).unwrap();
        assert_eq!(mgr_b.restore(&h_b_nvme).unwrap(), vec![0xBBu8; 256]);
        assert_eq!(mgr_a.restore(&h_a_nvme).unwrap(), vec![0xAAu8; 256]);
    }

    #[test]
    fn evict_pinned_skips_encryption_for_discarded_pending_entry() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc;
        use std::time::Duration;

        struct BlockingCountCipher {
            calls: AtomicUsize,
            entered: Mutex<Option<mpsc::Sender<()>>>,
            release: Mutex<mpsc::Receiver<()>>,
        }
        impl BlockCipherHook for BlockingCountCipher {
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let n = self.calls.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    if let Some(tx) = self.entered.lock().take() {
                        let _ = tx.send(());
                        let _ = self.release.lock().recv();
                    }
                }
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let cipher = Arc::new(BlockingCountCipher {
            calls: AtomicUsize::new(0),
            entered: Mutex::new(Some(entered_tx)),
            release: Mutex::new(release_rx),
        });
        let mgr = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 128,
                    nvme_budget_bytes: 64 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
            )
            .unwrap(),
        );

        let h1 = mgr.spill(b"first-victim-data").unwrap();
        let h2 = mgr.spill(b"second-victim-data").unwrap();

        let mgr_evict = Arc::clone(&mgr);
        let evictor = std::thread::spawn(move || mgr_evict.evict_pinned_to_nvme(128));

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("first victim entered encrypt");
        // Discard second victim while it is still waiting in `pending`.
        mgr.discard(&h2).unwrap();
        release_tx.send(()).unwrap();

        let moved = evictor.join().unwrap().unwrap();
        assert_eq!(moved, b"first-victim-data".len());
        assert_eq!(cipher.calls.load(Ordering::Relaxed), 1);
        assert_eq!(mgr.stats().pinned_used_bytes, 0);
        mgr.discard(&h1).unwrap();
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn compact_slabs_uses_current_key_id_for_u64_rotating_cipher_hooks() {
        struct CurrentKeyOnlyCipher {
            active: AtomicU64,
        }
        impl BlockCipherHook for CurrentKeyOnlyCipher {
            fn current_key_id(&self) -> Option<u64> {
                Some(self.active.load(Ordering::Relaxed))
            }
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let kid = self.active.load(Ordering::Relaxed);
                let mut out = Vec::with_capacity(8 + plaintext.len());
                out.extend_from_slice(&kid.to_le_bytes());
                out.extend_from_slice(plaintext);
                Ok(out)
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let kid = u64::from_le_bytes(ciphertext[..8].try_into().unwrap());
                if kid < (1u64 << 40) + 1 {
                    return Err(BoltError::SecurityViolation("pruned key".into()));
                }
                Ok(ciphertext[8..].to_vec())
            }
        }

        let key_v1 = (1u64 << 40) + 1;
        let key_v2 = (1u64 << 40) + 2;
        let cipher = Arc::new(CurrentKeyOnlyCipher {
            active: AtomicU64::new(key_v1),
        });
        let dir = tempfile::tempdir().unwrap();
        let align = 8 * 1024;
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: align,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let small_data = vec![0x1Au8; 256];
        let large_data = vec![0x2Bu8; align + 128];
        let h_small = mgr.spill_to_nvme(&small_data).unwrap();
        let h_large = mgr.spill_to_nvme(&large_data).unwrap();
        assert_eq!(mgr.min_live_key_id(), Some(key_v1));

        cipher.active.store(key_v2, Ordering::Relaxed);
        let reclaimed = mgr.compact_slabs(0.5).unwrap();
        assert_eq!(reclaimed, 2);
        assert_eq!(mgr.min_live_key_id(), Some(key_v2));
        assert_eq!(mgr.restore(&h_small).unwrap(), small_data);
        assert_eq!(mgr.restore(&h_large).unwrap(), large_data);
    }

    #[test]
    fn compact_slabs_migrates_reencrypted_slab_block_to_standalone_when_grown() {
        struct ExpandingCipher {
            active: AtomicU64,
            expanded_len: usize,
        }
        impl BlockCipherHook for ExpandingCipher {
            fn current_key_id(&self) -> Option<u64> {
                Some(self.active.load(Ordering::Relaxed))
            }
            fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let kid = self.active.load(Ordering::Relaxed);
                let mut out = Vec::new();
                out.extend_from_slice(&kid.to_le_bytes());
                out.extend_from_slice(&(plaintext.len() as u32).to_le_bytes());
                out.extend_from_slice(plaintext);
                if kid == 1 && out.len() < self.expanded_len {
                    out.resize(self.expanded_len, 0xEE);
                }
                Ok(out)
            }
            fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
                let len = u32::from_le_bytes(ciphertext[8..12].try_into().unwrap()) as usize;
                Ok(ciphertext[12..12 + len].to_vec())
            }
        }

        let align = 8 * 1024;
        let cipher = Arc::new(ExpandingCipher {
            active: AtomicU64::new(0),
            expanded_len: align + 128,
        });
        let dir = tempfile::tempdir().unwrap();
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 1024 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: align,
            },
            Some(Arc::clone(&cipher) as Arc<dyn BlockCipherHook>),
        )
        .unwrap();

        let payload = vec![0x5Au8; 256];
        let handle = mgr.spill_to_nvme(&payload).unwrap();
        assert_eq!(mgr.active_slab_files(), 1);
        assert_eq!(mgr.min_live_key_id(), Some(0));

        cipher.active.store(1, Ordering::Relaxed);
        let reclaimed = mgr.compact_slabs(0.5).unwrap();
        assert_eq!(reclaimed, 1);
        assert_eq!(mgr.active_slab_files(), 0);
        assert_eq!(mgr.min_live_key_id(), Some(1));
        assert_eq!(mgr.stats().nvme_used_bytes, align + 4096);
        assert_eq!(mgr.restore(&handle).unwrap(), payload);
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    fn sector_manager(dir: &Path, pinned: usize, nvme: usize, align: usize) -> SpillManager {
        SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: pinned,
                nvme_budget_bytes: nvme,
                nvme_dir: dir.to_path_buf(),
                nvme_alignment: align,
            },
            None,
        )
        .unwrap()
    }

    #[test]
    fn mostly_dead_slabs_do_not_grow_disk_use_past_nvme_budget() {
        let dir = tempfile::tempdir().unwrap();
        let budget = 1024 * 1024;
        let mgr = sector_manager(dir.path(), 0, budget, 64 * 1024);
        // One long-lived block per 16-slot slab keeps every slab file on disk.
        let mut kept = Vec::new();
        for i in 0..64u8 {
            let batch: Vec<_> = (0..16)
                .map(|_| mgr.spill(&vec![i; 4000]).unwrap())
                .collect();
            for h in &batch[1..] {
                mgr.discard(h).unwrap();
            }
            kept.push(batch[0].clone());
            let on_disk: u64 = fs::read_dir(&mgr.instance_dir)
                .unwrap()
                .map(|e| e.unwrap().metadata().unwrap().len())
                .sum();
            assert!(
                on_disk <= budget as u64,
                "round {i}: {on_disk} bytes on disk"
            );
        }
        for (i, h) in kept.iter().enumerate() {
            assert_eq!(mgr.restore(h).unwrap(), vec![i as u8; 4000]);
        }
    }

    #[test]
    fn evicting_pinned_blocks_does_not_grow_disk_use_past_nvme_budget() {
        let dir = tempfile::tempdir().unwrap();
        let budget = 1024 * 1024;
        let mgr = sector_manager(dir.path(), 64 * 1024, budget, 64 * 1024);
        let mut kept = Vec::new();
        for i in 0..64u8 {
            let batch: Vec<_> = (0..16)
                .map(|_| mgr.spill(&vec![i; 4000]).unwrap())
                .collect();
            assert_eq!(mgr.evict_pinned_to_nvme(usize::MAX).unwrap(), 16 * 4000);
            for h in &batch[1..] {
                mgr.discard(h).unwrap();
            }
            kept.push(batch[0].clone());
            let on_disk: u64 = fs::read_dir(&mgr.instance_dir)
                .unwrap()
                .map(|e| e.unwrap().metadata().unwrap().len())
                .sum();
            assert!(
                on_disk <= budget as u64,
                "round {i}: {on_disk} bytes on disk"
            );
        }
        for (i, h) in kept.iter().enumerate() {
            assert_eq!(mgr.restore(h).unwrap(), vec![i as u8; 4000]);
        }
    }

    /// A reaper in another PID namespace deletes a `mgr-*` directory that has no owner file.
    #[cfg(unix)]
    #[test]
    fn starting_manager_directory_is_never_visible_without_its_owner_file() {
        let dir = tempfile::tempdir().unwrap();
        std::thread::scope(|s| {
            let starter = s.spawn(|| {
                (0..300)
                    .map(|_| sector_manager(dir.path(), 0, 4096, 4096))
                    .collect::<Vec<_>>()
            });
            while !starter.is_finished() {
                for entry in fs::read_dir(dir.path()).unwrap() {
                    let entry = entry.unwrap();
                    if entry.file_name().to_string_lossy().starts_with("mgr-") {
                        assert!(entry.path().join(reap::OWNER_FILE_NAME).is_file());
                    }
                }
            }
            // Dropped only after the scan, so a missing owner file cannot come from a drop.
            drop(starter.join().unwrap());
        });
    }

    #[test]
    fn standalone_files_round_to_sector_and_budget_matches_file_size() {
        let dir = tempfile::tempdir().unwrap();
        let expected = NVME_ALIGNMENT + SLAB_SECTOR_ALIGNMENT;
        // The budget holds the real file but not a second 4 MiB of padding.
        let mgr = sector_manager(dir.path(), 0, expected, NVME_ALIGNMENT);
        let data = vec![0x5Au8; NVME_ALIGNMENT];
        let reservation = mgr.reserve_spill_budget(data.len()).unwrap();
        assert_eq!(reservation.nvme_bytes, expected);

        let (h, rest) = mgr.spill_consuming_reservation(&data, reservation).unwrap();
        assert_eq!(rest, SpillBudgetReservation::default());
        assert_eq!(h.stored_bytes(), expected);
        assert_eq!(mgr.stats().nvme_used_bytes, expected);
        let path = mgr.nvme_file_path(&h).unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), expected as u64);
        assert_eq!(mgr.restore(&h).unwrap(), data);
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn compact_slabs_skips_damaged_slab_and_reclaims_the_rest() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 1024 * 1024, 8 * 1024);
        // Three two-slot slabs, each half dead.
        let live: Vec<_> = (0..3u8)
            .map(|i| {
                let dead = mgr.spill(&vec![i; 512]).unwrap();
                let live = mgr.spill(&vec![i + 10; 512]).unwrap();
                mgr.discard(&dead).unwrap();
                live
            })
            .collect();
        let paths: Vec<_> = live
            .iter()
            .map(|h| mgr.nvme_file_path(h).unwrap())
            .collect();
        let mut raw = fs::read(&paths[0]).unwrap();
        raw[4096..4104].copy_from_slice(&99_999u64.to_le_bytes());
        fs::write(&paths[0], &raw).unwrap();

        assert!(
            mgr.compact_slabs(0.5).is_err(),
            "damage must still be reported"
        );
        assert!(paths[0].exists());
        assert!(!paths[1].exists() && !paths[2].exists());
        assert_eq!(mgr.active_slab_files(), 2);
        assert!(mgr.restore(&live[0]).is_err());
        for i in 1..3u8 {
            assert_eq!(
                mgr.restore(&live[usize::from(i)]).unwrap(),
                vec![i + 10; 512]
            );
        }
        mgr.discard(&live[0]).unwrap();
        assert_eq!(mgr.active_slab_files(), 0);
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn tier1_accounting_survives_concurrent_spill_restore_discard_and_evict() {
        let dir = tempfile::tempdir().unwrap();
        let pinned = 256 * 1024;
        let mgr = sector_manager(dir.path(), pinned, 64 * 1024 * 1024, 64 * 1024);
        std::thread::scope(|s| {
            for t in 0..6u8 {
                let mgr = &mgr;
                s.spawn(move || {
                    for i in 0..200usize {
                        let data = vec![t; 20_000 + i];
                        let h = mgr.spill(&data).unwrap();
                        assert!(mgr.stats().pinned_used_bytes <= pinned);
                        if i % 3 == 0 {
                            // Racing discard: restore returns the exact bytes or NotFound.
                            std::thread::scope(|r| {
                                r.spawn(|| mgr.discard(&h).unwrap());
                                match mgr.restore(&h) {
                                    Ok(got) => assert_eq!(got, data),
                                    Err(e) => assert!(matches!(e, BoltError::NotFound(_))),
                                }
                            });
                        } else {
                            assert_eq!(mgr.restore(&h).unwrap(), data);
                        }
                        assert!(mgr.restore(&h).is_err());
                    }
                });
            }
            s.spawn(|| {
                for _ in 0..200 {
                    mgr.evict_pinned_to_nvme(40_000).unwrap();
                }
            });
        });
        let stats = mgr.stats();
        assert_eq!((stats.pinned_used_bytes, stats.nvme_used_bytes), (0, 0));
        assert_eq!(stats.nvme_spill_files, 0);
        let st = mgr.state.lock();
        assert!(st.entries.is_empty() && st.pinned_ids.is_empty());
    }

    #[test]
    fn damaged_slab_does_not_trigger_pressure_compaction_again() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 8 * 1024, 8 * 1024);
        let dead = mgr.spill(&[1; 512]).unwrap();
        let live = mgr.spill(&[2; 512]).unwrap();
        mgr.discard(&dead).unwrap();
        fs::write(mgr.nvme_file_path(&live).unwrap(), [0xFF; 8192]).unwrap();

        assert!(mgr.needs_pressure_compaction(&mgr.state.lock()));
        assert!(mgr.compact_slabs(0.5).is_err());
        assert!(!mgr.needs_pressure_compaction(&mgr.state.lock()));
    }

    #[test]
    fn compaction_batch_can_be_split_over_two_target_slabs() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 1024 * 1024, 4 * 4096);
        // Slab 1: one dead and three live slots. Slab 2: two live slots and room for two more.
        let blocks: Vec<_> = (0..6u8).map(|i| mgr.spill(&[i; 512]).unwrap()).collect();
        mgr.discard(&blocks[0]).unwrap();
        assert_eq!(mgr.compact_slabs(0.25).unwrap(), 1);
        assert_eq!(mgr.active_slab_files(), 2);
        for (i, block) in (0..6u8).zip(&blocks).skip(1) {
            assert_eq!(mgr.restore(block).unwrap(), [i; 512]);
        }
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    /// Appends `padding` bytes to each ciphertext and runs `on_encrypt` once before the next one.
    #[derive(Default)]
    struct PaddingCipher {
        key_id: AtomicU64,
        padding: AtomicU64,
        on_encrypt: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }

    impl BlockCipherHook for PaddingCipher {
        fn current_key_id(&self) -> Option<u64> {
            Some(self.key_id.load(Ordering::Relaxed))
        }
        fn encrypt(&self, plaintext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
            let hook = self.on_encrypt.lock().take();
            if let Some(hook) = hook {
                hook();
            }
            let mut out = (plaintext.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(plaintext);
            out.resize(out.len() + self.padding.load(Ordering::Relaxed) as usize, 0);
            Ok(out)
        }
        fn decrypt(&self, ciphertext: &[u8], _aad: &[u8]) -> BoltResult<Vec<u8>> {
            let len = u64::from_le_bytes(ciphertext[..8].try_into().unwrap()) as usize;
            Ok(ciphertext[8..8 + len].to_vec())
        }
    }

    impl PaddingCipher {
        fn rotate(&self, padding: u64) {
            self.key_id.fetch_add(1, Ordering::Relaxed);
            self.padding.store(padding, Ordering::Relaxed);
        }
    }

    const PADDING_ALIGN: usize = 16 * 1024;

    fn padding_manager(dir: &Path, budget: usize) -> (Arc<PaddingCipher>, Arc<SpillManager>) {
        let cipher = Arc::new(PaddingCipher::default());
        let config = SpillConfig {
            pinned_host_budget_bytes: 0,
            nvme_budget_bytes: budget,
            nvme_dir: dir.to_path_buf(),
            nvme_alignment: PADDING_ALIGN,
        };
        let mgr = SpillManager::new(config, Some(Arc::clone(&cipher) as _)).unwrap();
        (cipher, Arc::new(mgr))
    }

    #[test]
    fn reencryption_charges_and_frees_only_the_size_change() {
        let dir = tempfile::tempdir().unwrap();
        for (len, standalone) in [(100, false), (PADDING_ALIGN, true)] {
            let (cipher, mgr) = padding_manager(dir.path(), 1024 * 1024);
            let data = vec![7u8; len];
            let handle = mgr.spill(&data).unwrap();
            let small = mgr.stats().nvme_used_bytes;

            cipher.rotate(4096);
            assert_eq!(mgr.compact_slabs(1.0).unwrap(), 1);
            assert_eq!(mgr.stats().nvme_used_bytes, small + 4096);
            cipher.rotate(0);
            assert_eq!(mgr.compact_slabs(1.0).unwrap(), 1);
            assert_eq!(mgr.stats().nvme_used_bytes, small);

            assert_eq!(mgr.active_slab_files() == 0, standalone);
            assert_eq!(mgr.restore(&handle).unwrap(), data);
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
        }
    }

    #[test]
    fn standalone_block_that_shrinks_below_the_slab_limit_moves_to_a_slab() {
        let dir = tempfile::tempdir().unwrap();
        let (cipher, mgr) = padding_manager(dir.path(), 1024 * 1024);
        cipher.rotate(PADDING_ALIGN as u64);
        let handle = mgr.spill(&[7; 100]).unwrap();
        let old_file = mgr.nvme_file_path(&handle).unwrap();
        assert_eq!(mgr.active_slab_files(), 0);

        cipher.rotate(0);
        assert_eq!(mgr.compact_slabs(1.0).unwrap(), 1);
        assert_eq!(mgr.active_slab_files(), 1);
        assert_eq!(mgr.stats().nvme_used_bytes, 4096);
        assert!(!old_file.exists());
        assert_eq!(mgr.restore(&handle).unwrap(), [7; 100]);
        assert_eq!(mgr.active_slab_files(), 0);
    }

    #[test]
    fn block_discarded_during_reencryption_leaves_no_budget_or_files_behind() {
        let dir = tempfile::tempdir().unwrap();
        for len in [100, PADDING_ALIGN] {
            let (cipher, mgr) = padding_manager(dir.path(), 1024 * 1024);
            let handle = mgr.spill(&vec![7u8; len]).unwrap();
            cipher.rotate(4096);
            let other = Arc::clone(&mgr);
            *cipher.on_encrypt.lock() = Some(Box::new(move || other.discard(&handle).unwrap()));

            assert_eq!(mgr.compact_slabs(1.0).unwrap(), 0);
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
            assert_eq!(mgr.stats().nvme_spill_files, 0);
            assert_eq!(mgr.active_slab_files(), 0);
            mgr.compact_slabs(1.0).unwrap();
            let left: Vec<_> = fs::read_dir(&mgr.instance_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .filter(|name| name != reap::OWNER_FILE_NAME)
                .collect();
            assert!(left.is_empty(), "{left:?}");
        }
    }

    #[test]
    fn block_being_read_during_reencryption_keeps_its_backing() {
        let dir = tempfile::tempdir().unwrap();
        for len in [100, PADDING_ALIGN] {
            let (cipher, mgr) = padding_manager(dir.path(), 1024 * 1024);
            let data = vec![7u8; len];
            let handle = mgr.spill(&data).unwrap();
            let used = mgr.stats().nvme_used_bytes;
            let path = mgr.nvme_file_path(&handle).unwrap();
            cipher.rotate(4096);
            let (other, id) = (Arc::clone(&mgr), handle.id);
            *cipher.on_encrypt.lock() = Some(Box::new(move || {
                // What `read` does before it opens the file.
                match other.state.lock().entries.get_mut(&id) {
                    Some(SpillEntry::Nvme { readers, .. }) => *readers += 1,
                    _ => panic!("block is on NVMe"),
                }
            }));

            assert_eq!(mgr.compact_slabs(1.0).unwrap(), 0);
            assert!(path.exists());
            assert_eq!(mgr.stats().nvme_used_bytes, used);
            drop(NvmeReadGuard { manager: &mgr, id });
            assert_eq!(mgr.restore(&handle).unwrap(), data);
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
        }
    }

    /// Makes the next slab and standalone files impossible to create.
    fn block_next_files(mgr: &SpillManager) {
        let st = mgr.state.lock();
        for name in [
            format!("slab-{:016x}.bolt", st.next_slab_id),
            format!("spill-{:016x}.bolt", st.next_id),
        ] {
            fs::create_dir(mgr.instance_dir.join(name)).unwrap();
        }
    }

    #[test]
    fn failed_nvme_write_gives_its_budget_back() {
        let dir = tempfile::tempdir().unwrap();
        for len in [100, PADDING_ALIGN] {
            // Exactly one block fits, so any budget lost would fail the second reservation.
            let budget = sector_padded_len(len + 64).unwrap();
            let (_, mgr) = padding_manager(dir.path(), budget);
            let reservation = mgr.reserve_spill_budget(len).unwrap();
            assert_eq!(reservation.nvme_bytes, budget);
            block_next_files(&mgr);

            let data = vec![7u8; len];
            let attempted = SpillBudgetReservation {
                instance_id: reservation.instance_id,
                pinned_bytes: reservation.pinned_bytes,
                nvme_bytes: reservation.nvme_bytes,
            };
            assert!(mgr.spill_consuming_reservation(&data, attempted).is_err());
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
            assert!(
                mgr.reserve_spill_budget(len).is_err(),
                "the failed spill must leave its reservation in place"
            );
            mgr.release_spill_budget(reservation);
            let _ = mgr.reserve_spill_budget(len).unwrap();
        }
    }

    #[test]
    fn failed_reencryption_write_keeps_the_block_and_its_budget() {
        let dir = tempfile::tempdir().unwrap();
        for len in [100, PADDING_ALIGN] {
            let (cipher, mgr) = padding_manager(dir.path(), 1024 * 1024);
            let data = vec![7u8; len];
            let handle = mgr.spill(&data).unwrap();
            let used = mgr.stats().nvme_used_bytes;
            cipher.rotate(4096);
            block_next_files(&mgr);

            assert!(mgr.compact_slabs(1.0).is_err());
            assert_eq!(mgr.stats().nvme_used_bytes, used);
            assert_eq!(mgr.restore(&handle).unwrap(), data);
            assert_eq!(mgr.stats().nvme_used_bytes, 0);
        }
    }

    #[test]
    fn write_framed_aligned_streams_multichunk_and_pads_tail() {
        let dir = tempfile::tempdir().unwrap();
        let payload_len = 600 * 1024 + 137;
        let data: Vec<u8> = (0..payload_len)
            .map(|i| ((i * 31 + 7) % 253) as u8)
            .collect();
        let checksum = bolt_core_spi::crc32c(&data);
        let min_aligned = (HEADER_LEN + data.len() + PLAIN_TRAILER_LEN)
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        // Force an extra zeroed chunk beyond the end of the payload.
        let aligned_len = min_aligned + 300 * 1024;

        let plain_path = dir.path().join("multichunk-plain.bolt");
        {
            let (mut f, _) = open_standalone_write(&plain_path, false).unwrap();
            write_framed_aligned(
                &mut f,
                &NvmePayload::Plain {
                    data: &data,
                    checksum,
                },
                aligned_len,
            )
            .unwrap();
        }
        assert_eq!(fs::metadata(&plain_path).unwrap().len(), aligned_len as u64);
        {
            let (f, _) = open_standalone_read(&plain_path, false).unwrap();
            let mut raw = Vec::new();
            read_framed_aligned(
                &f,
                0,
                (aligned_len - HEADER_LEN) as u64,
                aligned_len as u64,
                &mut raw,
            )
            .unwrap();
            assert_eq!(raw.len(), data.len() + PLAIN_TRAILER_LEN);
            assert_eq!(&raw[..data.len()], data.as_slice());
            assert_eq!(
                u32::from_le_bytes(raw[data.len()..].try_into().unwrap()),
                checksum
            );
        }
        let disk = fs::read(&plain_path).unwrap();
        assert!(disk[HEADER_LEN + data.len() + PLAIN_TRAILER_LEN..]
            .iter()
            .all(|&b| b == 0));

        let enc_path = dir.path().join("multichunk-enc.bolt");
        let enc_aligned = (HEADER_LEN + data.len())
            .checked_next_multiple_of(SLAB_SECTOR_ALIGNMENT)
            .unwrap();
        {
            let (mut f, _) = open_standalone_write(&enc_path, false).unwrap();
            write_framed_aligned(&mut f, &NvmePayload::Encrypted(data.clone()), enc_aligned)
                .unwrap();
        }
        assert_eq!(fs::metadata(&enc_path).unwrap().len(), enc_aligned as u64);
        {
            let (f, _) = open_standalone_read(&enc_path, false).unwrap();
            let mut raw = Vec::new();
            read_framed_aligned(
                &f,
                0,
                (enc_aligned - HEADER_LEN) as u64,
                enc_aligned as u64,
                &mut raw,
            )
            .unwrap();
            assert_eq!(raw, data);
        }
        let enc_disk = fs::read(&enc_path).unwrap();
        assert!(enc_disk[HEADER_LEN + data.len()..].iter().all(|&b| b == 0));
    }

    #[test]
    fn pinned_copy_drop_restores_reserved_pinned_without_corrupting_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 1000,
                nvme_budget_bytes: 0,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();
        let permit_a = mgr.reserve_spill_budget(500).unwrap();
        let permit_b = mgr.reserve_spill_budget(500).unwrap();
        assert_eq!(mgr.state.lock().reserved_pinned, 1000);

        // Simulate consuming permit_a's reservation and then unwinding before PinnedCopy::publish.
        let id = mgr.reserve_pinned_entry(500, 500).unwrap().unwrap();
        let _ = id;
        {
            let _copy = PinnedCopy {
                manager: &mgr,
                weight: 500,
                restore_reserved: 500,
            };
            // Dropped without calling publish().
        }
        assert_eq!(mgr.state.lock().pinned_used, 0);
        assert_eq!(mgr.state.lock().reserved_pinned, 1000);

        // Releasing both permits leaves reserved_pinned == 0 and full budget available.
        mgr.release_spill_budget(permit_a);
        assert_eq!(mgr.state.lock().reserved_pinned, 500);
        mgr.release_spill_budget(permit_b);
        assert_eq!(mgr.state.lock().reserved_pinned, 0);
        assert_eq!(mgr.available_spill_bytes(), 1000);
    }

    #[test]
    fn new_and_reap_validates_config_before_reaping_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let orphan = dir.path().join("mgr-99999999-1-deadbeefdeadbeef");
        fs::create_dir(&orphan).unwrap();

        let err = SpillManager::new_and_reap(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 4096,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 0,
            },
            None,
        )
        .unwrap_err();
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(
            orphan.exists(),
            "new_and_reap must not reap orphans when config validation fails"
        );

        let mgr = SpillManager::new_and_reap(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 4096,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            None,
        )
        .unwrap();
        assert!(!orphan.exists());
        drop(mgr);
    }

    #[test]
    fn spill_budget_reservation_getters_report_tier_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 1024, 64 * 1024, 4096);

        let zero = SpillBudgetReservation::default();
        assert_eq!((zero.pinned_bytes(), zero.nvme_bytes()), (0, 0));

        let pinned = mgr.reserve_spill_budget(256).unwrap();
        assert_eq!((pinned.pinned_bytes(), pinned.nvme_bytes()), (256, 0));
        mgr.release_spill_budget(pinned);

        let nvme = mgr.reserve_spill_budget(2048).unwrap();
        assert_eq!(nvme.pinned_bytes(), 0);
        assert_eq!(nvme.nvme_bytes(), 4096);
        mgr.release_spill_budget(nvme);
    }

    #[cfg(unix)]
    #[test]
    fn new_and_reap_rejects_symlinked_default_spill_root_before_reap() {
        const CHILD_ENV: &str = "BOLT_TEST_SYMLINK_DEFAULT_ROOT_CHILD";
        const TEST_NAME: &str =
            "spill::tests::new_and_reap_rejects_symlinked_default_spill_root_before_reap";
        if std::env::var_os(CHILD_ENV).is_some() {
            let tmp = std::env::temp_dir();
            let target = tmp.join("real-target");
            let orphan = target.join("mgr-99999999-1-deadbeefdeadbeef");
            fs::create_dir_all(&orphan).unwrap();
            let link = tmp.join("bolt-out-of-core-spill");
            std::os::unix::fs::symlink(&target, &link).unwrap();

            let err = SpillManager::new_and_reap(SpillConfig::default(), None).unwrap_err();
            assert!(
                matches!(err, BoltError::SecurityViolation(_)),
                "expected SecurityViolation, got {err:?}"
            );
            let reap_err = SpillManager::reap_orphaned_spill_dirs(&link).unwrap_err();
            assert!(
                matches!(reap_err, BoltError::SecurityViolation(_)),
                "expected SecurityViolation from reap_orphaned_spill_dirs, got {reap_err:?}"
            );
            assert!(
                orphan.exists(),
                "new_and_reap and reap_orphaned_spill_dirs must not reap orphans through a symlinked default spill root"
            );
            return;
        }

        let fake_tmp = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .env("TMPDIR", fake_tmp.path())
            .env(CHILD_ENV, "1")
            .args(["--exact", TEST_NAME])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "child test failed ({}): stdout={stdout}, stderr={}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            stdout.contains("1 passed"),
            "expected child test to execute once, stdout={stdout}"
        );
        assert!(
            fake_tmp
                .path()
                .join("real-target")
                .join("mgr-99999999-1-deadbeefdeadbeef")
                .exists(),
            "orphan directory must remain intact"
        );
    }

    #[test]
    fn release_nvme_backing_keeps_recycled_pool_when_total_exceeds_budget() {
        let dir = tempfile::tempdir().unwrap();
        let small_path = dir.path().join("small-cached.bolt");
        let large_path = dir.path().join("large-discarded.bolt");
        let small_file = File::create(&small_path).unwrap();
        let large_file = File::create(&large_path).unwrap();

        let budget = 64 * 1024;
        let small_bytes = 8 * 1024;
        let active_bytes = 40 * 1024;
        let discarded_bytes = 40 * 1024;
        assert!(discarded_bytes <= budget);
        assert!(active_bytes + discarded_bytes > budget);

        let mut st = SpillState {
            // Simulate active NVMe usage still remaining after subtracting `discarded_bytes`.
            nvme_used: active_bytes + discarded_bytes,
            nvme_files: 2,
            recycled_standalone: vec![RecycledStandaloneFile {
                path: small_path.clone(),
                file: small_file,
                allocated_bytes: small_bytes,
                written_end: small_bytes as u64,
                direct_io: false,
            }],
            ..SpillState::default()
        };

        let cleanup = release_nvme_backing(
            &mut st,
            large_path.clone(),
            None,
            Some((Arc::new(large_file), false)),
            discarded_bytes,
            budget,
        );

        assert_eq!(st.nvme_used, active_bytes);
        assert_eq!(st.recycled_standalone.len(), 1);
        assert_eq!(st.recycled_standalone[0].path, small_path);
        assert_eq!(cleanup.standalone.len(), 1);
        assert_eq!(cleanup.standalone[0].1, large_path);
    }

    #[test]
    fn maybe_compact_slabs_skips_compact_failed_slabs() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 8 * 1024, 8 * 1024);
        let dead = mgr.spill(&[1; 512]).unwrap();
        let live = mgr.spill(&[2; 512]).unwrap();
        mgr.discard(&dead).unwrap();
        fs::write(mgr.nvme_file_path(&live).unwrap(), [0xFF; 8192]).unwrap();

        assert!(mgr.compact_slabs(0.5).is_err());
        assert!(
            mgr.state
                .lock()
                .slabs
                .values()
                .next()
                .unwrap()
                .compact_failed
        );
        // maybe_compact_slabs must now skip the already-flagged damaged slab.
        assert_eq!(mgr.maybe_compact_slabs(0.5).unwrap(), 0);
    }

    #[test]
    fn read_into_and_restore_into_reuse_caller_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 1024, 256 * 1024, 8 * 1024);
        let pinned_payload = vec![0x11u8; 256];
        let nvme_payload = vec![0x22u8; 2048];
        let large_payload: Vec<u8> = (0..(40 * 1024))
            .map(|i| ((i * 13 + 5) % 251) as u8)
            .collect();
        let h_pinned = mgr.spill(&pinned_payload).unwrap();
        let h_nvme = mgr.spill(&nvme_payload).unwrap();
        let h_large = mgr.spill(&large_payload).unwrap();

        let mut buf = Vec::with_capacity(48 * 1024);
        let ptr = buf.as_ptr();
        mgr.read_into(&h_pinned, &mut buf).unwrap();
        assert_eq!(buf, pinned_payload);
        assert_eq!(buf.as_ptr(), ptr);

        mgr.read_into(&h_nvme, &mut buf).unwrap();
        assert_eq!(buf, nvme_payload);
        assert_eq!(buf.as_ptr(), ptr);

        // > 16 KiB unencrypted block exercises the two-syscall read_framed_into_at path
        // while still reusing the caller's Vec allocation.
        mgr.read_into(&h_large, &mut buf).unwrap();
        assert_eq!(buf, large_payload);
        assert_eq!(buf.as_ptr(), ptr);

        mgr.restore_into(&h_large, &mut buf).unwrap();
        assert_eq!(buf, large_payload);
        assert_eq!(buf.as_ptr(), ptr);
        assert!(mgr.read_into(&h_large, &mut buf).is_err());
        assert!(buf.is_empty());

        mgr.restore_into(&h_nvme, &mut buf).unwrap();
        assert_eq!(buf, nvme_payload);
        assert_eq!(buf.as_ptr(), ptr);
        assert!(mgr.read_into(&h_nvme, &mut buf).is_err());
        assert!(buf.is_empty());

        mgr.restore_into(&h_pinned, &mut buf).unwrap();
        assert_eq!(buf, pinned_payload);
        assert_eq!(buf.as_ptr(), ptr);

        // Encrypted read_into + restore_into round-trip.
        let enc_dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x55u8; 32]));
        let enc_mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024,
                nvme_dir: enc_dir.path().to_path_buf(),
                nvme_alignment: 8 * 1024,
            },
            Some(cipher),
        )
        .unwrap();
        let h_enc = enc_mgr.spill(b"secret-payload").unwrap();
        enc_mgr.read_into(&h_enc, &mut buf).unwrap();
        assert_eq!(buf, b"secret-payload");
        enc_mgr.restore_into(&h_enc, &mut buf).unwrap();
        assert_eq!(buf, b"secret-payload");
        assert!(enc_mgr.read_into(&h_enc, &mut buf).is_err());
        assert!(buf.is_empty());
    }

    #[test]
    fn cross_manager_spill_budget_reservation_rejected_and_ignored() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let mgr_a = sector_manager(dir_a.path(), 1024, 64 * 1024, 4096);
        let mgr_b = sector_manager(dir_b.path(), 1024, 64 * 1024, 4096);

        // Both managers hold active reservations so underflow/corruption would be observable.
        let res_a_pinned = mgr_a.reserve_spill_budget(512).unwrap();
        let res_a_nvme = mgr_a.reserve_spill_budget(2048).unwrap();
        let res_b_pinned = mgr_b.reserve_spill_budget(512).unwrap();
        let res_b_nvme = mgr_b.reserve_spill_budget(2048).unwrap();

        let b_before_pinned = mgr_b.state.lock().reserved_pinned;
        let b_before_nvme = mgr_b.state.lock().reserved_nvme;

        // spill_consuming_reservation must reject foreign non-empty reservations.
        let err_pinned = mgr_b
            .spill_consuming_reservation(
                b"hello",
                SpillBudgetReservation {
                    instance_id: res_a_pinned.instance_id,
                    pinned_bytes: res_a_pinned.pinned_bytes,
                    nvme_bytes: res_a_pinned.nvme_bytes,
                },
            )
            .unwrap_err();
        assert!(matches!(err_pinned, BoltError::InvalidArgument(_)));

        let err_nvme = mgr_b
            .spill_consuming_reservation(
                b"hello",
                SpillBudgetReservation {
                    instance_id: res_a_nvme.instance_id,
                    pinned_bytes: res_a_nvme.pinned_bytes,
                    nvme_bytes: res_a_nvme.nvme_bytes,
                },
            )
            .unwrap_err();
        assert!(matches!(err_nvme, BoltError::InvalidArgument(_)));

        // release_spill_budget must ignore foreign non-empty reservations without corrupting mgr_b.
        mgr_b.release_spill_budget(res_a_pinned);
        mgr_b.release_spill_budget(res_a_nvme);
        assert_eq!(mgr_b.state.lock().reserved_pinned, b_before_pinned);
        assert_eq!(mgr_b.state.lock().reserved_nvme, b_before_nvme);

        // Clean up mgr_b's own reservations.
        mgr_b.release_spill_budget(res_b_pinned);
        mgr_b.release_spill_budget(res_b_nvme);
        assert_eq!(mgr_b.state.lock().reserved_pinned, 0);
        assert_eq!(mgr_b.state.lock().reserved_nvme, 0);
    }

    #[test]
    fn reserve_spill_budget_uses_plain_trailer_len_overhead() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 4096, 4096);
        // HEADER_LEN (8) + 4084 + PLAIN_TRAILER_LEN (4) == 4096.
        let res = mgr.reserve_spill_budget(4084).unwrap();
        assert_eq!(res.nvme_bytes(), 4096);
        let (handle, rem) = mgr
            .spill_consuming_reservation(&vec![0x5Au8; 4084], res)
            .unwrap();
        assert_eq!(rem.nvme_bytes(), 0);
        assert_eq!(mgr.restore(&handle).unwrap(), vec![0x5Au8; 4084]);
    }

    #[test]
    fn read_into_and_restore_into_clear_dst_on_encrypted_tamper_error() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(Aes256GcmSpillCipher::new([0x77u8; 32]));
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 0,
                nvme_budget_bytes: 64 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 4096,
            },
            Some(cipher),
        )
        .unwrap();
        let h = mgr.spill(b"top-secret-encrypted-bytes").unwrap();
        let path = mgr.nvme_file_path(&h).unwrap();
        let mut raw = fs::read(&path).unwrap();
        raw[HEADER_LEN + 20] ^= 0xFF;
        fs::write(&path, &raw).unwrap();

        let mut buf = Vec::new();
        assert!(mgr.read_into(&h, &mut buf).is_err());
        assert!(buf.is_empty(), "read_into must clear dst on decrypt error");

        assert!(mgr.restore_into(&h, &mut buf).is_err());
        assert!(
            buf.is_empty(),
            "restore_into must clear dst on decrypt error"
        );
    }

    #[test]
    fn evict_pinned_to_nvme_compacts_mid_batch_to_fit_budget() {
        let dir = tempfile::tempdir().unwrap();
        let cipher = Arc::new(PaddingCipher::default());
        cipher.padding.store(4096, Ordering::Relaxed);
        let mgr = SpillManager::new(
            SpillConfig {
                pinned_host_budget_bytes: 16 * 1024,
                nvme_budget_bytes: 24 * 1024,
                nvme_dir: dir.path().to_path_buf(),
                nvme_alignment: 32 * 1024,
            },
            Some(Arc::clone(&cipher) as _),
        )
        .unwrap();

        // Key 0 pads each 512B block to an 8 KiB slab slot: 3 blocks fill the 24 KiB budget.
        let dead1 = mgr.spill_to_nvme(&[0x11; 512]).unwrap();
        let dead2 = mgr.spill_to_nvme(&[0x22; 512]).unwrap();
        let stale_live = mgr.spill_to_nvme(&[0x33; 512]).unwrap();
        mgr.discard(&dead1).unwrap();
        mgr.discard(&dead2).unwrap();
        // Now nvme_used = 8 KiB, slab allocated = 24 KiB, dead = 16 KiB (66.7%).

        // Rotate to key 1 (no padding): each 512B block now occupies 4 KiB.
        cipher.rotate(0);
        let pinned: Vec<_> = (0u8..5)
            .map(|i| mgr.spill(&[0xA0 + i; 512]).unwrap())
            .collect();
        // Without mid-batch compaction: 8 KiB + 5 * 4 KiB = 28 KiB > 24 KiB -> OOM.
        // With mid-batch compaction: after block 1 (12 KiB used), compaction re-encrypts
        // `stale_live` (8 -> 4 KiB) so all 5 fit in 4 KiB + 20 KiB = 24 KiB.
        let moved = mgr.evict_pinned_to_nvme(5 * 512).unwrap();
        assert_eq!(moved, 5 * 512);
        assert_eq!(mgr.stats().pinned_used_bytes, 0);
        assert_eq!(mgr.stats().nvme_used_bytes, 24 * 1024);
        assert_eq!(mgr.restore(&stale_live).unwrap(), vec![0x33; 512]);
        for (i, h) in (0u8..5).zip(&pinned) {
            assert_eq!(mgr.restore(h).unwrap(), vec![0xA0 + i; 512]);
        }
        assert_eq!(mgr.stats().nvme_used_bytes, 0);
    }

    #[test]
    fn is_default_spill_root_normalizes_lexical_components() {
        let tmp = std::env::temp_dir();
        let canonical = tmp.join("bolt-out-of-core-spill");
        let dot_parent = tmp.join("sub").join("..").join("bolt-out-of-core-spill");
        let cur_dir = tmp.join(".").join("bolt-out-of-core-spill");
        assert!(is_default_spill_root(&canonical));
        assert!(is_default_spill_root(&dot_parent));
        assert!(is_default_spill_root(&cur_dir));
        assert!(!is_default_spill_root(&tmp.join("other-spill")));
        assert_eq!(
            normalize_lexical(&tmp.join("x").join("..").join(".").join("y")),
            normalize_lexical(&tmp.join("y"))
        );
        assert_eq!(
            normalize_lexical(Path::new("../foo/bar/..")),
            Path::new("../foo")
        );
    }

    #[test]
    fn maybe_compact_slabs_treats_uncommitted_slab_slots_as_busy() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 64 * 1024, 16 * 1024);
        let dead = mgr.spill(&[1; 512]).unwrap();
        let live = mgr.spill(&[2; 512]).unwrap();
        mgr.discard(&dead).unwrap();

        let sid = {
            let mut st = mgr.state.lock();
            let (&sid, meta) = st.slabs.iter_mut().next().unwrap();
            assert_eq!(meta.live_blocks, meta.entry_ids.len());
            meta.live_blocks += 1; // simulate uncommitted in-flight writer slot
            sid
        };
        assert_eq!(mgr.maybe_compact_slabs(0.5).unwrap(), 0);
        assert!(mgr.state.lock().active_slab.is_some());

        {
            let mut st = mgr.state.lock();
            st.slabs.get_mut(&sid).unwrap().live_blocks -= 1;
        }
        assert_eq!(mgr.maybe_compact_slabs(0.5).unwrap(), 1);
        assert_eq!(mgr.restore(&live).unwrap(), vec![2; 512]);
    }

    #[test]
    fn compact_slabs_skips_uncommitted_slab_slots() {
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 64 * 1024, 16 * 1024);
        let dead = mgr.spill(&[1; 512]).unwrap();
        let live = mgr.spill(&[2; 512]).unwrap();
        mgr.discard(&dead).unwrap();

        let sid = {
            let mut st = mgr.state.lock();
            let (&sid, meta) = st.slabs.iter_mut().next().unwrap();
            assert_eq!(meta.live_blocks, meta.entry_ids.len());
            meta.live_blocks += 1; // simulate uncommitted in-flight writer slot
            sid
        };
        assert_eq!(mgr.compact_slabs(0.5).unwrap(), 0);
        assert!(mgr.state.lock().active_slab.is_some());

        {
            let mut st = mgr.state.lock();
            st.slabs.get_mut(&sid).unwrap().live_blocks -= 1;
        }
        assert_eq!(mgr.compact_slabs(0.5).unwrap(), 1);
        assert_eq!(mgr.restore(&live).unwrap(), vec![2; 512]);
    }

    #[test]
    fn alloc_slab_slot_returns_internal_error_on_slab_id_exhaustion() {
        let dir = tempfile::tempdir().unwrap();
        let mut st = SpillState {
            next_slab_id: u64::MAX,
            ..SpillState::default()
        };
        let err = alloc_slab_slot(&mut st, dir.path(), 8192, 4096).unwrap_err();
        assert!(matches!(err, BoltError::Internal(_)));
        assert_eq!(st.next_slab_id, u64::MAX);
        assert!(st.slabs.is_empty());
        assert!(st.active_slab.is_none());
    }

    #[test]
    fn recycled_standalone_zeros_stale_tail_ignoring_tampered_header() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let mgr = sector_manager(dir.path(), 0, 256 * 1024, 16 * 1024);

        let first = vec![0xABu8; 32 * 1024];
        let h1 = mgr.spill_to_nvme(&first).unwrap();
        let path1 = mgr.nvme_file_path(&h1).unwrap();
        mgr.discard(&h1).unwrap();

        // Tamper the recycled file's on-disk 8-byte header to 0 while leaving 0xAB bytes in tail.
        {
            let mut f = fs::OpenOptions::new().write(true).open(&path1).unwrap();
            f.write_all(&0u64.to_le_bytes()).unwrap();
        }

        let second = vec![0xCDu8; 30 * 1024];
        let h2 = mgr.spill_to_nvme(&second).unwrap();
        assert_eq!(mgr.nvme_file_path(&h2).unwrap(), path1);

        let new_end = HEADER_LEN + second.len() + PLAIN_TRAILER_LEN;
        let raw = fs::read(&path1).unwrap();
        assert!(new_end < raw.len());
        assert!(
            raw[new_end..].iter().all(|&b| b == 0),
            "stale tail bytes must be zeroed even if on-disk header was tampered to 0"
        );
        assert_eq!(mgr.restore(&h2).unwrap(), second);
    }
}
