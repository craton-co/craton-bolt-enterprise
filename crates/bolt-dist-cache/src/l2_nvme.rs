// SPDX-License-Identifier: BUSL-1.1

//! Directory-backed L2 NVMe block cache with capacity enforcement and LRU eviction.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::SystemTime;

use bolt_core_spi::{BoltError, BoltResult};
use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use sha2::{Digest, Sha256};

use crate::key::CacheBlockKey;

const BLOCK_EXT: &str = "blk";
const TMP_EXT: &str = "tmp";
const CHECKSUM_LEN: usize = 5;
/// Final byte of the v2 5-byte trailer (`[crc32c_le: 4B, mode_tag: 1B]`).
/// Legacy v1 8-byte trailers end in `0x00`, so neither v2 mode trusts them.
const PLAIN_BLOCK_TAG_V2: u8 = 0x11;
const ENCRYPTED_BLOCK_TAG_V2: u8 = 0x12;
const MANIFEST_FILE: &str = "l2_manifest.bin";
const MANIFEST_MAGIC: &[u8; 8] = b"BOLTL2MF";
const MANIFEST_VERSION: u32 = 1;
const MANIFEST_HEADER_LEN: usize = 8 + 4 + 8;
const MANIFEST_ENTRY_LEN: usize = 64 + 8 + 8;
const MANIFEST_HASH_LEN: usize = 32;
const MAX_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;
#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

/// Minimum accounting weight of 1 byte so 0-byte blocks cannot bypass `capacity_bytes`.
fn entry_weight(size: u64) -> u64 {
    size.max(1)
}

/// Snapshot of L2 NVMe cache statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct L2Metrics {
    pub hits: u64,
    pub misses: u64,
    pub puts: u64,
    pub evictions: u64,
    pub used_bytes: u64,
    pub capacity_bytes: u64,
    pub entry_count: usize,
}

#[derive(Debug, Default)]
struct L2LruNode {
    digest: Option<Arc<str>>,
    prev: Option<u32>,
    next: Option<u32>,
}

/// Zero-`unsafe`, O(1) index-based doubly-linked LRU slab for L2 entries.
#[derive(Debug, Default)]
struct L2Lru {
    nodes: Vec<L2LruNode>,
    free_list: Vec<u32>,
    head: Option<u32>,
    tail: Option<u32>,
}

impl L2Lru {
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

    fn push_back(&mut self, digest: Arc<str>) -> u32 {
        let idx = if let Some(free) = self.free_list.pop() {
            let node = &mut self.nodes[free as usize];
            node.digest = Some(digest);
            node.prev = None;
            node.next = None;
            free
        } else {
            let idx = u32::try_from(self.nodes.len()).expect("L2Lru exceeded u32::MAX nodes");
            self.nodes.push(L2LruNode {
                digest: Some(digest),
                prev: None,
                next: None,
            });
            idx
        };
        self.link_tail(idx);
        idx
    }

    fn move_to_back(&mut self, idx: u32) {
        if self.tail == Some(idx) {
            return;
        }
        self.unlink(idx);
        self.link_tail(idx);
    }

    fn remove(&mut self, idx: u32) -> Option<Arc<str>> {
        let node = self.nodes.get(idx as usize)?;
        node.digest.as_ref()?;
        self.unlink(idx);
        let digest = self.nodes[idx as usize].digest.take()?;
        self.free_list.push(idx);
        // Reclaim burst slab allocations once empty while keeping steady-state small slabs O(1).
        if self.head.is_none() && self.nodes.capacity() > 64 {
            self.nodes = Vec::new();
            self.free_list = Vec::new();
            self.tail = None;
        }
        Some(digest)
    }

    fn find_victim(&self, protected_digest: Option<&str>) -> Option<(u32, Arc<str>)> {
        let mut cur = self.head;
        while let Some(idx) = cur {
            let node = &self.nodes[idx as usize];
            if let Some(d) = &node.digest {
                if protected_digest != Some(d.as_ref()) {
                    return Some((idx, Arc::clone(d)));
                }
            }
            cur = node.next;
        }
        None
    }

    fn iter_digests(&self) -> impl Iterator<Item = &Arc<str>> {
        let mut cur = self.head;
        let nodes = &self.nodes;
        std::iter::from_fn(move || {
            while let Some(idx) = cur {
                let node = &nodes[idx as usize];
                cur = node.next;
                if let Some(d) = &node.digest {
                    return Some(d);
                }
            }
            None
        })
    }
}

#[derive(Debug)]
struct L2Entry {
    path: Arc<Path>,
    size: u64,
    lru_idx: u32,
    /// Generation suffix (`0` for legacy `<digest>.blk`, `>= 1` for `<digest>-<gen>.blk`).
    /// Prevents concurrent eviction of an older generation from deleting a newly written block.
    generation: u64,
    /// Cached payload SHA-256 digest (`None` for blocks recovered on restart before first read/put).
    /// Used by `put_by_digest` to skip redundant writes without risking 32-bit CRC32 collisions.
    content_hash: Option<[u8; 32]>,
}

#[derive(Debug)]
struct L2State {
    capacity_bytes: u64,
    used_bytes: u64,
    entries: HashMap<Arc<str>, L2Entry>,
    /// Intrusive O(1) LRU slab eliminating per-hit `String` allocations and `BTreeMap` churn.
    lru_order: L2Lru,
    hits: u64,
    misses: u64,
    puts: u64,
    evictions: u64,
    /// Per-path active reader counts to defer unlinking while concurrent reads hold FDs.
    active_readers: HashMap<Arc<Path>, usize>,
    /// Block paths queued for deletion once their last active reader finishes.
    deferred_unlinks: HashSet<Arc<Path>>,
}

impl L2State {
    fn schedule_unlink(&mut self, path: Arc<Path>) -> Option<Arc<Path>> {
        if self.active_readers.get(&path).copied().unwrap_or(0) > 0 {
            self.deferred_unlinks.insert(path);
            None
        } else {
            Some(path)
        }
    }

    fn schedule_unlinks(&mut self, paths: Vec<Arc<Path>>) -> Vec<Arc<Path>> {
        let mut ready = Vec::new();
        for p in paths {
            if let Some(path) = self.schedule_unlink(p) {
                ready.push(path);
            }
        }
        ready
    }
    fn touch(&mut self, digest: &str) {
        if let Some(entry) = self.entries.get(digest) {
            let lru_idx = entry.lru_idx;
            self.lru_order.move_to_back(lru_idx);
        }
    }

    fn remove_entry(&mut self, digest: &str) -> Option<L2Entry> {
        let removed = self.entries.remove(digest)?;
        self.lru_order.remove(removed.lru_idx);
        self.used_bytes = self.used_bytes.saturating_sub(entry_weight(removed.size));
        Some(removed)
    }

    /// Select and unlink LRU entries from metadata, returning file paths to delete outside the lock.
    fn evict_to_fit_paths(
        &mut self,
        incoming_bytes: u64,
        protected_digest: Option<&str>,
    ) -> Vec<Arc<Path>> {
        let mut to_delete = Vec::new();
        while self.used_bytes.saturating_add(incoming_bytes) > self.capacity_bytes {
            let Some((idx, digest)) = self.lru_order.find_victim(protected_digest) else {
                break;
            };
            self.lru_order.remove(idx);
            if let Some(removed) = self.entries.remove(&digest) {
                self.used_bytes = self.used_bytes.saturating_sub(entry_weight(removed.size));
                self.evictions += 1;
                to_delete.push(removed.path);
            }
        }
        to_delete
    }
}

fn parse_block_stem(stem: &str) -> Option<(&str, u64)> {
    if is_valid_sha256_hex(stem) {
        return Some((stem, 0));
    }
    let (digest, gen_str) = stem.split_once('-')?;
    if is_valid_sha256_hex(digest)
        && !gen_str.starts_with('0')
        && gen_str.bytes().all(|b| b.is_ascii_digit())
    {
        let gen = gen_str.parse::<u64>().ok()?;
        // Reserve `u64::MAX - 1` and `u64::MAX` so a crafted file cannot seed `tmp_seq` at `u64::MAX`.
        if gen > 0 && gen < u64::MAX - 1 {
            return Some((digest, gen));
        }
    }
    None
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn remove_files_quiet<P: AsRef<Path>>(paths: Vec<P>) {
    for path in paths {
        let path = path.as_ref();
        if let Err(err) = fs::remove_file(path) {
            if err.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(path = %path.display(), error = %err, "failed to remove evicted L2 block");
            }
        }
    }
}

const MAX_CACHED_READ_FDS: usize = 64;
const DEFAULT_MAX_POOLED_READ_BUFS: usize = 4;
const DEFAULT_MAX_POOLED_BUF_BYTES: usize = 16 * 1024 * 1024 + CHECKSUM_LEN;

#[derive(Debug)]
struct ReadBufPool {
    bufs: Mutex<Vec<Vec<u8>>>,
    max_pooled: usize,
    max_buf_bytes: usize,
}

impl ReadBufPool {
    fn new(max_pooled: usize, max_buf_bytes: usize) -> Self {
        Self {
            bufs: Mutex::new(Vec::with_capacity(max_pooled)),
            max_pooled,
            max_buf_bytes,
        }
    }

    fn checkout(&self, required_len: usize) -> Vec<u8> {
        let mut buf = {
            let mut pool = self.bufs.lock();
            if let Some(pos) = pool
                .iter()
                .enumerate()
                .filter(|(_, b)| b.capacity() >= required_len)
                .min_by_key(|(_, b)| b.capacity())
                .map(|(i, _)| i)
            {
                pool.swap_remove(pos)
            } else if let Some(pos) = pool
                .iter()
                .enumerate()
                .max_by_key(|(_, b)| b.capacity())
                .map(|(i, _)| i)
            {
                pool.swap_remove(pos)
            } else {
                Vec::new()
            }
        };
        if buf.len() < required_len {
            buf.resize(required_len, 0);
        }
        buf
    }

    fn checkin(&self, buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > self.max_buf_bytes {
            return;
        }
        let mut pool = self.bufs.lock();
        if pool.len() < self.max_pooled {
            pool.push(buf);
        }
    }
}

struct PooledReadBuf {
    buf: Vec<u8>,
    len: usize,
    pool: Arc<ReadBufPool>,
}

impl AsRef<[u8]> for PooledReadBuf {
    fn as_ref(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl Drop for PooledReadBuf {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        self.pool.checkin(buf);
    }
}

#[derive(Debug)]
struct CachedReadFd {
    file: Arc<File>,
    total_len: u64,
    seq: u64,
}

#[derive(Debug, Default)]
struct ReadFdCache {
    entries: HashMap<Arc<Path>, CachedReadFd>,
    order: BTreeSet<(u64, Arc<Path>)>,
    seq: u64,
}

impl ReadFdCache {
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    fn get(&mut self, path: &Path) -> Option<(Arc<File>, u64)> {
        let (key_arc, old_seq) = {
            let (k, entry) = self.entries.get_key_value(path)?;
            (Arc::clone(k), entry.seq)
        };
        let new_seq = self.next_seq();
        let entry = self.entries.get_mut(path)?;
        self.order.remove(&(old_seq, Arc::clone(&key_arc)));
        entry.seq = new_seq;
        self.order.insert((new_seq, key_arc));
        Some((Arc::clone(&entry.file), entry.total_len))
    }

    fn insert(&mut self, path: &Path, file: Arc<File>, total_len: u64) -> (Arc<File>, u64) {
        if let Some(existing) = self.get(path) {
            return existing;
        }
        while self.entries.len() >= MAX_CACHED_READ_FDS {
            let Some((_, evict_path)) = self.order.pop_first() else {
                break;
            };
            self.entries.remove(&evict_path);
        }
        let seq = self.next_seq();
        let key_arc: Arc<Path> = Arc::from(path);
        self.order.insert((seq, Arc::clone(&key_arc)));
        self.entries.insert(
            key_arc,
            CachedReadFd {
                file: Arc::clone(&file),
                total_len,
                seq,
            },
        );
        (file, total_len)
    }

    fn remove(&mut self, path: &Path) {
        if let Some((key_arc, entry)) = self.entries.remove_entry(path) {
            self.order.remove(&(entry.seq, key_arc));
        }
    }
}

/// Panic-safe guard decrementing active reader count for `path` and unlinking
/// it once the final concurrent reader finishes if removal/eviction was deferred.
struct L2ReadGuard<'a> {
    cache: &'a L2NvmeCache,
    path: Arc<Path>,
}

impl Drop for L2ReadGuard<'_> {
    fn drop(&mut self) {
        let should_unlink = {
            let mut s = self.cache.state.lock();
            if let Some(count) = s.active_readers.get_mut(&self.path) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    s.active_readers.remove(&self.path);
                    s.deferred_unlinks.remove(&self.path)
                } else {
                    false
                }
            } else {
                false
            }
        };
        if should_unlink {
            self.cache.evict_read_fd(&self.path);
            remove_files_quiet(vec![self.path.clone()]);
        }
    }
}

fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        #[cfg(unix)]
        let res = std::os::unix::fs::FileExt::read_at(file, buf, offset);
        #[cfg(windows)]
        let res = std::os::windows::fs::FileExt::seek_read(file, buf, offset);
        match res {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF reading L2 cache block",
                ));
            }
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn load_manifest(dir: &Path) -> Option<HashMap<String, (usize, u64, u64)>> {
    load_manifest_with_limit(dir, MAX_MANIFEST_BYTES)
}

fn load_manifest_with_limit(
    dir: &Path,
    max_bytes: u64,
) -> Option<HashMap<String, (usize, u64, u64)>> {
    use std::io::Read;

    let path = dir.join(MANIFEST_FILE);
    let link_meta = fs::symlink_metadata(&path).ok()?;
    if !link_meta.is_file() || link_meta.len() > max_bytes {
        return None;
    }
    let mut open_opts = fs::OpenOptions::new();
    open_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        open_opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = open_opts.open(&path).ok()?;
    let open_meta = file.metadata().ok()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (open_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return None;
        }
    }
    if !open_meta.is_file() || open_meta.len() > max_bytes {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if link_meta.dev() != open_meta.dev() || link_meta.ino() != open_meta.ino() {
            return None;
        }
    }
    let read_limit = max_bytes.saturating_add(1);
    let mut bytes = Vec::with_capacity(usize::try_from(open_meta.len()).ok()?);
    file.take(read_limit).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > max_bytes {
        return None;
    }
    let min_len = MANIFEST_HEADER_LEN + MANIFEST_HASH_LEN;
    if bytes.len() < min_len {
        tracing::warn!(path = %path.display(), "ignoring truncated L2 manifest");
        return None;
    }
    let (body, stored_hash) = bytes.split_at(bytes.len() - MANIFEST_HASH_LEN);
    if sha256_bytes(body).as_slice() != stored_hash {
        tracing::warn!(path = %path.display(), "ignoring tampered/corrupt L2 manifest checksum mismatch");
        return None;
    }
    if &body[..8] != MANIFEST_MAGIC {
        tracing::warn!(path = %path.display(), "ignoring L2 manifest with invalid magic");
        return None;
    }
    let version = u32::from_le_bytes(body[8..12].try_into().ok()?);
    if version != MANIFEST_VERSION {
        tracing::warn!(path = %path.display(), version, "ignoring L2 manifest with unsupported version");
        return None;
    }
    let count = usize::try_from(u64::from_le_bytes(body[12..20].try_into().ok()?)).ok()?;
    let expected_body_len =
        MANIFEST_HEADER_LEN.checked_add(count.checked_mul(MANIFEST_ENTRY_LEN)?)?;
    if body.len() != expected_body_len {
        tracing::warn!(path = %path.display(), "ignoring L2 manifest with mismatched entry length");
        return None;
    }
    let mut map = HashMap::with_capacity(count);
    let mut cursor = MANIFEST_HEADER_LEN;
    for rank in 0..count {
        let digest = std::str::from_utf8(&body[cursor..cursor + 64]).ok()?;
        if !is_valid_sha256_hex(digest) {
            return None;
        }
        let size = u64::from_le_bytes(body[cursor + 64..cursor + 72].try_into().ok()?);
        let generation = u64::from_le_bytes(body[cursor + 72..cursor + 80].try_into().ok()?);
        if map
            .insert(digest.to_string(), (rank, size, generation))
            .is_some()
        {
            return None;
        }
        cursor += MANIFEST_ENTRY_LEN;
    }
    Some(map)
}

/// v2 trailer of a `.blk` file: 4-byte Castagnoli CRC32C plus 1-byte mode tag,
/// so a cache opened with the cipher switched on or off never serves the other mode's bytes.
fn block_trailer(disk_bytes: &[u8], encrypted: bool) -> [u8; CHECKSUM_LEN] {
    let mut out = [0u8; CHECKSUM_LEN];
    out[..4].copy_from_slice(&bolt_core_spi::crc32c(disk_bytes).to_le_bytes());
    out[4] = if encrypted {
        ENCRYPTED_BLOCK_TAG_V2
    } else {
        PLAIN_BLOCK_TAG_V2
    };
    out
}

/// Optional at-rest encryption hook for L2 NVMe `.blk` files.
pub trait L2BlockCipher: Send + Sync {
    fn encrypt(&self, digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>>;
    fn decrypt(&self, digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>>;

    /// Whether [`Self::encrypt`] may produce ciphertext smaller than `plaintext`.
    /// Defaults to `false` so oversized writes are rejected before invoking `encrypt`.
    fn may_compress(&self) -> bool {
        false
    }
}

/// Persistent local NVMe block cache storing `<sha256>-<gen>.blk` files.
///
/// Each file records whether it was written through a cipher. A file in the other mode, or one
/// from before this was recorded (including legacy `<sha256>.blk` names), is still counted and
/// evicted after [`Self::open`], but reading it is a miss that deletes it. New writes always
/// allocate monotonically increasing `<sha256>-<gen>.blk`
/// generations (`gen >= 1`).
///
/// Calling [`Self::save_manifest`] persists a SHA-256 checksummed LRU index manifest
/// (`l2_manifest.bin`) that [`Self::open`] automatically loads to preserve exact LRU
/// order across restarts, safely falling back to a directory scan if missing or corrupt.
pub struct L2NvmeCache {
    dir: PathBuf,
    tmp_seq: AtomicU64,
    sync_on_write: bool,
    cipher: Option<Arc<dyn L2BlockCipher>>,
    state: Mutex<L2State>,
    manifest_lock: Mutex<()>,
    read_fds: Mutex<ReadFdCache>,
    read_buf_pool: Arc<ReadBufPool>,
}

impl fmt::Debug for L2NvmeCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("L2NvmeCache")
            .field("dir", &self.dir)
            .field("sync_on_write", &self.sync_on_write)
            .field("encrypted", &self.cipher.is_some())
            .finish_non_exhaustive()
    }
}

impl L2NvmeCache {
    /// Open (or create) an L2 cache backed by `dir` with the given byte capacity.
    ///
    /// Existing `*.blk` files are discovered automatically so cached blocks
    /// persist across restarts. Leftover `*.tmp` files are cleaned up.
    /// Defaults to `sync_on_write = false` (rebuildable cache); call
    /// [`Self::with_sync_on_write`] to enable `sync_data()` per write.
    pub fn open(dir: impl AsRef<Path>, capacity_bytes: u64) -> BoltResult<Self> {
        let dir = dir.as_ref().to_path_buf();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&dir)?;
        }
        #[cfg(not(unix))]
        fs::create_dir_all(&dir)?;

        // Deduplicate by digest keeping ONLY the highest generation so clock skew
        // can never delete a newer generation in favor of an older one.
        let mut latest_by_digest: HashMap<String, (u64, u64, SystemTime)> = HashMap::new();
        let mut stale_paths: Vec<PathBuf> = Vec::new();
        let mut max_gen = 0u64;
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let file_type = match entry.file_type() {
                Ok(ft) => ft,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => return Err(err.into()),
            };
            if !file_type.is_file() {
                continue;
            }
            match path.extension().and_then(|e| e.to_str()) {
                Some(TMP_EXT) => {
                    let _ = fs::remove_file(&path);
                }
                Some(BLOCK_EXT) => {
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        if let Some((digest, gen)) = parse_block_stem(stem) {
                            let meta = match entry.metadata() {
                                Ok(meta) => meta,
                                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                                Err(err) => return Err(err.into()),
                            };
                            let file_len = meta.len();
                            if file_len < CHECKSUM_LEN as u64 {
                                let _ = fs::remove_file(&path);
                                continue;
                            }
                            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                            let size = file_len - CHECKSUM_LEN as u64;
                            max_gen = max_gen.max(gen);
                            match latest_by_digest.get_mut(digest) {
                                Some((prev_size, prev_gen, prev_mtime)) => {
                                    if gen > *prev_gen {
                                        let old_path = if *prev_gen == 0 {
                                            dir.join(format!("{digest}.{BLOCK_EXT}"))
                                        } else {
                                            dir.join(format!("{digest}-{prev_gen}.{BLOCK_EXT}"))
                                        };
                                        stale_paths.push(old_path);
                                        *prev_size = size;
                                        *prev_gen = gen;
                                        *prev_mtime = mtime;
                                    } else {
                                        stale_paths.push(path);
                                    }
                                }
                                None => {
                                    latest_by_digest.insert(digest.to_string(), (size, gen, mtime));
                                }
                            }
                        } else {
                            tracing::warn!(
                                path = %path.display(),
                                "ignoring L2 block with invalid or reserved generation"
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        remove_files_quiet(stale_paths);

        // Seed LRU order from valid manifest when present; any blocks written or updated
        // after the snapshot follow in (mtime, gen) order (higher generation wins on ties).
        let manifest = load_manifest(&dir);
        let mut discovered: Vec<(String, u64, u64, SystemTime)> = latest_by_digest
            .into_iter()
            .map(|(digest, (size, gen, mtime))| (digest, size, gen, mtime))
            .collect();
        discovered.sort_by_key(|(digest, size, gen, mtime)| {
            let manifest_rank = manifest
                .as_ref()
                .and_then(|m| m.get(digest))
                .filter(|&&(_, m_size, m_gen)| m_size == *size && m_gen == *gen)
                .map(|&(rank, _, _)| rank);
            match manifest_rank {
                Some(rank) => (0u8, rank, SystemTime::UNIX_EPOCH, *gen),
                None => (1u8, usize::MAX, *mtime, *gen),
            }
        });

        let mut entries: HashMap<Arc<str>, L2Entry> = HashMap::with_capacity(discovered.len());
        let mut lru_order = L2Lru::default();
        let mut used_bytes = 0u64;
        for (digest, size, generation, _) in discovered {
            used_bytes = used_bytes.saturating_add(entry_weight(size));
            let digest_arc: Arc<str> = Arc::from(digest);
            let path: Arc<Path> = Arc::from(if generation == 0 {
                dir.join(format!("{digest_arc}.{BLOCK_EXT}"))
            } else {
                dir.join(format!("{digest_arc}-{generation}.{BLOCK_EXT}"))
            });
            let lru_idx = lru_order.push_back(Arc::clone(&digest_arc));
            entries.insert(
                digest_arc,
                L2Entry {
                    path,
                    size,
                    lru_idx,
                    generation,
                    content_hash: None,
                },
            );
        }

        let mut state = L2State {
            capacity_bytes,
            used_bytes,
            entries,
            lru_order,
            hits: 0,
            misses: 0,
            puts: 0,
            evictions: 0,
            active_readers: HashMap::new(),
            deferred_unlinks: HashSet::new(),
        };
        let to_delete = state.evict_to_fit_paths(0, None);
        remove_files_quiet(to_delete);

        Ok(Self {
            dir,
            tmp_seq: AtomicU64::new(max_gen.saturating_add(1).max(1)),
            sync_on_write: false,
            cipher: None,
            state: Mutex::new(state),
            manifest_lock: Mutex::new(()),
            read_fds: Mutex::new(ReadFdCache::default()),
            read_buf_pool: Arc::new(ReadBufPool::new(
                DEFAULT_MAX_POOLED_READ_BUFS,
                DEFAULT_MAX_POOLED_BUF_BYTES,
            )),
        })
    }

    fn open_block_read(path: &Path) -> std::io::Result<File> {
        let mut open_opts = fs::OpenOptions::new();
        open_opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            open_opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
        // shortcut: on Windows, concurrent open() may see transient sharing violations
        // while an external process holds a non-shared handle; retry if seen in production.
        let file = open_opts.open(path)?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if (file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "refusing to open L2 block symlink/reparse point",
                ));
            }
        }
        Ok(file)
    }

    fn get_or_open_read_fd(&self, path: &Path) -> std::io::Result<(Arc<File>, u64)> {
        if let Some(hit) = self.read_fds.lock().get(path) {
            return Ok(hit);
        }
        let file = Arc::new(Self::open_block_read(path)?);
        let total_len = file.metadata()?.len();
        Ok(self.read_fds.lock().insert(path, file, total_len))
    }

    /// Persist a SHA-256 checksummed LRU index manifest (`l2_manifest.bin`) atomically
    /// so [`Self::open`] restores exact LRU ordering across restarts.
    pub fn save_manifest(&self) -> BoltResult<()> {
        self.save_manifest_with_limit(MAX_MANIFEST_BYTES)
    }

    fn save_manifest_with_limit(&self, max_bytes: u64) -> BoltResult<()> {
        let _manifest_guard = self.manifest_lock.lock();
        let snapshot: Vec<(Arc<str>, u64, u64)> = {
            let s = self.state.lock();
            s.lru_order
                .iter_digests()
                .filter_map(|digest| {
                    let e = s.entries.get(digest)?;
                    Some((Arc::clone(digest), e.size, e.generation))
                })
                .collect()
        };
        let total_body = MANIFEST_HEADER_LEN
            .checked_add(
                snapshot
                    .len()
                    .checked_mul(MANIFEST_ENTRY_LEN)
                    .ok_or_else(|| BoltError::Internal("L2 manifest size overflow".into()))?,
            )
            .ok_or_else(|| BoltError::Internal("L2 manifest size overflow".into()))?;
        let total_len = total_body
            .checked_add(MANIFEST_HASH_LEN)
            .ok_or_else(|| BoltError::Internal("L2 manifest size overflow".into()))?;
        if total_len as u64 > max_bytes {
            return Err(BoltError::InvalidArgument(format!(
                "L2 manifest size {total_len} exceeds maximum {max_bytes} bytes"
            )));
        }
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(MANIFEST_MAGIC);
        buf.extend_from_slice(&MANIFEST_VERSION.to_le_bytes());
        buf.extend_from_slice(&(snapshot.len() as u64).to_le_bytes());
        for (digest, size, generation) in &snapshot {
            if !is_valid_sha256_hex(digest) {
                return Err(BoltError::Internal(format!(
                    "invalid digest in L2 manifest snapshot: {digest}"
                )));
            }
            buf.extend_from_slice(digest.as_bytes());
            buf.extend_from_slice(&size.to_le_bytes());
            buf.extend_from_slice(&generation.to_le_bytes());
        }
        let hash = sha256_bytes(&buf);
        buf.extend_from_slice(&hash);

        let seq = self.next_generation()?;
        let tmp_path = self.dir.join(format!("l2_manifest.{seq}.{TMP_EXT}"));
        let final_path = self.dir.join(MANIFEST_FILE);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let write_res = (|| -> std::io::Result<()> {
            f.write_all(&buf)?;
            f.sync_data()?;
            Ok(())
        })();
        drop(f);
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        #[cfg(unix)]
        if let Err(err) = File::open(&self.dir).and_then(|d| d.sync_all()) {
            tracing::warn!(
                path = %self.dir.display(),
                error = %err,
                "failed to fsync L2 cache directory after rename"
            );
        }
        Ok(())
    }

    fn evict_read_fd(&self, path: &Path) {
        self.read_fds.lock().remove(path);
    }

    fn remove_files_with_fd_evict(&self, paths: Vec<Arc<Path>>) {
        if paths.is_empty() {
            return;
        }
        {
            let mut cache = self.read_fds.lock();
            for p in &paths {
                cache.remove(p);
            }
        }
        remove_files_quiet(paths);
    }

    /// Enable or disable `File::sync_data()` on each write (default `false`).
    pub fn with_sync_on_write(mut self, sync_on_write: bool) -> Self {
        self.sync_on_write = sync_on_write;
        self
    }

    /// Attach an optional at-rest encryption hook for L2 `.blk` files.
    pub fn with_cipher(mut self, cipher: Arc<dyn L2BlockCipher>) -> Self {
        self.cipher = Some(cipher);
        self
    }

    /// Backing directory path.
    pub fn dir(&self) -> PathBuf {
        self.dir.clone()
    }

    /// Maximum configured capacity in bytes.
    pub fn capacity_bytes(&self) -> u64 {
        self.state.lock().capacity_bytes
    }

    /// Currently tracked bytes on disk.
    pub fn used_bytes(&self) -> u64 {
        self.state.lock().used_bytes
    }

    /// Number of tracked block files.
    pub fn entry_count(&self) -> usize {
        self.state.lock().entries.len()
    }

    /// Return `true` if `key` is currently indexed in L2.
    pub fn contains(&self, key: &CacheBlockKey) -> bool {
        let digest = key.digest();
        self.state.lock().entries.contains_key(digest.as_str())
    }

    /// Read a block from disk without holding the global mutex across file I/O.
    pub fn get(&self, key: &CacheBlockKey) -> BoltResult<Option<Bytes>> {
        self.get_by_digest(&key.digest())
    }

    /// Read a block directly into `dst`, reusing `dst`'s capacity on repeated hits.
    /// Returns `Ok(true)` on hit, or `Ok(false)` (clearing `dst`) on miss/corruption.
    pub fn get_into(&self, key: &CacheBlockKey, dst: &mut Vec<u8>) -> BoltResult<bool> {
        let digest = key.digest();
        match self.read_verified_block(
            &digest,
            true,
            None,
            |total_len| {
                if dst.len() < total_len {
                    dst.resize(total_len, 0);
                } else {
                    dst.truncate(total_len);
                }
                &mut *dst
            },
            |buf| buf.as_mut_slice(),
            |buf, payload_len, decrypted| match decrypted {
                Some(plaintext) => {
                    if buf.capacity() > plaintext.capacity() {
                        buf.clear();
                        buf.extend_from_slice(&plaintext);
                    } else {
                        *buf = plaintext;
                    }
                }
                None => buf.truncate(payload_len),
            },
        ) {
            Ok(Some(())) => Ok(true),
            Ok(None) => {
                dst.clear();
                Ok(false)
            }
            Err(err) => {
                dst.clear();
                Err(err)
            }
        }
    }

    fn evict_bad_entry(&self, digest: &str, generation: u64, count_miss: bool, path: Arc<Path>) {
        let immediate = {
            let mut s = self.state.lock();
            if s.entries
                .get(digest)
                .is_some_and(|e| e.generation == generation)
            {
                s.remove_entry(digest);
            }
            if count_miss {
                s.misses += 1;
            }
            s.schedule_unlink(path)
        };
        if let Some(p) = immediate {
            self.remove_files_with_fd_evict(vec![p]);
        }
    }

    pub(crate) fn get_by_digest(&self, digest: &str) -> BoltResult<Option<Bytes>> {
        self.get_by_digest_inner(digest, true, None)
    }

    /// Lookup rejecting and evicting entries whose payload exceeds `max_len` as misses
    /// rather than hits. Pass `count_miss = false` on single-flight post-lock re-checks
    /// so a cold miss is not double-counted in `L2Metrics::misses`.
    pub(crate) fn get_by_digest_max_len(
        &self,
        digest: &str,
        max_len: u64,
        count_miss: bool,
    ) -> BoltResult<Option<Bytes>> {
        self.get_by_digest_inner(digest, count_miss, Some(max_len))
    }

    fn get_by_digest_inner(
        &self,
        digest: &str,
        count_miss: bool,
        max_payload_len: Option<u64>,
    ) -> BoltResult<Option<Bytes>> {
        self.read_verified_block(
            digest,
            count_miss,
            max_payload_len,
            |total_len| PooledReadBuf {
                buf: self.read_buf_pool.checkout(total_len),
                len: 0,
                pool: Arc::clone(&self.read_buf_pool),
            },
            |pooled| pooled.buf.as_mut_slice(),
            |mut pooled, payload_len, decrypted| match decrypted {
                Some(plaintext) => {
                    drop(pooled);
                    Bytes::from(plaintext)
                }
                None => {
                    if payload_len == 0 {
                        drop(pooled);
                        Bytes::new()
                    } else if pooled.buf.capacity() > payload_len.saturating_mul(4) {
                        let copy = Bytes::copy_from_slice(&pooled.buf[..payload_len]);
                        drop(pooled);
                        copy
                    } else {
                        pooled.len = payload_len;
                        Bytes::from_owner(pooled)
                    }
                }
            },
        )
    }

    fn read_verified_block<B, T>(
        &self,
        digest: &str,
        count_miss: bool,
        max_payload_len: Option<u64>,
        prepare: impl FnOnce(usize) -> B,
        as_mut_slice: impl Fn(&mut B) -> &mut [u8],
        finish: impl FnOnce(B, usize, Option<Vec<u8>>) -> T,
    ) -> BoltResult<Option<T>> {
        let (path, expected_size, generation) = {
            let mut s = self.state.lock();
            match s.entries.get(digest) {
                Some(entry)
                    if self.cipher.is_none()
                        && max_payload_len.is_some_and(|max| entry.size > max) =>
                {
                    let actual_len = entry.size;
                    let max_len = max_payload_len.unwrap_or(0);
                    let path = Arc::clone(&entry.path);
                    s.remove_entry(digest);
                    if count_miss {
                        s.misses += 1;
                    }
                    let immediate = s.schedule_unlink(path);
                    drop(s);
                    tracing::warn!(
                        actual_len,
                        max_len,
                        "L2 NVMe entry exceeds key length; evicting and treating as miss"
                    );
                    if let Some(p) = immediate {
                        self.remove_files_with_fd_evict(vec![p]);
                    }
                    return Ok(None);
                }
                Some(entry) => {
                    let path = Arc::clone(&entry.path);
                    let expected_size = entry.size;
                    let generation = entry.generation;
                    *s.active_readers.entry(Arc::clone(&path)).or_insert(0) += 1;
                    (path, expected_size, generation)
                }
                None => {
                    if count_miss {
                        s.misses += 1;
                    }
                    return Ok(None);
                }
            }
        };
        let _read_guard = L2ReadGuard {
            cache: self,
            path: Arc::clone(&path),
        };

        // Perform disk I/O outside the mutex using cached read-only FDs and positional reads.
        let Some(total_len) = usize::try_from(expected_size)
            .ok()
            .and_then(|s| s.checked_add(CHECKSUM_LEN))
        else {
            return Err(BoltError::Internal("L2 cache block size overflow".into()));
        };
        let read_res: std::io::Result<Option<B>> = (|| {
            let (file, cached_len) = self.get_or_open_read_fd(&path)?;
            if cached_len != total_len as u64 {
                return Ok(None);
            }
            let mut buf = prepare(total_len);
            match read_exact_at(&file, 0, &mut as_mut_slice(&mut buf)[..total_len]) {
                Ok(()) => Ok(Some(buf)),
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    // File shrank externally: drop stale cached FD and re-check metadata.
                    self.evict_read_fd(&path);
                    let actual_len = file.metadata()?.len();
                    if actual_len != total_len as u64 {
                        Ok(None)
                    } else {
                        Err(e)
                    }
                }
                Err(e) => Err(e),
            }
        })();
        match read_res {
            Ok(Some(mut buf)) => {
                let csum_offset = total_len - CHECKSUM_LEN;
                let (trailer_ok, decrypted) = {
                    let slice = as_mut_slice(&mut buf);
                    let payload = &slice[..csum_offset];
                    let ok = slice[csum_offset..total_len]
                        == block_trailer(payload, self.cipher.is_some());
                    if !ok {
                        (false, Ok(None))
                    } else {
                        let dec = match &self.cipher {
                            Some(cipher) => cipher.decrypt(digest, payload).map(Some),
                            None => Ok(None),
                        };
                        (true, dec)
                    }
                };
                if !trailer_ok {
                    drop(buf);
                    self.evict_bad_entry(digest, generation, count_miss, path);
                    return Ok(None);
                }
                let decrypted = match decrypted {
                    Ok(dec) => dec,
                    Err(err) => {
                        drop(buf);
                        self.evict_bad_entry(digest, generation, count_miss, path);
                        return Err(err);
                    }
                };
                if let (Some(max_len), Some(pt)) = (max_payload_len, decrypted.as_ref()) {
                    if (pt.len() as u64) > max_len {
                        tracing::warn!(
                            actual_len = pt.len(),
                            max_len,
                            "L2 NVMe entry exceeds key length; evicting and treating as miss"
                        );
                        drop(buf);
                        self.evict_bad_entry(digest, generation, count_miss, path);
                        return Ok(None);
                    }
                }
                let out = finish(buf, csum_offset, decrypted);
                let mut s = self.state.lock();
                if let Some(entry) = s.entries.get(digest) {
                    if entry.generation == generation {
                        s.touch(digest);
                    }
                }
                s.hits += 1;
                Ok(Some(out))
            }
            Ok(None) => {
                // Truncated/corrupted block file: evict metadata and treat as miss.
                self.evict_bad_entry(digest, generation, count_miss, path);
                Ok(None)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.evict_read_fd(&path);
                let mut s = self.state.lock();
                if s.entries
                    .get(digest)
                    .is_some_and(|e| e.generation == generation)
                {
                    s.remove_entry(digest);
                }
                if count_miss {
                    s.misses += 1;
                }
                Ok(None)
            }
            Err(err) => {
                self.evict_read_fd(&path);
                // Without the hash, the next put of the same bytes writes a readable file again.
                if let Some(entry) = self.state.lock().entries.get_mut(digest) {
                    if entry.generation == generation {
                        entry.content_hash = None;
                    }
                }
                Err(err.into())
            }
        }
    }

    /// Persist a block atomically outside the global mutex, evicting LRU entries as needed.
    ///
    /// Calls `File::sync_data()` only when enabled via [`Self::with_sync_on_write`].
    /// Returns `Ok(false)` if `data.len()` exceeds the cache's total capacity.
    pub fn put(&self, key: &CacheBlockKey, data: &[u8]) -> BoltResult<bool> {
        self.put_by_digest(&key.digest(), data)
    }

    fn next_generation(&self) -> BoltResult<u64> {
        let mut cur = self.tmp_seq.load(Ordering::Relaxed);
        loop {
            // Reserve `u64::MAX - 1` and `u64::MAX` to match `parse_block_stem`.
            if cur >= u64::MAX - 1 {
                return Err(BoltError::Internal(
                    "L2 NVMe generation counter exhausted".into(),
                ));
            }
            let next = cur + 1;
            match self.tmp_seq.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    fn read_existing_plain_hash(&self, path: &Path, expected_size: u64) -> Option<[u8; 32]> {
        let total_len = usize::try_from(expected_size)
            .ok()
            .and_then(|s| s.checked_add(CHECKSUM_LEN))?;
        // Open by path rather than reusing a cached FD so externally unlinked files trigger rewrite.
        let file = match Self::open_block_read(path) {
            Ok(f) => f,
            Err(_) => {
                self.evict_read_fd(path);
                return None;
            }
        };
        if file.metadata().ok()?.len() != total_len as u64 {
            self.evict_read_fd(path);
            return None;
        }
        let mut buf = self.read_buf_pool.checkout(total_len);
        if read_exact_at(&file, 0, &mut buf[..total_len]).is_err() {
            self.read_buf_pool.checkin(buf);
            self.evict_read_fd(path);
            return None;
        }
        let csum_offset = total_len - CHECKSUM_LEN;
        let payload = &buf[..csum_offset];
        let hash = (buf[csum_offset..total_len] == block_trailer(payload, false))
            .then(|| sha256_bytes(payload));
        self.read_buf_pool.checkin(buf);
        hash
    }

    pub(crate) fn put_by_digest(&self, digest: &str, data: &[u8]) -> BoltResult<bool> {
        if self.capacity_bytes() == 0 {
            return Ok(false);
        }
        // Reject oversized payloads before computing SHA-256/CRC32; allow compressing ciphers
        // to transform first in case ciphertext fits within capacity.
        let disk_bytes: Cow<'_, [u8]> = match &self.cipher {
            Some(cipher) => {
                if !cipher.may_compress() && entry_weight(data.len() as u64) > self.capacity_bytes()
                {
                    return Ok(false);
                }
                Cow::Owned(cipher.encrypt(digest, data)?)
            }
            None => Cow::Borrowed(data),
        };
        let size = disk_bytes.len() as u64;
        let weight = entry_weight(size);
        if weight > self.capacity_bytes() {
            return Ok(false);
        }
        let (existing_meta, guard_path) = if self.cipher.is_none() {
            let mut s = self.state.lock();
            match s.entries.get(digest) {
                Some(e) => {
                    let meta = (e.size, e.content_hash, Arc::clone(&e.path), e.generation);
                    let guard_path = (meta.0 == size && meta.1.is_none()).then(|| {
                        *s.active_readers.entry(Arc::clone(&meta.2)).or_insert(0) += 1;
                        Arc::clone(&meta.2)
                    });
                    (Some(meta), guard_path)
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let _read_guard = guard_path.map(|path| L2ReadGuard { cache: self, path });
        let content_hash = match existing_meta {
            Some((existing_size, existing_hash, existing_path, existing_gen)) => {
                let hash = sha256_bytes(&disk_bytes);
                if existing_size == size {
                    if existing_hash == Some(hash) {
                        let mut s = self.state.lock();
                        // Re-check under the lock after hashing outside it.
                        if s.entries
                            .get(digest)
                            .is_some_and(|e| e.size == size && e.content_hash == Some(hash))
                        {
                            s.touch(digest);
                            return Ok(true);
                        }
                    } else if existing_hash.is_none() {
                        if let Some(existing_h) =
                            self.read_existing_plain_hash(&existing_path, existing_size)
                        {
                            let mut s = self.state.lock();
                            if let Some(entry) = s.entries.get_mut(digest) {
                                if entry.generation == existing_gen {
                                    entry.content_hash = Some(existing_h);
                                    if existing_h == hash {
                                        s.touch(digest);
                                        return Ok(true);
                                    }
                                }
                            }
                        }
                    }
                }
                Some(hash)
            }
            None => None,
        };
        drop(_read_guard);
        let trailer = block_trailer(&disk_bytes, self.cipher.is_some());

        // Write payload + 5-byte v2 trailer to a unique generation file so concurrent
        // eviction of an older generation can never unlink this newly written file.
        let generation = self.next_generation()?;
        let tmp_path = self.dir.join(format!("{digest}.{generation}.{TMP_EXT}"));
        let final_path = self.dir.join(format!("{digest}-{generation}.{BLOCK_EXT}"));
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        let write_res = (|| -> std::io::Result<()> {
            f.write_all(&disk_bytes)?;
            f.write_all(&trailer)?;
            if self.sync_on_write {
                f.sync_data()?;
            } else {
                f.flush()?;
            }
            Ok(())
        })();
        drop(f);
        if let Err(err) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        if let Err(err) = fs::rename(&tmp_path, &final_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(err.into());
        }
        #[cfg(unix)]
        if self.sync_on_write {
            if let Err(err) = File::open(&self.dir).and_then(|d| d.sync_all()) {
                tracing::warn!(
                    path = %self.dir.display(),
                    error = %err,
                    "failed to fsync L2 cache directory after rename"
                );
            }
        }

        let to_delete = {
            let mut s = self.state.lock();
            // Do not let a slower, older generation overwrite a newer resident generation.
            if s.entries
                .get(digest)
                .is_some_and(|existing| existing.generation > generation)
            {
                vec![Arc::from(final_path)]
            } else {
                let mut to_delete = Vec::new();
                if let Some(prev) = s.remove_entry(digest) {
                    to_delete.push(prev.path);
                }
                to_delete.extend(s.evict_to_fit_paths(weight, Some(digest)));
                let digest_arc: Arc<str> = Arc::from(digest);
                let lru_idx = s.lru_order.push_back(Arc::clone(&digest_arc));
                let path_arc: Arc<Path> = Arc::from(final_path);
                s.entries.insert(
                    digest_arc,
                    L2Entry {
                        path: path_arc,
                        size,
                        lru_idx,
                        generation,
                        content_hash,
                    },
                );
                s.used_bytes = s.used_bytes.saturating_add(weight);
                s.puts += 1;
                s.schedule_unlinks(to_delete)
            }
        };
        self.remove_files_with_fd_evict(to_delete);
        Ok(true)
    }

    /// Remove a block from L2 if present.
    pub fn remove(&self, key: &CacheBlockKey) -> BoltResult<bool> {
        let digest = key.digest();
        let immediate_path = {
            let mut s = self.state.lock();
            let Some(removed) = s.remove_entry(&digest) else {
                return Ok(false);
            };
            s.schedule_unlink(removed.path)
        };
        let Some(path) = immediate_path else {
            return Ok(true);
        };
        self.evict_read_fd(&path);
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(true),
            Err(err) => Err(err.into()),
        }
    }

    /// Snapshot current hit/miss/put/eviction metrics.
    pub fn metrics(&self) -> L2Metrics {
        let s = self.state.lock();
        L2Metrics {
            hits: s.hits,
            misses: s.misses,
            puts: s.puts,
            evictions: s.evictions,
            used_bytes: s.used_bytes,
            capacity_bytes: s.capacity_bytes,
            entry_count: s.entries.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn concurrent_read_and_remove_defers_unlink_without_orphans() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(L2NvmeCache::open(dir.path(), 1024 * 1024).unwrap());
        let key = CacheBlockKey::new("s3://bucket/part-0.parquet", "etag-1", 0, 128);
        let payload = vec![0xABu8; 128];
        assert!(cache.put(&key, &payload).unwrap());

        // Simulate an active reader holding a guard on the block path while remove() runs.
        let digest = key.digest();
        let path = {
            let mut s = cache.state.lock();
            let entry = s.entries.get(digest.as_str()).expect("entry present");
            let p = Arc::clone(&entry.path);
            *s.active_readers.entry(Arc::clone(&p)).or_insert(0) += 1;
            p
        };
        assert!(path.exists());

        // Hold an open cached read FD as well (reproducing Windows open-handle unlink contention).
        let (cached_fd, _) = cache.get_or_open_read_fd(&path).unwrap();

        // Concurrent remove() succeeds immediately and defers unlink until reader finishes.
        assert!(cache.remove(&key).unwrap());
        assert!(
            path.exists(),
            "file must stay alive while active reader guard is held"
        );

        // Drop the reader's Arc<File> first, then drop the L2ReadGuard -> must unlink cleanly.
        drop(cached_fd);
        let guard = L2ReadGuard {
            cache: &cache,
            path: Arc::clone(&path),
        };
        drop(guard);
        assert!(
            !path.exists(),
            "deferred unlink must remove file once last reader finishes"
        );

        // Stress test concurrent get() + remove() across threads leaves zero orphan .blk files.
        for round in 0..16u64 {
            let k = CacheBlockKey::new(format!("s3://bucket/stress-{round}"), "v1", 0, 64);
            let data = vec![round as u8; 64];
            assert!(cache.put(&k, &data).unwrap());

            let barrier = Arc::new(Barrier::new(3));
            let c1 = Arc::clone(&cache);
            let k1 = k.clone();
            let b1 = Arc::clone(&barrier);
            let r1 = std::thread::spawn(move || {
                b1.wait();
                for _ in 0..8 {
                    let _ = c1.get(&k1);
                }
            });

            let c2 = Arc::clone(&cache);
            let k2 = k.clone();
            let b2 = Arc::clone(&barrier);
            let r2 = std::thread::spawn(move || {
                b2.wait();
                let _ = c2.remove(&k2);
            });

            barrier.wait();
            r1.join().unwrap();
            r2.join().unwrap();
        }

        let remaining_blk: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(BLOCK_EXT))
            .collect();
        assert!(
            remaining_blk.is_empty(),
            "expected no orphaned .blk files, found {remaining_blk:?}"
        );
    }

    struct XorTestCipher(u8);

    impl L2BlockCipher for XorTestCipher {
        fn encrypt(&self, digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
            let mask = self.0 ^ digest.as_bytes().first().copied().unwrap_or(0);
            Ok(plaintext.iter().map(|b| b ^ mask).collect())
        }

        fn decrypt(&self, digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
            self.encrypt(digest, ciphertext)
        }
    }

    #[test]
    fn l2_cipher_encrypts_on_disk_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x5A)));
        let key = CacheBlockKey::new("s3://bucket/secret.parquet", "etag-enc", 0, 128);
        let plaintext = b"sensitive-enterprise-column-payload-0123456789";

        assert!(cache.put(&key, plaintext).unwrap());

        // Inspect raw .blk file on disk and verify plaintext does not appear.
        let blk_path = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .find(|p| p.extension().and_then(|e| e.to_str()) == Some(BLOCK_EXT))
            .expect("encrypted .blk file exists");
        let on_disk = fs::read(&blk_path).unwrap();
        assert_eq!(on_disk.len(), plaintext.len() + CHECKSUM_LEN);
        assert_ne!(&on_disk[..plaintext.len()], plaintext);

        // Round-trip read decrypts after CRC32 verification.
        let got = cache.get(&key).unwrap().expect("cache hit");
        assert_eq!(got.as_ref(), plaintext);

        // Reopen with same cipher succeeds across restart.
        let reopened = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x5A)));
        let got2 = reopened.get(&key).unwrap().expect("reopened cache hit");
        assert_eq!(got2.as_ref(), plaintext);
    }

    #[test]
    fn open_ignores_directories_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let key = CacheBlockKey::new("s3://bucket/real.parquet", "v1", 0, 16);
        let digest = key.digest();

        // A subdirectory named like a `.blk` file must be ignored.
        fs::create_dir(dir.path().join(format!("{digest}-1.blk"))).unwrap();

        // A symlink pointing at an external `.blk` file must not be loaded or deleted.
        let ext_key = CacheBlockKey::new("s3://bucket/ext.parquet", "v1", 0, 16);
        let ext_digest = ext_key.digest();
        let ext_file = outside.path().join(format!("{ext_digest}-1.blk"));
        let mut raw = vec![0x42u8; 16];
        let trailer = block_trailer(&raw, false);
        raw.extend_from_slice(&trailer);
        fs::write(&ext_file, &raw).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&ext_file, dir.path().join(format!("{ext_digest}-1.blk")))
                .unwrap();
        }

        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        assert_eq!(cache.entry_count(), 0);
        assert!(ext_file.exists());
    }

    #[test]
    fn parse_block_stem_rejects_non_canonical_generations() {
        let dir = tempfile::tempdir().unwrap();
        let key = CacheBlockKey::new("s3://bucket/canon.parquet", "v1", 0, 8);
        let digest = key.digest();

        assert_eq!(parse_block_stem(&digest), Some((digest.as_str(), 0)));
        assert_eq!(
            parse_block_stem(&format!("{digest}-1")),
            Some((digest.as_str(), 1))
        );
        for bad in [
            format!("{digest}-0"),
            format!("{digest}-01"),
            format!("{digest}-+1"),
            format!("{digest}-"),
        ] {
            assert_eq!(parse_block_stem(&bad), None, "should reject {bad}");
        }

        // Write canonical gen=1 alongside non-canonical -01 and -+1; open must keep gen=1.
        let write_blk = |name: String, payload: &[u8]| {
            let mut raw = payload.to_vec();
            raw.extend_from_slice(&block_trailer(payload, false));
            let p = dir.path().join(name);
            fs::write(&p, &raw).unwrap();
            p
        };
        let _ = write_blk(format!("{digest}-01.blk"), b"BADGEN01");
        let _ = write_blk(format!("{digest}-+1.blk"), b"BADGENP1");
        let good = write_blk(format!("{digest}-1.blk"), b"GOODGEN1");

        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        assert_eq!(cache.entry_count(), 1);
        assert!(good.exists());
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&b"GOODGEN1"[..]));
    }

    #[test]
    fn put_by_digest_distinguishes_crc32_collision_with_sha256() {
        // Find two distinct 8-byte payloads that collide under IEEE CRC32
        // (4-byte CRC32 is a bijection over u32, so vary >4 bytes non-linearly).
        let make_payload = |x: u32| -> [u8; 8] {
            let mut buf = [0u8; 8];
            buf[..4].copy_from_slice(&x.to_le_bytes());
            buf[4..].copy_from_slice(&x.wrapping_mul(0x9e37_79b9).to_le_bytes());
            buf
        };
        let mut seen: HashMap<u32, u32> = HashMap::new();
        let (a, b) = (0u32..)
            .find_map(|x| {
                let p = make_payload(x);
                let h = bolt_core_spi::crc32c(&p);
                seen.insert(h, x).map(|prev| (make_payload(prev), p))
            })
            .expect("CRC32C birthday collision");
        assert_ne!(a, b);
        assert_eq!(bolt_core_spi::crc32c(&a), bolt_core_spi::crc32c(&b));

        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        let key = CacheBlockKey::new("s3://bucket/crc-collide.parquet", "v1", 0, 8);
        let digest = key.digest();

        assert!(cache.put(&key, &a).unwrap());
        let gen1 = cache.state.lock().entries[digest.as_str()].generation;
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(a.as_slice()));

        // Identical payload must skip disk write and retain gen1.
        assert!(cache.put(&key, &a).unwrap());
        assert_eq!(cache.state.lock().entries[digest.as_str()].generation, gen1);

        // Same-length CRC32-colliding payload MUST overwrite on disk with a new generation.
        assert!(cache.put(&key, &b).unwrap());
        let gen2 = cache.state.lock().entries[digest.as_str()].generation;
        assert!(gen2 > gen1, "SHA-256 mismatch must write a new generation");
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(b.as_slice()));
    }

    #[test]
    fn manifest_roundtrip_preserves_exact_lru_order_and_falls_back_on_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let k1 = CacheBlockKey::new("s3://bucket/m1.parquet", "v1", 0, 16);
        let k2 = CacheBlockKey::new("s3://bucket/m2.parquet", "v1", 0, 16);
        let k3 = CacheBlockKey::new("s3://bucket/m3.parquet", "v1", 0, 16);

        {
            let cache = L2NvmeCache::open(dir.path(), 64).unwrap();
            assert!(cache.put(&k1, &[1u8; 16]).unwrap());
            assert!(cache.put(&k2, &[2u8; 16]).unwrap());
            assert!(cache.put(&k3, &[3u8; 16]).unwrap());
            // Touch k1 so exact LRU order (oldest -> newest) is k2, k3, k1.
            assert!(cache.get(&k1).unwrap().is_some());
            cache.save_manifest().unwrap();
        }

        // Reopen with capacity for only 2 blocks (32B): k2 (oldest in manifest) MUST be evicted.
        {
            let reopened = L2NvmeCache::open(dir.path(), 32).unwrap();
            assert_eq!(reopened.entry_count(), 2);
            assert!(
                !reopened.contains(&k2),
                "oldest manifest entry must be evicted first"
            );
            assert!(reopened.contains(&k3));
            assert!(reopened.contains(&k1));
            assert_eq!(reopened.get(&k1).unwrap().as_deref(), Some(&[1u8; 16][..]));
            assert_eq!(reopened.get(&k3).unwrap().as_deref(), Some(&[3u8; 16][..]));
            reopened.save_manifest().unwrap();
        }

        // Tamper a single byte in the manifest -> open must safely fall back to directory scan.
        let manifest_path = dir.path().join(MANIFEST_FILE);
        let mut raw = fs::read(&manifest_path).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&manifest_path, &raw).unwrap();
        let recovered = L2NvmeCache::open(dir.path(), 64).unwrap();
        assert_eq!(recovered.entry_count(), 2);
        assert!(recovered.contains(&k1));
        assert!(recovered.contains(&k3));

        // Truncate manifest -> open must still succeed safely.
        fs::write(&manifest_path, b"short").unwrap();
        let recovered2 = L2NvmeCache::open(dir.path(), 64).unwrap();
        assert_eq!(recovered2.entry_count(), 2);
    }

    #[test]
    fn read_fd_cache_rechecks_metadata_on_unexpected_eof() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        let key = CacheBlockKey::new("s3://bucket/trunc.parquet", "v1", 0, 32);
        assert!(cache.put(&key, &[0xCCu8; 32]).unwrap());

        // Populate ReadFdCache and exercise cached-length hit path.
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&[0xCCu8; 32][..]));
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&[0xCCu8; 32][..]));

        let digest = key.digest();
        let path = {
            let s = cache.state.lock();
            s.entries[digest.as_str()].path.to_path_buf()
        };
        assert!(cache.read_fds.lock().get(&path).is_some());

        // Truncate the backing file externally while its FD is cached.
        fs::write(&path, b"tiny").unwrap();
        assert!(cache.get(&key).unwrap().is_none());
        assert!(!cache.contains(&key));
        assert!(cache.read_fds.lock().get(&path).is_none());
    }

    #[test]
    fn pooled_read_buffers_recycle_across_mixed_sizes_and_enforce_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4 * 1024 * 1024).unwrap();

        let k_large = CacheBlockKey::new("s3://bucket/large.parquet", "v1", 0, 64 * 1024);
        let k_small = CacheBlockKey::new("s3://bucket/small.parquet", "v1", 0, 1024);
        let k_empty = CacheBlockKey::new("s3://bucket/empty.parquet", "v1", 0, 0);
        let large_data: Vec<u8> = (0..(64 * 1024)).map(|i| (i % 251) as u8).collect();
        let small_data: Vec<u8> = (0..1024).map(|i| ((i * 7) % 251) as u8).collect();

        assert!(cache.put(&k_large, &large_data).unwrap());
        assert!(cache.put(&k_small, &small_data).unwrap());
        assert!(cache.put(&k_empty, &[]).unwrap());

        // First large read allocates a fresh buffer; dropping Bytes recycles it into the pool.
        let b1 = cache.get(&k_large).unwrap().expect("large hit 1");
        assert_eq!(b1.as_ref(), large_data.as_slice());
        let ptr1 = b1.as_ptr();
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 0);
        drop(b1);
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 1);
        let pooled_cap = cache.read_buf_pool.bufs.lock()[0].capacity();
        assert!(pooled_cap >= large_data.len() + CHECKSUM_LEN);

        // Second large read reuses the exact same backing allocation without reallocating.
        let b2 = cache.get(&k_large).unwrap().expect("large hit 2");
        assert_eq!(b2.as_ref(), large_data.as_slice());
        assert_eq!(b2.as_ptr(), ptr1, "warm pooled buffer should be reused");
        drop(b2);

        // A much smaller read is copied out, so the warm large buffer goes back to the pool.
        let b_small = cache.get(&k_small).unwrap().expect("small hit");
        assert_eq!(b_small.len(), small_data.len());
        assert_eq!(b_small.as_ref(), small_data.as_slice());
        assert_ne!(b_small.as_ptr(), ptr1);
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 1);
        drop(b_small);

        // Empty 0-byte payload returns an empty slice cleanly and recycles the buffer.
        let b_empty = cache.get(&k_empty).unwrap().expect("empty hit");
        assert!(b_empty.is_empty());
        drop(b_empty);
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 1);

        // Pool bounds: max_pooled caps retained count and max_buf_bytes drops oversized buffers.
        let bounded = Arc::new(ReadBufPool::new(2, 1024));
        bounded.checkin(vec![0u8; 2048]); // exceeds max_buf_bytes -> rejected
        assert_eq!(bounded.bufs.lock().len(), 0);
        bounded.checkin(vec![0u8; 256]);
        bounded.checkin(vec![0u8; 512]);
        bounded.checkin(vec![0u8; 128]); // exceeds max_pooled=2 -> rejected
        assert_eq!(bounded.bufs.lock().len(), 2);
    }

    #[test]
    fn small_read_does_not_pin_multi_mib_pooled_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 8 * 1024 * 1024).unwrap();

        let k_huge = CacheBlockKey::new("s3://bucket/huge-4m.parquet", "v1", 0, 4 * 1024 * 1024);
        let k_small = CacheBlockKey::new("s3://bucket/tiny-1k.parquet", "v1", 0, 1024);
        let huge_data = vec![0x5Au8; 4 * 1024 * 1024];
        let small_data: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();

        assert!(cache.put(&k_huge, &huge_data).unwrap());
        assert!(cache.put(&k_small, &small_data).unwrap());

        let b_huge = cache.get(&k_huge).unwrap().expect("huge hit");
        let huge_ptr = b_huge.as_ptr();
        drop(b_huge);
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 1);
        assert!(cache.read_buf_pool.bufs.lock()[0].capacity() >= huge_data.len() + CHECKSUM_LEN);

        // Reading 1 KiB must copy out and immediately return the 4 MiB buffer to the pool.
        let b_small = cache.get(&k_small).unwrap().expect("small hit");
        assert_eq!(b_small.as_ref(), small_data.as_slice());
        assert_ne!(
            b_small.as_ptr(),
            huge_ptr,
            "small block must not pin the 4 MiB pooled buffer"
        );
        assert_eq!(
            cache.read_buf_pool.bufs.lock().len(),
            1,
            "4 MiB pooled buffer must already be recycled while small Bytes is alive"
        );
        assert!(cache.read_buf_pool.bufs.lock()[0].capacity() >= huge_data.len() + CHECKSUM_LEN);
        drop(b_small);
        assert_eq!(cache.read_buf_pool.bufs.lock().len(), 1);
    }

    #[test]
    fn save_manifest_rejects_oversized_before_touching_disk() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        let k1 = CacheBlockKey::new("s3://bucket/mf1.parquet", "v1", 0, 16);
        assert!(cache.put(&k1, &[1u8; 16]).unwrap());

        let needed = (MANIFEST_HEADER_LEN + MANIFEST_ENTRY_LEN + MANIFEST_HASH_LEN) as u64;
        let err = cache.save_manifest_with_limit(needed - 1).unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(_)),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(!dir.path().join(MANIFEST_FILE).exists());
        let tmp_count = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(TMP_EXT))
            .count();
        assert_eq!(tmp_count, 0);

        // Exact boundary succeeds.
        cache.save_manifest_with_limit(needed).unwrap();
        assert!(dir.path().join(MANIFEST_FILE).exists());
        assert!(load_manifest_with_limit(dir.path(), needed).is_some());
        assert!(
            load_manifest_with_limit(dir.path(), needed - 1).is_none(),
            "load_manifest_with_limit must reject manifests exceeding max_bytes"
        );
    }

    #[test]
    fn load_manifest_ignores_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(outside.path(), 4096).unwrap();
        let k1 = CacheBlockKey::new("s3://bucket/sym.parquet", "v1", 0, 16);
        assert!(cache.put(&k1, &[1u8; 16]).unwrap());
        cache.save_manifest().unwrap();

        let ext_manifest = outside.path().join(MANIFEST_FILE);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&ext_manifest, dir.path().join(MANIFEST_FILE)).unwrap();
            assert!(load_manifest(dir.path()).is_none());
        }
        #[cfg(windows)]
        {
            // Unprivileged Windows accounts may lack SeCreateSymbolicLinkPrivilege; assert when created.
            if std::os::windows::fs::symlink_file(&ext_manifest, dir.path().join(MANIFEST_FILE))
                .is_ok()
            {
                assert!(load_manifest(dir.path()).is_none());
            }
        }

        // A directory named `l2_manifest.bin` must also be rejected cleanly on all platforms.
        let dir_manifest = tempfile::tempdir().unwrap();
        fs::create_dir(dir_manifest.path().join(MANIFEST_FILE)).unwrap();
        assert!(load_manifest(dir_manifest.path()).is_none());
    }

    #[test]
    fn save_manifest_serializes_concurrent_writers() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let k1 = CacheBlockKey::new("s3://bucket/sm1.parquet", "v1", 0, 16);
        let k2 = CacheBlockKey::new("s3://bucket/sm2.parquet", "v1", 0, 16);
        assert!(cache.put(&k1, &[1u8; 16]).unwrap());

        // Holding `manifest_lock` must block a concurrent `save_manifest()` until released.
        let guard = cache.manifest_lock.lock();
        let started = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let c_bg = Arc::clone(&cache);
        let s_bg = Arc::clone(&started);
        let f_bg = Arc::clone(&finished);
        let bg = std::thread::spawn(move || {
            s_bg.store(true, Ordering::Release);
            c_bg.save_manifest().unwrap();
            f_bg.store(true, Ordering::Release);
        });
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            !finished.load(Ordering::Acquire),
            "save_manifest must wait for manifest_lock"
        );
        // Insert k2 before releasing so the serialized writer captures the newer state.
        assert!(cache.put(&k2, &[2u8; 16]).unwrap());
        drop(guard);
        bg.join().unwrap();
        assert!(finished.load(Ordering::Acquire));

        let manifest = load_manifest(dir.path()).expect("manifest readable");
        assert!(manifest.contains_key(&k1.digest()));
        assert!(manifest.contains_key(&k2.digest()));

        let tmp_count = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(TMP_EXT))
            .count();
        assert_eq!(tmp_count, 0);
    }

    #[test]
    fn parse_block_stem_and_open_reject_u64_max_generation() {
        let dir = tempfile::tempdir().unwrap();
        let key = CacheBlockKey::new("s3://bucket/maxgen.parquet", "v1", 0, 8);
        let digest = key.digest();
        let max_stem = format!("{digest}-{}", u64::MAX);
        let max_minus_one_stem = format!("{digest}-{}", u64::MAX - 1);
        let max_minus_two_stem = format!("{digest}-{}", u64::MAX - 2);
        assert_eq!(parse_block_stem(&max_stem), None);
        assert_eq!(parse_block_stem(&max_minus_one_stem), None);
        assert_eq!(
            parse_block_stem(&max_minus_two_stem),
            Some((digest.as_str(), u64::MAX - 2))
        );

        let mut raw = b"CRAFTED!".to_vec();
        let trailer = block_trailer(&raw, false);
        raw.extend_from_slice(&trailer);
        fs::write(dir.path().join(format!("{max_stem}.blk")), &raw).unwrap();
        fs::write(dir.path().join(format!("{max_minus_one_stem}.blk")), &raw).unwrap();

        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        assert_eq!(cache.entry_count(), 0);
        assert!(cache.get(&key).unwrap().is_none());

        // Generation counter must remain usable after ignoring the crafted files.
        assert!(cache.put(&key, b"FRESHBLK").unwrap());
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&b"FRESHBLK"[..]));
    }

    #[test]
    fn next_generation_rejects_reserved_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();

        cache.tmp_seq.store(u64::MAX - 3, Ordering::Relaxed);
        assert_eq!(cache.next_generation().unwrap(), u64::MAX - 3);
        assert_eq!(cache.next_generation().unwrap(), u64::MAX - 2);

        let err = cache.next_generation().unwrap_err();
        assert!(
            matches!(err, BoltError::Internal(_)),
            "expected Internal error at reserved generation u64::MAX - 1, got {err:?}"
        );
        assert_eq!(cache.tmp_seq.load(Ordering::Relaxed), u64::MAX - 1);

        // Even if seeded at u64::MAX, must reject without wrapping.
        cache.tmp_seq.store(u64::MAX, Ordering::Relaxed);
        assert!(matches!(
            cache.next_generation().unwrap_err(),
            BoltError::Internal(_)
        ));
    }

    #[test]
    fn default_read_buf_pool_accepts_exact_16mib_block_with_trailer() {
        let exact_block_len = 16 * 1024 * 1024 + CHECKSUM_LEN;
        assert_eq!(DEFAULT_MAX_POOLED_BUF_BYTES, exact_block_len);

        let pool = ReadBufPool::new(DEFAULT_MAX_POOLED_READ_BUFS, DEFAULT_MAX_POOLED_BUF_BYTES);
        let buf = pool.checkout(exact_block_len);
        assert_eq!(buf.len(), exact_block_len);
        pool.checkin(buf);
        assert_eq!(
            pool.bufs.lock().len(),
            1,
            "exact 16 MiB block + checksum trailer must check back into ReadBufPool"
        );

        // One byte over the pooled limit must be dropped rather than retained.
        pool.checkin(vec![0u8; exact_block_len + 1]);
        assert_eq!(pool.bufs.lock().len(), 1);
    }

    #[test]
    fn sync_on_write_put_and_manifest_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_sync_on_write(true);
        let key = CacheBlockKey::new("s3://bucket/synced.parquet", "v1", 0, 16);
        assert!(cache.put(&key, b"durable-block-16").unwrap());
        cache.save_manifest().unwrap();

        let reopened = L2NvmeCache::open(dir.path(), 4096).unwrap();
        assert_eq!(
            reopened.get(&key).unwrap().as_deref(),
            Some(&b"durable-block-16"[..])
        );
    }

    #[test]
    fn manifest_round_trip_succeeds_with_sync_on_write_disabled() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_sync_on_write(false);
        let key = CacheBlockKey::new("s3://bucket/manifest-sync.parquet", "v1", 0, 16);
        assert!(cache.put(&key, b"manifest-data-16").unwrap());
        cache.save_manifest().unwrap();

        let reopened = L2NvmeCache::open(dir.path(), 4096).unwrap();
        assert_eq!(
            reopened.get(&key).unwrap().as_deref(),
            Some(&b"manifest-data-16"[..])
        );
    }

    #[test]
    fn read_buf_pool_checkout_fallback_pops_largest_buffer() {
        let pool = ReadBufPool::new(4, 1024);
        // Push non-largest buffer last so naive `pop()` would pick 128 instead of 256.
        pool.checkin(vec![0u8; 256]);
        pool.checkin(vec![0u8; 64]);
        pool.checkin(vec![0u8; 128]);

        let buf = pool.checkout(512);
        assert_eq!(buf.len(), 512);
        let mut remaining: Vec<usize> = pool.bufs.lock().iter().map(|b| b.len()).collect();
        remaining.sort_unstable();
        assert_eq!(
            remaining,
            vec![64, 128],
            "fallback checkout must remove the largest pooled buffer (256)"
        );
    }

    #[test]
    fn put_by_digest_rejects_oversized_plaintext_without_side_effects() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 64).unwrap();
        let big_key = CacheBlockKey::new("s3://bucket/oversized.parquet", "v1", 0, 65);
        assert!(!cache.put(&big_key, &[0xABu8; 65]).unwrap());
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.used_bytes(), 0);
        assert_eq!(cache.metrics().puts, 0);
        assert!(fs::read_dir(dir.path()).unwrap().next().is_none());

        // Exact capacity fits.
        let fit_key = CacheBlockKey::new("s3://bucket/exact.parquet", "v1", 0, 64);
        assert!(cache.put(&fit_key, &[0xCDu8; 64]).unwrap());
        assert_eq!(cache.entry_count(), 1);
        assert_eq!(cache.used_bytes(), 64);

        // Zero-capacity cache rejects 0-byte block (minimum weight is 1).
        let zero_dir = tempfile::tempdir().unwrap();
        let zero_cache = L2NvmeCache::open(zero_dir.path(), 0).unwrap();
        let empty_key = CacheBlockKey::new("s3://bucket/empty.parquet", "v1", 0, 0);
        assert!(!zero_cache.put(&empty_key, b"").unwrap());
        assert_eq!(zero_cache.entry_count(), 0);
        assert_eq!(zero_cache.metrics().puts, 0);
    }

    #[test]
    fn tmp_writes_use_create_new_and_preserve_existing_file() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();

        let manifest_seq = cache.tmp_seq.load(Ordering::Relaxed);
        let manifest_tmp = dir
            .path()
            .join(format!("l2_manifest.{manifest_seq}.{TMP_EXT}"));
        fs::write(&manifest_tmp, b"sentinel-manifest").unwrap();
        let manifest_err = cache
            .save_manifest_with_limit(MAX_MANIFEST_BYTES)
            .expect_err("save_manifest_with_limit must fail when tmp_path already exists");
        assert!(
            matches!(manifest_err, BoltError::Io(ref e) if e.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists error, got {manifest_err:?}"
        );
        assert_eq!(
            fs::read(&manifest_tmp).unwrap(),
            b"sentinel-manifest",
            "pre-existing manifest tmp file must not be overwritten or removed"
        );

        let block_gen = cache.tmp_seq.load(Ordering::Relaxed);
        let key = CacheBlockKey::new("s3://bucket/create-new.parquet", "v1", 0, 7);
        let digest = key.digest();
        let block_tmp = dir.path().join(format!("{digest}.{block_gen}.{TMP_EXT}"));
        fs::write(&block_tmp, b"sentinel-block").unwrap();
        let block_err = cache
            .put_by_digest(&digest, b"payload")
            .expect_err("put_by_digest must fail when tmp_path already exists");
        assert!(
            matches!(block_err, BoltError::Io(ref e) if e.kind() == std::io::ErrorKind::AlreadyExists),
            "expected AlreadyExists error, got {block_err:?}"
        );
        assert_eq!(
            fs::read(&block_tmp).unwrap(),
            b"sentinel-block",
            "pre-existing block tmp file must not be overwritten or removed"
        );
        assert_eq!(cache.entry_count(), 0);
        assert_eq!(cache.used_bytes(), 0);
    }

    #[test]
    fn block_written_in_another_cipher_mode_is_a_miss_not_data() {
        let dir = tempfile::tempdir().unwrap();
        let encrypted = || {
            L2NvmeCache::open(dir.path(), 4096)
                .unwrap()
                .with_cipher(Arc::new(XorTestCipher(0x5A)))
        };
        let plain = || L2NvmeCache::open(dir.path(), 4096).unwrap();
        let key = CacheBlockKey::new("s3://bucket/mode.parquet", "v1", 0, 16);

        encrypted().put(&key, &[7u8; 16]).unwrap();
        let cache = plain();
        assert_eq!(cache.get(&key).unwrap(), None, "ciphertext served as data");
        assert!(!cache.contains(&key));

        cache.put(&key, &[7u8; 16]).unwrap();
        drop(cache);
        assert_eq!(encrypted().get(&key).unwrap(), None);

        // Files from before the mode was recorded could be either, so neither mode trusts them.
        let raw = [&[7u8; 16][..], &[0x8f, 0x26, 0x64, 0x49, 0, 0, 0, 0]].concat();
        for cipher in [false, true] {
            fs::write(dir.path().join(format!("{}-99.blk", key.digest())), &raw).unwrap();
            let cache = if cipher { encrypted() } else { plain() };
            assert!(cache.contains(&key));
            assert_eq!(cache.get(&key).unwrap(), None);
        }
    }

    #[test]
    fn small_read_does_not_pin_a_256_kib_pooled_buffer() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 1024 * 1024).unwrap();
        let big = CacheBlockKey::new("s3://bucket/big.parquet", "v1", 0, 200 * 1024);
        let small = CacheBlockKey::new("s3://bucket/small.parquet", "v1", 0, 1024);
        cache.put(&big, &vec![1u8; 200 * 1024]).unwrap();
        cache.put(&small, &[2u8; 1024]).unwrap();
        drop(cache.get(&big).unwrap().unwrap());

        let held = cache.get(&small).unwrap().unwrap();
        assert_eq!(held.as_ref(), [2u8; 1024]);
        assert_eq!(
            cache.read_buf_pool.bufs.lock().len(),
            1,
            "a held 1 KiB block must not keep the 200 KiB buffer"
        );
    }

    #[test]
    fn put_rewrites_a_block_that_could_not_be_read() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        let key = CacheBlockKey::new("s3://bucket/bad-sector.parquet", "v1", 0, 16);
        let digest = key.digest();
        cache.put(&key, &[7u8; 16]).unwrap();
        cache.get(&key).unwrap().unwrap(); // records the content hash

        // A write-only handle makes every read fail like a bad sector.
        let path = {
            let s = cache.state.lock();
            s.entries[digest.as_str()].path.to_path_buf()
        };
        let unreadable = fs::OpenOptions::new().write(true).open(&path).unwrap();
        cache.evict_read_fd(&path);
        let len = (16 + CHECKSUM_LEN) as u64;
        cache
            .read_fds
            .lock()
            .insert(&path, Arc::new(unreadable), len);
        assert!(cache.get(&key).is_err());

        assert!(cache.put(&key, &[7u8; 16]).unwrap());
        assert_eq!(cache.get(&key).unwrap().as_deref(), Some(&[7u8; 16][..]));
    }

    #[test]
    fn decrypt_failure_evicts_entry_and_unlinks_block_file() {
        struct FailDecryptCipher(bool);
        impl L2BlockCipher for FailDecryptCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                if self.0 {
                    Ok(ciphertext.to_vec())
                } else {
                    Err(BoltError::SecurityViolation("rotated key".into()))
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let key = CacheBlockKey::new("s3://bucket/decrypt-fail.parquet", "v1", 0, 16);
        let digest = key.digest();

        let writer = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(FailDecryptCipher(true)));
        assert!(writer.put(&key, &[0x33u8; 16]).unwrap());
        let blk_path = {
            let s = writer.state.lock();
            s.entries[digest.as_str()].path.to_path_buf()
        };
        assert!(blk_path.exists());
        drop(writer);

        let reader = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(FailDecryptCipher(false)));
        assert!(reader.contains(&key));
        let misses_before = reader.metrics().misses;

        let err = reader.get(&key).unwrap_err();
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(!reader.contains(&key), "failed decrypt must evict entry");
        assert!(!blk_path.exists(), "failed decrypt must unlink .blk file");
        assert_eq!(reader.metrics().misses, misses_before + 1);
        assert_eq!(reader.used_bytes(), 0);
        assert_eq!(reader.entry_count(), 0);

        // Subsequent get misses cleanly without returning an error.
        assert_eq!(reader.get(&key).unwrap(), None);
        assert_eq!(reader.metrics().misses, misses_before + 2);
    }

    #[test]
    fn skips_content_hash_for_encrypted_and_first_unencrypted_put() {
        let dir = tempfile::tempdir().unwrap();
        let key = CacheBlockKey::new("s3://bucket/skip-hash.parquet", "v1", 0, 16);
        let digest = key.digest();

        // Encrypted put and post-restart get both leave content_hash as None.
        let enc = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x3C)));
        assert!(enc.put(&key, &[0x11u8; 16]).unwrap());
        assert!(enc.state.lock().entries[digest.as_str()]
            .content_hash
            .is_none());
        drop(enc);

        let enc2 = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x3C)));
        assert_eq!(enc2.get(&key).unwrap().as_deref(), Some(&[0x11u8; 16][..]));
        assert!(enc2.state.lock().entries[digest.as_str()]
            .content_hash
            .is_none());

        // Unencrypted first put and get both leave content_hash as None (CRC32C-only reads);
        // a duplicate put lazily hashes the resident file, caches content_hash, and skips rewrite.
        let plain_dir = tempfile::tempdir().unwrap();
        let plain = L2NvmeCache::open(plain_dir.path(), 4096).unwrap();
        assert!(plain.put(&key, &[0x22u8; 16]).unwrap());
        assert!(plain.state.lock().entries[digest.as_str()]
            .content_hash
            .is_none());
        let (gen_before, path_before) = {
            let s = plain.state.lock();
            let e = &s.entries[digest.as_str()];
            (e.generation, e.path.clone())
        };
        let puts_before = plain.metrics().puts;
        assert_eq!(plain.get(&key).unwrap().as_deref(), Some(&[0x22u8; 16][..]));
        assert!(plain.state.lock().entries[digest.as_str()]
            .content_hash
            .is_none());
        assert!(plain.put(&key, &[0x22u8; 16]).unwrap());
        {
            let s = plain.state.lock();
            let e = &s.entries[digest.as_str()];
            assert!(e.content_hash.is_some());
            assert_eq!(e.generation, gen_before);
            assert_eq!(e.path, path_before);
        }
        assert_eq!(plain.metrics().puts, puts_before);

        // Missing backing file during lazy duplicate hash falls through and rewrites cleanly.
        std::fs::remove_file(&path_before).unwrap();
        plain
            .state
            .lock()
            .entries
            .get_mut(digest.as_str())
            .unwrap()
            .content_hash = None;
        assert!(plain.put(&key, &[0x22u8; 16]).unwrap());
        assert_eq!(plain.metrics().puts, puts_before + 1);
        assert_eq!(plain.get(&key).unwrap().as_deref(), Some(&[0x22u8; 16][..]));
    }

    #[test]
    fn oversized_non_compressing_put_skips_cipher_encrypt() {
        struct CountingCipher(Arc<AtomicU64>);
        impl L2BlockCipher for CountingCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let calls = Arc::new(AtomicU64::new(0));
        let cache = L2NvmeCache::open(dir.path(), 64)
            .unwrap()
            .with_cipher(Arc::new(CountingCipher(Arc::clone(&calls))));
        let key = CacheBlockKey::new("s3://bucket/oversized.parquet", "v1", 0, 128);
        assert!(!cache.put(&key, &[0xABu8; 128]).unwrap());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(cache.entry_count(), 0);
    }

    #[test]
    fn read_buf_pool_matches_capacity_without_reallocating() {
        let pool = ReadBufPool::new(4, 1024);
        let mut big = vec![0u8; 256];
        big.truncate(8);
        let big_ptr = big.as_ptr();
        let small = vec![0u8; 32];
        pool.checkin(big);
        pool.checkin(small);

        let reused = pool.checkout(128);
        assert_eq!(reused.len(), 128);
        assert_eq!(reused.as_ptr(), big_ptr);
    }

    #[test]
    fn get_into_reuses_caller_buffer_and_rejects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(dir.path(), 4096).unwrap();
        let k1 = CacheBlockKey::new("s3://bucket/reuse-1.parquet", "v1", 0, 128);
        let k2 = CacheBlockKey::new("s3://bucket/reuse-2.parquet", "v1", 0, 64);
        let miss_key = CacheBlockKey::new("s3://bucket/missing.parquet", "v1", 0, 16);
        let p1 = vec![0x33u8; 128];
        let p2 = vec![0x44u8; 64];
        assert!(cache.put(&k1, &p1).unwrap());
        assert!(cache.put(&k2, &p2).unwrap());

        let mut dst = Vec::with_capacity(256);
        let ptr = dst.as_ptr();
        assert!(cache.get_into(&k1, &mut dst).unwrap());
        assert_eq!(dst, p1);
        assert_eq!(dst.as_ptr(), ptr);

        assert!(cache.get_into(&k2, &mut dst).unwrap());
        assert_eq!(dst, p2);
        assert_eq!(dst.as_ptr(), ptr);

        assert!(!cache.get_into(&miss_key, &mut dst).unwrap());
        assert!(dst.is_empty());

        // Corrupt the on-disk payload for k2 -> get_into returns false and clears dst.
        let k2_path = cache.state.lock().entries[k2.digest().as_str()]
            .path
            .clone();
        let mut raw = fs::read(&k2_path).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&k2_path, raw).unwrap();
        assert!(!cache.get_into(&k2, &mut dst).unwrap());
        assert!(dst.is_empty());

        // Encrypted get_into round-trip.
        let enc_dir = tempfile::tempdir().unwrap();
        let enc = L2NvmeCache::open(enc_dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0xA5)));
        let ke = CacheBlockKey::new("s3://bucket/enc-into.parquet", "v1", 0, 32);
        assert!(enc.put(&ke, &[0x55u8; 32]).unwrap());
        assert!(enc.get_into(&ke, &mut dst).unwrap());
        assert_eq!(dst, vec![0x55u8; 32]);
    }

    #[test]
    fn get_into_handles_decrypt_err_mode_mismatch_empty_truncation_and_deferred_unlink() {
        struct ToggleDecryptCipher(bool);
        impl L2BlockCipher for ToggleDecryptCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                if self.0 {
                    Ok(ciphertext.to_vec())
                } else {
                    Err(BoltError::SecurityViolation("decrypt failed".into()))
                }
            }
        }

        // 1. Cipher decrypt error: returns Err, evicts entry, unlinks file, and clears dst.
        let dec_dir = tempfile::tempdir().unwrap();
        let k_dec = CacheBlockKey::new("s3://bucket/gi-dec.parquet", "v1", 0, 16);
        let writer = L2NvmeCache::open(dec_dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(ToggleDecryptCipher(true)));
        assert!(writer.put(&k_dec, &[0x11u8; 16]).unwrap());
        let dec_path = writer.state.lock().entries[k_dec.digest().as_str()]
            .path
            .to_path_buf();
        drop(writer);
        let reader = L2NvmeCache::open(dec_dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(ToggleDecryptCipher(false)));
        let mut dst = vec![0xEEu8; 32];
        let err = reader.get_into(&k_dec, &mut dst).unwrap_err();
        assert!(matches!(err, BoltError::SecurityViolation(_)));
        assert!(dst.is_empty());
        assert!(!reader.contains(&k_dec));
        assert!(!dec_path.exists());

        // 2. Plain/encrypted v2 mode tag mismatch: returns Ok(false), evicts entry, clears dst.
        let mode_dir = tempfile::tempdir().unwrap();
        let k_mode = CacheBlockKey::new("s3://bucket/gi-mode.parquet", "v1", 0, 16);
        let enc_cache = L2NvmeCache::open(mode_dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x5A)));
        assert!(enc_cache.put(&k_mode, &[0x22u8; 16]).unwrap());
        drop(enc_cache);
        let plain_cache = L2NvmeCache::open(mode_dir.path(), 4096).unwrap();
        dst = vec![0xDDu8; 16];
        assert!(!plain_cache.get_into(&k_mode, &mut dst).unwrap());
        assert!(dst.is_empty());
        assert!(!plain_cache.contains(&k_mode));

        assert!(plain_cache.put(&k_mode, &[0x22u8; 16]).unwrap());
        drop(plain_cache);
        let enc_cache2 = L2NvmeCache::open(mode_dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0x5A)));
        dst = vec![0xDDu8; 16];
        assert!(!enc_cache2.get_into(&k_mode, &mut dst).unwrap());
        assert!(dst.is_empty());
        assert!(!enc_cache2.contains(&k_mode));

        // 3. 0-byte payload hit: returns Ok(true) and truncates dst to empty while preserving capacity.
        let dir = tempfile::tempdir().unwrap();
        let cache = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let k_empty = CacheBlockKey::new("s3://bucket/gi-empty.parquet", "v1", 0, 0);
        assert!(cache.put(&k_empty, b"").unwrap());
        dst = vec![0x99u8; 64];
        let cap = dst.capacity();
        assert!(cache.get_into(&k_empty, &mut dst).unwrap());
        assert!(dst.is_empty());
        assert_eq!(dst.capacity(), cap);

        // 4. External file truncation while FD is cached: UnexpectedEof evicts FD cache & entry.
        let k_trunc = CacheBlockKey::new("s3://bucket/gi-trunc.parquet", "v1", 0, 32);
        assert!(cache.put(&k_trunc, &[0x77u8; 32]).unwrap());
        assert!(cache.get_into(&k_trunc, &mut dst).unwrap());
        assert_eq!(dst, vec![0x77u8; 32]);
        let trunc_path = cache.state.lock().entries[k_trunc.digest().as_str()]
            .path
            .to_path_buf();
        assert!(cache.read_fds.lock().get(&trunc_path).is_some());
        fs::write(&trunc_path, b"tiny").unwrap();
        assert!(!cache.get_into(&k_trunc, &mut dst).unwrap());
        assert!(dst.is_empty());
        assert!(!cache.contains(&k_trunc));
        assert!(cache.read_fds.lock().get(&trunc_path).is_none());

        // 5. Concurrent remove() + L2ReadGuard deferred unlink and concurrent get_into()/remove().
        let k_rem = CacheBlockKey::new("s3://bucket/gi-rem.parquet", "v1", 0, 64);
        assert!(cache.put(&k_rem, &[0x42u8; 64]).unwrap());
        let rem_path = {
            let mut s = cache.state.lock();
            let p = Arc::clone(&s.entries[k_rem.digest().as_str()].path);
            *s.active_readers.entry(Arc::clone(&p)).or_insert(0) += 1;
            p
        };
        assert!(cache.remove(&k_rem).unwrap());
        assert!(rem_path.exists());
        drop(L2ReadGuard {
            cache: &cache,
            path: Arc::clone(&rem_path),
        });
        assert!(!rem_path.exists());

        for round in 0..8u64 {
            let k = CacheBlockKey::new(format!("s3://bucket/gi-stress-{round}"), "v1", 0, 64);
            assert!(cache.put(&k, &[round as u8; 64]).unwrap());
            let barrier = Arc::new(Barrier::new(3));
            let (c1, k1, b1) = (Arc::clone(&cache), k.clone(), Arc::clone(&barrier));
            let t1 = std::thread::spawn(move || {
                let mut buf = Vec::with_capacity(128);
                b1.wait();
                for _ in 0..8 {
                    let _ = c1.get_into(&k1, &mut buf);
                }
            });
            let (c2, k2, b2) = (Arc::clone(&cache), k.clone(), Arc::clone(&barrier));
            let t2 = std::thread::spawn(move || {
                b2.wait();
                let _ = c2.remove(&k2);
            });
            barrier.wait();
            t1.join().unwrap();
            t2.join().unwrap();
        }
        assert!(cache.remove(&k_empty).unwrap());
        let remaining_blk: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some(BLOCK_EXT))
            .collect();
        assert!(remaining_blk.is_empty(), "orphaned .blk: {remaining_blk:?}");
    }

    #[test]
    fn l2_lru_reclaims_burst_capacity_on_remove() {
        let mut lru = L2Lru::default();
        let small: Vec<u32> = (0..10)
            .map(|i| lru.push_back(Arc::from(format!("small-{i}"))))
            .collect();
        for idx in small {
            assert!(lru.remove(idx).is_some());
        }
        let retained = lru.nodes.capacity();
        assert!((10..=64).contains(&retained));

        let burst: Vec<u32> = (0..100)
            .map(|i| lru.push_back(Arc::from(format!("burst-{i}"))))
            .collect();
        assert!(lru.nodes.capacity() > 64);
        for idx in burst {
            assert!(lru.remove(idx).is_some());
        }
        assert_eq!(lru.nodes.capacity(), 0);
        assert_eq!(lru.free_list.capacity(), 0);
        assert!(lru.head.is_none());
        assert!(lru.tail.is_none());

        let idx = lru.push_back(Arc::from("after-reclaim"));
        assert_eq!(lru.remove(idx).as_deref(), Some("after-reclaim"));
    }

    #[test]
    fn get_into_preserves_caller_capacity_on_encrypted_hit() {
        let dir = tempfile::tempdir().unwrap();
        let enc = L2NvmeCache::open(dir.path(), 4096)
            .unwrap()
            .with_cipher(Arc::new(XorTestCipher(0xA5)));
        let ke = CacheBlockKey::new("s3://bucket/enc-cap.parquet", "v1", 0, 32);
        let payload = vec![0x77u8; 32];
        assert!(enc.put(&ke, &payload).unwrap());

        let mut dst = Vec::with_capacity(256);
        let orig_ptr = dst.as_ptr();
        let orig_cap = dst.capacity();
        assert!(enc.get_into(&ke, &mut dst).unwrap());
        assert_eq!(dst, payload);
        assert_eq!(dst.as_ptr(), orig_ptr);
        assert_eq!(dst.capacity(), orig_cap);

        // Smaller caller buffer adopts decrypted plaintext allocation directly.
        let mut small = Vec::new();
        assert!(enc.get_into(&ke, &mut small).unwrap());
        assert_eq!(small, payload);
    }

    #[test]
    fn zero_capacity_put_skips_compressing_cipher_encrypt() {
        struct CompressingCountingCipher(Arc<AtomicU64>);
        impl L2BlockCipher for CompressingCountingCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(plaintext.to_vec())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.to_vec())
            }
            fn may_compress(&self) -> bool {
                true
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let calls = Arc::new(AtomicU64::new(0));
        let cache = L2NvmeCache::open(dir.path(), 0)
            .unwrap()
            .with_cipher(Arc::new(CompressingCountingCipher(Arc::clone(&calls))));
        let key = CacheBlockKey::new("s3://bucket/zero-cap.parquet", "v1", 0, 16);
        assert!(!cache.put(&key, &[0x11u8; 16]).unwrap());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(cache.entry_count(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn windows_open_block_read_and_manifest_reject_reparse_point() {
        let dir = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let cache = L2NvmeCache::open(outside.path(), 4096).unwrap();
        let key = CacheBlockKey::new("s3://bucket/win-sym.parquet", "v1", 0, 16);
        assert!(cache.put(&key, &[0x22u8; 16]).unwrap());
        cache.save_manifest().unwrap();

        let block_path = cache.state.lock().entries[key.digest().as_str()]
            .path
            .clone();
        // Regular file must succeed.
        assert!(L2NvmeCache::open_block_read(&block_path).is_ok());

        let sym_block = dir.path().join("link.blk");
        if std::os::windows::fs::symlink_file(&block_path, &sym_block).is_ok() {
            let err = L2NvmeCache::open_block_read(&sym_block).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }

        let ext_manifest = outside.path().join(MANIFEST_FILE);
        let sym_manifest = dir.path().join(MANIFEST_FILE);
        if std::os::windows::fs::symlink_file(&ext_manifest, &sym_manifest).is_ok() {
            assert!(load_manifest_with_limit(dir.path(), MAX_MANIFEST_BYTES).is_none());
        }
    }
}
