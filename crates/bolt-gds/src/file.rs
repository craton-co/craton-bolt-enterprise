// SPDX-License-Identifier: BUSL-1.1

//! Safe file handle, CUDA-Oxide async read guard, and [`DirectStorageSpi`] adapter.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

use bolt_core_spi::{
    validate_kernel_view_context, BoltError, BoltResult, CudaEvent, CudaStream, DirectStorageSpi,
    GpuViewMut,
};

use crate::driver::CuFileDriver;

/// Standard 4 KiB page alignment required by `O_DIRECT` / `libcufile`.
pub const GDS_PAGE_SIZE: u64 = 4096;

/// Maximum number of cached open [`GdsFile`] handles per [`GdsDirectStorage`].
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
const MAX_OPEN_FILES: usize = 32;

/// Upper bound on host staging buffer allocation per streaming chunk in `read_range_to_vram` (4 MiB, 4 KiB-aligned).
const MAX_STAGING_CHUNK_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of reusable staging buffers kept per [`GdsDirectStorage`].
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
const MAX_STAGING_POOL_BUFFERS: usize = 8;

/// Maximum cumulative capacity (32 MiB) of pooled staging buffers per [`GdsDirectStorage`].
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
const MAX_STAGING_POOL_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Default)]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
struct StagingBufferPool {
    buffers: Vec<Vec<u8>>,
    total_bytes: usize,
}

#[cfg(feature = "cuda-stub")]
impl StagingBufferPool {
    fn checkout(&mut self, len: usize) -> Vec<u8> {
        let idx = self
            .buffers
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
            .or_else(|| self.buffers.len().checked_sub(1));
        if let Some(i) = idx {
            let mut buf = self.buffers.swap_remove(i);
            self.total_bytes = self.total_bytes.saturating_sub(buf.capacity());
            if buf.capacity() >= len {
                if buf.len() < len {
                    buf.resize(len, 0);
                }
                return buf;
            }
            drop(buf);
        }
        vec![0u8; len]
    }

    fn checkin(&mut self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0
            || cap > MAX_STAGING_CHUNK_BYTES
            || self.buffers.len() >= MAX_STAGING_POOL_BUFFERS
            || self.total_bytes.saturating_add(cap) > MAX_STAGING_POOL_BYTES
        {
            return;
        }
        // Keep initialized length so subsequent checkouts skip re-zeroing up to 4 MiB.
        if buf.len() > MAX_STAGING_CHUNK_BYTES {
            buf.truncate(MAX_STAGING_CHUNK_BYTES);
        }
        self.total_bytes += cap;
        self.buffers.push(buf);
    }
}

#[cfg(feature = "cuda-stub")]
struct PooledStagingBuf {
    pool: Arc<Mutex<StagingBufferPool>>,
    buf: Option<Vec<u8>>,
}

#[cfg(feature = "cuda-stub")]
impl PooledStagingBuf {
    fn checkout(pool: &Arc<Mutex<StagingBufferPool>>, len: usize) -> Self {
        let buf = pool.lock().unwrap_or_else(|e| e.into_inner()).checkout(len);
        Self {
            pool: Arc::clone(pool),
            buf: Some(buf),
        }
    }

    fn as_mut(&mut self) -> &mut Vec<u8> {
        self.buf.as_mut().expect("staging buffer already taken")
    }
}

#[cfg(feature = "cuda-stub")]
impl Drop for PooledStagingBuf {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .checkin(buf);
        }
    }
}

/// Byte range requested from a [`GdsFile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdsReadRange {
    pub offset: u64,
    pub len: usize,
}

/// File handle registered with a [`CuFileDriver`].
/// Uses positional OS reads (`pread` / `seek_read`) with no mutex across blocking I/O.
#[derive(Debug)]
pub struct GdsFile {
    file: File,
    path: PathBuf,
    driver: Arc<CuFileDriver>,
    require_aligned: bool,
}

fn ensure_regular_file(path: &Path, meta: &std::fs::Metadata) -> BoltResult<()> {
    if !meta.is_file() {
        return Err(BoltError::InvalidArgument(format!(
            "GDS path is not a regular file: {}",
            path.display()
        )));
    }
    Ok(())
}

fn open_regular_file_with_meta(
    path: &Path,
    pre_meta: &std::fs::Metadata,
) -> BoltResult<(File, std::fs::Metadata)> {
    ensure_regular_file(path, pre_meta)?;
    #[cfg(all(
        target_os = "linux",
        any(
            target_arch = "x86",
            target_arch = "x86_64",
            target_arch = "arm",
            target_arch = "aarch64"
        )
    ))]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        // Kernel UAPI constants avoid adding a `libc` dependency solely for two open flags.
        const O_NONBLOCK: i32 = 0o0004000;
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        const O_NOFOLLOW: i32 = 0o0400000;
        #[cfg(any(target_arch = "arm", target_arch = "aarch64"))]
        const O_NOFOLLOW: i32 = 0o0100000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK | O_NOFOLLOW)
            .open(path)?
    };
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?
    };
    #[cfg(not(any(
        all(
            target_os = "linux",
            any(
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "arm",
                target_arch = "aarch64"
            )
        ),
        windows
    )))]
    let file = {
        // shortcut: std::fs::File::open cannot pass O_NONBLOCK/O_NOFOLLOW without libc,
        // so a FIFO or symlink swapped between pre_meta and open can block or escape on macOS/BSD/
        // non-listed Linux arches; upgrade once native FFI crates are linked.
        File::open(path)?
    };
    let opened_meta = file.metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        if (opened_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(BoltError::SecurityViolation(format!(
                "GDS path is a Windows reparse point: {}",
                path.display()
            )));
        }
    }
    ensure_regular_file(path, &opened_meta)?;
    Ok((file, opened_meta))
}

fn open_regular_file(path: &Path) -> BoltResult<File> {
    // The open below refuses symlinks on Linux, so follow the caller's own links here.
    #[cfg(unix)]
    let path = &std::fs::canonicalize(path)?;
    let meta = std::fs::metadata(path)?;
    open_regular_file_with_meta(path, &meta).map(|(file, _)| file)
}

impl GdsFile {
    fn from_verified(
        file: File,
        path: PathBuf,
        driver: Arc<CuFileDriver>,
        require_aligned: bool,
    ) -> Self {
        Self {
            file,
            path,
            driver,
            require_aligned,
        }
    }

    /// Open a file without strict 4 KiB alignment enforcement.
    pub fn open(path: impl AsRef<Path>, driver: Arc<CuFileDriver>) -> BoltResult<Self> {
        let path = path.as_ref().to_path_buf();
        let file = open_regular_file(&path)?;
        Ok(Self::from_verified(file, path, driver, false))
    }

    /// Open a file enforcing 4 KiB aligned offsets and transfer lengths.
    ///
    /// In `cuda-stub` mode, alignment is enforced in software over buffered host I/O
    /// (synchronous `pread`/`seek_read`, not `O_DIRECT`).
    pub fn open_aligned(path: impl AsRef<Path>, driver: Arc<CuFileDriver>) -> BoltResult<Self> {
        let path = path.as_ref().to_path_buf();
        let file = open_regular_file(&path)?;
        Ok(Self::from_verified(file, path, driver, true))
    }

    /// Wrap an already-open [`File`] handle, rejecting non-regular files.
    pub fn from_file(
        file: File,
        path: impl Into<PathBuf>,
        driver: Arc<CuFileDriver>,
        require_aligned: bool,
    ) -> BoltResult<Self> {
        let path = path.into();
        let meta = file.metadata()?;
        ensure_regular_file(&path, &meta)?;
        Ok(Self::from_verified(file, path, driver, require_aligned))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn driver(&self) -> &Arc<CuFileDriver> {
        &self.driver
    }

    pub fn require_aligned(&self) -> bool {
        self.require_aligned
    }

    pub fn file_len(&self) -> BoltResult<u64> {
        Ok(self.file.metadata()?.len())
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> BoltResult<usize> {
        if self.require_aligned {
            if offset % GDS_PAGE_SIZE != 0 {
                return Err(BoltError::InvalidArgument(format!(
                    "GDS offset {offset} is not aligned to {GDS_PAGE_SIZE} bytes"
                )));
            }
            if (dst.len() as u64) % GDS_PAGE_SIZE != 0 {
                return Err(BoltError::InvalidArgument(format!(
                    "GDS transfer length {} is not aligned to {GDS_PAGE_SIZE} bytes",
                    dst.len()
                )));
            }
        }

        let mut total = 0usize;
        let res = (|| -> BoltResult<()> {
            while total < dst.len() {
                let pos = offset
                    .checked_add(total as u64)
                    .ok_or_else(|| BoltError::InvalidArgument("GDS read offset overflow".into()))?;
                match self.driver.read_at(&self.file, pos, &mut dst[total..]) {
                    Ok(0) => break,
                    Ok(n) => {
                        if n > dst.len() - total {
                            return Err(BoltError::Internal(format!(
                                "GDS backend returned {n} bytes for {}-byte remaining buffer",
                                dst.len() - total
                            )));
                        }
                        total += n;
                        // Under O_DIRECT / libcufile, a short unaligned read means EOF; retrying
                        // with `&mut dst[total..]` would pass an unaligned offset and length.
                        if self.require_aligned && (n as u64) % GDS_PAGE_SIZE != 0 {
                            break;
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) => return Err(BoltError::Io(e)),
                }
            }
            Ok(())
        })();

        if total > 0 {
            self.driver.record_read(total);
        }
        res?;
        Ok(total)
    }

    /// Read multiple ranges from this file, coalescing adjacent or nearby spans separated by at
    /// most `max_gap_bytes` (up to `MAX_STAGING_CHUNK_BYTES` per I/O) and reusing a single staging
    /// buffer across spans. Results are returned in the caller's original range order, truncated
    /// cleanly on EOF.
    pub fn read_ranges_coalesced(
        &self,
        ranges: &[GdsReadRange],
        max_gap_bytes: u64,
    ) -> BoltResult<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        for r in ranges {
            r.offset
                .checked_add(r.len as u64)
                .ok_or_else(|| BoltError::InvalidArgument("GDS read range overflow".into()))?;
            if self.require_aligned {
                if r.offset % GDS_PAGE_SIZE != 0 {
                    return Err(BoltError::InvalidArgument(format!(
                        "GDS offset {} is not aligned to {GDS_PAGE_SIZE} bytes",
                        r.offset
                    )));
                }
                if (r.len as u64) % GDS_PAGE_SIZE != 0 {
                    return Err(BoltError::InvalidArgument(format!(
                        "GDS transfer length {} is not aligned to {GDS_PAGE_SIZE} bytes",
                        r.len
                    )));
                }
            }
        }

        let mut order: Vec<usize> = (0..ranges.len()).filter(|&i| ranges[i].len > 0).collect();
        let mut results: Vec<Vec<u8>> = vec![Vec::new(); ranges.len()];
        if order.is_empty() {
            return Ok(results);
        }
        let file_len = self.file_len()?;
        let file_cap = if self.require_aligned {
            file_len
                .div_ceil(GDS_PAGE_SIZE)
                .saturating_mul(GDS_PAGE_SIZE)
        } else {
            file_len
        };
        order.retain(|&i| ranges[i].offset < file_len);
        order.sort_unstable_by_key(|&i| (ranges[i].offset, ranges[i].len));

        let mut staging: Vec<u8> = Vec::new();
        let mut idx = 0usize;
        while idx < order.len() {
            let first = ranges[order[idx]];
            let span_start = first.offset;
            let mut span_end = (span_start + first.len as u64).min(file_cap);
            let mut group_end = idx + 1;
            while group_end < order.len() {
                let next = ranges[order[group_end]];
                let next_end = (next.offset + next.len as u64).min(file_cap);
                let candidate_end = span_end.max(next_end);
                let within_gap = next.offset <= span_end.saturating_add(max_gap_bytes);
                let within_cap = candidate_end <= span_end
                    || candidate_end - span_start <= MAX_STAGING_CHUNK_BYTES as u64;
                if within_gap && within_cap {
                    span_end = candidate_end;
                    group_end += 1;
                } else {
                    break;
                }
            }

            let mut chunk_start = span_start;
            while chunk_start < span_end {
                let chunk_len =
                    usize::try_from((span_end - chunk_start).min(MAX_STAGING_CHUNK_BYTES as u64))
                        .expect("chunk_len is bounded by MAX_STAGING_CHUNK_BYTES");
                if staging.len() < chunk_len {
                    staging.reserve(chunk_len - staging.len());
                    staging.resize(chunk_len, 0);
                } else {
                    staging.truncate(chunk_len);
                }
                let n_read = self.read_at(chunk_start, &mut staging[..chunk_len])?;
                if n_read == 0 {
                    break;
                }
                let filled = &staging[..n_read];
                let filled_start = chunk_start;
                let filled_end = chunk_start + n_read as u64;
                for &orig_idx in &order[idx..group_end] {
                    let r = ranges[orig_idx];
                    let r_start = r.offset;
                    let r_end = r_start + r.len as u64;
                    let ov_start = r_start.max(filled_start);
                    let ov_end = r_end.min(filled_end);
                    if ov_start < ov_end {
                        let src_start = (ov_start - filled_start) as usize;
                        let src_end = (ov_end - filled_start) as usize;
                        results[orig_idx].extend_from_slice(&filled[src_start..src_end]);
                    }
                }
                if n_read < chunk_len {
                    break;
                }
                chunk_start += n_read as u64;
            }
            idx = group_end;
        }
        Ok(results)
    }
}

/// Exclusive guard tying an in-flight GDS read to a [`GpuViewMut<'a, u8>`] borrow
/// and its completion [`CudaEvent`].
///
/// While this guard is alive, Rust's borrow checker forbids any other read or
/// write access to the underlying [`bolt_core_spi::GpuVec`]. Dropping the guard or calling
/// [`GdsReadGuard::wait`] synchronizes the completion event before releasing the borrow.
pub struct GdsReadGuard<'a> {
    dst: Option<GpuViewMut<'a, u8>>,
    event: CudaEvent,
    bytes_read: usize,
}

impl GdsReadGuard<'_> {
    pub fn bytes_read(&self) -> usize {
        self.bytes_read
    }

    pub fn event(&self) -> &CudaEvent {
        &self.event
    }

    pub fn is_complete(&self) -> bool {
        self.event.is_complete()
    }

    /// Synchronize DMA completion, release the exclusive GPU borrow, and return bytes read.
    ///
    /// On synchronization failure, the failing event remains bound to the underlying buffer
    /// when the borrow drops.
    pub fn try_wait(mut self) -> BoltResult<usize> {
        let _dst = self.dst.take();
        self.event.synchronize()?;
        Ok(self.bytes_read)
    }

    /// Synchronize DMA completion, release the exclusive GPU borrow, and return bytes read.
    ///
    /// Logs a warning and returns `bytes_read` if event synchronization fails; prefer
    /// [`Self::try_wait`] when callers need to observe synchronization faults.
    pub fn wait(self) -> usize {
        let bytes_read = self.bytes_read;
        let event_id = self.event.id();
        if let Err(err) = self.try_wait() {
            tracing::warn!(
                error = %err,
                event_id,
                "GDS read event synchronize failed"
            );
        }
        bytes_read
    }
}

impl Drop for GdsReadGuard<'_> {
    fn drop(&mut self) {
        if self.dst.is_some() {
            if let Err(err) = self.event.synchronize() {
                tracing::warn!(
                    error = %err,
                    event_id = self.event.id(),
                    "GDS read event synchronize failed in drop"
                );
            }
            self.dst.take();
        }
    }
}

/// Enqueue a read from `file` at `offset` into `dst` on `stream`.
///
/// In `cuda-stub` mode, this performs a synchronous buffered host-file read fallback
/// into the stub slice and then records a completion [`CudaEvent`] on `stream`.
/// Returns a [`GdsReadGuard<'a>`] that holds the exclusive `GpuViewMut<'a, u8>`
/// borrow until completion is synchronized via [`GdsReadGuard::wait`] or [`Drop`].
#[cfg(feature = "cuda-stub")]
pub fn gds_read_async<'a>(
    file: &GdsFile,
    offset: u64,
    mut dst: GpuViewMut<'a, u8>,
    stream: &CudaStream,
) -> BoltResult<GdsReadGuard<'a>> {
    validate_kernel_view_context(dst.ctx_id(), stream.ctx(), None)?;
    // Pre-sync with an already-complete sentinel event so prior stream faults fail fast
    // without performing I/O, mutating `dst`, or pushing a new event onto `pending_events`.
    let pre_sync = CudaEvent::new(dst.ctx_id());
    pre_sync.mark_complete();
    dst.try_bind_event(pre_sync)?;
    let bytes_read = file.read_at(offset, dst.as_mut_slice_stub())?;
    let event = stream.record_event();
    dst.try_bind_event(event.clone())?;
    tracing::debug!(
        driver_kind = ?file.driver().kind(),
        stream_id = stream.id(),
        offset,
        bytes_read,
        "gds_read_async enqueued"
    );
    Ok(GdsReadGuard {
        dst: Some(dst),
        event,
        bytes_read,
    })
}

/// Enqueue a read from `file` at `offset` into `dst` on `stream`.
///
/// Without `cuda-stub` (and until native `libcufile` FFI is linked), returns
/// [`BoltError::Unsupported`].
#[cfg(not(feature = "cuda-stub"))]
pub fn gds_read_async<'a>(
    _file: &GdsFile,
    _offset: u64,
    dst: GpuViewMut<'a, u8>,
    stream: &CudaStream,
) -> BoltResult<GdsReadGuard<'a>> {
    validate_kernel_view_context(dst.ctx_id(), stream.ctx(), None)?;
    Err(BoltError::Unsupported(
        "native libcufile GDS read requires cuda-stub feature or cuFile FFI".into(),
    ))
}

#[derive(Debug, Clone)]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
struct CachedGdsFile {
    file: Arc<GdsFile>,
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(windows)]
    file_size: u64,
    #[cfg(windows)]
    creation_time: u64,
    #[cfg(windows)]
    last_write_time: u64,
    #[cfg(windows)]
    file_attributes: u32,
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    generation: u64,
}

/// File identity stamp used by [`OpenFileCache`] to detect external replacements.
///
/// On Unix, tracks `(len, modified, dev, ino)` so in-place replacements are caught.
/// On Windows, tracks `(len, modified, file_size, creation_time, last_write_time, file_attributes)`
/// via `MetadataExt` — still without a Win32 file-ID handle (`GetFileInformationByHandle`), so a
/// same-length replacement within filesystem timestamp granularity can collide with a cached handle.
/// On other targets, only `(len, modified)` is recorded.
#[cfg(feature = "cuda-stub")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(windows)]
    file_size: u64,
    #[cfg(windows)]
    creation_time: u64,
    #[cfg(windows)]
    last_write_time: u64,
    #[cfg(windows)]
    file_attributes: u32,
}

#[cfg(feature = "cuda-stub")]
impl FileStamp {
    fn from_metadata(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                len: meta.len(),
                modified: meta.modified().ok(),
                dev: meta.dev(),
                ino: meta.ino(),
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            // shortcut: no Win32 file-ID handle (`GetFileInformationByHandle`) yet without
            // windows-sys; upgrade to volume+index ID once native FFI crates are linked.
            Self {
                len: meta.len(),
                modified: meta.modified().ok(),
                file_size: meta.file_size(),
                creation_time: meta.creation_time(),
                last_write_time: meta.last_write_time(),
                file_attributes: meta.file_attributes(),
            }
        }
        #[cfg(not(any(unix, windows)))]
        {
            Self {
                len: meta.len(),
                modified: meta.modified().ok(),
            }
        }
    }
}

#[cfg(feature = "cuda-stub")]
impl CachedGdsFile {
    fn new(file: Arc<GdsFile>, stamp: FileStamp) -> Self {
        Self {
            file,
            len: stamp.len,
            modified: stamp.modified,
            #[cfg(unix)]
            dev: stamp.dev,
            #[cfg(unix)]
            ino: stamp.ino,
            #[cfg(windows)]
            file_size: stamp.file_size,
            #[cfg(windows)]
            creation_time: stamp.creation_time,
            #[cfg(windows)]
            last_write_time: stamp.last_write_time,
            #[cfg(windows)]
            file_attributes: stamp.file_attributes,
            generation: 0,
        }
    }

    fn stamp(&self) -> FileStamp {
        FileStamp {
            len: self.len,
            modified: self.modified,
            #[cfg(unix)]
            dev: self.dev,
            #[cfg(unix)]
            ino: self.ino,
            #[cfg(windows)]
            file_size: self.file_size,
            #[cfg(windows)]
            creation_time: self.creation_time,
            #[cfg(windows)]
            last_write_time: self.last_write_time,
            #[cfg(windows)]
            file_attributes: self.file_attributes,
        }
    }
}

/// LRU-bounded cache of open [`GdsFile`] handles (same ordering pattern as `l2_nvme::ReadFdCache`).
///
/// On Unix, staleness checks compare `(len, modified, dev, ino)`. On Windows/non-Unix
/// targets, checks fall back to `(len, modified)` only, so a same-length overwrite or
/// rename within filesystem mtime granularity may collide with a cached handle.
#[derive(Debug, Default)]
struct OpenFileCache {
    entries: HashMap<Arc<Path>, (CachedGdsFile, u64)>,
    order: BTreeSet<(u64, Arc<Path>)>,
    seq: u64,
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    generation: u64,
}

impl OpenFileCache {
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.wrapping_add(1);
        self.seq
    }

    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    fn next_generation(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    #[cfg(feature = "cuda-stub")]
    fn entry_generation(&self, path: &Path) -> Option<u64> {
        self.entries.get(path).map(|(entry, _)| entry.generation)
    }

    #[cfg(feature = "cuda-stub")]
    fn entry_stamp(&self, path: &Path) -> Option<FileStamp> {
        self.entries.get(path).map(|(entry, _)| entry.stamp())
    }

    #[cfg(feature = "cuda-stub")]
    fn get_if_fresh(&mut self, path: &Path, stamp: FileStamp) -> Option<Arc<GdsFile>> {
        let (key, entry_stamp, old_seq) = {
            let (key, (entry, seq)) = self.entries.get_key_value(path)?;
            (Arc::clone(key), entry.stamp(), *seq)
        };
        if entry_stamp != stamp {
            self.order.remove(&(old_seq, key));
            self.entries.remove(path);
            return None;
        }
        // Skip BTreeSet remove+insert when this entry is already the MRU tail.
        if old_seq == self.seq {
            return self
                .entries
                .get(path)
                .map(|(entry, _)| Arc::clone(&entry.file));
        }
        let new_seq = self.next_seq();
        let (entry, seq) = self.entries.get_mut(path)?;
        self.order.remove(&(old_seq, Arc::clone(&key)));
        *seq = new_seq;
        self.order.insert((new_seq, key));
        Some(Arc::clone(&entry.file))
    }

    #[cfg(feature = "cuda-stub")]
    fn get_if_fresh_matching_gen(
        &mut self,
        path: &Path,
        stamp: FileStamp,
        expected_gen: Option<u64>,
    ) -> Option<Arc<GdsFile>> {
        let (existing_stamp, existing_gen) = {
            let entry = &self.entries.get(path)?.0;
            (entry.stamp(), entry.generation)
        };
        if existing_stamp == stamp && expected_gen == Some(existing_gen) {
            self.get_if_fresh(path, stamp)
        } else {
            self.remove(path);
            None
        }
    }

    #[cfg(feature = "cuda-stub")]
    fn insert(&mut self, path: PathBuf, mut entry: CachedGdsFile) -> u64 {
        let path: Arc<Path> = Arc::from(path);
        if let Some((old_key, (_, old_seq))) = self.entries.remove_entry(&*path) {
            self.order.remove(&(old_seq, old_key));
        }
        while self.entries.len() >= MAX_OPEN_FILES {
            let Some((_, evict_path)) = self.order.pop_first() else {
                break;
            };
            self.entries.remove(&evict_path);
        }
        let seq = self.next_seq();
        let entry_gen = self.next_generation();
        entry.generation = entry_gen;
        self.order.insert((seq, Arc::clone(&path)));
        self.entries.insert(path, (entry, seq));
        entry_gen
    }

    fn remove(&mut self, path: &Path) -> bool {
        if let Some((old_key, (_, old_seq))) = self.entries.remove_entry(path) {
            self.order.remove(&(old_seq, old_key));
            true
        } else {
            false
        }
    }

    #[cfg(all(test, feature = "cuda-stub"))]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// [`DirectStorageSpi`] implementation backed by [`CuFileDriver`] and [`GdsFile`].
///
/// # Examples
///
/// ```
/// use bolt_gds::{CuFileDriver, CuFileDriverKind, GdsDirectStorage};
///
/// let driver = CuFileDriver::open();
/// let store = GdsDirectStorage::new(driver).with_allowed_root(".");
/// assert_eq!(store.driver().kind(), CuFileDriverKind::BufferedHostFallback);
/// assert_eq!(store.driver().read_count(), 0);
/// ```
#[derive(Debug, Clone)]
pub struct GdsDirectStorage {
    driver: Arc<CuFileDriver>,
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    require_aligned: bool,
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    allowed_root: Option<PathBuf>,
    open_files: Arc<Mutex<OpenFileCache>>,
    #[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
    staging_pool: Arc<Mutex<StagingBufferPool>>,
}

impl GdsDirectStorage {
    pub fn new(driver: Arc<CuFileDriver>) -> Self {
        Self {
            driver,
            require_aligned: false,
            allowed_root: None,
            open_files: Arc::new(Mutex::new(OpenFileCache::default())),
            staging_pool: Arc::new(Mutex::new(StagingBufferPool::default())),
        }
    }

    pub fn with_alignment(driver: Arc<CuFileDriver>, require_aligned: bool) -> Self {
        Self {
            driver,
            require_aligned,
            allowed_root: None,
            open_files: Arc::new(Mutex::new(OpenFileCache::default())),
            staging_pool: Arc::new(Mutex::new(StagingBufferPool::default())),
        }
    }

    /// Restrict local file reads to canonical paths inside `root`.
    pub fn with_allowed_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.allowed_root = Some(root.into());
        self
    }

    pub fn driver(&self) -> &Arc<CuFileDriver> {
        &self.driver
    }

    /// Evict a cached open file handle for `path` (if present) so the next read reopens it.
    pub fn invalidate(&self, path: &Path) -> bool {
        if self
            .open_files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entries
            .is_empty()
        {
            return false;
        }
        let candidates = invalidation_candidates(path, self.allowed_root.as_deref());
        let mut guard = self.open_files.lock().unwrap_or_else(|e| e.into_inner());
        candidates.into_iter().any(|p| guard.remove(&p))
    }
}

fn canonicalize_existing_or_parent(path: &Path) -> Option<PathBuf> {
    let mut cur = path.to_path_buf();
    let mut suffix = Vec::new();
    let mut hops = 0usize;
    loop {
        if let Ok(canon) = std::fs::canonicalize(&cur) {
            let mut resolved = canon;
            for part in suffix.into_iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        if let Ok(target) = std::fs::read_link(&cur) {
            if hops >= 32 {
                // Symlink chain too deep to prove containment inside `allowed_root`.
                return None;
            }
            hops += 1;
            cur = if target.is_relative() {
                match cur.parent() {
                    Some(p) if !p.as_os_str().is_empty() => p.join(target),
                    _ => target,
                }
            } else {
                target
            };
            continue;
        }
        let name = cur.file_name()?.to_os_string();
        let parent = cur.parent()?;
        suffix.push(name);
        if parent.as_os_str().is_empty() {
            let mut resolved = std::fs::canonicalize(".").ok()?;
            for part in suffix.into_iter().rev() {
                resolved.push(part);
            }
            return Some(resolved);
        }
        cur = parent.to_path_buf();
    }
}

fn is_verbatim_local_drive_bytes(bytes: &[u8]) -> bool {
    matches!(bytes, [b'\\', b'\\', b'?', b'\\', drive, b':', b'\\', ..] if drive.is_ascii_alphabetic())
}

fn invalidation_candidates(path: &Path, allowed_root: Option<&Path>) -> Vec<PathBuf> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if is_verbatim_local_drive_bytes(bytes) {
        return vec![path.to_path_buf()];
    }
    if is_unc_bytes(bytes) {
        return Vec::new();
    }
    let mut candidates = vec![path.to_path_buf()];
    if let (Some(root), true) = (allowed_root, path.is_relative()) {
        let joined = root.join(path);
        if let Some(canon) = canonicalize_existing_or_parent(&joined) {
            candidates.push(canon);
        }
        if let Ok(canon_root) = std::fs::canonicalize(root) {
            candidates.push(canon_root.join(path));
        }
        candidates.push(joined);
    } else if let Some(canon) = canonicalize_existing_or_parent(path) {
        candidates.push(canon);
    }
    candidates
}

#[cfg(feature = "cuda-stub")]
fn eviction_target_for_rejected_uri(uri: &str) -> Option<PathBuf> {
    let raw = extract_local_path(uri).ok()?;
    if is_drive_relative(&raw) || raw.components().any(|c| matches!(c, Component::ParentDir)) {
        return None;
    }
    Some(raw)
}

#[cfg(feature = "cuda-stub")]
fn rejection_eviction_candidates(path: &Path, allowed_root: Option<&Path>) -> Vec<PathBuf> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if is_verbatim_local_drive_bytes(bytes) {
        return vec![path.to_path_buf()];
    }
    if is_unc_bytes(bytes) {
        return Vec::new();
    }
    if let (Some(root), true) = (allowed_root, path.is_absolute()) {
        let in_root = path.starts_with(root)
            || std::fs::canonicalize(root).is_ok_and(|cr| path.starts_with(&cr));
        if !in_root {
            return vec![path.to_path_buf()];
        }
    }
    invalidation_candidates(path, allowed_root)
}

#[cfg(feature = "cuda-stub")]
fn store_opened_file(
    open_files: &Mutex<OpenFileCache>,
    path: &Path,
    opened: Arc<GdsFile>,
    opened_stamp: FileStamp,
    expected_gen: Option<u64>,
    mut read_current_stamp: impl FnMut() -> Option<FileStamp>,
) -> Arc<GdsFile> {
    let observed_gen = {
        let mut guard = open_files.lock().unwrap_or_else(|e| e.into_inner());
        if guard.entry_stamp(path).is_some_and(|s| s != opened_stamp) {
            guard.entry_generation(path)
        } else if let Some(existing) =
            guard.get_if_fresh_matching_gen(path, opened_stamp, expected_gen)
        {
            return existing;
        } else {
            guard.insert(
                path.to_path_buf(),
                CachedGdsFile::new(Arc::clone(&opened), opened_stamp),
            );
            return opened;
        }
    };
    let current_stamp = read_current_stamp();
    let mut guard = open_files.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(disk_stamp) = current_stamp {
        if guard.entry_stamp(path) == Some(disk_stamp) {
            if let Some(existing) = guard.get_if_fresh(path, disk_stamp) {
                return existing;
            }
        }
        if disk_stamp == opened_stamp && guard.entry_generation(path) == observed_gen {
            guard.insert(
                path.to_path_buf(),
                CachedGdsFile::new(Arc::clone(&opened), opened_stamp),
            );
        }
    }
    opened
}

#[cfg(feature = "cuda-stub")]
fn should_evict_on_error(err: &BoltError) -> bool {
    matches!(
        err,
        BoltError::SecurityViolation(_) | BoltError::InvalidArgument(_)
    ) || matches!(
        err,
        BoltError::Io(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::PermissionDenied)
    )
}

#[async_trait::async_trait(?Send)]
impl DirectStorageSpi for GdsDirectStorage {
    async fn read_range_to_vram(
        &self,
        uri: &str,
        offset: u64,
        len: usize,
        mut dst: GpuViewMut<'_, u8>,
    ) -> BoltResult<usize> {
        if dst.ctx_id().instance_id() == 0 {
            return Err(BoltError::InvalidArgument(
                "destination GPU view has an invalid device context".into(),
            ));
        }
        if len > dst.len() {
            return Err(BoltError::InvalidArgument(format!(
                "requested read length {len} exceeds destination buffer capacity {}",
                dst.len()
            )));
        }

        #[cfg(not(feature = "cuda-stub"))]
        {
            let _ = (uri, offset, &mut dst);
            return Err(BoltError::Unsupported(
                "native libcufile GDS read requires cuda-stub feature or cuFile FFI".into(),
            ));
        }

        #[cfg(feature = "cuda-stub")]
        {
            let pre_sync = CudaEvent::new(dst.ctx_id());
            pre_sync.mark_complete();
            dst.try_bind_event(pre_sync)?;

            let uri = uri.to_string();
            let allowed_root = self.allowed_root.clone();
            let driver = Arc::clone(&self.driver);
            let require_aligned = self.require_aligned;
            let open_files = Arc::clone(&self.open_files);
            let staging_pool = Arc::clone(&self.staging_pool);

            // Fuse open and the first chunk read (<= MAX_STAGING_CHUNK_BYTES) into one blocking
            // task so reads up to 4 MiB only pay a single spawn_blocking hop.
            let (file, total_target, first_chunk) = tokio::task::spawn_blocking(
                move || -> BoltResult<(Arc<GdsFile>, usize, Option<(PooledStagingBuf, usize, usize)>)> {
                    let (path, canon_root) = match resolve_local_uri(&uri, allowed_root.as_deref())
                    {
                        Ok(resolved) => resolved,
                        Err(err) => {
                            if should_evict_on_error(&err) {
                                if let Some(target) = eviction_target_for_rejected_uri(&uri) {
                                    let candidates = rejection_eviction_candidates(
                                        &target,
                                        allowed_root.as_deref(),
                                    );
                                    let mut guard =
                                        open_files.lock().unwrap_or_else(|e| e.into_inner());
                                    for p in candidates {
                                        guard.remove(&p);
                                    }
                                }
                            }
                            return Err(err);
                        }
                    };
                    if require_aligned {
                        if offset % GDS_PAGE_SIZE != 0 {
                            return Err(BoltError::InvalidArgument(format!(
                                "GDS offset {offset} is not aligned to {GDS_PAGE_SIZE} bytes"
                            )));
                        }
                        if (len as u64) % GDS_PAGE_SIZE != 0 {
                            return Err(BoltError::InvalidArgument(format!(
                                "GDS transfer length {len} is not aligned to {GDS_PAGE_SIZE} bytes"
                            )));
                        }
                    }
                    let result =
                        (|| -> BoltResult<(Arc<GdsFile>, usize, Option<(PooledStagingBuf, usize, usize)>)> {
                            let disk_meta = std::fs::metadata(&path)?;
                            ensure_regular_file(&path, &disk_meta)?;
                            let disk_stamp = FileStamp::from_metadata(&disk_meta);
                            let (cached, expected_gen) = {
                                let mut guard =
                                    open_files.lock().unwrap_or_else(|e| e.into_inner());
                                let expected_gen = guard.entry_generation(&path);
                                let cached = guard.get_if_fresh(&path, disk_stamp);
                                (cached, expected_gen)
                            };
                            let file = match cached {
                                Some(f) => f,
                                None => {
                                    let (raw_file, opened_stamp) = open_verified_file(
                                        &path,
                                        disk_meta,
                                        canon_root.as_deref(),
                                    )?;
                                    let opened = Arc::new(GdsFile::from_verified(
                                        raw_file,
                                        path.clone(),
                                        driver,
                                        require_aligned,
                                    ));
                                    store_opened_file(
                                        &open_files,
                                        &path,
                                        opened,
                                        opened_stamp,
                                        expected_gen,
                                        || {
                                            std::fs::metadata(&path)
                                                .ok()
                                                .filter(|m| m.is_file())
                                                .map(|m| FileStamp::from_metadata(&m))
                                        },
                                    )
                                }
                            };
                            let remaining = file.file_len()?.saturating_sub(offset);
                            let cap = if require_aligned {
                                remaining
                                    .div_ceil(GDS_PAGE_SIZE)
                                    .saturating_mul(GDS_PAGE_SIZE)
                            } else {
                                remaining
                            };
                            let total_target = len.min(usize::try_from(cap).unwrap_or(usize::MAX));
                            let first_chunk = if total_target > 0 {
                                let first_len = total_target.min(MAX_STAGING_CHUNK_BYTES);
                                let mut chunk_buf =
                                    PooledStagingBuf::checkout(&staging_pool, first_len);
                                let n =
                                    file.read_at(offset, &mut chunk_buf.as_mut()[..first_len])?;
                                Some((chunk_buf, first_len, n))
                            } else {
                                None
                            };
                            Ok((file, total_target, first_chunk))
                        })();
                    if result.as_ref().is_err_and(should_evict_on_error) {
                        open_files
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .remove(&path);
                    }
                    result
                },
            )
            .await
            .map_err(|e| BoltError::Internal(format!("blocking GDS read task failed: {e}")))??;

            let mut total_read = 0usize;
            let mut staging: Option<PooledStagingBuf> = None;
            if let Some((mut first_buf, first_len, n)) = first_chunk {
                dst.as_mut_slice_stub()[..n].copy_from_slice(&first_buf.as_mut()[..n]);
                total_read = n;
                staging = Some(first_buf);
                if n < first_len || total_read >= total_target {
                    return Ok(total_read);
                }
            }

            // shortcut: per-chunk spawn_blocking stays for chunks past 4 MiB because GpuViewMut
            // is !Send; upgrade once native cuFileReadAsync replaces host staging.
            while total_read < total_target {
                let cur_offset = offset
                    .checked_add(total_read as u64)
                    .ok_or_else(|| BoltError::InvalidArgument("GDS read offset overflow".into()))?;
                let chunk_len = (total_target - total_read).min(MAX_STAGING_CHUNK_BYTES);
                let mut chunk_buf = match staging.take() {
                    Some(mut guard) => {
                        let buf = guard.as_mut();
                        if buf.len() < chunk_len {
                            buf.resize(chunk_len, 0);
                        }
                        guard
                    }
                    None => PooledStagingBuf::checkout(&self.staging_pool, chunk_len),
                };
                let file_chunk = Arc::clone(&file);
                let (mut chunk_buf, n) = tokio::task::spawn_blocking(
                    move || -> BoltResult<(PooledStagingBuf, usize)> {
                        let n =
                            file_chunk.read_at(cur_offset, &mut chunk_buf.as_mut()[..chunk_len])?;
                        Ok((chunk_buf, n))
                    },
                )
                .await
                .map_err(|e| {
                    BoltError::Internal(format!("blocking GDS read task failed: {e}"))
                })??;
                dst.as_mut_slice_stub()[total_read..total_read + n]
                    .copy_from_slice(&chunk_buf.as_mut()[..n]);
                total_read += n;
                staging = Some(chunk_buf);
                if n < chunk_len {
                    break;
                }
            }

            Ok(total_read)
        }
    }
}

#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn percent_decode(s: &str) -> BoltResult<String> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(BoltError::InvalidArgument(
                    "invalid percent-encoding in URI".into(),
                ));
            }
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            match (hi, lo) {
                (Some(h), Some(l)) => {
                    let b = ((h << 4) | l) as u8;
                    if b == 0 {
                        return Err(BoltError::InvalidArgument(
                            "NUL byte rejected in file URI".into(),
                        ));
                    }
                    out.push(b);
                    i += 3;
                }
                _ => {
                    return Err(BoltError::InvalidArgument(
                        "invalid hex escape in URI".into(),
                    ));
                }
            }
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| BoltError::InvalidArgument("non-UTF-8 file URI".into()))
}

fn is_unc_bytes(bytes: &[u8]) -> bool {
    matches!(bytes, [b'/' | b'\\', b'/' | b'\\', ..])
}

#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn is_unc_prefix(s: &str) -> bool {
    is_unc_bytes(s.as_bytes())
}

#[cfg(any(windows, test))]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn is_windows_reserved_device_name(name: &str) -> bool {
    let before_ads = name.split(':').next().unwrap_or(name);
    let stem = before_ads
        .split('.')
        .next()
        .unwrap_or(before_ads)
        .trim_end_matches([' ', '.']);
    match stem.as_bytes() {
        s if s.eq_ignore_ascii_case(b"CON")
            || s.eq_ignore_ascii_case(b"PRN")
            || s.eq_ignore_ascii_case(b"AUX")
            || s.eq_ignore_ascii_case(b"NUL")
            || s.eq_ignore_ascii_case(b"CONIN$")
            || s.eq_ignore_ascii_case(b"CONOUT$")
            || s.eq_ignore_ascii_case(b"CLOCK$") =>
        {
            true
        }
        [a, b, c, d] => {
            (b'1'..=b'9').contains(d)
                && ([*a, *b, *c].eq_ignore_ascii_case(b"COM")
                    || [*a, *b, *c].eq_ignore_ascii_case(b"LPT"))
        }
        [a, b, c, 0xC2, d] => {
            matches!(d, 0xB2 | 0xB3 | 0xB9)
                && ([*a, *b, *c].eq_ignore_ascii_case(b"COM")
                    || [*a, *b, *c].eq_ignore_ascii_case(b"LPT"))
        }
        _ => false,
    }
}

#[cfg(any(windows, test))]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn has_windows_reserved_device_name(path: &Path) -> bool {
    path.components().any(|c| match c {
        Component::Normal(seg) => seg.to_str().is_some_and(is_windows_reserved_device_name),
        _ => false,
    })
}

/// Extract a local filesystem path from a `file://` URI or raw path string.
///
/// On Windows, strips the leading `/` from `/X:` for RFC 8089 drive paths and rejects DOS
/// reserved device stems. Elsewhere `X:` is an ordinary file name and the path stays absolute.
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn extract_local_path(uri: &str) -> BoltResult<PathBuf> {
    if uri.as_bytes().contains(&0) {
        return Err(BoltError::InvalidArgument(
            "NUL byte rejected in GDS URI".into(),
        ));
    }
    let file_rest = if uri
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
    {
        Some(&uri[7..])
    } else {
        None
    };
    let path = if let Some(rest) = file_rest {
        // RFC 8089: only empty authority (`file:///...`) or `localhost` (`file://localhost/...`)
        // is valid for local files; reject remote or malformed authorities.
        let path_part = if rest.starts_with('/') {
            rest
        } else if rest
            .get(..9)
            .is_some_and(|p| p.eq_ignore_ascii_case("localhost"))
            && rest.as_bytes().get(9) == Some(&b'/')
        {
            &rest[9..]
        } else {
            return Err(BoltError::InvalidArgument(format!(
                "non-local or malformed authority in file:// URI: {uri}"
            )));
        };
        let decoded = percent_decode(path_part)?;
        let bytes = decoded.as_bytes();
        let path_str = if cfg!(windows)
            && bytes.len() >= 3
            && bytes[0] == b'/'
            && bytes[1].is_ascii_alphabetic()
            && bytes[2] == b':'
        {
            &decoded[1..]
        } else {
            decoded.as_str()
        };
        if path_str.is_empty() {
            return Err(BoltError::InvalidArgument("empty file:// URI".into()));
        }
        if is_unc_prefix(path_str) {
            return Err(BoltError::SecurityViolation(format!(
                "UNC / network share path rejected in GDS URI: {uri}"
            )));
        }
        PathBuf::from(path_str)
    } else if uri.contains("://") {
        return Err(BoltError::Unsupported(format!(
            "unsupported URI scheme for local GDS: {uri}"
        )));
    } else if uri.is_empty() {
        return Err(BoltError::InvalidArgument("empty storage path".into()));
    } else if is_unc_prefix(uri) {
        return Err(BoltError::SecurityViolation(format!(
            "UNC / network share path rejected in GDS URI: {uri}"
        )));
    } else {
        PathBuf::from(uri)
    };
    #[cfg(windows)]
    if has_windows_reserved_device_name(&path) {
        return Err(BoltError::InvalidArgument(format!(
            "Windows reserved device name rejected in GDS URI: {uri}"
        )));
    }
    #[cfg(windows)]
    if path
        .components()
        .any(|c| matches!(c, Component::Normal(seg) if seg.as_encoded_bytes().contains(&b':')))
    {
        return Err(BoltError::InvalidArgument(format!(
            "Windows alternate data stream rejected in GDS URI: {uri}"
        )));
    }
    Ok(path)
}

#[cfg(any(all(unix, feature = "cuda-stub"), test))]
fn check_dev_ino_match(pre_dev: u64, pre_ino: u64, open_dev: u64, open_ino: u64) -> BoltResult<()> {
    if pre_dev != open_dev || pre_ino != open_ino {
        return Err(BoltError::SecurityViolation(
            "GDS file identity (dev, ino) changed between validation and open".into(),
        ));
    }
    Ok(())
}

#[cfg(any(all(target_os = "linux", feature = "cuda-stub"), test))]
fn check_fd_path_in_root(fd_path: &Path, canon_root: &Path) -> BoltResult<()> {
    if !fd_path.starts_with(canon_root) {
        return Err(BoltError::SecurityViolation(format!(
            "opened GDS fd {} escapes allowed root {}",
            fd_path.display(),
            canon_root.display()
        )));
    }
    Ok(())
}

#[cfg(all(unix, feature = "cuda-stub"))]
fn verify_opened_file_in_root(
    file: &File,
    pre_open: FileStamp,
    opened: FileStamp,
    canon_root: Option<&Path>,
) -> BoltResult<()> {
    check_dev_ino_match(pre_open.dev, pre_open.ino, opened.dev, opened.ino)?;
    #[cfg(target_os = "linux")]
    if let Some(root) = canon_root {
        use std::os::unix::io::AsRawFd;
        let link =
            std::fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())).map_err(|e| {
                BoltError::SecurityViolation(format!(
                    "failed to verify opened GDS fd containment in {}: {e}",
                    root.display()
                ))
            })?;
        check_fd_path_in_root(&link, root)?;
    }
    #[cfg(not(target_os = "linux"))]
    {
        // shortcut: post-open fd path verification is Linux-only (`/proc/self/fd`), leaving a
        // TOCTOU window on non-Linux Unix (`F_GETPATH`) and Windows (`GetFinalPathNameByHandleW`)
        // until native FFI crates are linked.
        let _ = (file, canon_root);
    }
    Ok(())
}

/// Open `path` and verify that it is still the file seen as `pre_meta` and inside `canon_root`.
#[cfg(all(unix, feature = "cuda-stub"))]
fn open_verified_file(
    path: &Path,
    mut pre_meta: std::fs::Metadata,
    canon_root: Option<&Path>,
) -> BoltResult<(File, FileStamp)> {
    // A writer may atomically replace the file between stat and open. Retrying is safe only on
    // Linux, where containment is re-checked on the opened descriptor itself.
    let mut retries = if cfg!(target_os = "linux") { 8 } else { 0 };
    loop {
        // The open refuses symlinks on Linux. With a root, `path` is already resolved and a link
        // there is an attack; without one, a link is just the caller's path.
        let target = match canon_root {
            Some(_) => path.to_path_buf(),
            None => std::fs::canonicalize(path)?,
        };
        let (file, opened_meta) = open_regular_file_with_meta(&target, &pre_meta)?;
        let pre = FileStamp::from_metadata(&pre_meta);
        let opened = FileStamp::from_metadata(&opened_meta);
        if retries > 0 && (pre.dev, pre.ino) != (opened.dev, opened.ino) {
            retries -= 1;
            pre_meta = std::fs::metadata(path)?;
            continue;
        }
        verify_opened_file_in_root(&file, pre, opened, canon_root)?;
        return Ok((file, opened));
    }
}

#[cfg(all(not(unix), feature = "cuda-stub"))]
fn open_verified_file(
    path: &Path,
    pre_meta: std::fs::Metadata,
    _canon_root: Option<&Path>,
) -> BoltResult<(File, FileStamp)> {
    let (file, opened_meta) = open_regular_file_with_meta(path, &pre_meta)?;
    Ok((file, FileStamp::from_metadata(&opened_meta)))
}

#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn is_drive_relative(path: &Path) -> bool {
    // Drive letters exist only on Windows; elsewhere `a:data.bin` is an ordinary file name.
    if !cfg!(windows) {
        return false;
    }
    let mut has_prefix = false;
    let mut has_root = false;
    for c in path.components() {
        match c {
            Component::Prefix(_) => has_prefix = true,
            Component::RootDir => has_root = true,
            _ => {}
        }
    }
    if has_prefix && !has_root {
        return true;
    }
    match path.to_str().map(str::as_bytes) {
        Some([drive, b':']) => drive.is_ascii_alphabetic(),
        Some([drive, b':', next, ..]) => {
            drive.is_ascii_alphabetic() && !matches!(next, b'/' | b'\\')
        }
        _ => false,
    }
}

#[cfg(windows)]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn is_ntfs_deleted_path(path: &Path) -> bool {
    let mut comps = path.components();
    matches!(comps.next(), Some(Component::Prefix(_)))
        && matches!(comps.next(), Some(Component::RootDir))
        && matches!(comps.next(), Some(Component::Normal(s)) if s.eq_ignore_ascii_case("$Extend"))
        && matches!(comps.next(), Some(Component::Normal(s)) if s.eq_ignore_ascii_case("$Deleted"))
}

/// NTFS POSIX-semantics rename moves an unlinked-but-open entry to `\$Extend\$Deleted\<id>`;
/// retry briefly before checking containment.
#[cfg(windows)]
#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn retry_ntfs_deleted(
    candidate: &Path,
    mut res: std::io::Result<PathBuf>,
) -> std::io::Result<PathBuf> {
    if is_ntfs_deleted_path(candidate) {
        return res;
    }
    for _ in 0..3 {
        match &res {
            Ok(p) if is_ntfs_deleted_path(p) => res = std::fs::canonicalize(candidate),
            _ => break,
        }
    }
    res
}

#[cfg_attr(not(feature = "cuda-stub"), allow(dead_code))]
fn resolve_local_uri(
    uri: &str,
    allowed_root: Option<&Path>,
) -> BoltResult<(PathBuf, Option<PathBuf>)> {
    let raw_path = extract_local_path(uri)?;

    if is_drive_relative(&raw_path) {
        return Err(BoltError::InvalidArgument(format!(
            "drive-relative path rejected in GDS URI: {uri}"
        )));
    }

    if raw_path
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(BoltError::SecurityViolation(format!(
            "path traversal ('..') rejected in GDS URI: {uri}"
        )));
    }

    #[cfg(windows)]
    if raw_path.has_root() && !raw_path.is_absolute() {
        return Err(BoltError::InvalidArgument(format!(
            "root-relative path without drive prefix rejected in GDS URI: {uri}"
        )));
    }

    if let Some(root) = allowed_root {
        // shortcut: canonicalize allowed_root per call so late-created/replaced roots stay accurate; cache once with_allowed_root returns BoltResult.
        let canon_root = std::fs::canonicalize(root)?;
        let candidate = if raw_path.is_relative() {
            root.join(&raw_path)
        } else {
            raw_path
        };
        let canon_res = std::fs::canonicalize(&candidate);
        #[cfg(windows)]
        let canon_res = retry_ntfs_deleted(&candidate, canon_res);
        return match canon_res {
            Ok(canon_path) => {
                if !canon_path.starts_with(&canon_root) {
                    return Err(BoltError::SecurityViolation(format!(
                        "GDS path {} escapes allowed root {}",
                        canon_path.display(),
                        canon_root.display()
                    )));
                }
                Ok((canon_path, Some(canon_root)))
            }
            Err(err) => match canonicalize_existing_or_parent(&candidate) {
                // Only preserve the OS error (e.g. NotFound) once containment is verified;
                // outside or unverifiable paths always return SecurityViolation to avoid an existence oracle.
                Some(resolved) if resolved.starts_with(&canon_root) => Err(BoltError::Io(err)),
                _ => Err(BoltError::SecurityViolation(format!(
                    "GDS path {} escapes allowed root {}",
                    candidate.display(),
                    canon_root.display()
                ))),
            },
        };
    }

    Ok((raw_path, None))
}

#[cfg(test)]
fn parse_local_uri(uri: &str, allowed_root: Option<&Path>) -> BoltResult<PathBuf> {
    resolve_local_uri(uri, allowed_root).map(|(path, _)| path)
}

#[cfg(test)]
mod tests {
    use super::parse_local_uri;

    #[cfg(unix)]
    #[test]
    fn symlinked_file_opens_without_an_allowed_root() {
        let dir = tempfile::tempdir().unwrap();
        let link = dir.path().join("current.bin");
        std::fs::write(dir.path().join("v1.bin"), b"data").unwrap();
        std::os::unix::fs::symlink("v1.bin", &link).unwrap();

        let driver = crate::CuFileDriver::buffered_fallback();
        let gds = super::GdsFile::open(&link, driver).unwrap();
        assert_eq!(gds.path(), link);
        assert_eq!(gds.file_len().unwrap(), 4);

        #[cfg(feature = "cuda-stub")]
        {
            let meta = std::fs::metadata(&link).unwrap();
            let (file, _) = super::open_verified_file(&link, meta, None).unwrap();
            assert_eq!(file.metadata().unwrap().len(), 4);
        }
    }

    #[test]
    fn parse_local_uri_handles_multibyte_utf8_at_prefix_boundaries() {
        // 'é' is 2 bytes in UTF-8: straddles byte index 7 in "abcdefég".
        let boundary_7 = "abcdefég";
        assert_eq!(
            parse_local_uri(boundary_7, None).expect("non-URI path"),
            std::path::PathBuf::from(boundary_7)
        );

        // In rest = "abcdefghéi", 'é' straddles byte index 9.
        let boundary_9 = "file://abcdefghéi";
        assert!(parse_local_uri(boundary_9, None).is_err());

        // Embedded NUL bytes (raw or percent-encoded) are rejected at the URI parser boundary.
        assert!(parse_local_uri("file:///tmp/foo%00bar", None).is_err());
        assert!(parse_local_uri("/tmp/foo\0bar", None).is_err());
    }

    #[test]
    fn parse_local_uri_no_existence_oracle_outside_allowed_root() {
        use bolt_core_spi::BoltError;
        use std::io::ErrorKind;

        let sandbox = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let existing_outside = outside.path().join("exists.bin");
        std::fs::write(&existing_outside, b"secret").unwrap();
        let missing_outside = outside.path().join("nested").join("does_not_exist.bin");

        let err_existing =
            parse_local_uri(&existing_outside.to_string_lossy(), Some(sandbox.path())).unwrap_err();
        assert!(
            matches!(err_existing, BoltError::SecurityViolation(_)),
            "existing outside file must return SecurityViolation, got {err_existing:?}"
        );

        let err_missing =
            parse_local_uri(&missing_outside.to_string_lossy(), Some(sandbox.path())).unwrap_err();
        assert!(
            matches!(err_missing, BoltError::SecurityViolation(_)),
            "nonexistent outside file must return SecurityViolation, got {err_missing:?}"
        );

        // Nonexistent path inside allowed_root still returns Io(NotFound).
        let err_inside_missing =
            parse_local_uri("missing_inside.bin", Some(sandbox.path())).unwrap_err();
        assert!(
            matches!(&err_inside_missing, BoltError::Io(e) if e.kind() == ErrorKind::NotFound),
            "nonexistent inside file must return Io(NotFound), got {err_inside_missing:?}"
        );

        // Symlink inside allowed_root pointing inside stays allowed; outside/dangling-outside rejected.
        let real_inside = sandbox.path().join("real.bin");
        std::fs::write(&real_inside, b"ok").unwrap();
        let ok_link = sandbox.path().join("ok_link.bin");
        let bad_link = sandbox.path().join("bad_link.bin");
        let dangling_outside = sandbox.path().join("dangling_outside.bin");
        let dangling_inside = sandbox.path().join("dangling_inside.bin");

        #[cfg(unix)]
        let symlink_res = std::os::unix::fs::symlink(&real_inside, &ok_link)
            .and_then(|_| std::os::unix::fs::symlink(&existing_outside, &bad_link))
            .and_then(|_| std::os::unix::fs::symlink(&missing_outside, &dangling_outside))
            .and_then(|_| {
                std::os::unix::fs::symlink(sandbox.path().join("no_such.bin"), &dangling_inside)
            });
        #[cfg(windows)]
        let symlink_res = std::os::windows::fs::symlink_file(&real_inside, &ok_link)
            .and_then(|_| std::os::windows::fs::symlink_file(&existing_outside, &bad_link))
            .and_then(|_| std::os::windows::fs::symlink_file(&missing_outside, &dangling_outside))
            .and_then(|_| {
                std::os::windows::fs::symlink_file(
                    sandbox.path().join("no_such.bin"),
                    &dangling_inside,
                )
            });

        if symlink_res.is_ok() {
            let resolved =
                parse_local_uri("ok_link.bin", Some(sandbox.path())).expect("in-root symlink");
            assert_eq!(resolved, std::fs::canonicalize(&real_inside).unwrap());
            assert!(matches!(
                parse_local_uri("bad_link.bin", Some(sandbox.path())),
                Err(BoltError::SecurityViolation(_))
            ));
            assert!(matches!(
                parse_local_uri("dangling_outside.bin", Some(sandbox.path())),
                Err(BoltError::SecurityViolation(_))
            ));
            assert!(matches!(
                parse_local_uri("dangling_inside.bin", Some(sandbox.path())),
                Err(BoltError::Io(e)) if e.kind() == ErrorKind::NotFound
            ));
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn gds_read_guard_wait_and_drop_synchronize_exactly_once() {
        use super::{gds_read_async, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{
            BoltError, BoltResult, DeviceBackend, DeviceContext, DeviceId, GpuVec, StreamPriority,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Debug)]
        struct CountingSyncBackend {
            sync_calls: AtomicUsize,
            fail_sync: bool,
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
                self.sync_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_sync {
                    Err(BoltError::Internal("simulated sync fault".into()))
                } else {
                    Ok(())
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sync.bin");
        std::fs::write(&path, b"01234567").unwrap();
        let gds = GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap();

        for fail_sync in [false, true] {
            let backend = Arc::new(CountingSyncBackend {
                sync_calls: AtomicUsize::new(0),
                fail_sync,
            });
            let ctx = DeviceContext::with_backend(
                DeviceId(0),
                4096,
                "sm_90",
                Arc::clone(&backend) as Arc<dyn DeviceBackend>,
            );
            let stream = ctx.create_stream(StreamPriority::Normal);
            let mut dst = GpuVec::<u8>::zeros(&ctx, 8).unwrap();

            let guard = gds_read_async(&gds, 0, dst.view_mut(), &stream).unwrap();
            assert_eq!(guard.wait(), 8);
            // On sync failure, GpuViewMut::drop retries the still-incomplete bound event once (2 total, not 3).
            let expected_after_wait = if fail_sync { 2 } else { 1 };
            assert_eq!(
                backend.sync_calls.load(Ordering::SeqCst),
                expected_after_wait,
                "wait() must not trigger a redundant sync in GdsReadGuard::drop (fail_sync={fail_sync})"
            );

            if fail_sync {
                // On sync failure, gds_read_async fails fast during pre-sync before reading:
                // view_mut() retries retained E1 (3), pre_sync retries E1 (4), and dropping
                // the temporary GpuViewMut retries E1 (5).
                let err = gds_read_async(&gds, 0, dst.view_mut(), &stream)
                    .err()
                    .expect("second gds_read_async must fail fast on retained sync fault");
                assert!(matches!(err, BoltError::Internal(_)));
                assert_eq!(backend.sync_calls.load(Ordering::SeqCst), 5);
            } else {
                let guard = gds_read_async(&gds, 0, dst.view_mut(), &stream).unwrap();
                drop(guard);
                assert_eq!(
                    backend.sync_calls.load(Ordering::SeqCst),
                    2,
                    "drop() without wait() must synchronize via GdsReadGuard::drop"
                );
            }
        }
    }

    #[cfg(not(feature = "cuda-stub"))]
    #[tokio::test]
    async fn non_stub_fallback_returns_unsupported() {
        use super::{gds_read_async, GdsDirectStorage, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{
            BoltError, BoltResult, DeviceBackend, DeviceContext, DeviceId, DirectStorageSpi,
            GpuVec, StreamPriority,
        };
        use std::sync::Arc;

        #[derive(Debug)]
        struct NoopTestBackend;

        impl DeviceBackend for NoopTestBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Ok(())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, b"01234567").unwrap();

        let driver = CuFileDriver::open();
        let gds = GdsFile::open(&path, Arc::clone(&driver)).unwrap();
        let ctx =
            DeviceContext::with_backend(DeviceId(0), 4096, "sm_90", Arc::new(NoopTestBackend));
        let stream = ctx.create_stream(StreamPriority::Normal);
        let mut dst = GpuVec::<u8>::zeros(&ctx, 8).unwrap();

        assert!(matches!(
            gds_read_async(&gds, 0, dst.view_mut(), &stream),
            Err(BoltError::Unsupported(_))
        ));

        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        assert!(matches!(
            store
                .read_range_to_vram("data.bin", 0, 8, dst.view_mut())
                .await,
            Err(BoltError::Unsupported(_))
        ));
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_caches_open_fds_and_evicts_at_cap() {
        use super::{GdsDirectStorage, MAX_OPEN_FILES};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let driver = CuFileDriver::open();
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        // Repeated reads to the same path reuse the cached GdsFile handle.
        let p0 = dir.path().join("f0.bin");
        std::fs::write(&p0, b"0123456789abcdef").unwrap();
        assert_eq!(
            store
                .read_range_to_vram("f0.bin", 0, 8, dst.view_mut())
                .await
                .unwrap(),
            8
        );
        assert_eq!(&dst.copy_to_vec()[..8], b"01234567");
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        assert_eq!(
            store
                .read_range_to_vram("f0.bin", 8, 8, dst.view_mut())
                .await
                .unwrap(),
            8
        );
        assert_eq!(&dst.copy_to_vec()[..8], b"89abcdef");
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        // Opening more than MAX_OPEN_FILES distinct files keeps the cache bounded.
        for i in 1..=(MAX_OPEN_FILES + 4) {
            let name = format!("f{i}.bin");
            std::fs::write(dir.path().join(&name), b"abcd").unwrap();
            let n = store
                .read_range_to_vram(&name, 0, 4, dst.view_mut())
                .await
                .unwrap();
            assert_eq!(n, 4);
            assert!(store.open_files.lock().unwrap().len() <= MAX_OPEN_FILES);
        }
        assert_eq!(store.open_files.lock().unwrap().len(), MAX_OPEN_FILES);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_detects_atomic_replacement_and_supports_invalidate() {
        use super::GdsDirectStorage;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let driver = CuFileDriver::open();
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 32).unwrap();

        let target = dir.path().join("data.bin");
        let staged = dir.path().join("data.bin.new");
        std::fs::write(&target, b"old-bytes").unwrap();

        let n1 = store
            .read_range_to_vram("data.bin", 0, 9, dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n1, 9);
        assert_eq!(&dst.copy_to_vec()[..9], b"old-bytes");
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        // Explicit invalidate removes cached entry.
        assert!(store.invalidate(std::path::Path::new("data.bin")));
        assert!(!store.invalidate(std::path::Path::new("data.bin")));
        assert_eq!(store.open_files.lock().unwrap().len(), 0);

        // Re-populate cache, then atomically replace the file on disk.
        let _ = store
            .read_range_to_vram("data.bin", 0, 9, dst.view_mut())
            .await
            .unwrap();
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        std::fs::write(&staged, b"new-replaced-payload").unwrap();
        // On Windows, rename fails if target has an open handle without FILE_SHARE_DELETE,
        // or succeeds with std::fs::File (which opens with FILE_SHARE_DELETE on Windows).
        std::fs::rename(&staged, &target).unwrap();

        let n2 = store
            .read_range_to_vram("data.bin", 0, 20, dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n2, 20);
        assert_eq!(&dst.copy_to_vec()[..20], b"new-replaced-payload");
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        // Invalidate still finds and removes the canonical cache entry even after file deletion.
        std::fs::remove_file(&target).unwrap();
        assert!(store.invalidate(std::path::Path::new("data.bin")));
        assert_eq!(store.open_files.lock().unwrap().len(), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn gds_file_rejects_backend_returning_more_bytes_than_dst() {
        use super::GdsFile;
        use crate::driver::{CuFileBackend, CuFileDriver, CuFileDriverKind};
        use std::sync::Arc;

        #[derive(Debug)]
        struct OverReportingBackend;
        impl CuFileBackend for OverReportingBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }
            fn read_at(
                &self,
                _file: &std::fs::File,
                _offset: u64,
                dst: &mut [u8],
            ) -> std::io::Result<usize> {
                Ok(dst.len() + 1)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("over.bin");
        std::fs::write(&path, b"abcd").unwrap();
        let driver = CuFileDriver::with_backend(Arc::new(OverReportingBackend));
        let gds = GdsFile::open(&path, driver).unwrap();
        let mut buf = [0u8; 4];
        let err = gds.read_at(0, &mut buf).unwrap_err();
        assert!(matches!(err, bolt_core_spi::BoltError::Internal(_)));
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_evicts_deleted_fd_on_not_found() {
        use super::GdsDirectStorage;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{BoltError, DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let driver = CuFileDriver::open();
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        // 1. With allowed_root: read, delete, re-read -> NotFound and entry evicted.
        let rooted = GdsDirectStorage::new(driver.clone()).with_allowed_root(dir.path());
        let p_rooted = dir.path().join("rooted_del.bin");
        std::fs::write(&p_rooted, b"hello").unwrap();
        assert_eq!(
            rooted
                .read_range_to_vram("rooted_del.bin", 0, 5, dst.view_mut())
                .await
                .unwrap(),
            5
        );
        assert_eq!(rooted.open_files.lock().unwrap().len(), 1);
        std::fs::remove_file(&p_rooted).unwrap();
        let err = rooted
            .read_range_to_vram("rooted_del.bin", 0, 5, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::Io(_)));
        assert_eq!(
            rooted.open_files.lock().unwrap().len(),
            0,
            "deleted file with allowed_root must be evicted on NotFound"
        );

        // 2. Without allowed_root: read, delete, re-read -> NotFound and entry evicted.
        let direct = GdsDirectStorage::new(driver);
        let p_direct = dir.path().join("direct_del.bin");
        let p_direct_str = p_direct.to_string_lossy().into_owned();
        std::fs::write(&p_direct, b"world").unwrap();
        assert_eq!(
            direct
                .read_range_to_vram(&p_direct_str, 0, 5, dst.view_mut())
                .await
                .unwrap(),
            5
        );
        assert_eq!(direct.open_files.lock().unwrap().len(), 1);
        std::fs::remove_file(&p_direct).unwrap();
        let err = direct
            .read_range_to_vram(&p_direct_str, 0, 5, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::Io(_)));
        assert_eq!(
            direct.open_files.lock().unwrap().len(),
            0,
            "deleted file without allowed_root must be evicted on NotFound"
        );

        // 3. With allowed_root and percent-encoded file:// URI: read, delete, re-read -> evicted.
        let p_uri = dir.path().join("uri del.bin");
        std::fs::write(&p_uri, b"bytes").unwrap();
        let normalized = p_uri
            .to_string_lossy()
            .replace('\\', "/")
            .replace(' ', "%20");
        let uri = if normalized.starts_with('/') {
            format!("file://{normalized}")
        } else {
            format!("file:///{normalized}")
        };
        assert_eq!(
            rooted
                .read_range_to_vram(&uri, 0, 5, dst.view_mut())
                .await
                .unwrap(),
            5
        );
        assert_eq!(rooted.open_files.lock().unwrap().len(), 1);
        std::fs::remove_file(&p_uri).unwrap();
        let err = rooted
            .read_range_to_vram(&uri, 0, 5, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::Io(_)));
        assert_eq!(
            rooted.open_files.lock().unwrap().len(),
            0,
            "deleted file accessed via file:// URI with allowed_root must be evicted on NotFound"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_open_files_evicts_lru() {
        use super::{GdsDirectStorage, MAX_OPEN_FILES};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let driver = CuFileDriver::open();
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        // Populate exactly MAX_OPEN_FILES entries: f0..f31.
        for i in 0..MAX_OPEN_FILES {
            let name = format!("lru_{i}.bin");
            std::fs::write(dir.path().join(&name), b"abcd").unwrap();
            assert_eq!(
                store
                    .read_range_to_vram(&name, 0, 4, dst.view_mut())
                    .await
                    .unwrap(),
                4
            );
        }

        // Re-touch the oldest 8 entries so f8..f15 become the true LRU victims.
        for i in 0..8 {
            let name = format!("lru_{i}.bin");
            assert_eq!(
                store
                    .read_range_to_vram(&name, 0, 4, dst.view_mut())
                    .await
                    .unwrap(),
                4
            );
        }

        // Insert 8 new files to trigger 8 evictions.
        for i in MAX_OPEN_FILES..(MAX_OPEN_FILES + 8) {
            let name = format!("lru_{i}.bin");
            std::fs::write(dir.path().join(&name), b"wxyz").unwrap();
            assert_eq!(
                store
                    .read_range_to_vram(&name, 0, 4, dst.view_mut())
                    .await
                    .unwrap(),
                4
            );
        }

        // All 8 recently-touched files must still be cached, and all 8 oldest cold files evicted.
        for i in 0..8 {
            let name = format!("lru_{i}.bin");
            assert!(
                store.invalidate(std::path::Path::new(&name)),
                "recently used {name} should still be in LRU cache"
            );
        }
        for i in 8..16 {
            let name = format!("lru_{i}.bin");
            assert!(
                !store.invalidate(std::path::Path::new(&name)),
                "least recently used {name} should have been evicted"
            );
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn gds_read_guard_try_wait_reports_ok_and_sync_fault() {
        use super::{gds_read_async, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{
            BoltError, BoltResult, DeviceBackend, DeviceContext, DeviceId, GpuVec, StreamPriority,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Debug)]
        struct ToggleSyncBackend {
            sync_calls: AtomicUsize,
            fail_sync: bool,
        }

        impl DeviceBackend for ToggleSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.sync_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_sync {
                    Err(BoltError::Internal("simulated try_wait fault".into()))
                } else {
                    Ok(())
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("try_wait.bin");
        std::fs::write(&path, b"abcdefgh").unwrap();
        let gds = GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap();

        let ok_backend = Arc::new(ToggleSyncBackend {
            sync_calls: AtomicUsize::new(0),
            fail_sync: false,
        });
        let ok_ctx = DeviceContext::with_backend(
            DeviceId(0),
            4096,
            "sm_90",
            Arc::clone(&ok_backend) as Arc<dyn DeviceBackend>,
        );
        let ok_stream = ok_ctx.create_stream(StreamPriority::Normal);
        let mut ok_dst = GpuVec::<u8>::zeros(&ok_ctx, 8).unwrap();
        let ok_guard = gds_read_async(&gds, 0, ok_dst.view_mut(), &ok_stream).unwrap();
        assert_eq!(ok_guard.try_wait().unwrap(), 8);
        assert_eq!(ok_backend.sync_calls.load(Ordering::SeqCst), 1);

        let err_backend = Arc::new(ToggleSyncBackend {
            sync_calls: AtomicUsize::new(0),
            fail_sync: true,
        });
        let err_ctx = DeviceContext::with_backend(
            DeviceId(0),
            4096,
            "sm_90",
            Arc::clone(&err_backend) as Arc<dyn DeviceBackend>,
        );
        let err_stream = err_ctx.create_stream(StreamPriority::Normal);
        let mut err_dst = GpuVec::<u8>::zeros(&err_ctx, 8).unwrap();
        let err_guard = gds_read_async(&gds, 0, err_dst.view_mut(), &err_stream).unwrap();
        let err = err_guard.try_wait().unwrap_err();
        assert!(matches!(err, BoltError::Internal(_)));
        // try_wait syncs once (1) and GpuViewMut::drop retries the retained failing event once (2),
        // without GdsReadGuard::drop performing a redundant third sync.
        assert_eq!(err_backend.sync_calls.load(Ordering::SeqCst), 2);
        // Subsequent mutable borrow still observes the retained failing event on GpuBuffer:
        // view_mut() retries it (3), and dropping that temporary GpuViewMut retries it again (4).
        let _ = err_dst.view_mut();
        assert_eq!(err_backend.sync_calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn verify_opened_file_identity_helpers_reject_mismatches() {
        use super::{check_dev_ino_match, check_fd_path_in_root};
        use bolt_core_spi::BoltError;
        use std::path::Path;

        assert!(check_dev_ino_match(1, 42, 1, 42).is_ok());
        assert!(matches!(
            check_dev_ino_match(1, 42, 2, 42),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            check_dev_ino_match(1, 42, 1, 43),
            Err(BoltError::SecurityViolation(_))
        ));

        let root = Path::new("/sandbox/root");
        assert!(check_fd_path_in_root(Path::new("/sandbox/root/file.bin"), root).is_ok());
        assert!(matches!(
            check_fd_path_in_root(Path::new("/sandbox/root-evil/file.bin"), root),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            check_fd_path_in_root(Path::new("/etc/passwd"), root),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[cfg(all(unix, feature = "cuda-stub"))]
    #[test]
    fn verify_opened_file_in_root_accepts_in_root_and_rejects_escape() {
        use super::{verify_opened_file_in_root, FileStamp};
        use bolt_core_spi::BoltError;

        let sandbox = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let inside_path = sandbox.path().join("ok.bin");
        let outside_path = outside.path().join("secret.bin");
        std::fs::write(&inside_path, b"ok").unwrap();
        std::fs::write(&outside_path, b"no").unwrap();

        let canon_root = std::fs::canonicalize(sandbox.path()).unwrap();
        let inside_file = std::fs::File::open(&inside_path).unwrap();
        let inside_stamp = FileStamp::from_metadata(&inside_file.metadata().unwrap());
        assert!(verify_opened_file_in_root(
            &inside_file,
            inside_stamp,
            inside_stamp,
            Some(&canon_root)
        )
        .is_ok());

        let outside_file = std::fs::File::open(&outside_path).unwrap();
        let outside_stamp = FileStamp::from_metadata(&outside_file.metadata().unwrap());
        assert!(matches!(
            verify_opened_file_in_root(
                &outside_file,
                inside_stamp,
                outside_stamp,
                Some(&canon_root)
            ),
            Err(BoltError::SecurityViolation(_))
        ));

        #[cfg(target_os = "linux")]
        assert!(matches!(
            verify_opened_file_in_root(
                &outside_file,
                outside_stamp,
                outside_stamp,
                Some(&canon_root)
            ),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[cfg(not(windows))]
    #[test]
    fn colon_file_names_are_plain_relative_paths_off_windows() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        std::fs::write(root.join("a:data.bin"), b"x").unwrap();
        let canon = std::fs::canonicalize(root.join("a:data.bin")).unwrap();
        assert_eq!(parse_local_uri("a:data.bin", Some(root)).unwrap(), canon);
        // A `file://` path stays absolute, so it cannot turn into a root-relative one.
        assert_eq!(
            parse_local_uri("file:///a:data.bin", None).unwrap(),
            std::path::Path::new("/a:data.bin")
        );
        assert!(parse_local_uri("file:///a:data.bin", Some(root)).is_err());
        assert!(parse_local_uri("a:../data.bin", Some(root)).is_err());
        assert!(parse_local_uri("a:/../../x", Some(root)).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn parse_local_uri_rejects_windows_drive_relative_paths() {
        use bolt_core_spi::BoltError;

        for bad in [
            "C:",
            "C:foo.bin",
            "c:sub/file.bin",
            "file:///C:foo.bin",
            "file://localhost/C:foo.bin",
            "file:///%43:foo.bin",
        ] {
            let err = parse_local_uri(bad, None).unwrap_err();
            assert!(
                matches!(err, BoltError::InvalidArgument(_)),
                "expected InvalidArgument for {bad}, got {err:?}"
            );
        }

        // Properly rooted drive paths remain accepted.
        assert!(parse_local_uri("C:/foo.bin", None).is_ok());
        assert!(parse_local_uri("C:\\foo.bin", None).is_ok());
        assert!(parse_local_uri("file:///C:/foo.bin", None).is_ok());
    }

    #[cfg(windows)]
    #[test]
    fn parse_local_uri_rejects_windows_root_relative_paths_without_drive() {
        use bolt_core_spi::BoltError;

        let dir = tempfile::tempdir().unwrap();
        for bad in [
            "/foo/bar.bin",
            "\\foo\\bar.bin",
            "file:///foo/bar.bin",
            "file://localhost/foo/bar.bin",
        ] {
            for root in [None, Some(dir.path())] {
                let err = parse_local_uri(bad, root).unwrap_err();
                assert!(
                    matches!(err, BoltError::InvalidArgument(_)),
                    "expected InvalidArgument for {bad} (root={root:?}), got {err:?}"
                );
            }
        }
        // Traversal errors remain SecurityViolation.
        assert!(matches!(
            parse_local_uri("/foo/../bar.bin", None),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            parse_local_uri("file:///foo/../bar.bin", Some(dir.path())),
            Err(BoltError::SecurityViolation(_))
        ));
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn gds_read_skips_record_read_for_empty_and_past_eof() {
        use super::{GdsDirectStorage, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.bin");
        std::fs::write(&path, b"hello").unwrap();

        let driver = CuFileDriver::open();
        let gds = GdsFile::open(&path, std::sync::Arc::clone(&driver)).unwrap();
        assert_eq!(gds.read_at(0, &mut []).unwrap(), 0);
        // Past-EOF direct GdsFile::read_at with a non-empty buffer must not increment read_count.
        assert_eq!(gds.read_at(100, &mut [0u8; 16]).unwrap(), 0);
        assert_eq!(driver.read_count(), 0);
        assert_eq!(driver.bytes_read(), 0);

        let store =
            GdsDirectStorage::new(std::sync::Arc::clone(&driver)).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        // 0-byte read via DirectStorageSpi.
        assert_eq!(
            store
                .read_range_to_vram("short.bin", 0, 0, dst.view_mut())
                .await
                .unwrap(),
            0
        );
        // Past-EOF read via DirectStorageSpi.
        assert_eq!(
            store
                .read_range_to_vram("short.bin", 100, 16, dst.view_mut())
                .await
                .unwrap(),
            0
        );
        assert_eq!(driver.read_count(), 0);
        assert_eq!(driver.bytes_read(), 0);

        // Non-empty in-bounds read increments read_count once.
        assert_eq!(
            store
                .read_range_to_vram("short.bin", 0, 5, dst.view_mut())
                .await
                .unwrap(),
            5
        );
        assert_eq!(driver.read_count(), 1);
        assert_eq!(driver.bytes_read(), 5);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn gds_rejects_non_regular_directory_paths() {
        use super::{GdsDirectStorage, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{BoltError, DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let subdir = dir.path().join("subdir");
        std::fs::create_dir(&subdir).unwrap();

        let driver = CuFileDriver::open();
        assert!(matches!(
            GdsFile::open(&subdir, std::sync::Arc::clone(&driver)),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            GdsFile::open_aligned(&subdir, std::sync::Arc::clone(&driver)),
            Err(BoltError::InvalidArgument(_))
        ));

        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();
        assert!(matches!(
            store
                .read_range_to_vram("subdir", 0, 16, dst.view_mut())
                .await,
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(store.open_files.lock().unwrap().len(), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn gds_evicts_cached_handle_when_replaced_with_directory() {
        use super::GdsDirectStorage;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{BoltError, DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("swap.bin");
        std::fs::write(&path, b"hello world!!!!!").unwrap();

        let store = GdsDirectStorage::new(CuFileDriver::open()).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        assert_eq!(
            store
                .read_range_to_vram("swap.bin", 0, 16, dst.view_mut())
                .await
                .unwrap(),
            16
        );
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        // Replace cached regular file with a directory at the same path.
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();

        assert!(matches!(
            store
                .read_range_to_vram("swap.bin", 0, 16, dst.view_mut())
                .await,
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(
            store.open_files.lock().unwrap().len(),
            0,
            "stale cached handle must be evicted when path becomes a directory"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn open_file_cache_get_if_fresh_evicts_stale_entry() {
        use super::{CachedGdsFile, FileStamp, GdsFile, OpenFileCache};
        use crate::driver::CuFileDriver;
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stale.bin");
        std::fs::write(&path, b"initial").unwrap();
        let gds = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());
        let stamp = FileStamp::from_metadata(&gds.file.metadata().unwrap());

        let mut cache = OpenFileCache::default();
        cache.insert(
            path.clone(),
            CachedGdsFile {
                file: gds,
                len: stamp.len,
                modified: stamp.modified,
                #[cfg(unix)]
                dev: stamp.dev,
                #[cfg(unix)]
                ino: stamp.ino,
                #[cfg(windows)]
                file_size: stamp.file_size,
                #[cfg(windows)]
                creation_time: stamp.creation_time,
                #[cfg(windows)]
                last_write_time: stamp.last_write_time,
                #[cfg(windows)]
                file_attributes: stamp.file_attributes,
                generation: 0,
            },
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.order.len(), 1);

        let mut mismatched = stamp;
        mismatched.len = stamp.len + 1;
        assert!(cache.get_if_fresh(&path, mismatched).is_none());
        assert_eq!(cache.len(), 0, "stale entry must be evicted from entries");
        assert!(
            cache.order.is_empty(),
            "stale entry must be evicted from order"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn open_file_cache_get_if_fresh_matching_gen_rejects_older_mtime_and_stale_gen() {
        use super::{CachedGdsFile, FileStamp, GdsFile, OpenFileCache};
        use crate::driver::CuFileDriver;
        use std::sync::Arc;
        use std::time::{Duration, SystemTime};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("race.bin");
        std::fs::write(&path, b"newer-bytes").unwrap();
        let newer = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());
        let base_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let newer_stamp = FileStamp {
            len: 11,
            modified: Some(base_time + Duration::from_secs(10)),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 2,
            #[cfg(windows)]
            file_size: 11,
            #[cfg(windows)]
            creation_time: 100,
            #[cfg(windows)]
            last_write_time: 200,
            #[cfg(windows)]
            file_attributes: 0x20,
        };
        let entry = |file: &Arc<GdsFile>, stamp: FileStamp| CachedGdsFile {
            file: Arc::clone(file),
            len: stamp.len,
            modified: stamp.modified,
            #[cfg(unix)]
            dev: stamp.dev,
            #[cfg(unix)]
            ino: stamp.ino,
            #[cfg(windows)]
            file_size: stamp.file_size,
            #[cfg(windows)]
            creation_time: stamp.creation_time,
            #[cfg(windows)]
            last_write_time: stamp.last_write_time,
            #[cfg(windows)]
            file_attributes: stamp.file_attributes,
            generation: 0,
        };

        let mut cache = OpenFileCache::default();
        let gen1 = cache.insert(path.clone(), entry(&newer, newer_stamp));

        // Exact stamp + matching generation reuses the cached handle.
        let got = cache
            .get_if_fresh_matching_gen(&path, newer_stamp, Some(gen1))
            .expect("matching stamp and generation must reuse cached handle");
        assert!(Arc::ptr_eq(&got, &newer));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.order.len(), 1);

        // Older-mtime rollback stamp must NOT keep the stale higher-mtime cached handle.
        let older_stamp = FileStamp {
            len: 11,
            modified: Some(base_time),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 1,
            #[cfg(windows)]
            file_size: 11,
            #[cfg(windows)]
            creation_time: 90,
            #[cfg(windows)]
            last_write_time: 190,
            #[cfg(windows)]
            file_attributes: 0x20,
        };
        assert!(cache
            .get_if_fresh_matching_gen(&path, older_stamp, Some(gen1))
            .is_none());
        assert_eq!(cache.len(), 0);
        assert!(cache.order.is_empty());

        // Same stamp with a stale generation (after remove + re-insert) is not reused.
        let gen2 = cache.insert(path.clone(), entry(&newer, newer_stamp));
        assert_ne!(gen1, gen2);
        assert!(cache
            .get_if_fresh_matching_gen(&path, newer_stamp, Some(gen1))
            .is_none());
        assert_eq!(cache.len(), 0);

        // Same stamp when caller originally observed no entry (None) is not reused.
        let gen3 = cache.insert(path.clone(), entry(&newer, newer_stamp));
        assert!(cache
            .get_if_fresh_matching_gen(&path, newer_stamp, None)
            .is_none());
        assert_eq!(cache.len(), 0);

        // Same mtime with different length is still a mismatch and evicts.
        let gen4 = cache.insert(path.clone(), entry(&newer, newer_stamp));
        let mut same_mtime_diff_len = newer_stamp;
        same_mtime_diff_len.len += 1;
        assert!(cache
            .get_if_fresh_matching_gen(&path, same_mtime_diff_len, Some(gen4))
            .is_none());
        assert_eq!(cache.len(), 0);

        // Strictly newer incoming stamp replaces (evicts) the older cached entry.
        let _gen5 = cache.insert(path.clone(), entry(&newer, newer_stamp));
        let newest_stamp = FileStamp {
            modified: Some(base_time + Duration::from_secs(20)),
            ..newer_stamp
        };
        assert!(cache
            .get_if_fresh_matching_gen(&path, newest_stamp, Some(gen3))
            .is_none());
        assert_eq!(cache.len(), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn gds_read_guard_try_wait_panic_does_not_double_sync_in_drop() {
        use super::{gds_read_async, GdsFile};
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{
            BoltResult, DeviceBackend, DeviceContext, DeviceId, GpuVec, StreamPriority,
        };
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Debug)]
        struct PanicOnceSyncBackend {
            sync_calls: AtomicUsize,
        }

        impl DeviceBackend for PanicOnceSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                let n = self.sync_calls.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    panic!("simulated backend sync panic");
                }
                Err(bolt_core_spi::BoltError::Internal(
                    "stream faulted after panic".into(),
                ))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("panic_sync.bin");
        std::fs::write(&path, b"01234567").unwrap();
        let gds = GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap();

        let backend = Arc::new(PanicOnceSyncBackend {
            sync_calls: AtomicUsize::new(0),
        });
        let ctx = DeviceContext::with_backend(
            DeviceId(0),
            4096,
            "sm_90",
            Arc::clone(&backend) as Arc<dyn DeviceBackend>,
        );
        let stream = ctx.create_stream(StreamPriority::Normal);
        let mut dst = GpuVec::<u8>::zeros(&ctx, 8).unwrap();

        let guard = gds_read_async(&gds, 0, dst.view_mut(), &stream).unwrap();
        let res = catch_unwind(AssertUnwindSafe(move || guard.try_wait()));
        assert!(res.is_err(), "expected simulated panic to propagate");
        // Expect 2 total calls: try_wait (1, panicked) + GpuViewMut::drop (2).
        // GdsReadGuard::drop must NOT trigger a second synchronize() during unwind (would be 3).
        assert_eq!(backend.sync_calls.load(Ordering::SeqCst), 2);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_streams_large_reads_in_bounded_chunks() {
        use super::GdsDirectStorage;
        use crate::driver::{BufferedHostBackend, CuFileBackend, CuFileDriver, CuFileDriverKind};
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        const CHUNK_CAP: usize = 4 * 1024 * 1024;
        const TOTAL_LEN: usize = CHUNK_CAP + 1024;

        #[derive(Debug)]
        struct RecordingBackend {
            inner: BufferedHostBackend,
            calls: AtomicUsize,
            max_dst_len: AtomicUsize,
        }

        impl CuFileBackend for RecordingBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }

            fn read_at(
                &self,
                file: &std::fs::File,
                offset: u64,
                dst: &mut [u8],
            ) -> std::io::Result<usize> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.max_dst_len.fetch_max(dst.len(), Ordering::SeqCst);
                self.inner.read_at(file, offset, dst)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("large.bin");
        let payload: Vec<u8> = (0..TOTAL_LEN).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &payload).unwrap();

        let backend = Arc::new(RecordingBackend {
            inner: BufferedHostBackend,
            calls: AtomicUsize::new(0),
            max_dst_len: AtomicUsize::new(0),
        });
        let driver = CuFileDriver::with_backend(Arc::clone(&backend) as Arc<dyn CuFileBackend>);
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), TOTAL_LEN * 2, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, TOTAL_LEN).unwrap();

        let n = store
            .read_range_to_vram("large.bin", 0, TOTAL_LEN, dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n, TOTAL_LEN);
        assert!(
            backend.max_dst_len.load(Ordering::SeqCst) <= CHUNK_CAP,
            "staging buffer exceeded 4 MiB cap: {}",
            backend.max_dst_len.load(Ordering::SeqCst)
        );
        assert_eq!(backend.calls.load(Ordering::SeqCst), 2);
        assert_eq!(dst.copy_to_vec(), payload);
    }

    #[test]
    fn invalidation_candidates_skips_unc_prefixes() {
        use super::{invalidation_candidates, GdsDirectStorage};
        use crate::driver::CuFileDriver;
        use std::path::Path;

        for unc in [
            "//server/share/file.bin",
            "\\\\server\\share\\file.bin",
            "/\\server/share/file.bin",
            "\\/server/share/file.bin",
            r"\\?\UNC\server\share\file.bin",
            r"\\.\PhysicalDrive0",
        ] {
            assert!(
                invalidation_candidates(Path::new(unc), None).is_empty(),
                "expected no invalidation candidates for UNC path {unc}"
            );
        }

        // Verbatim local drive paths (returned by std::fs::canonicalize on Windows)
        // stay eligible as exact cache-key lookup candidates without filesystem probes.
        let verbatim_local = Path::new(r"\\?\C:\sandbox\file.bin");
        assert_eq!(
            invalidation_candidates(verbatim_local, None),
            vec![verbatim_local.to_path_buf()]
        );

        let store = GdsDirectStorage::new(CuFileDriver::open());
        assert!(!store.invalidate(Path::new("//server/share/file.bin")));
        assert!(!invalidation_candidates(Path::new("local.bin"), None).is_empty());

        let sandbox = tempfile::tempdir().unwrap();
        let rel = Path::new("scoped_rel.bin");
        let cwd_canon = std::fs::canonicalize(".").unwrap().join(rel);
        let root_canon = std::fs::canonicalize(sandbox.path()).unwrap().join(rel);
        let scoped = invalidation_candidates(rel, Some(sandbox.path()));
        assert!(
            !scoped.contains(&cwd_canon),
            "relative path with allowed_root must not include CWD-canonicalized candidate"
        );
        assert!(
            scoped.contains(&root_canon),
            "relative path with allowed_root must include allowed_root candidate"
        );
    }

    #[cfg(all(windows, feature = "cuda-stub"))]
    #[tokio::test]
    async fn direct_storage_invalidate_accepts_canonical_verbatim_windows_path() {
        use super::GdsDirectStorage;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("canon.bin");
        std::fs::write(&target, b"cached-data").unwrap();

        let store = GdsDirectStorage::new(CuFileDriver::open()).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        assert_eq!(
            store
                .read_range_to_vram("canon.bin", 0, 11, dst.view_mut())
                .await
                .unwrap(),
            11
        );
        assert_eq!(store.open_files.lock().unwrap().len(), 1);

        let canon = std::fs::canonicalize(&target).unwrap();
        assert!(
            store.invalidate(&canon),
            "invalidate must evict exact canonical Windows verbatim path {}",
            canon.display()
        );
        assert_eq!(store.open_files.lock().unwrap().len(), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn gds_file_read_at_records_partial_bytes_before_error() {
        use super::GdsFile;
        use crate::driver::{CuFileBackend, CuFileDriver, CuFileDriverKind};
        use bolt_core_spi::BoltError;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Debug)]
        struct PartialThenErrBackend {
            calls: AtomicUsize,
        }

        impl CuFileBackend for PartialThenErrBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }

            fn read_at(
                &self,
                _file: &std::fs::File,
                _offset: u64,
                dst: &mut [u8],
            ) -> std::io::Result<usize> {
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => {
                        dst[..4].copy_from_slice(b"abcd");
                        Ok(4)
                    }
                    1 => Err(std::io::Error::other("mid-read fault")),
                    2 => {
                        dst[..4].copy_from_slice(b"wxyz");
                        Ok(4)
                    }
                    _ => unreachable!("overflow check must stop loop before fourth call"),
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("partial.bin");
        std::fs::write(&path, b"abcdefgh").unwrap();

        let driver = CuFileDriver::with_backend(Arc::new(PartialThenErrBackend {
            calls: AtomicUsize::new(0),
        }));
        let gds = GdsFile::open(&path, Arc::clone(&driver)).unwrap();
        let mut buf = [0u8; 8];

        let err = gds.read_at(0, &mut buf).unwrap_err();
        assert!(matches!(err, BoltError::Io(_)));
        assert_eq!(driver.read_count(), 1);
        assert_eq!(driver.bytes_read(), 4);

        let err_ovf = gds.read_at(u64::MAX - 3, &mut buf).unwrap_err();
        assert!(matches!(err_ovf, BoltError::InvalidArgument(_)));
        assert_eq!(driver.read_count(), 2);
        assert_eq!(driver.bytes_read(), 8);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn gds_read_paths_fail_fast_on_prior_sync_fault_without_reading() {
        use super::{gds_read_async, GdsDirectStorage, GdsFile};
        use crate::driver::{BufferedHostBackend, CuFileBackend, CuFileDriver, CuFileDriverKind};
        use bolt_core_spi::{
            BoltError, BoltResult, DeviceBackend, DeviceContext, DeviceId, DirectStorageSpi,
            GpuVec, StreamPriority,
        };
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        #[derive(Debug)]
        struct FailingSyncBackend;

        impl DeviceBackend for FailingSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }
            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}
            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }
            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Err(BoltError::Internal("prior stream fault".into()))
            }
        }

        #[derive(Debug)]
        struct CountingReadBackend {
            inner: BufferedHostBackend,
            reads: AtomicUsize,
        }

        impl CuFileBackend for CountingReadBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }
            fn read_at(
                &self,
                file: &std::fs::File,
                offset: u64,
                dst: &mut [u8],
            ) -> std::io::Result<usize> {
                self.reads.fetch_add(1, Ordering::SeqCst);
                self.inner.read_at(file, offset, dst)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fault.bin");
        std::fs::write(&path, b"new-data").unwrap();

        let read_backend = Arc::new(CountingReadBackend {
            inner: BufferedHostBackend,
            reads: AtomicUsize::new(0),
        });
        let driver =
            CuFileDriver::with_backend(Arc::clone(&read_backend) as Arc<dyn CuFileBackend>);
        let gds = GdsFile::open(&path, Arc::clone(&driver)).unwrap();
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());

        let ctx = DeviceContext::with_backend(
            DeviceId(0),
            4096,
            "sm_90",
            Arc::new(FailingSyncBackend) as Arc<dyn DeviceBackend>,
        );
        let stream = ctx.create_stream(StreamPriority::Normal);
        let mut dst = GpuVec::<u8>::from_slice(&ctx, b"sentinel").unwrap();

        // Bind an incomplete event on the faulted stream.
        {
            let mut vm = dst.view_mut();
            vm.bind_event(stream.record_event());
        }

        // gds_read_async must propagate the prior sync fault immediately without reading.
        let err = gds_read_async(&gds, 0, dst.view_mut(), &stream)
            .err()
            .expect("gds_read_async must fail fast on prior sync fault");
        assert!(matches!(err, BoltError::Internal(_)));
        assert_eq!(read_backend.reads.load(Ordering::SeqCst), 0);

        // read_range_to_vram must also propagate the prior sync fault without reading.
        let err = store
            .read_range_to_vram("fault.bin", 0, 8, dst.view_mut())
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::Internal(_)));
        assert_eq!(read_backend.reads.load(Ordering::SeqCst), 0);
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn direct_storage_older_mtime_atomic_rollback_never_serves_stale_handle() {
        use super::GdsDirectStorage;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};
        use std::time::{Duration, SystemTime};

        let dir = tempfile::tempdir().unwrap();
        let store = GdsDirectStorage::new(CuFileDriver::open()).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 4096, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, 16).unwrap();

        let target = dir.path().join("rollback.bin");
        let staged = dir.path().join("rollback.bin.old");
        let base_time = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);

        // Newer mtime version is cached first.
        {
            let f = std::fs::File::create(&target).unwrap();
            std::io::Write::write_all(&mut &f, b"pre-rollback-v02").unwrap();
            f.set_modified(base_time + Duration::from_secs(10)).unwrap();
        }
        assert_eq!(
            store
                .read_range_to_vram("rollback.bin", 0, 16, dst.view_mut())
                .await
                .unwrap(),
            16
        );
        assert_eq!(&dst.copy_to_vec()[..16], b"pre-rollback-v02");

        // Atomically roll back to a same-length file carrying an older mtime.
        {
            let f = std::fs::File::create(&staged).unwrap();
            std::io::Write::write_all(&mut &f, b"post-rollback-01").unwrap();
            f.set_modified(base_time).unwrap();
        }
        std::fs::rename(&staged, &target).unwrap();

        assert_eq!(
            store
                .read_range_to_vram("rollback.bin", 0, 16, dst.view_mut())
                .await
                .unwrap(),
            16
        );
        assert_eq!(&dst.copy_to_vec()[..16], b"post-rollback-01");
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn eviction_target_skips_unparsed_traversal_and_drive_relative_uris() {
        use super::eviction_target_for_rejected_uri;
        use std::path::PathBuf;

        for rejected in [
            "file:///%5cevil-server/share/secret.parquet",
            "file://remotehost/share/data.parquet",
            "file:///tmp/../etc/passwd",
            "../secret.bin",
            #[cfg(windows)]
            "C:foo.bin",
            #[cfg(windows)]
            "file:///C:foo.bin",
            "\\\\evil-server\\share\\secret.bin",
        ] {
            assert_eq!(
                eviction_target_for_rejected_uri(rejected),
                None,
                "rejected URI must not probe filesystem for cache eviction: {rejected}"
            );
        }

        assert_eq!(
            eviction_target_for_rejected_uri("deleted.bin"),
            Some(PathBuf::from("deleted.bin"))
        );
        assert_eq!(
            eviction_target_for_rejected_uri("file:///sandbox/symlink.bin"),
            Some(PathBuf::from("/sandbox/symlink.bin"))
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn should_evict_on_error_includes_permission_denied() {
        use super::should_evict_on_error;
        use bolt_core_spi::BoltError;
        use std::io::{Error, ErrorKind};

        assert!(should_evict_on_error(&BoltError::SecurityViolation(
            "escape".into()
        )));
        assert!(should_evict_on_error(&BoltError::InvalidArgument(
            "dir".into()
        )));
        assert!(should_evict_on_error(&BoltError::Io(Error::from(
            ErrorKind::NotFound
        ))));
        assert!(should_evict_on_error(&BoltError::Io(Error::from(
            ErrorKind::PermissionDenied
        ))));
        assert!(!should_evict_on_error(&BoltError::Io(Error::from(
            ErrorKind::TimedOut
        ))));
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn rejection_eviction_candidates_skips_canonicalize_outside_allowed_root() {
        use super::rejection_eviction_candidates;

        let sandbox = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_path = outside.path().join("outside.bin");
        std::fs::write(&outside_path, b"secret").unwrap();

        // Must return only the exact key without canonicalizing the outside path.
        assert_eq!(
            rejection_eviction_candidates(&outside_path, Some(sandbox.path())),
            vec![outside_path.clone()],
            "rejected absolute path outside allowed_root must not be canonicalized"
        );

        // If an outside path is a symlink to an inside file, it must NOT resolve to the inside file.
        let inside_path = sandbox.path().join("inside.bin");
        std::fs::write(&inside_path, b"cached").unwrap();
        let outside_link = outside.path().join("link_to_inside.bin");
        #[cfg(unix)]
        let link_res = std::os::unix::fs::symlink(&inside_path, &outside_link);
        #[cfg(windows)]
        let link_res = std::os::windows::fs::symlink_file(&inside_path, &outside_link);
        if link_res.is_ok() {
            assert_eq!(
                rejection_eviction_candidates(&outside_link, Some(sandbox.path())),
                vec![outside_link]
            );
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn store_opened_file_preserves_newer_concurrent_insert_matching_disk() {
        use super::{store_opened_file, CachedGdsFile, FileStamp, GdsFile, OpenFileCache};
        use crate::driver::CuFileDriver;
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, SystemTime};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("concurrent.bin");
        std::fs::write(&path, b"v1").unwrap();
        let v1 = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());
        std::fs::write(&path, b"v2-newer").unwrap();
        let v2 = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());

        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let stamp_v1 = FileStamp {
            len: 2,
            modified: Some(base),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 1,
            #[cfg(windows)]
            file_size: 2,
            #[cfg(windows)]
            creation_time: 100,
            #[cfg(windows)]
            last_write_time: 100,
            #[cfg(windows)]
            file_attributes: 0x20,
        };
        let stamp_v2 = FileStamp {
            len: 8,
            modified: Some(base + Duration::from_secs(5)),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 2,
            #[cfg(windows)]
            file_size: 8,
            #[cfg(windows)]
            creation_time: 105,
            #[cfg(windows)]
            last_write_time: 105,
            #[cfg(windows)]
            file_attributes: 0x20,
        };

        let open_files = Mutex::new(OpenFileCache::default());
        // Concurrent task inserted v2 while this caller initially observed None.
        open_files.lock().unwrap().insert(
            path.clone(),
            CachedGdsFile {
                file: Arc::clone(&v2),
                len: stamp_v2.len,
                modified: stamp_v2.modified,
                #[cfg(unix)]
                dev: stamp_v2.dev,
                #[cfg(unix)]
                ino: stamp_v2.ino,
                #[cfg(windows)]
                file_size: stamp_v2.file_size,
                #[cfg(windows)]
                creation_time: stamp_v2.creation_time,
                #[cfg(windows)]
                last_write_time: stamp_v2.last_write_time,
                #[cfg(windows)]
                file_attributes: stamp_v2.file_attributes,
                generation: 0,
            },
        );

        // Disk currently matches v2; stale v1 (with expected_gen = None) must NOT overwrite v2.
        let got = store_opened_file(&open_files, &path, Arc::clone(&v1), stamp_v1, None, || {
            Some(stamp_v2)
        });
        assert!(
            Arc::ptr_eq(&got, &v2),
            "must return cached v2 when disk matches v2"
        );
        let still_cached = open_files
            .lock()
            .unwrap()
            .get_if_fresh(&path, stamp_v2)
            .expect("cached v2 must not be evicted or overwritten by stale v1");
        assert!(Arc::ptr_eq(&still_cached, &v2));

        // When disk actually matches v1 (rollback), stale v2 is replaced with v1.
        let got_rollback =
            store_opened_file(&open_files, &path, Arc::clone(&v1), stamp_v1, None, || {
                Some(stamp_v1)
            });
        assert!(Arc::ptr_eq(&got_rollback, &v1));
        let replaced = open_files
            .lock()
            .unwrap()
            .get_if_fresh(&path, stamp_v1)
            .expect("v1 must be cached when disk matches v1");
        assert!(Arc::ptr_eq(&replaced, &v1));
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn store_opened_file_with_expected_gen_preserves_newer_concurrent_insert() {
        use super::{store_opened_file, CachedGdsFile, FileStamp, GdsFile, OpenFileCache};
        use crate::driver::CuFileDriver;
        use std::sync::{Arc, Mutex};
        use std::time::{Duration, SystemTime};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gen_race.bin");
        std::fs::write(&path, b"v2").unwrap();
        let v2 = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());
        std::fs::write(&path, b"v3-newest").unwrap();
        let v3 = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());

        let base = SystemTime::UNIX_EPOCH + Duration::from_secs(1_700_000_000);
        let stamp_v2 = FileStamp {
            len: 2,
            modified: Some(base),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 2,
            #[cfg(windows)]
            file_size: 2,
            #[cfg(windows)]
            creation_time: 100,
            #[cfg(windows)]
            last_write_time: 100,
            #[cfg(windows)]
            file_attributes: 0x20,
        };
        let stamp_v3 = FileStamp {
            len: 9,
            modified: Some(base + Duration::from_secs(5)),
            #[cfg(unix)]
            dev: 1,
            #[cfg(unix)]
            ino: 3,
            #[cfg(windows)]
            file_size: 9,
            #[cfg(windows)]
            creation_time: 105,
            #[cfg(windows)]
            last_write_time: 105,
            #[cfg(windows)]
            file_attributes: 0x20,
        };

        let open_files = Mutex::new(OpenFileCache::default());
        // Caller originally observed an evicted gen=1; meanwhile another task inserted v3 (gen=2).
        let gen_v3 = open_files.lock().unwrap().insert(
            path.clone(),
            CachedGdsFile {
                file: Arc::clone(&v3),
                len: stamp_v3.len,
                modified: stamp_v3.modified,
                #[cfg(unix)]
                dev: stamp_v3.dev,
                #[cfg(unix)]
                ino: stamp_v3.ino,
                #[cfg(windows)]
                file_size: stamp_v3.file_size,
                #[cfg(windows)]
                creation_time: stamp_v3.creation_time,
                #[cfg(windows)]
                last_write_time: stamp_v3.last_write_time,
                #[cfg(windows)]
                file_attributes: stamp_v3.file_attributes,
                generation: 0,
            },
        );
        assert_ne!(gen_v3, 999);

        // Disk currently matches v3; stale v2 (with expected_gen = Some(999)) must NOT overwrite v3.
        let got = store_opened_file(&open_files, &path, v2, stamp_v2, Some(999), || {
            Some(stamp_v3)
        });
        assert!(
            Arc::ptr_eq(&got, &v3),
            "must return cached v3 when disk matches v3 even with expected_gen = Some(_)"
        );
        let still_cached = open_files
            .lock()
            .unwrap()
            .get_if_fresh(&path, stamp_v3)
            .expect("cached v3 must not be evicted or overwritten by stale v2");
        assert!(Arc::ptr_eq(&still_cached, &v3));
    }

    #[cfg(windows)]
    #[test]
    fn is_ntfs_deleted_path_matches_only_volume_extend_deleted() {
        use super::is_ntfs_deleted_path;
        use std::path::Path;

        assert!(is_ntfs_deleted_path(Path::new(
            r"\\?\C:\$Extend\$Deleted\00200000001B59A41BF01BA5"
        )));
        assert!(is_ntfs_deleted_path(Path::new(r"C:\$extend\$deleted\abc")));
        assert!(!is_ntfs_deleted_path(Path::new(
            r"\\?\C:\Users\data\race.bin"
        )));
        assert!(!is_ntfs_deleted_path(Path::new(r"$Extend\$Deleted\abc")));
    }

    #[test]
    fn gds_file_from_file_rejects_directory() {
        use super::GdsFile;
        use crate::driver::CuFileDriver;
        use bolt_core_spi::BoltError;

        let dir = tempfile::tempdir().unwrap();
        #[cfg(windows)]
        let dir_handle = {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
            std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
                .open(dir.path())
                .unwrap()
        };
        #[cfg(not(windows))]
        let dir_handle = std::fs::File::open(dir.path()).unwrap();

        let err = GdsFile::from_file(
            dir_handle,
            dir.path(),
            CuFileDriver::buffered_fallback(),
            false,
        )
        .unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(_)),
            "expected InvalidArgument for directory handle, got {err:?}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn read_range_to_vram_reuses_staging_pool_and_handles_multi_chunk() {
        use super::{
            GdsDirectStorage, MAX_STAGING_CHUNK_BYTES, MAX_STAGING_POOL_BUFFERS,
            MAX_STAGING_POOL_BYTES,
        };
        use crate::driver::CuFileDriver;
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};

        let dir = tempfile::tempdir().unwrap();
        let small = dir.path().join("small.bin");
        let small_data = b"single-hop-small-read-payload";
        std::fs::write(&small, small_data).unwrap();

        let driver = CuFileDriver::open();
        let store = GdsDirectStorage::new(driver).with_allowed_root(dir.path());
        let ctx = DeviceContext::new(DeviceId(0), 16 * 1024 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, small_data.len()).unwrap();

        // Small read (<= 4 MiB) completes via the fused single blocking hop and pools its buffer.
        let n1 = store
            .read_range_to_vram("small.bin", 0, small_data.len(), dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n1, small_data.len());
        assert_eq!(dst.copy_to_vec().as_slice(), small_data);

        let (pooled_count, pooled_ptr, pooled_cap) = {
            let pool = store.staging_pool.lock().unwrap();
            assert_eq!(pool.buffers.len(), 1);
            assert_eq!(pool.total_bytes, pool.buffers[0].capacity());
            (
                pool.buffers.len(),
                pool.buffers[0].as_ptr(),
                pool.buffers[0].capacity(),
            )
        };
        assert_eq!(pooled_count, 1);

        // Second identical small read reuses the exact same pooled allocation.
        let n2 = store
            .read_range_to_vram("small.bin", 0, small_data.len(), dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n2, small_data.len());
        assert_eq!(dst.copy_to_vec().as_slice(), small_data);
        {
            let pool = store.staging_pool.lock().unwrap();
            assert_eq!(pool.buffers.len(), 1);
            assert_eq!(pool.buffers[0].as_ptr(), pooled_ptr);
            assert_eq!(pool.buffers[0].capacity(), pooled_cap);
        }

        // Multi-chunk read (> 4 MiB) succeeds across the fused first chunk and follow-up chunk.
        let multi_len = MAX_STAGING_CHUNK_BYTES + 128;
        let multi_path = dir.path().join("multi.bin");
        let multi_data: Vec<u8> = (0..multi_len).map(|i| (i % 251) as u8).collect();
        std::fs::write(&multi_path, &multi_data).unwrap();
        let mut big_dst = GpuVec::<u8>::zeros(&ctx, multi_len).unwrap();
        let n_big = store
            .read_range_to_vram("multi.bin", 0, multi_len, big_dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n_big, multi_len);
        assert_eq!(big_dst.copy_to_vec(), multi_data);
        {
            let pool = store.staging_pool.lock().unwrap();
            assert_eq!(pool.buffers.len(), 1);
            assert!(pool.total_bytes <= MAX_STAGING_POOL_BYTES);
        }

        // Pool strictly enforces buffer-count and total-byte bounds.
        {
            let mut pool = store.staging_pool.lock().unwrap();
            pool.buffers.clear();
            pool.total_bytes = 0;
            for _ in 0..(MAX_STAGING_POOL_BUFFERS + 4) {
                pool.checkin(Vec::with_capacity(MAX_STAGING_CHUNK_BYTES));
            }
            assert!(pool.buffers.len() <= MAX_STAGING_POOL_BUFFERS);
            assert!(pool.total_bytes <= MAX_STAGING_POOL_BYTES);
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn staging_buffer_pool_alternating_3mib_4mib_retains_4mib_without_thrashing() {
        use super::{StagingBufferPool, MAX_STAGING_CHUNK_BYTES};

        const THREE_MIB: usize = 3 * 1024 * 1024;
        const FOUR_MIB: usize = MAX_STAGING_CHUNK_BYTES;

        let mut pool = StagingBufferPool::default();

        // Prime pool with a 3 MiB buffer.
        let b3 = pool.checkout(THREE_MIB);
        assert_eq!(b3.len(), THREE_MIB);
        assert_eq!(b3.capacity(), THREE_MIB);
        pool.checkin(b3);
        assert_eq!(pool.buffers.len(), 1);
        assert_eq!(pool.total_bytes, THREE_MIB);

        // Next 4 MiB checkout must drop the undersized 3 MiB buffer rather than doubling it to 6 MiB,
        // returning an exact 4 MiB buffer that `checkin` retains.
        let b4 = pool.checkout(FOUR_MIB);
        assert_eq!(b4.len(), FOUR_MIB);
        assert_eq!(b4.capacity(), FOUR_MIB);
        let retained_ptr = b4.as_ptr();
        pool.checkin(b4);
        assert_eq!(pool.buffers.len(), 1);
        assert_eq!(pool.total_bytes, FOUR_MIB);
        assert_eq!(pool.buffers[0].as_ptr(), retained_ptr);

        // Alternating 3 MiB and 4 MiB checkouts/checkins must reuse the exact same 4 MiB allocation
        // without truncating or re-zeroing its initialized length.
        for _ in 0..8 {
            let mut cur3 = pool.checkout(THREE_MIB);
            assert!(cur3.len() >= THREE_MIB);
            assert_eq!(cur3.len(), FOUR_MIB);
            assert_eq!(cur3.capacity(), FOUR_MIB);
            assert_eq!(cur3.as_ptr(), retained_ptr);
            cur3[FOUR_MIB - 1] = 0xA5;
            pool.checkin(cur3);
            assert_eq!(pool.buffers.len(), 1);
            assert_eq!(pool.total_bytes, FOUR_MIB);

            let cur4 = pool.checkout(FOUR_MIB);
            assert_eq!(cur4.len(), FOUR_MIB);
            assert_eq!(cur4.capacity(), FOUR_MIB);
            assert_eq!(cur4.as_ptr(), retained_ptr);
            assert_eq!(
                cur4[FOUR_MIB - 1],
                0xA5,
                "initialized bytes must not be cleared"
            );
            pool.checkin(cur4);
            assert_eq!(pool.buffers.len(), 1);
            assert_eq!(pool.total_bytes, FOUR_MIB);
        }

        // Growing a buffer with spare capacity zero-fills only the newly exposed tail.
        let mut small = Vec::with_capacity(4096);
        small.resize(1024, 0x5Au8);
        pool.checkin(small);
        let grown = pool.checkout(2048);
        assert_eq!(grown.len(), 2048);
        assert!(grown[..1024].iter().all(|&b| b == 0x5A));
        assert!(grown[1024..].iter().all(|&b| b == 0));
    }

    #[cfg(all(windows, feature = "cuda-stub"))]
    #[test]
    fn windows_file_stamp_tracks_metadata_ext_and_rejects_reparse_points() {
        use super::{
            open_regular_file_with_meta, CachedGdsFile, FileStamp, GdsFile, OpenFileCache,
        };
        use crate::driver::CuFileDriver;
        use bolt_core_spi::BoltError;
        use std::os::windows::fs::MetadataExt;
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("stamp.bin");
        std::fs::write(&path, b"hello world").unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        let stamp = FileStamp::from_metadata(&meta);
        assert_eq!(stamp.file_size, meta.file_size());
        assert_eq!(stamp.creation_time, meta.creation_time());
        assert_eq!(stamp.last_write_time, meta.last_write_time());
        assert_eq!(stamp.file_attributes, meta.file_attributes());

        let gds = Arc::new(GdsFile::open(&path, CuFileDriver::buffered_fallback()).unwrap());
        let mut cache = OpenFileCache::default();
        cache.insert(path.clone(), CachedGdsFile::new(gds, stamp));

        let mut perms = meta.permissions();
        perms.set_readonly(true);
        std::fs::set_permissions(&path, perms).unwrap();
        let ro_meta = std::fs::metadata(&path).unwrap();
        let ro_stamp = FileStamp::from_metadata(&ro_meta);
        assert_ne!(ro_stamp.file_attributes, stamp.file_attributes);
        assert!(
            cache.get_if_fresh(&path, ro_stamp).is_none(),
            "attribute change must invalidate cached Windows FileStamp"
        );
        let mut restore = ro_meta.permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        restore.set_readonly(false);
        let _ = std::fs::set_permissions(&path, restore);

        // Verify reparse points (file symlinks) are rejected on the opened handle when permitted.
        let link = dir.path().join("link.bin");
        if std::os::windows::fs::symlink_file(&path, &link).is_ok() {
            let err = open_regular_file_with_meta(&link, &ro_meta).unwrap_err();
            assert!(
                matches!(err, BoltError::SecurityViolation(_)),
                "expected SecurityViolation for Windows reparse point, got {err:?}"
            );
        }
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn staging_buffer_returned_on_mid_chunk_error_and_cancellation() {
        use super::{GdsDirectStorage, MAX_STAGING_CHUNK_BYTES};
        use crate::driver::{CuFileBackend, CuFileDriver, CuFileDriverKind};
        use bolt_core_spi::{DeviceContext, DeviceId, DirectStorageSpi, GpuVec};
        use std::fs::File;
        use std::future::Future;
        use std::io;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Condvar, Mutex};

        #[derive(Debug)]
        struct FailSecondChunkBackend {
            calls: AtomicUsize,
        }
        impl CuFileBackend for FailSecondChunkBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }
            fn read_at(&self, _file: &File, _offset: u64, dst: &mut [u8]) -> io::Result<usize> {
                if self.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    dst.fill(0x11);
                    Ok(dst.len())
                } else {
                    Err(io::Error::other("simulated mid-chunk error"))
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("multi.bin");
        let total = MAX_STAGING_CHUNK_BYTES + 4096;
        std::fs::File::create(&path)
            .unwrap()
            .set_len(total as u64)
            .unwrap();

        let store = GdsDirectStorage::new(CuFileDriver::with_backend(Arc::new(
            FailSecondChunkBackend {
                calls: AtomicUsize::new(0),
            },
        )));
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90");
        let mut dst = GpuVec::<u8>::zeros(&ctx, total).unwrap();
        let err = store
            .read_range_to_vram(&path.to_string_lossy(), 0, total, dst.view_mut())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("simulated mid-chunk error"));
        assert_eq!(
            store.staging_pool.lock().unwrap().buffers.len(),
            1,
            "mid-chunk error must return staging buffer to pool"
        );

        // Now verify dropping the future mid-await returns the buffer once the blocking read ends.
        #[derive(Debug)]
        struct GateBackend {
            state: Arc<(Mutex<(bool, bool)>, Condvar)>,
        }
        impl CuFileBackend for GateBackend {
            fn kind(&self) -> CuFileDriverKind {
                CuFileDriverKind::BufferedHostFallback
            }
            fn read_at(&self, _file: &File, _offset: u64, dst: &mut [u8]) -> io::Result<usize> {
                let (lock, cv) = &*self.state;
                let mut guard = lock.lock().unwrap();
                guard.0 = true;
                cv.notify_all();
                while !guard.1 {
                    guard = cv.wait(guard).unwrap();
                }
                dst.fill(0x22);
                Ok(dst.len())
            }
        }

        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let cancel_store =
            GdsDirectStorage::new(CuFileDriver::with_backend(Arc::new(GateBackend {
                state: Arc::clone(&gate),
            })));
        let mut small_dst = GpuVec::<u8>::zeros(&ctx, 4096).unwrap();
        let path_str = path.to_string_lossy();
        let fut = cancel_store.read_range_to_vram(&path_str, 0, 4096, small_dst.view_mut());
        let mut fut = Box::pin(fut);
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(waker);
        assert!(fut.as_mut().poll(&mut cx).is_pending());

        // Wait until the blocking read has checked out a buffer and entered `read_at`.
        {
            let (lock, cv) = &*gate;
            let mut guard = lock.lock().unwrap();
            while !guard.0 {
                guard = cv.wait(guard).unwrap();
            }
            assert_eq!(cancel_store.staging_pool.lock().unwrap().buffers.len(), 0);
            drop(fut); // cancel mid-await
            guard.1 = true;
            cv.notify_all();
        }
        drop(small_dst);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while cancel_store.staging_pool.lock().unwrap().buffers.is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "cancelled read must return staging buffer to pool"
            );
            std::thread::yield_now();
        }
        assert_eq!(cancel_store.staging_pool.lock().unwrap().buffers.len(), 1);
    }

    mod proptests {
        use super::super::percent_decode;
        use super::parse_local_uri;
        use bolt_core_spi::BoltError;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn percent_decode_and_parse_local_uri_never_panic(s in ".*") {
                let _ = percent_decode(&s);
                let _ = parse_local_uri(&s, None);
            }

            #[test]
            fn parse_local_uri_rejects_percent_encoded_nul(
                prefix in "[a-zA-Z0-9_]{0,12}",
                suffix in "[a-zA-Z0-9_]{0,12}",
            ) {
                let uri = format!("file:///{prefix}%00{suffix}");
                prop_assert!(parse_local_uri(&uri, None).is_err());
                let pct = format!("{prefix}%00{suffix}");
                prop_assert!(percent_decode(&pct).is_err());
            }

            #[test]
            fn parse_local_uri_rejects_dot_dot_traversal(
                prefix in "[a-zA-Z0-9_]{1,8}",
                suffix in "[a-zA-Z0-9_]{1,8}",
                encoded in any::<bool>(),
            ) {
                let seg = if encoded { "%2e%2e" } else { ".." };
                let uri = format!("file:///{prefix}/{seg}/{suffix}");
                let err = parse_local_uri(&uri, None).unwrap_err();
                prop_assert!(matches!(err, BoltError::SecurityViolation(_)));
            }
        }
    }

    #[test]
    fn read_ranges_coalesced_merges_nearby_spans_and_preserves_order() {
        use super::*;
        use crate::driver::{BufferedHostBackend, CuFileBackend, CuFileDriverKind};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct CountingBackend {
            inner: BufferedHostBackend,
            calls: AtomicUsize,
        }
        impl CuFileBackend for CountingBackend {
            fn kind(&self) -> CuFileDriverKind {
                self.inner.kind()
            }
            fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.inner.read_at(file, offset, dst)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("coalesce.bin");
        let data: Vec<u8> = (0u32..16_384).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();

        let backend = Arc::new(CountingBackend {
            inner: BufferedHostBackend,
            calls: AtomicUsize::new(0),
        });
        let driver = CuFileDriver::with_backend(backend.clone());
        let file = GdsFile::open(&path, driver).unwrap();

        assert!(file.read_ranges_coalesced(&[], 64).unwrap().is_empty());

        // Unsorted ranges: [200..250], [10..60], [65..100], overlapping [50..80], far [10_000..10_064], EOF [16_370..16_400]
        let ranges = [
            GdsReadRange {
                offset: 200,
                len: 50,
            },
            GdsReadRange {
                offset: 10,
                len: 50,
            },
            GdsReadRange {
                offset: 65,
                len: 35,
            },
            GdsReadRange {
                offset: 50,
                len: 30,
            },
            GdsReadRange {
                offset: 10_000,
                len: 64,
            },
            GdsReadRange {
                offset: 16_370,
                len: 30,
            },
        ];
        // With gap=16: [10..100] coalesces (gap 5), [200..250] separate, [10_000..10_064] separate,
        // [16_370..16_400] clamped to file_len [16_370..16_384] (no extra Ok(0) read) => 4 backend calls.
        let out = file.read_ranges_coalesced(&ranges, 16).unwrap();
        assert_eq!(out.len(), ranges.len());
        assert_eq!(out[0], data[200..250]);
        assert_eq!(out[1], data[10..60]);
        assert_eq!(out[2], data[65..100]);
        assert_eq!(out[3], data[50..80]);
        assert_eq!(out[4], data[10_000..10_064]);
        assert_eq!(out[5], data[16_370..16_384]);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 4);

        // With gap=200: [10..250] coalesces into 1 read => 3 backend calls total.
        backend.calls.store(0, Ordering::Relaxed);
        let out2 = file.read_ranges_coalesced(&ranges, 200).unwrap();
        assert_eq!(out2, out);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 3);

        // Aligned file rejects unaligned ranges.
        let aligned = GdsFile::open_aligned(&path, CuFileDriver::buffered_fallback()).unwrap();
        assert!(aligned
            .read_ranges_coalesced(
                &[GdsReadRange {
                    offset: 1,
                    len: 4096
                }],
                0
            )
            .is_err());
        assert!(aligned
            .read_ranges_coalesced(
                &[GdsReadRange {
                    offset: 0,
                    len: 100
                }],
                0
            )
            .is_err());
    }

    #[cfg(feature = "cuda-stub")]
    #[tokio::test]
    async fn aligned_read_stops_after_short_eof_and_continues_split_page_reads() {
        use super::*;
        use crate::driver::{BufferedHostBackend, CuFileBackend, CuFileDriverKind};
        use bolt_core_spi::{DeviceContext, DeviceId, GpuVec, StreamPriority};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct StrictAlignedBackend {
            inner: BufferedHostBackend,
            max_chunk: usize,
            calls: AtomicUsize,
        }
        impl CuFileBackend for StrictAlignedBackend {
            fn kind(&self) -> CuFileDriverKind {
                self.inner.kind()
            }
            fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
                if offset % GDS_PAGE_SIZE != 0 || (dst.len() as u64) % GDS_PAGE_SIZE != 0 {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        format!("unaligned read: offset={offset}, len={}", dst.len()),
                    ));
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                let limit = dst.len().min(self.max_chunk);
                self.inner.read_at(file, offset, &mut dst[..limit])
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let short_path = dir.path().join("short.bin");
        let short_data = b"0123456789";
        std::fs::write(&short_path, short_data).unwrap();

        let backend = Arc::new(StrictAlignedBackend {
            inner: BufferedHostBackend,
            max_chunk: usize::MAX,
            calls: AtomicUsize::new(0),
        });
        let driver = CuFileDriver::with_backend(backend.clone());
        let file = GdsFile::open_aligned(&short_path, driver.clone()).unwrap();
        let ctx = DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90");
        let stream = ctx.create_stream(StreamPriority::Normal);

        let mut dst = GpuVec::<u8>::zeros(&ctx, GDS_PAGE_SIZE as usize).unwrap();
        let n = gds_read_async(&file, 0, dst.view_mut(), &stream)
            .unwrap()
            .try_wait()
            .unwrap();
        assert_eq!(n, 10);
        assert_eq!(&dst.copy_to_vec()[..10], short_data);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);

        let out = file
            .read_ranges_coalesced(
                &[GdsReadRange {
                    offset: 0,
                    len: GDS_PAGE_SIZE as usize,
                }],
                0,
            )
            .unwrap();
        assert_eq!(out, vec![short_data.to_vec()]);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 2);

        let store = GdsDirectStorage::with_alignment(driver, true).with_allowed_root(dir.path());
        let n_vram = store
            .read_range_to_vram("short.bin", 0, GDS_PAGE_SIZE as usize, dst.view_mut())
            .await
            .unwrap();
        assert_eq!(n_vram, 10);
        assert_eq!(&dst.copy_to_vec()[..10], short_data);
        assert_eq!(backend.calls.load(Ordering::Relaxed), 3);

        let split_path = dir.path().join("two_pages.bin");
        let split_data: Vec<u8> = (0..(2 * GDS_PAGE_SIZE as usize))
            .map(|i| (i % 251) as u8)
            .collect();
        std::fs::write(&split_path, &split_data).unwrap();

        let split_backend = Arc::new(StrictAlignedBackend {
            inner: BufferedHostBackend,
            max_chunk: GDS_PAGE_SIZE as usize,
            calls: AtomicUsize::new(0),
        });
        let split_driver = CuFileDriver::with_backend(split_backend.clone());
        let split_file = GdsFile::open_aligned(&split_path, split_driver).unwrap();
        let mut split_dst = GpuVec::<u8>::zeros(&ctx, split_data.len()).unwrap();
        let n_split = gds_read_async(&split_file, 0, split_dst.view_mut(), &stream)
            .unwrap()
            .try_wait()
            .unwrap();
        assert_eq!(n_split, split_data.len());
        assert_eq!(split_dst.copy_to_vec(), split_data);
        assert_eq!(split_backend.calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn read_ranges_coalesced_ignores_zero_length_ranges() {
        use super::*;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("zero_len.bin");
        let mut data = vec![0u8; 4_000_064];
        for (i, b) in data[4_000_000..].iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        std::fs::write(&path, &data).unwrap();

        let driver = CuFileDriver::buffered_fallback();
        let file = GdsFile::open(&path, driver.clone()).unwrap();
        let out = file
            .read_ranges_coalesced(
                &[
                    GdsReadRange { offset: 0, len: 0 },
                    GdsReadRange {
                        offset: 2_000_000,
                        len: 0,
                    },
                    GdsReadRange {
                        offset: 4_000_000,
                        len: 64,
                    },
                ],
                2_000_000,
            )
            .unwrap();

        assert_eq!(driver.read_count(), 1);
        assert_eq!(driver.bytes_read(), 64);
        assert!(out[0].is_empty());
        assert!(out[1].is_empty());
        assert_eq!(out[2], data[4_000_000..4_000_064]);
    }

    #[test]
    fn read_ranges_coalesced_bounds_staging_and_coalesces_contained_ranges() {
        use super::*;
        use crate::driver::{BufferedHostBackend, CuFileBackend, CuFileDriverKind};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Debug)]
        struct TrackingBackend {
            inner: BufferedHostBackend,
            max_dst_len: AtomicUsize,
        }
        impl CuFileBackend for TrackingBackend {
            fn kind(&self) -> CuFileDriverKind {
                self.inner.kind()
            }
            fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<usize> {
                self.max_dst_len.fetch_max(dst.len(), Ordering::Relaxed);
                self.inner.read_at(file, offset, dst)
            }
        }

        let dir = tempfile::tempdir().unwrap();

        // (a) Oversized request on a 16-byte file clamps to file_len and bounds dst.len().
        let tiny_path = dir.path().join("tiny.bin");
        let tiny_data: Vec<u8> = (0u8..16).collect();
        std::fs::write(&tiny_path, &tiny_data).unwrap();

        let tiny_backend = Arc::new(TrackingBackend {
            inner: BufferedHostBackend,
            max_dst_len: AtomicUsize::new(0),
        });
        let tiny_driver = CuFileDriver::with_backend(tiny_backend.clone());
        let tiny_file = GdsFile::open(&tiny_path, tiny_driver).unwrap();
        let tiny_out = tiny_file
            .read_ranges_coalesced(
                &[GdsReadRange {
                    offset: 0,
                    len: 256 * 1024 * 1024,
                }],
                0,
            )
            .unwrap();
        assert_eq!(tiny_out, vec![tiny_data]);
        assert!(tiny_backend.max_dst_len.load(Ordering::Relaxed) <= MAX_STAGING_CHUNK_BYTES);

        // (b) 5 MiB range with contained 4 KiB range streams in <= 4 MiB chunks without re-reading.
        const FIVE_MIB: usize = 5 * 1024 * 1024;
        let big_path = dir.path().join("five_mib.bin");
        let big_data: Vec<u8> = (0..FIVE_MIB).map(|i| (i % 251) as u8).collect();
        std::fs::write(&big_path, &big_data).unwrap();

        let big_backend = Arc::new(TrackingBackend {
            inner: BufferedHostBackend,
            max_dst_len: AtomicUsize::new(0),
        });
        let big_driver = CuFileDriver::with_backend(big_backend.clone());
        let big_file = GdsFile::open(&big_path, big_driver.clone()).unwrap();
        let big_out = big_file
            .read_ranges_coalesced(
                &[
                    GdsReadRange {
                        offset: 0,
                        len: FIVE_MIB,
                    },
                    GdsReadRange {
                        offset: 4096,
                        len: 4096,
                    },
                ],
                0,
            )
            .unwrap();
        assert_eq!(big_driver.bytes_read(), FIVE_MIB as u64);
        assert!(big_backend.max_dst_len.load(Ordering::Relaxed) <= MAX_STAGING_CHUNK_BYTES);
        assert_eq!(big_out[0], big_data);
        assert_eq!(big_out[1], big_data[4096..8192]);
    }

    #[test]
    fn windows_reserved_device_name_helper_matches_dos_stems() {
        use std::path::Path;
        for name in [
            "CON",
            "con",
            "PRN",
            "AUX",
            "NUL",
            "NUL.parquet",
            "con.",
            "nul   ",
            "aux .parquet",
            "COM1",
            "com9.txt",
            "LPT1",
            "lpt9.",
            "CON:stream",
            "CONIN$",
            "conout$.parquet",
            "CLOCK$",
            "COM\u{00B9}",
            "com\u{00B2}.bin",
            "LPT\u{00B3}.parquet",
        ] {
            assert!(
                super::is_windows_reserved_device_name(name),
                "expected reserved DOS device name: {name}"
            );
        }
        for safe in [
            "COM0",
            "LPT0",
            "COM10",
            "CONSOLE",
            "NULL",
            "AUXILIARY",
            ".nul",
            "my_nul.parquet",
            "part-0.parquet",
        ] {
            assert!(
                !super::is_windows_reserved_device_name(safe),
                "unexpectedly rejected normal filename: {safe}"
            );
        }
        assert!(super::has_windows_reserved_device_name(Path::new(
            "data/NUL.parquet"
        )));
        assert!(super::has_windows_reserved_device_name(Path::new(
            "data/con./part.parquet"
        )));
        assert!(!super::has_windows_reserved_device_name(Path::new(
            "data/normal/part.parquet"
        )));
        #[cfg(windows)]
        {
            for uri in [
                "file:///C:/data/NUL.parquet",
                "file:///C:/data/con.",
                r"C:\data\COM1.parquet",
                r"C:\data\lpt9 .bin",
                "file:///C:/data/CONIN$",
                "file:///C:/data/COM%C2%B9.parquet",
                r"C:\data\part.parquet:secret",
                r"C:\data\part.parquet::$DATA",
                "file:///C:/data/part.parquet%3Asecret",
            ] {
                assert!(
                    matches!(
                        super::extract_local_path(uri),
                        Err(super::BoltError::InvalidArgument(_))
                    ),
                    "expected InvalidArgument for reserved Windows URI: {uri}"
                );
            }
            assert!(super::extract_local_path("file:///C:/data/part.parquet").is_ok());
        }
    }

    #[cfg(all(windows, feature = "cuda-stub"))]
    #[test]
    fn parse_local_uri_rejects_windows_ntfs_ads_inside_allowed_root() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("f.bin");
        std::fs::write(&target, b"MAIN").unwrap();
        let ads = format!("{}:secret", target.display());
        std::fs::write(&ads, b"ADS!").unwrap();

        assert!(matches!(
            parse_local_uri(&ads, Some(dir.path())),
            Err(super::BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            parse_local_uri("f.bin:secret", Some(dir.path())),
            Err(super::BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            parse_local_uri("f.bin::$DATA", Some(dir.path())),
            Err(super::BoltError::InvalidArgument(_))
        ));
        assert!(parse_local_uri("f.bin", Some(dir.path())).is_ok());
    }
}
