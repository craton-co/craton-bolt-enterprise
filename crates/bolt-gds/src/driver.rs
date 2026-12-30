// SPDX-License-Identifier: BUSL-1.1

//! Runtime `libcufile` driver probe, pluggable [`CuFileBackend`] seam, and DMA transfer telemetry.

use std::fmt;
use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Active backend selected by [`CuFileDriver::open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CuFileDriverKind {
    /// NVIDIA GPUDirect Storage (`libcufile.so`) detected at runtime.
    CuFileGds,
    /// Portable buffered host-file fallback (used under `cuda-stub` or when
    /// `libcufile.so` / `nvidia-fs` is unavailable).
    BufferedHostFallback,
}

/// Pluggable storage read backend seam for [`CuFileDriver`].
///
/// The default [`BufferedHostBackend`] performs positional host OS reads (`pread` / `seek_read`).
/// Once a native `libcufile.so` FFI backend is implemented, it can be wired via
/// [`CuFileDriver::with_backend`] without changing [`crate::GdsDirectStorage`] callers.
pub trait CuFileBackend: Send + Sync + fmt::Debug {
    /// Driver kind reported by [`CuFileDriver::kind`].
    fn kind(&self) -> CuFileDriverKind;

    /// Perform a positional read from `file` at `offset` into `dst`.
    fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize>;
}

/// Portable buffered host-file backend using positional OS reads (`pread` / `seek_read`).
#[derive(Debug, Default)]
pub struct BufferedHostBackend;

impl CuFileBackend for BufferedHostBackend {
    fn kind(&self) -> CuFileDriverKind {
        CuFileDriverKind::BufferedHostFallback
    }

    fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            file.read_at(dst, offset)
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            file.seek_read(dst, offset)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (file, offset, dst);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "positional file reads are only supported on Unix and Windows",
            ))
        }
    }
}

/// Handle to the GDS driver backend tracking cumulative DMA read statistics.
///
/// # Examples
///
/// ```
/// use bolt_gds::{CuFileDriver, CuFileDriverKind};
///
/// let driver = CuFileDriver::open();
/// assert_eq!(driver.kind(), CuFileDriverKind::BufferedHostFallback);
/// driver.record_read(4096);
/// assert_eq!(driver.read_count(), 1);
/// assert_eq!(driver.bytes_read(), 4096);
/// ```
#[derive(Debug)]
pub struct CuFileDriver {
    backend: Arc<dyn CuFileBackend>,
    read_ops: AtomicU64,
    bytes_read: AtomicU64,
}

impl CuFileDriver {
    /// Initialize the GDS driver backend.
    ///
    /// Always selects [`BufferedHostBackend`] until native `libcufile.so` FFI (`cuFileReadAsync`)
    /// is implemented and wired via [`Self::with_backend`].
    pub fn open() -> Arc<Self> {
        // shortcut: cuFile FFI (`cuFileReadAsync`) is not linked yet, so always select
        // `BufferedHostBackend` rather than misreporting `CuFileGds` while doing host reads.
        let driver = Self::with_backend(Arc::new(BufferedHostBackend));
        tracing::info!(driver_kind = ?driver.kind(), "initialized bolt-gds cuFile driver");
        driver
    }

    /// Explicitly construct a buffered host fallback driver (useful in tests).
    pub fn buffered_fallback() -> Arc<Self> {
        Self::with_backend(Arc::new(BufferedHostBackend))
    }

    /// Construct a [`CuFileDriver`] backed by a custom [`CuFileBackend`] (e.g., native
    /// `libcufile.so` FFI or a test double) without changing [`crate::GdsDirectStorage`] callers.
    pub fn with_backend(backend: Arc<dyn CuFileBackend>) -> Arc<Self> {
        Arc::new(Self {
            backend,
            read_ops: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
        })
    }

    pub fn kind(&self) -> CuFileDriverKind {
        self.backend.kind()
    }

    pub fn backend(&self) -> &Arc<dyn CuFileBackend> {
        &self.backend
    }

    pub(crate) fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
        self.backend.read_at(file, offset, dst)
    }

    pub fn record_read(&self, bytes: usize) {
        self.read_ops.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    /// Cumulative number of recorded read operations.
    ///
    /// Reads an independent `Relaxed` atomic; paired with [`Self::bytes_read`], values sampled
    /// concurrently with [`Self::record_read`] are an approximate snapshot.
    pub fn read_count(&self) -> u64 {
        self.read_ops.load(Ordering::Relaxed)
    }

    /// Cumulative number of recorded bytes read.
    ///
    /// Reads an independent `Relaxed` atomic; paired with [`Self::read_count`], values sampled
    /// concurrently with [`Self::record_read`] are an approximate snapshot.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct CountingBackend {
        inner: BufferedHostBackend,
        calls: AtomicU64,
    }

    impl CuFileBackend for CountingBackend {
        fn kind(&self) -> CuFileDriverKind {
            CuFileDriverKind::CuFileGds
        }

        fn read_at(&self, file: &File, offset: u64, dst: &mut [u8]) -> io::Result<usize> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.read_at(file, offset, dst)
        }
    }

    #[test]
    fn custom_cufile_backend_seam_dispatches_reads() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("seam.bin");
        std::fs::write(&path, b"hello-cufile").unwrap();

        let backend = Arc::new(CountingBackend {
            inner: BufferedHostBackend,
            calls: AtomicU64::new(0),
        });
        let driver = CuFileDriver::with_backend(Arc::clone(&backend) as Arc<dyn CuFileBackend>);
        assert_eq!(driver.kind(), CuFileDriverKind::CuFileGds);

        let file = File::open(&path).unwrap();
        let mut buf = [0u8; 5];
        let n = driver.backend().read_at(&file, 6, &mut buf).unwrap();
        assert_eq!(n, 5);
        assert_eq!(&buf, b"cufil");
        assert_eq!(backend.calls.load(Ordering::Relaxed), 1);
    }
}
