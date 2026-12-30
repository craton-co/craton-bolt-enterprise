// SPDX-License-Identifier: BUSL-1.1

//! Low-level slab and standalone file I/O helpers (buffered and optional Linux `O_DIRECT`).

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

use bolt_core_spi::{BoltError, BoltResult};

/// Sector alignment used for small blocks packed into NVMe slab files.
pub(crate) const SLAB_SECTOR_ALIGNMENT: usize = 4096;
/// Length of the little-endian payload length prefix preceding every framed spill block.
pub(crate) const HEADER_LEN: usize = 8;
/// Length of the little-endian Castagnoli CRC32C trailer on unencrypted spill blocks.
pub(crate) const PLAIN_TRAILER_LEN: usize = 4;

pub(crate) enum NvmePayload<'a> {
    Encrypted(Vec<u8>),
    Plain { data: &'a [u8], checksum: u32 },
}

/// 4 KiB-aligned page used to construct zero-`unsafe` `O_DIRECT` bounce buffers.
#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
#[repr(C, align(4096))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct AlignedPage(pub(crate) [u8; SLAB_SECTOR_ALIGNMENT]);

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
const IO_CHUNK_PAGES: usize = 64;

/// Zero-`unsafe`, 4 KiB-aligned bounce buffer for standalone `O_DIRECT` spill I/O.
#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
pub(crate) struct AlignedDirectBuffer {
    pub(crate) pages: Vec<AlignedPage>,
}

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
impl AlignedDirectBuffer {
    #[cfg(test)]
    pub(crate) fn new_zeroed(min_bytes: usize) -> io::Result<Self> {
        let pages_needed = min_bytes
            .checked_add(SLAB_SECTOR_ALIGNMENT - 1)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "aligned buffer overflow")
            })?
            / SLAB_SECTOR_ALIGNMENT;
        Ok(Self {
            pages: vec![AlignedPage([0u8; SLAB_SECTOR_ALIGNMENT]); pages_needed],
        })
    }

    #[cfg(test)]
    pub(crate) fn page_count(&self) -> usize {
        self.pages.len()
    }

    #[cfg(test)]
    pub(crate) fn byte_len(&self) -> usize {
        self.pages.len() * SLAB_SECTOR_ALIGNMENT
    }

    #[cfg(test)]
    pub(crate) fn is_page_aligned(&self) -> bool {
        self.pages
            .iter()
            .all(|p| (p.0.as_ptr() as usize) % SLAB_SECTOR_ALIGNMENT == 0)
    }

    #[cfg(test)]
    pub(crate) fn write_at(&mut self, mut offset: usize, mut src: &[u8]) {
        debug_assert!(offset.saturating_add(src.len()) <= self.byte_len());
        while !src.is_empty() {
            let page_idx = offset / SLAB_SECTOR_ALIGNMENT;
            let page_off = offset % SLAB_SECTOR_ALIGNMENT;
            let avail = SLAB_SECTOR_ALIGNMENT - page_off;
            let n = src.len().min(avail);
            self.pages[page_idx].0[page_off..page_off + n].copy_from_slice(&src[..n]);
            offset += n;
            src = &src[n..];
        }
    }

    #[cfg(test)]
    pub(crate) fn copy_out(&self, mut offset: usize, mut dst: &mut [u8]) {
        debug_assert!(offset.saturating_add(dst.len()) <= self.byte_len());
        while !dst.is_empty() {
            let page_idx = offset / SLAB_SECTOR_ALIGNMENT;
            let page_off = offset % SLAB_SECTOR_ALIGNMENT;
            let avail = SLAB_SECTOR_ALIGNMENT - page_off;
            let n = dst.len().min(avail);
            dst[..n].copy_from_slice(&self.pages[page_idx].0[page_off..page_off + n]);
            offset += n;
            dst = &mut dst[n..];
        }
    }
}

/// Write a 4 KiB-aligned `O_DIRECT` buffer without retrying on a non-sector-aligned
/// offset (which would trigger a spurious `EINVAL` and permanently disable `O_DIRECT`).
#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
fn write_aligned_bytes(writer: &mut impl Write, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        match writer.write(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole aligned buffer",
                ));
            }
            Ok(n) => {
                if n < buf.len() && n % SLAB_SECTOR_ALIGNMENT != 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "unaligned short write on O_DIRECT spill buffer",
                    ));
                }
                buf = &buf[n..];
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
fn read_aligned_pages_at(
    file: &File,
    pages: &mut [AlignedPage],
    offset: u64,
    expected: usize,
    direct_io: bool,
) -> io::Result<usize> {
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(pages);
    let mut filled = 0usize;
    while filled < expected {
        let buf = &mut bytes[filled..];
        #[cfg(windows)]
        let res = std::os::windows::fs::FileExt::seek_read(file, buf, offset + filled as u64);
        #[cfg(unix)]
        let res = std::os::unix::fs::FileExt::read_at(file, buf, offset + filled as u64);
        match res {
            Ok(0) => break,
            Ok(n) => {
                filled += n;
                if direct_io && n % SLAB_SECTOR_ALIGNMENT != 0 {
                    // Concurrent truncation under O_DIRECT: stop before issuing an unaligned read (EINVAL).
                    break;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(filled)
}

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
pub(crate) fn write_framed_aligned(
    file: &mut File,
    payload: &NvmePayload<'_>,
    aligned_len: usize,
) -> io::Result<()> {
    write_framed_aligned_to(file, payload, aligned_len)
}

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
fn write_framed_aligned_to(
    writer: &mut impl Write,
    payload: &NvmePayload<'_>,
    aligned_len: usize,
) -> io::Result<()> {
    let total_payload = match payload {
        NvmePayload::Encrypted(ct) => ct.len(),
        NvmePayload::Plain { data, .. } => {
            data.len().checked_add(PLAIN_TRAILER_LEN).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill payload size overflow")
            })?
        }
    };
    let framed_len = HEADER_LEN
        .checked_add(total_payload)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "spill frame size overflow"))?;
    let buf_len = aligned_len.max(framed_len);
    let total_pages = buf_len
        .checked_add(SLAB_SECTOR_ALIGNMENT - 1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "aligned buffer overflow"))?
        / SLAB_SECTOR_ALIGNMENT;
    let chunk_cap_pages = total_pages.min(IO_CHUNK_PAGES);
    let mut buf = AlignedDirectBuffer {
        pages: vec![AlignedPage([0u8; SLAB_SECTOR_ALIGNMENT]); chunk_cap_pages],
    };

    let header = (total_payload as u64).to_le_bytes();
    let checksum_bytes;
    let segments: [&[u8]; 3] = match payload {
        NvmePayload::Encrypted(ct) => [&header, ct.as_slice(), &[]],
        NvmePayload::Plain { data, checksum } => {
            checksum_bytes = checksum.to_le_bytes();
            [&header, data, &checksum_bytes]
        }
    };
    let mut seg_idx = 0usize;
    let mut seg_off = 0usize;
    let mut pages_written = 0usize;

    while pages_written < total_pages {
        let n_pages = (total_pages - pages_written).min(chunk_cap_pages);
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut buf.pages[..n_pages]);
        let mut filled = 0usize;
        while filled < dst.len() && seg_idx < segments.len() {
            let seg = segments[seg_idx];
            if seg_off >= seg.len() {
                seg_idx += 1;
                seg_off = 0;
                continue;
            }
            let take = (dst.len() - filled).min(seg.len() - seg_off);
            dst[filled..filled + take].copy_from_slice(&seg[seg_off..seg_off + take]);
            filled += take;
            seg_off += take;
        }
        // First chunk is freshly zeroed; subsequent chunks must clear any stale tail bytes.
        if pages_written > 0 && filled < dst.len() {
            dst[filled..].fill(0);
        }
        write_aligned_bytes(writer, dst)?;
        pages_written += n_pages;
    }
    Ok(())
}

#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
pub(crate) fn read_framed_aligned(
    file: &File,
    offset: u64,
    max_slot_payload: u64,
    file_len: u64,
    dst: &mut Vec<u8>,
) -> BoltResult<()> {
    let header_end = offset
        .checked_add(HEADER_LEN as u64)
        .ok_or_else(|| BoltError::Internal("corrupted spill file offset".into()))?;
    if file_len < header_end {
        return Err(BoltError::Internal("corrupted spill file header".into()));
    }
    let avail_total = file_len - offset;
    let first_chunk_pages = avail_total
        .div_ceil(SLAB_SECTOR_ALIGNMENT as u64)
        .clamp(1, IO_CHUNK_PAGES as u64) as usize;
    let mut chunk_buf = vec![AlignedPage([0u8; SLAB_SECTOR_ALIGNMENT]); first_chunk_pages];
    let first_expected =
        avail_total.min((first_chunk_pages * SLAB_SECTOR_ALIGNMENT) as u64) as usize;
    let first_read = read_aligned_pages_at(file, &mut chunk_buf, offset, first_expected, true)?;
    if first_read < HEADER_LEN {
        return Err(BoltError::Internal("corrupted spill file header".into()));
    }

    let first_bytes: &[u8] = bytemuck::cast_slice(&chunk_buf);
    let header: [u8; HEADER_LEN] = first_bytes[..HEADER_LEN].try_into().expect("8-byte header");
    let payload_len_u64 = u64::from_le_bytes(header);
    if payload_len_u64 > max_slot_payload || payload_len_u64 > file_len - header_end {
        return Err(BoltError::Internal("truncated spill file payload".into()));
    }
    let payload_len = usize::try_from(payload_len_u64)
        .map_err(|_| BoltError::Internal("spill payload length overflow".into()))?;

    dst.clear();
    dst.resize(payload_len, 0);
    let first_payload_avail = first_read.saturating_sub(HEADER_LEN);
    let copied = payload_len.min(first_payload_avail);
    dst[..copied].copy_from_slice(&first_bytes[HEADER_LEN..HEADER_LEN + copied]);

    let mut remaining = payload_len - copied;
    if remaining == 0 {
        return Ok(());
    }
    if first_read < first_expected {
        return Err(BoltError::Internal("truncated spill file payload".into()));
    }

    let mut read_off = offset
        .checked_add((first_chunk_pages * SLAB_SECTOR_ALIGNMENT) as u64)
        .ok_or_else(|| BoltError::Internal("corrupted spill file offset".into()))?;
    let mut out_pos = copied;
    while remaining > 0 {
        let bytes_left = file_len.saturating_sub(read_off);
        if bytes_left == 0 {
            return Err(BoltError::Internal("truncated spill file payload".into()));
        }
        let chunk_pages = bytes_left
            .div_ceil(SLAB_SECTOR_ALIGNMENT as u64)
            .clamp(1, IO_CHUNK_PAGES as u64) as usize;
        let chunk_slice = &mut chunk_buf[..chunk_pages];
        let expected = bytes_left.min((chunk_pages * SLAB_SECTOR_ALIGNMENT) as u64) as usize;
        let n = read_aligned_pages_at(file, chunk_slice, read_off, expected, true)?;
        let take = remaining.min(n);
        if take == 0 {
            return Err(BoltError::Internal("truncated spill file payload".into()));
        }
        let chunk_bytes: &[u8] = bytemuck::cast_slice(chunk_slice);
        dst[out_pos..out_pos + take].copy_from_slice(&chunk_bytes[..take]);
        out_pos += take;
        remaining -= take;
        if remaining > 0 && n < expected {
            return Err(BoltError::Internal("truncated spill file payload".into()));
        }
        read_off = read_off
            .checked_add((chunk_pages * SLAB_SECTOR_ALIGNMENT) as u64)
            .ok_or_else(|| BoltError::Internal("corrupted spill file offset".into()))?;
    }
    Ok(())
}

/// Write a framed spill payload using buffered sequential I/O (used when `O_DIRECT` is disabled
/// or unsupported on the target filesystem).
pub(crate) fn write_framed_buffered(file: &mut File, payload: &NvmePayload<'_>) -> io::Result<()> {
    match payload {
        NvmePayload::Encrypted(ct) => {
            file.write_all(&(ct.len() as u64).to_le_bytes())?;
            file.write_all(ct)?;
        }
        NvmePayload::Plain { data, checksum } => {
            let total_payload = data.len().checked_add(PLAIN_TRAILER_LEN).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill payload size overflow")
            })?;
            file.write_all(&(total_payload as u64).to_le_bytes())?;
            file.write_all(data)?;
            file.write_all(&checksum.to_le_bytes())?;
        }
    }
    Ok(())
}

/// Coalesce a slab block header, payload, and optional checksum into a single positioned write
/// so shared slab file descriptors remain thread-safe while avoiding multiple syscalls.
pub(crate) fn write_slab_payload_coalesced(
    file: &File,
    offset: u64,
    payload: &NvmePayload<'_>,
) -> io::Result<u64> {
    let (total_payload, frame_len) = match payload {
        NvmePayload::Encrypted(ct) => {
            let total = ct.len();
            let frame = HEADER_LEN.checked_add(total).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill frame size overflow")
            })?;
            (total, frame)
        }
        NvmePayload::Plain { data, .. } => {
            let total = data.len().checked_add(PLAIN_TRAILER_LEN).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill payload size overflow")
            })?;
            let frame = HEADER_LEN.checked_add(total).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "spill frame size overflow")
            })?;
            (total, frame)
        }
    };
    let header = (total_payload as u64).to_le_bytes();
    if frame_len <= SLAB_SECTOR_ALIGNMENT {
        let mut stack_buf = [0u8; SLAB_SECTOR_ALIGNMENT];
        let dst = &mut stack_buf[..frame_len];
        dst[..HEADER_LEN].copy_from_slice(&header);
        match payload {
            NvmePayload::Encrypted(ct) => dst[HEADER_LEN..].copy_from_slice(ct),
            NvmePayload::Plain { data, checksum } => {
                dst[HEADER_LEN..HEADER_LEN + data.len()].copy_from_slice(data);
                dst[HEADER_LEN + data.len()..].copy_from_slice(&checksum.to_le_bytes());
            }
        }
        write_all_at(file, dst, offset)?;
    } else {
        let mut heap_buf = Vec::with_capacity(frame_len);
        heap_buf.extend_from_slice(&header);
        match payload {
            NvmePayload::Encrypted(ct) => heap_buf.extend_from_slice(ct),
            NvmePayload::Plain { data, checksum } => {
                heap_buf.extend_from_slice(data);
                heap_buf.extend_from_slice(&checksum.to_le_bytes());
            }
        }
        write_all_at(file, &heap_buf, offset)?;
    }
    Ok(frame_len as u64)
}

pub(crate) fn read_framed_into_at(
    file: &File,
    offset: u64,
    max_slot_payload: u64,
    file_len: u64,
    dst: &mut Vec<u8>,
) -> BoltResult<()> {
    let header_end = offset
        .checked_add(HEADER_LEN as u64)
        .ok_or_else(|| BoltError::Internal("corrupted spill file offset".into()))?;
    if file_len < header_end {
        return Err(BoltError::Internal("corrupted spill file header".into()));
    }
    // Single positioned read covers header + small payloads in one syscall.
    const PREFETCH_BYTES: usize = 16 * 1024;
    let avail = (file_len - offset).min(max_slot_payload.saturating_add(HEADER_LEN as u64));
    let initial_len = avail.min(PREFETCH_BYTES as u64) as usize;
    let mut initial = [0u8; PREFETCH_BYTES];
    read_exact_at(file, &mut initial[..initial_len], offset)?;
    let header: [u8; HEADER_LEN] = initial[..HEADER_LEN]
        .try_into()
        .expect("HEADER_LEN <= initial_len");
    let payload_len = u64::from_le_bytes(header);
    if payload_len > max_slot_payload || payload_len > file_len - header_end {
        return Err(BoltError::Internal("truncated spill file payload".into()));
    }
    let payload_len = usize::try_from(payload_len)
        .map_err(|_| BoltError::Internal("spill payload length overflow".into()))?;
    dst.clear();
    dst.resize(payload_len, 0);
    if HEADER_LEN + payload_len <= initial_len {
        dst[..payload_len].copy_from_slice(&initial[HEADER_LEN..HEADER_LEN + payload_len]);
        return Ok(());
    }
    let already = initial_len - HEADER_LEN;
    dst[..already].copy_from_slice(&initial[HEADER_LEN..initial_len]);
    read_exact_at(
        file,
        &mut dst[already..payload_len],
        offset + initial_len as u64,
    )?;
    Ok(())
}

pub(crate) fn write_all_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let res = std::os::windows::fs::FileExt::seek_write(file, buf, offset);
        #[cfg(unix)]
        let res = std::os::unix::fs::FileExt::write_at(file, buf, offset);
        match res {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

pub(crate) fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(windows)]
        let res = std::os::windows::fs::FileExt::seek_read(file, buf, offset);
        #[cfg(unix)]
        let res = std::os::unix::fs::FileExt::read_at(file, buf, offset);
        match res {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "file offset overflow")
                })?;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Returns `true` when an OS I/O error is `EINVAL`, indicating `O_DIRECT` is unsupported.
#[cfg(any(all(target_os = "linux", feature = "linux-direct-io"), test))]
pub(crate) fn is_direct_io_unsupported(err: &io::Error) -> bool {
    #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
    const EINVAL: i32 = libc::EINVAL;
    #[cfg(not(all(target_os = "linux", feature = "linux-direct-io")))]
    const EINVAL: i32 = 22;
    err.raw_os_error() == Some(EINVAL)
}

/// Open a standalone spill file for read/write. Returns `(file, used_direct_io)`.
/// On Linux with `linux-direct-io`, falls back cleanly to buffered I/O when `O_DIRECT` fails with `EINVAL`.
pub(crate) fn open_standalone_write(path: &Path, direct_io: bool) -> io::Result<(File, bool)> {
    #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
    if direct_io {
        use std::os::unix::fs::OpenOptionsExt;
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok((file, true)),
            Err(err) if is_direct_io_unsupported(&err) => {
                tracing::warn!(
                    path = %path.display(),
                    "O_DIRECT unsupported on spill filesystem (EINVAL); falling back to buffered I/O"
                );
            }
            Err(err) => return Err(err),
        }
    }
    let _ = direct_io;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    Ok((file, false))
}

/// Open a standalone spill file for reading. Returns `(file, used_direct_io)`.
/// On Linux with `linux-direct-io`, falls back cleanly to buffered I/O when `O_DIRECT` fails with `EINVAL`.
pub(crate) fn open_standalone_read(path: &Path, direct_io: bool) -> io::Result<(File, bool)> {
    #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
    if direct_io {
        use std::os::unix::fs::OpenOptionsExt;
        match OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
        {
            Ok(file) => return Ok((file, true)),
            Err(err) if is_direct_io_unsupported(&err) => {
                tracing::warn!(
                    path = %path.display(),
                    "O_DIRECT unsupported on spill filesystem (EINVAL); falling back to buffered I/O"
                );
            }
            Err(err) => return Err(err),
        }
    }
    let _ = direct_io;
    let file = OpenOptions::new().read(true).open(path)?;
    Ok((file, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_direct_io_unsupported_matches_only_os_einval() {
        #[cfg(all(target_os = "linux", feature = "linux-direct-io"))]
        let einval = io::Error::from_raw_os_error(libc::EINVAL);
        #[cfg(not(all(target_os = "linux", feature = "linux-direct-io")))]
        let einval = io::Error::from_raw_os_error(22);
        assert!(is_direct_io_unsupported(&einval));

        let synthetic_invalid = io::Error::new(io::ErrorKind::InvalidInput, "size overflow");
        assert!(!is_direct_io_unsupported(&synthetic_invalid));

        let eio = io::Error::from_raw_os_error(5);
        assert!(!is_direct_io_unsupported(&eio));
    }

    #[test]
    fn write_aligned_bytes_rejects_unaligned_short_write_without_einval() {
        struct ShortWriter {
            step: usize,
            calls: usize,
            out: Vec<u8>,
        }
        impl Write for ShortWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.calls += 1;
                if self.calls == 1 && self.step == 0 {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                let n = self.step.min(buf.len());
                self.out.extend_from_slice(&buf[..n]);
                Ok(n)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let data = vec![0x5Au8; SLAB_SECTOR_ALIGNMENT * 2];

        // Non-4KiB-aligned short write must fail immediately with non-EINVAL (WriteZero).
        let mut unaligned = ShortWriter {
            step: SLAB_SECTOR_ALIGNMENT - 13,
            calls: 0,
            out: Vec::new(),
        };
        let err = write_aligned_bytes(&mut unaligned, &data).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WriteZero);
        assert!(!is_direct_io_unsupported(&err));
        assert_eq!(unaligned.calls, 1);

        // 4KiB-aligned short writes complete cleanly across multiple calls.
        let mut aligned = ShortWriter {
            step: SLAB_SECTOR_ALIGNMENT,
            calls: 0,
            out: Vec::new(),
        };
        write_aligned_bytes(&mut aligned, &data).unwrap();
        assert_eq!(aligned.calls, 2);
        assert_eq!(aligned.out, data);
    }
}
