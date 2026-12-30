// SPDX-License-Identifier: Apache-2.0

//! Atomic same-directory file replacement shared across Bolt crates.
//!
//! Writes to a uniquely named temporary sibling (`create_new`, `0o600` on Unix),
//! calls `sync_all`, renames into place (with brief Windows `PermissionDenied`
//! retries for transient reader/antivirus holds), and syncs the parent directory
//! on Unix.

use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

use crate::{BoltError, BoltResult};

const MAX_TMP_CREATE_RETRIES: usize = 16;
const MAX_FILENAME_BYTES: usize = 255;

static NEXT_TMP_SEQ: OnceLock<AtomicU64> = OnceLock::new();

// Seed lazily from wall-clock nanos so PID-1 container restarts don't collide with stale .1.1..16.tmp files.
fn next_tmp_seq() -> &'static AtomicU64 {
    NEXT_TMP_SEQ.get_or_init(|| {
        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |d| (d.as_nanos() as u64).max(1));
        AtomicU64::new(seed)
    })
}

/// Build a bounded (`<= 255`-byte) same-directory temporary sibling path for `path`.
///
/// Rejects paths without a file name component. Oversized or non-UTF-8 file names
/// are shortened along a UTF-8 char boundary and suffixed with a 16-hex-char SHA-256
/// digest of the original encoded bytes so distinct names never collide.
pub fn atomic_temp_path(path: &Path, pid: u32, seq: u64) -> BoltResult<PathBuf> {
    let raw_name = path.file_name().ok_or_else(|| {
        BoltError::InvalidArgument(format!(
            "atomic write path must include a file name: {}",
            path.display()
        ))
    })?;
    let suffix = format!(".{pid}.{seq}.tmp");
    let max_stem_bytes = MAX_FILENAME_BYTES.saturating_sub(1 + suffix.len());
    let tmp_name = match raw_name.to_str().filter(|s| s.len() <= max_stem_bytes) {
        Some(fname) => format!(".{fname}{suffix}"),
        None => hashed_temp_name(raw_name, max_stem_bytes, &suffix),
    };
    Ok(path.with_file_name(tmp_name))
}

fn hashed_temp_name(raw_name: &OsStr, max_stem_bytes: usize, suffix: &str) -> String {
    let digest_hex = hex::encode(Sha256::digest(raw_name.as_encoded_bytes()));
    let short_hash = &digest_hex[..16];
    let lossy = raw_name.to_string_lossy();
    let prefix_budget = max_stem_bytes.saturating_sub(1 + short_hash.len());
    let mut prefix_end = prefix_budget.min(lossy.len());
    while !lossy.is_char_boundary(prefix_end) {
        prefix_end -= 1;
    }
    format!(".{}-{short_hash}{suffix}", &lossy[..prefix_end])
}

struct TempFileGuard<'a> {
    path: &'a Path,
    active: bool,
}

impl Drop for TempFileGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(self.path);
        }
    }
}

#[cfg(any(windows, test))]
fn is_transient_rename_error(err: &std::io::Error) -> bool {
    // Win32 ERROR_SHARING_VIOLATION (32) and ERROR_LOCK_VIOLATION (33) map to Uncategorized in std.
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(32 | 33))
}

/// On Windows a virus scanner or concurrent reader briefly holding the target makes `rename` fail.
#[cfg(any(windows, test))]
fn rename_with_retry(mut rename: impl FnMut() -> std::io::Result<()>) -> std::io::Result<()> {
    const MAX_RETRIES: u32 = 6;
    let mut retries = 0u32;
    loop {
        match rename() {
            Err(err) if is_transient_rename_error(&err) && retries < MAX_RETRIES => {
                retries += 1;
                // 2 + 4 + 8 + 16 + 32 + 64 = 126 ms max backoff window.
                let delay_ms = 2u64 << (retries - 1).min(5);
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            res => return res,
        }
    }
}

fn write_temp_and_rename(tmp_path: &Path, path: &Path, bytes: &[u8]) -> BoltResult<()> {
    // Open with create_new before arming TempFileGuard so AlreadyExists never deletes a foreign file.
    let mut opts = OpenOptions::new();
    opts.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(tmp_path)?;
    let mut guard = TempFileGuard {
        path: tmp_path,
        active: true,
    };
    {
        // Close handle before guard drops on error or unwind (required for unlink on Windows).
        let mut file = file;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    #[cfg(windows)]
    rename_with_retry(|| fs::rename(tmp_path, path))?;
    #[cfg(not(windows))]
    fs::rename(tmp_path, path)?;
    guard.active = false;
    #[cfg(unix)]
    {
        let dir_to_sync = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::File::open(dir_to_sync)?.sync_all()?;
    }
    Ok(())
}

/// Atomically persist `bytes` to `path` using a nano-seeded process-unique temp file.
pub fn write_file_atomic(path: &Path, bytes: &[u8]) -> BoltResult<()> {
    write_file_atomic_with_seq(path, bytes, next_tmp_seq())
}

fn ensure_parent_dir(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            #[cfg(unix)]
            let missing = {
                let mut missing = Vec::new();
                let mut cur = parent;
                while !cur.as_os_str().is_empty() && !cur.exists() {
                    missing.push(cur.to_path_buf());
                    match cur.parent() {
                        Some(p) if p != cur => cur = p,
                        _ => break,
                    }
                }
                missing
            };
            fs::create_dir_all(parent)?;
            #[cfg(unix)]
            if let Some(top) = missing.last() {
                for dir in &missing {
                    fs::File::open(dir)?.sync_all()?;
                }
                let existing_parent = top
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or_else(|| Path::new("."));
                fs::File::open(existing_parent)?.sync_all()?;
            }
        }
    }
    Ok(())
}

fn is_retriable_collision(err: &BoltError, attempt: usize) -> bool {
    matches!(err, BoltError::Io(e) if e.kind() == std::io::ErrorKind::AlreadyExists)
        && attempt + 1 < MAX_TMP_CREATE_RETRIES
}

/// Atomically persist `bytes` to `path`, drawing temp-file sequence numbers from `next_seq`.
pub fn write_file_atomic_with_seq(
    path: &Path,
    bytes: &[u8],
    next_seq: &AtomicU64,
) -> BoltResult<()> {
    let pid = std::process::id();
    // Validate `file_name()` before creating parent directories.
    let mut tmp_path = atomic_temp_path(path, pid, next_seq.fetch_add(1, Ordering::Relaxed))?;
    ensure_parent_dir(path)?;
    let mut attempt = 0;
    loop {
        match write_temp_and_rename(&tmp_path, path, bytes) {
            Ok(()) => return Ok(()),
            Err(err) if is_retriable_collision(&err, attempt) => {
                attempt += 1;
                tmp_path = atomic_temp_path(path, pid, next_seq.fetch_add(1, Ordering::Relaxed))?;
            }
            Err(err) => return Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        fn new(label: &str) -> Self {
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            let dir = std::env::temp_dir().join(format!("bolt-core-spi-{label}-{pid}-{nanos}"));
            fs::create_dir_all(&dir).expect("create test temp dir");
            Self(dir)
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn atomic_temp_path_rejects_missing_filename_and_bounds_long_stems() {
        for bad in ["", "/", "."] {
            let err = atomic_temp_path(Path::new(bad), 123, 1).unwrap_err();
            assert!(matches!(err, BoltError::InvalidArgument(_)), "for {bad:?}");
        }

        let dir = TempDirGuard::new("long-stem");
        let long_a = dir.0.join(format!("{}a.json", "x".repeat(240)));
        let long_b = dir.0.join(format!("{}b.json", "x".repeat(240)));
        let tmp_a = atomic_temp_path(&long_a, u32::MAX, u64::MAX).expect("long_a");
        let tmp_b = atomic_temp_path(&long_b, u32::MAX, u64::MAX).expect("long_b");
        assert_ne!(tmp_a, tmp_b);
        assert!(tmp_a.file_name().unwrap().len() <= MAX_FILENAME_BYTES);
        assert!(tmp_b.file_name().unwrap().len() <= MAX_FILENAME_BYTES);

        let long_utf8 = dir.0.join(format!("{}é.json", "é".repeat(120)));
        let tmp_utf8 = atomic_temp_path(&long_utf8, u32::MAX, u64::MAX).expect("long_utf8");
        assert!(tmp_utf8.file_name().unwrap().len() <= MAX_FILENAME_BYTES);
    }

    #[test]
    fn write_file_atomic_creates_parents_and_replaces_existing_file() {
        let dir = TempDirGuard::new("create-replace");
        let target = dir.0.join("nested").join("state.json");
        write_file_atomic(&target, br#"{"v":1}"#).expect("initial write");
        assert_eq!(fs::read(&target).unwrap(), br#"{"v":1}"#);

        write_file_atomic(&target, br#"{"v":2}"#).expect("overwrite");
        assert_eq!(fs::read(&target).unwrap(), br#"{"v":2}"#);

        assert!(matches!(
            write_file_atomic(Path::new("/"), b"x"),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn write_file_atomic_retries_already_exists_without_deleting_foreign_files() {
        let dir = TempDirGuard::new("collision");
        let target = dir.0.join("manifest.json");
        let pid = std::process::id();
        let c0 = atomic_temp_path(&target, pid, 100).unwrap();
        let c1 = atomic_temp_path(&target, pid, 101).unwrap();
        fs::write(&c0, b"foreign-0").unwrap();
        fs::write(&c1, b"foreign-1").unwrap();

        let seq = AtomicU64::new(100);
        write_file_atomic_with_seq(&target, br#"{"ok":true}"#, &seq).expect("skip collisions");
        assert_eq!(seq.load(Ordering::Relaxed), 103);
        assert_eq!(fs::read(&target).unwrap(), br#"{"ok":true}"#);
        assert_eq!(fs::read(&c0).unwrap(), b"foreign-0");
        assert_eq!(fs::read(&c1).unwrap(), b"foreign-1");

        // Exhausting all 16 attempts returns AlreadyExists and leaves foreign files untouched.
        let low: Vec<_> = (200..200 + MAX_TMP_CREATE_RETRIES as u64)
            .map(|s| {
                let p = atomic_temp_path(&target, pid, s).unwrap();
                fs::write(&p, b"keep").unwrap();
                p
            })
            .collect();
        let err = write_file_atomic_with_seq(&target, b"fail", &AtomicU64::new(200)).unwrap_err();
        assert!(matches!(err, BoltError::Io(e) if e.kind() == io::ErrorKind::AlreadyExists));
        for p in low {
            assert_eq!(fs::read(&p).unwrap(), b"keep");
        }
    }

    #[test]
    fn rename_with_retry_retries_only_permission_denied() {
        let mut calls = 0u32;
        rename_with_retry(|| {
            calls += 1;
            if calls < 3 {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            } else {
                Ok(())
            }
        })
        .expect("succeeds on third attempt");
        assert_eq!(calls, 3);

        let mut perm_calls = 0u32;
        let err = rename_with_retry(|| {
            perm_calls += 1;
            Err(io::Error::from(io::ErrorKind::PermissionDenied))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(perm_calls, 7);

        let mut not_found_calls = 0u32;
        let err = rename_with_retry(|| {
            not_found_calls += 1;
            Err(io::Error::from(io::ErrorKind::NotFound))
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
        assert_eq!(not_found_calls, 1);

        let mut sharing_calls = 0u32;
        rename_with_retry(|| {
            sharing_calls += 1;
            if sharing_calls < 3 {
                Err(io::Error::from_raw_os_error(32))
            } else {
                Ok(())
            }
        })
        .expect("retries ERROR_SHARING_VIOLATION (32) and succeeds");
        assert_eq!(sharing_calls, 3);

        let mut lock_calls = 0u32;
        rename_with_retry(|| {
            lock_calls += 1;
            if lock_calls < 3 {
                Err(io::Error::from_raw_os_error(33))
            } else {
                Ok(())
            }
        })
        .expect("retries ERROR_LOCK_VIOLATION (33) and succeeds");
        assert_eq!(lock_calls, 3);

        let mut raw_not_found_calls = 0u32;
        let err = rename_with_retry(|| {
            raw_not_found_calls += 1;
            Err(io::Error::from_raw_os_error(2))
        })
        .unwrap_err();
        assert_eq!(err.raw_os_error(), Some(2));
        assert_eq!(raw_not_found_calls, 1);
    }

    #[test]
    fn write_file_atomic_handles_long_filename_and_cleans_up_on_rename_error() {
        let dir = TempDirGuard::new("cleanup");
        let long_target = dir.0.join(format!("{}.bin", "a".repeat(236)));
        write_file_atomic(&long_target, b"long-ok").expect("long write");
        assert_eq!(fs::read(&long_target).unwrap(), b"long-ok");

        // Renaming a file over an existing directory fails; temp file must be removed.
        let target_dir = dir.0.join("occupied-dir");
        fs::create_dir(&target_dir).unwrap();
        let err = write_file_atomic_with_seq(&target_dir, b"nope", &AtomicU64::new(500));
        assert!(err.is_err());
        let leftover = atomic_temp_path(&target_dir, std::process::id(), 500).unwrap();
        assert!(
            !leftover.exists(),
            "temp file must be cleaned up on rename error"
        );
    }
}
