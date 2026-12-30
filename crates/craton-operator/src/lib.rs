// SPDX-License-Identifier: BUSL-1.1

//! Kubernetes Operator CRDs, scale-to-zero GPU gateway proxy, BYOC anonymized
//! heartbeat validation, and air-gapped offline license verification.

use std::borrow::Cow;
use std::fs::{self, OpenOptions};
use std::path::Path;

use bolt_core_spi::BoltResult;
use ed25519_dalek::Signature;
use sha2::{Digest, Sha256};

pub mod byoc;
pub mod crds;
pub mod scale_to_zero;

pub(crate) const ED25519_SIG_BYTES: usize = 64;
const MAX_TEMP_FNAME_PREFIX_BYTES: usize = 120;

/// Decodes a hex-encoded 64-byte Ed25519 signature into a stack buffer without
/// allocating an intermediate `Vec<u8>`.
pub(crate) fn decode_ed25519_signature(sig_hex: &str) -> Result<Signature, &'static str> {
    if sig_hex.len() != ED25519_SIG_BYTES * 2 {
        return Err("malformed Ed25519 signature length");
    }
    let mut sig_arr = [0u8; ED25519_SIG_BYTES];
    hex::decode_to_slice(sig_hex, &mut sig_arr)
        .map_err(|_| "malformed Ed25519 signature encoding")?;
    Ok(Signature::from_bytes(&sig_arr))
}

/// Bounds a filename prefix for temp/lock sidecar files so suffixed names never
/// hit `ENAMETOOLONG` on ext4/APFS/NTFS while remaining unique per target name.
pub(crate) fn bounded_temp_prefix(fname: &str) -> Cow<'_, str> {
    if fname.len() <= MAX_TEMP_FNAME_PREFIX_BYTES {
        return Cow::Borrowed(fname);
    }
    let mut end = MAX_TEMP_FNAME_PREFIX_BYTES;
    while end > 0 && !fname.is_char_boundary(end) {
        end -= 1;
    }
    let digest = Sha256::digest(fname.as_bytes());
    let short_hex = hex::encode(&digest[..8]);
    Cow::Owned(format!("{}.{short_hex}", &fname[..end]))
}

pub(crate) fn has_ascii_control(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

pub(crate) fn ensure_parent_dir(path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

const STATE_LOCK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
const STATE_LOCK_INITIAL_POLL: std::time::Duration = std::time::Duration::from_millis(1);
const STATE_LOCK_MAX_POLL: std::time::Duration = std::time::Duration::from_millis(25);

/// Exclusive cross-process lock on the sidecar file of a state file.
///
/// The OS drops the lock when its holder dies, so a crash never leaves it behind. The empty
/// lock file itself stays on disk: deleting it would let two processes lock different files.
pub(crate) struct StateFileLock {
    _file: fs::File,
}

#[derive(Debug)]
enum LockOpenError {
    Io(std::io::Error),
    #[cfg(windows)]
    ReparsePoint,
}

#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[cfg(windows)]
fn is_reparse_point_attrs(file_attributes: u32) -> bool {
    (file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
}

/// Opens and locks `path`; `Ok(None)` means that another handle holds the lock.
#[cfg(windows)]
fn try_lock_exclusive(path: &Path) -> Result<Option<fs::File>, LockOpenError> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    const ERROR_SHARING_VIOLATION: i32 = 32;
    match OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .share_mode(0)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
    {
        Ok(file) => {
            let meta = file.metadata().map_err(LockOpenError::Io)?;
            if is_reparse_point_attrs(meta.file_attributes()) {
                return Err(LockOpenError::ReparsePoint);
            }
            if !meta.is_file() {
                return Err(LockOpenError::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "lock path is not a regular file",
                )));
            }
            Ok(Some(file))
        }
        Err(err) if err.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => Ok(None),
        Err(err) => Err(LockOpenError::Io(err)),
    }
}

/// Opens an existing regular file without following symlinks or Windows reparse points.
#[cfg(windows)]
pub(crate) fn open_regular_file_no_follow(path: &Path) -> std::io::Result<fs::File> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let meta = file.metadata()?;
    if is_reparse_point_attrs(meta.file_attributes()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "refusing to follow reparse point/symlink {}",
                path.display()
            ),
        ));
    }
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to open non-regular file {}", path.display()),
        ));
    }
    Ok(file)
}

// shortcut: `File::try_lock` needs Rust 1.89 and `libc` is not a dependency; switch when either lands.
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "riscv64",
        target_arch = "s390x",
        target_arch = "loongarch64"
    )
))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0o400_000 | 0o4_000;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(
        target_arch = "arm",
        target_arch = "aarch64",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "m68k"
    )
))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0o100_000 | 0o4_000;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "mips", target_arch = "mips64")
))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x80;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "sparc", target_arch = "sparc64")
))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x4000;
#[cfg(all(
    unix,
    any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    )
))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
#[cfg(all(unix, any(target_os = "solaris", target_os = "illumos")))]
const UNIX_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x80;
#[cfg(all(
    unix,
    not(any(
        all(
            any(target_os = "linux", target_os = "android"),
            any(
                target_arch = "x86",
                target_arch = "x86_64",
                target_arch = "riscv64",
                target_arch = "s390x",
                target_arch = "loongarch64",
                target_arch = "arm",
                target_arch = "aarch64",
                target_arch = "powerpc",
                target_arch = "powerpc64",
                target_arch = "m68k",
                target_arch = "mips",
                target_arch = "mips64",
                target_arch = "sparc",
                target_arch = "sparc64"
            )
        ),
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly",
        target_os = "solaris",
        target_os = "illumos"
    ))
))]
compile_error!("unsupported Unix target for O_NOFOLLOW | O_NONBLOCK");

/// Opens an existing regular file without following symlinks or blocking on FIFOs.
#[cfg(unix)]
pub(crate) fn open_regular_file_no_follow(path: &Path) -> std::io::Result<fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(UNIX_O_NOFOLLOW_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing to open non-regular file {}", path.display()),
        ));
    }
    Ok(file)
}

#[cfg(unix)]
fn try_lock_exclusive(path: &Path) -> Result<Option<fs::File>, LockOpenError> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(UNIX_O_NOFOLLOW_NONBLOCK)
        .open(path)
        .map_err(LockOpenError::Io)?;
    if !file.metadata().map_err(LockOpenError::Io)?.is_file() {
        return Err(LockOpenError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "lock path is not a regular file",
        )));
    }
    // SAFETY: `file` keeps the descriptor open for the duration of the call.
    if unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) } == 0 {
        return Ok(Some(file));
    }
    let err = std::io::Error::last_os_error();
    match err.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted => Ok(None),
        _ => Err(LockOpenError::Io(err)),
    }
}

fn state_lock_path(state_path: &Path) -> std::path::PathBuf {
    let prefix: Cow<'_, str> = match state_path.file_name() {
        Some(name) => match name.to_str() {
            Some(utf8) => bounded_temp_prefix(utf8),
            None => Cow::Owned(hex::encode(Sha256::digest(name.as_encoded_bytes()))),
        },
        None => Cow::Borrowed("state"),
    };
    state_path.with_file_name(format!(".{prefix}.lock"))
}

fn format_lock_io_error(
    action: &str,
    label: &str,
    dir_label: &str,
    path: &Path,
    err: &std::io::Error,
) -> String {
    let hint = if err.kind() == std::io::ErrorKind::PermissionDenied {
        format!(" ({dir_label} must be writable)")
    } else {
        String::new()
    };
    format!("{action} {label} lock {}{hint}: {err}", path.display())
}

impl StateFileLock {
    pub(crate) fn acquire(
        state_path: &Path,
        label: &str,
        dir_label: &str,
        map_err: impl Fn(String) -> bolt_core_spi::BoltError,
    ) -> BoltResult<Self> {
        Self::acquire_with_timeout(state_path, label, dir_label, STATE_LOCK_TIMEOUT, map_err)
    }

    pub(crate) fn acquire_with_timeout(
        state_path: &Path,
        label: &str,
        dir_label: &str,
        timeout: std::time::Duration,
        map_err: impl Fn(String) -> bolt_core_spi::BoltError,
    ) -> BoltResult<Self> {
        ensure_parent_dir(state_path).map_err(|err| {
            map_err(format_lock_io_error(
                "create parent dir for",
                label,
                dir_label,
                state_path,
                &err,
            ))
        })?;
        let lock_path = state_lock_path(state_path);
        let deadline = std::time::Instant::now().checked_add(timeout);
        let mut backoff = STATE_LOCK_INITIAL_POLL;
        loop {
            match try_lock_exclusive(&lock_path) {
                Ok(Some(file)) => return Ok(Self { _file: file }),
                Ok(None) => {
                    let sleep_for = match deadline {
                        Some(dl) => {
                            let now = std::time::Instant::now();
                            if now >= dl {
                                return Err(map_err(format!(
                                    "timed out acquiring {label} lock {}",
                                    lock_path.display()
                                )));
                            }
                            backoff.min(dl.saturating_duration_since(now))
                        }
                        None => backoff,
                    };
                    std::thread::sleep(sleep_for);
                    backoff = backoff.saturating_mul(2).min(STATE_LOCK_MAX_POLL);
                }
                #[cfg(windows)]
                Err(LockOpenError::ReparsePoint) => {
                    return Err(bolt_core_spi::BoltError::SecurityViolation(format!(
                        "refusing to follow reparse point/symlink for {label} lock {}",
                        lock_path.display()
                    )));
                }
                Err(LockOpenError::Io(err)) => {
                    return Err(map_err(format_lock_io_error(
                        "acquire", label, dir_label, &lock_path, &err,
                    )));
                }
            }
        }
    }
}

pub(crate) use bolt_core_spi::write_file_atomic;

pub use byoc::{
    anonymize_identifier, derive_license_verifying_key, sign_crl, sign_offline_license,
    validate_heartbeat_json, verify_crl, verify_offline_license, ByocHeartbeatPayload,
    HealthStatus, LicenseEntitlement, LicenseRevocationList, OfflineLicenseCert,
    OfflineLicenseVerifier, StatefulCrlTracker,
};
pub use crds::{
    export_crd_manifests, reconcile_cluster, reconcile_warehouse, validate_resolved_ips,
    validate_resolved_ips_with_policy, BoltCatalogBinding, BoltCatalogBindingSpec, BoltCluster,
    BoltClusterSpec, BoltClusterStatus, BoltSecurityPolicy, BoltSecurityPolicySpec, BoltWarehouse,
    BoltWarehouseSpec, BoltWarehouseStatus, CatalogKind, ClusterPhase, ColumnMaskRule,
    GpuInstanceType, GpuWorkerPoolSpec, NvmeScratchMount, ObjectMeta, ReconcileAction,
    ResourcePoolMapping, RowFilterRule, WarehousePhase, API_VERSION,
};
pub use scale_to_zero::{
    ActiveQuery, PtxCacheEntry, ResumeMetadata, ScaleToZeroGateway, SuspendReport, MAX_PTX_ARCH_LEN,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_file_atomic_handles_240_byte_filename() {
        let dir = tempfile::tempdir().expect("tempdir");
        let name = format!("{}.json", "a".repeat(235));
        assert_eq!(name.len(), 240);
        let prefix = bounded_temp_prefix(&name);
        assert!(prefix.len() <= MAX_TEMP_FNAME_PREFIX_BYTES + 17);
        assert_ne!(
            bounded_temp_prefix(&format!("{}.json", "a".repeat(235))),
            bounded_temp_prefix(&format!("{}b.json", "a".repeat(234)))
        );
        // UTF-8 multi-byte boundary stays valid.
        let utf8_name = format!("{}é.json", "x".repeat(MAX_TEMP_FNAME_PREFIX_BYTES - 1));
        assert!(bounded_temp_prefix(&utf8_name).len() <= MAX_TEMP_FNAME_PREFIX_BYTES + 17);

        let target = dir.path().join(&name);
        write_file_atomic(&target, b"long-name-ok")
            .expect("atomic write should bound temp filename length");
        assert_eq!(fs::read(&target).expect("read target"), b"long-name-ok");
    }

    #[test]
    fn write_file_atomic_avoids_preexisting_low_seq_temp_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("state.json");
        let pid = std::process::id();
        let stale: Vec<_> = (1..=17u64)
            .map(|seq| {
                let p = bolt_core_spi::atomic_temp_path(&target, pid, seq).expect("temp path");
                fs::write(&p, b"stale").expect("write stale");
                p
            })
            .collect();
        write_file_atomic(&target, b"fresh").expect("seeded seq must skip stale 1..=17 slots");
        assert_eq!(fs::read(&target).expect("read target"), b"fresh");
        for p in stale {
            assert_eq!(fs::read(&p).expect("stale intact"), b"stale");
        }
    }

    #[test]
    fn state_lock_path_hashes_non_utf8_filename_without_collapsing() {
        let dir = tempfile::tempdir().expect("tempdir");

        #[cfg(windows)]
        let (name_a, name_b) = {
            use std::ffi::OsString;
            use std::os::windows::ffi::OsStringExt;
            (
                OsString::from_wide(&[0xD800, b'a' as u16]),
                OsString::from_wide(&[0xD800, b'b' as u16]),
            )
        };
        #[cfg(unix)]
        let (name_a, name_b) = {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            (
                OsString::from_vec(vec![0xff, b'a']),
                OsString::from_vec(vec![0xff, b'b']),
            )
        };

        let path_a = dir.path().join(&name_a);
        let path_b = dir.path().join(&name_b);
        assert!(path_a.file_name().unwrap().to_str().is_none());
        assert!(path_b.file_name().unwrap().to_str().is_none());

        let lock_a = state_lock_path(&path_a);
        let lock_b = state_lock_path(&path_b);
        assert_ne!(
            lock_a.file_name(),
            Some(std::ffi::OsStr::new(".state.lock"))
        );
        assert_ne!(
            lock_b.file_name(),
            Some(std::ffi::OsStr::new(".state.lock"))
        );
        assert_ne!(lock_a, lock_b);

        let expected_a = format!(
            ".{}.lock",
            hex::encode(Sha256::digest(name_a.as_encoded_bytes()))
        );
        assert_eq!(
            lock_a.file_name().and_then(|n| n.to_str()),
            Some(expected_a.as_str())
        );

        // Path with no file_name falls back to ".state.lock".
        assert_eq!(
            state_lock_path(Path::new("/"))
                .file_name()
                .and_then(|n| n.to_str()),
            Some(".state.lock")
        );
    }

    #[test]
    fn decode_ed25519_signature_decodes_on_stack_and_rejects_bad_inputs() {
        let mut expected = [0u8; ED25519_SIG_BYTES];
        for (i, b) in expected.iter_mut().enumerate() {
            *b = (i * 3 + 1) as u8;
        }
        let lower_hex = hex::encode(expected);
        let upper_hex = lower_hex.to_ascii_uppercase();

        assert_eq!(
            decode_ed25519_signature(&lower_hex)
                .expect("valid lowercase hex")
                .to_bytes(),
            expected
        );
        assert_eq!(
            decode_ed25519_signature(&upper_hex)
                .expect("valid uppercase hex")
                .to_bytes(),
            expected
        );

        for bad_len in [
            String::new(),
            "00".repeat(ED25519_SIG_BYTES - 1),
            "00".repeat(ED25519_SIG_BYTES + 1),
        ] {
            assert_eq!(
                decode_ed25519_signature(&bad_len).expect_err("wrong length"),
                "malformed Ed25519 signature length"
            );
        }

        let bad_hex = format!("zz{}", "00".repeat(ED25519_SIG_BYTES - 1));
        assert_eq!(bad_hex.len(), ED25519_SIG_BYTES * 2);
        assert_eq!(
            decode_ed25519_signature(&bad_hex).expect_err("non-hex"),
            "malformed Ed25519 signature encoding"
        );
    }

    #[test]
    fn state_file_lock_excludes_other_handles_until_dropped() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = dir.path().join("state.json");
        let lock_path = state_lock_path(&state);
        let held = StateFileLock::acquire(&state, "t", "d", bolt_core_spi::BoltError::Internal)
            .expect("lock");
        assert!(try_lock_exclusive(&lock_path).expect("probe").is_none());
        drop(held);
        assert!(try_lock_exclusive(&lock_path).expect("probe").is_some());
    }

    #[test]
    fn format_lock_io_error_hints_writable_on_permission_denied() {
        let perm = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "read-only fs");
        let msg = format_lock_io_error(
            "acquire",
            "PTX manifest high-water",
            "cache_dir",
            Path::new("/ro/.wh.lock"),
            &perm,
        );
        assert!(msg.contains("cache_dir must be writable"), "got: {msg}");
        assert!(msg.contains("read-only fs"), "got: {msg}");

        let other = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
        let other_msg = format_lock_io_error(
            "acquire",
            "PTX manifest high-water",
            "cache_dir",
            Path::new("/missing/.wh.lock"),
            &other,
        );
        assert!(
            !other_msg.contains("must be writable"),
            "unexpected hint for non-PermissionDenied: {other_msg}"
        );
    }

    #[test]
    fn state_file_lock_acquire_with_max_duration_does_not_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = dir.path().join("overflow-deadline.json");
        let lock = StateFileLock::acquire_with_timeout(
            &state,
            "t",
            "d",
            std::time::Duration::MAX,
            bolt_core_spi::BoltError::Internal,
        )
        .expect("Duration::MAX must not overflow Instant::now() + timeout");
        drop(lock);
    }

    #[cfg(windows)]
    #[test]
    fn windows_reparse_point_attribute_check_detects_reparse_flag() {
        assert!(!is_reparse_point_attrs(0));
        assert!(!is_reparse_point_attrs(0x80)); // FILE_ATTRIBUTE_NORMAL
        assert!(!is_reparse_point_attrs(0x20)); // FILE_ATTRIBUTE_ARCHIVE
        assert!(is_reparse_point_attrs(FILE_ATTRIBUTE_REPARSE_POINT));
        assert!(is_reparse_point_attrs(FILE_ATTRIBUTE_REPARSE_POINT | 0x20));
    }

    #[cfg(windows)]
    #[test]
    fn open_regular_file_no_follow_rejects_non_regular_and_reparse_points() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("target.json");
        fs::write(&target, b"ok").expect("write target");
        let mut f = open_regular_file_no_follow(&target).expect("regular file opens");
        let mut buf = String::new();
        std::io::Read::read_to_string(&mut f, &mut buf).expect("read");
        assert_eq!(buf, "ok");

        let err = open_regular_file_no_follow(&dir.path().join("missing.json"))
            .expect_err("missing must fail");
        assert_eq!(err.kind(), std::io::ErrorKind::NotFound);

        assert!(open_regular_file_no_follow(dir.path()).is_err());

        // Junction (reparse point, no admin required on Windows) must be rejected.
        let junction = dir.path().join("junction");
        let output = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&junction)
            .arg(dir.path())
            .output();
        if output.is_ok_and(|o| o.status.success()) {
            assert!(
                open_regular_file_no_follow(&junction).is_err(),
                "junction reparse point must be rejected"
            );
            let _ = fs::remove_dir(&junction);
        }

        // File symlink (when OS policy allows creating one without elevation).
        let link = dir.path().join("link.json");
        match std::os::windows::fs::symlink_file(&target, &link) {
            Ok(()) => {
                let err = open_regular_file_no_follow(&link)
                    .expect_err("file symlink reparse point must be rejected");
                assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
                assert!(err.to_string().contains("reparse point"));
            }
            Err(e) if e.raw_os_error() == Some(1314) => {}
            Err(e) => panic!("unexpected symlink_file error: {e}"),
        }
    }
}
