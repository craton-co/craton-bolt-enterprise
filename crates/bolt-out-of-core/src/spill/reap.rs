// SPDX-License-Identifier: BUSL-1.1

//! Orphaned spill directory ownership metadata (`owner.json`) and dead-PID reaping.

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use bolt_core_spi::BoltResult;

pub(crate) const OWNER_FILE_NAME: &str = "owner.json";
const OWNER_TMP_FILE_NAME: &str = "owner.json.tmp";
const MAX_OWNER_JSON_BYTES: usize = 4096;

#[derive(Debug, Clone, PartialEq, Eq)]
struct SpillOwner {
    pid: u32,
    started_at_secs: u64,
    boot_epoch: Option<u64>,
    boot_id: Option<String>,
    start_ticks: Option<u64>,
    /// The owner held the file lock before `owner.json` became visible, so a free lock proves
    /// it is dead even when its PID looks alive.
    locked: bool,
}

fn current_boot_id() -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let id = fs::read_to_string("/proc/sys/kernel/random/boot_id").ok()?;
        let trimmed = id.trim();
        (!trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'))
            .then(|| trimmed.to_owned())
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn current_proc_start_ticks() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string("/proc/self/stat").ok()?;
        parse_proc_stat_start_ticks(&stat)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn current_boot_epoch() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string("/proc/stat").ok()?;
        for line in stat.lines() {
            if let Some(rest) = line.strip_prefix("btime ") {
                return rest.trim().parse().ok();
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

fn format_owner_json(owner: &SpillOwner) -> String {
    let boot_epoch = owner
        .boot_epoch
        .map_or_else(|| "null".to_owned(), |b| b.to_string());
    let boot_id = owner
        .boot_id
        .as_deref()
        .filter(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-'))
        .map_or_else(|| "null".to_owned(), |id| format!("\"{id}\""));
    let start_ticks = owner
        .start_ticks
        .map_or_else(|| "null".to_owned(), |t| t.to_string());
    format!(
        "{{\"pid\":{},\"started_at_secs\":{},\"boot_epoch\":{boot_epoch},\"boot_id\":{boot_id},\"start_ticks\":{start_ticks},\"locked\":{}}}\n",
        owner.pid, owner.started_at_secs, u8::from(owner.locked)
    )
}

/// Locate the trimmed value slice following a unique top-level JSON key, ignoring matches
/// inside quoted string values, nested objects, or arrays. Returns `None` if the key is
/// missing, malformed, or appears more than once at the top level.
fn find_top_level_value<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let bytes = json.as_bytes();
    let key_bytes = key.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut expect_key = false;
    let mut found: Option<&'a str> = None;
    while i < bytes.len() {
        match bytes[i] {
            b @ (b'{' | b'[') => {
                depth += 1;
                expect_key = b == b'{' && depth == 1;
                i += 1;
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                expect_key = false;
                i += 1;
            }
            b',' => {
                expect_key = depth == 1;
                i += 1;
            }
            b'"' => {
                let is_top_key = depth == 1 && expect_key;
                expect_key = false;
                let str_start = i + 1;
                i = str_start;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i = (i + 2).min(bytes.len()),
                        b'"' => break,
                        _ => i += 1,
                    }
                }
                if i >= bytes.len() {
                    return None;
                }
                let token = &bytes[str_start..i];
                i += 1; // skip closing quote
                if is_top_key && token == key_bytes {
                    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n') {
                        i += 1;
                    }
                    if bytes.get(i) != Some(&b':') {
                        return None;
                    }
                    if found.is_some() {
                        return None;
                    }
                    found = Some(json[i + 1..].trim_start());
                    i += 1; // skip ':'
                }
            }
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            _ => {
                expect_key = false;
                i += 1;
            }
        }
    }
    found
}

fn is_value_delimiter(bytes: &[u8], idx: usize) -> bool {
    matches!(
        bytes.get(idx),
        Some(b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')
    )
}

/// Parse a top-level unsigned integer field from `owner.json`.
fn parse_u64_field(json: &str, key: &str) -> Option<u64> {
    let rest = find_top_level_value(json, key)?;
    if rest.starts_with("null") {
        return None;
    }
    let digits_len = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits_len == 0 || !is_value_delimiter(rest.as_bytes(), digits_len) {
        return None;
    }
    rest[..digits_len].parse().ok()
}

/// Parse a top-level hex/dash identifier string field (such as Linux `boot_id`) from `owner.json`.
fn parse_id_string_field(json: &str, key: &str) -> Option<String> {
    let rest = find_top_level_value(json, key)?;
    let after_open = rest.strip_prefix('"')?;
    let end = after_open.find('"')?;
    let val = &after_open[..end];
    if val.is_empty()
        || !val.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-')
        || !is_value_delimiter(after_open.as_bytes(), end + 1)
    {
        return None;
    }
    Some(val.to_owned())
}

fn parse_owner_json(json: &str) -> Option<SpillOwner> {
    let pid = u32::try_from(parse_u64_field(json, "pid")?).ok()?;
    if pid == 0 {
        return None;
    }
    let started_at_secs = parse_u64_field(json, "started_at_secs")?;
    let boot_epoch = parse_u64_field(json, "boot_epoch");
    let boot_id = parse_id_string_field(json, "boot_id");
    let start_ticks = parse_u64_field(json, "start_ticks");
    let locked = parse_u64_field(json, "locked") == Some(1);
    Some(SpillOwner {
        pid,
        started_at_secs,
        boot_epoch,
        boot_id,
        start_ticks,
        locked,
    })
}

/// Atomically write `owner.json` and return its handle, which keeps the file locked until
/// dropped (see [`probe_owner_lock`]).
pub(crate) fn write_owner_file(instance_dir: &Path) -> io::Result<fs::File> {
    let started_at_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let owner = SpillOwner {
        pid: std::process::id(),
        started_at_secs,
        boot_epoch: current_boot_epoch(),
        boot_id: current_boot_id(),
        start_ticks: current_proc_start_ticks(),
        locked: false,
    };
    let tmp_path = instance_dir.join(OWNER_TMP_FILE_NAME);
    let owner_path = instance_dir.join(OWNER_FILE_NAME);
    let res = write_locked_owner(&tmp_path, &owner_path, owner);
    if res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    res
}

#[cfg(unix)]
fn write_locked_owner(
    tmp_path: &Path,
    owner_path: &Path,
    mut owner: SpillOwner,
) -> io::Result<fs::File> {
    let mut file = fs::File::create(tmp_path)?;
    // Lock before the rename so `owner.json` is never visible unlocked.
    match unix_lock::try_flock(&file, unix_lock::LOCK_EX) {
        Ok(()) => owner.locked = true,
        Err(e) => {
            tracing::warn!(error = %e, "spill filesystem has no file locks; orphan reaping relies on PID liveness only");
        }
    }
    file.write_all(format_owner_json(&owner).as_bytes())?;
    fs::rename(tmp_path, owner_path)?;
    Ok(file)
}

#[cfg(windows)]
fn write_locked_owner(
    tmp_path: &Path,
    owner_path: &Path,
    mut owner: SpillOwner,
) -> io::Result<fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_DELETE: u32 = 4;

    // Refusing other writers is the lock. It is taken before the rename so `owner.json` is never
    // visible unlocked; the rename needs delete sharing.
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_DELETE)
        .open(tmp_path)?;
    owner.locked = true;
    file.write_all(format_owner_json(&owner).as_bytes())?;
    fs::rename(tmp_path, owner_path)?;
    Ok(file)
}

/// Open `owner.json` without following symlinks or reparse points and verify it is a regular
/// file using handle-based metadata (avoiding a `symlink_metadata`-then-open TOCTOU).
#[cfg(unix)]
fn open_owner_no_follow(path: &Path) -> io::Result<(fs::File, fs::Metadata)> {
    use std::os::unix::fs::OpenOptionsExt;

    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(target_os = "linux")]
    opts.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    // shortcut: `libc` is currently Linux-only in Cargo.toml; switch to `libc::O_NOFOLLOW | libc::O_NONBLOCK` if enabled for all Unix targets.
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    ))]
    opts.custom_flags(0x0100 | 0x0004);
    #[cfg(not(any(
        target_os = "linux",
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos",
        target_os = "freebsd",
        target_os = "dragonfly",
        target_os = "openbsd",
        target_os = "netbsd"
    )))]
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "owner.json is not a regular file",
        ));
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "owner.json is not a regular file",
        ));
    }
    Ok((file, meta))
}

#[cfg(windows)]
fn open_owner_no_follow(path: &Path, write: bool) -> io::Result<(fs::File, fs::Metadata)> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

    let mut opts = fs::OpenOptions::new();
    if write {
        opts.write(true);
    } else {
        opts.read(true);
    }
    let file = opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT).open(path)?;
    let meta = file.metadata()?;
    if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 || !meta.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "owner.json is a reparse point or not a regular file",
        ));
    }
    Ok((file, meta))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OwnerLock {
    Held,
    Free,
    NotFound,
    Unknown,
}

/// Probe the lock taken by [`write_owner_file`], distinguishing contention from missing files
/// and non-contention I/O errors so callers fail safe on permission/fd/lock errors.
///
/// Unlike PID or start-time checks, this holds across PID namespaces (containers sharing
/// `nvme_dir`) and wall-clock steps, and the OS drops it when the owner dies.
fn probe_owner_lock(dir: &Path) -> OwnerLock {
    let path = dir.join(OWNER_FILE_NAME);
    #[cfg(windows)]
    {
        const ERROR_SHARING_VIOLATION: i32 = 32;
        match open_owner_no_follow(&path, true) {
            Ok(_) => OwnerLock::Free,
            Err(e) if e.kind() == io::ErrorKind::NotFound => OwnerLock::NotFound,
            Err(e) if e.raw_os_error() == Some(ERROR_SHARING_VIOLATION) => OwnerLock::Held,
            Err(_) => OwnerLock::Unknown,
        }
    }
    #[cfg(unix)]
    {
        let file = match open_owner_no_follow(&path) {
            Ok((file, _)) => file,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return OwnerLock::NotFound,
            Err(_) => return OwnerLock::Unknown,
        };
        // A shared lock, so that two concurrent reapers do not take each other for the owner.
        match unix_lock::try_flock(&file, unix_lock::LOCK_SH) {
            Ok(()) => OwnerLock::Free,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => OwnerLock::Held,
            Err(_) => OwnerLock::Unknown,
        }
    }
}

// shortcut: `File::try_lock` needs Rust 1.89; use it once the MSRV (1.85) allows.
#[cfg(unix)]
mod unix_lock {
    use std::os::fd::AsRawFd;
    use std::{fs, io};

    #[cfg(target_os = "linux")]
    pub(super) const LOCK_SH: i32 = libc::LOCK_SH;
    #[cfg(target_os = "linux")]
    pub(super) const LOCK_EX: i32 = libc::LOCK_EX;
    #[cfg(target_os = "linux")]
    const LOCK_NB: i32 = libc::LOCK_NB;

    #[cfg(not(target_os = "linux"))]
    pub(super) const LOCK_SH: i32 = 1;
    #[cfg(not(target_os = "linux"))]
    pub(super) const LOCK_EX: i32 = 2;
    #[cfg(not(target_os = "linux"))]
    const LOCK_NB: i32 = 4;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub(super) fn try_flock(file: &fs::File, operation: i32) -> io::Result<()> {
        // SAFETY: `file` keeps the descriptor open for the duration of the call.
        if unsafe { flock(file.as_raw_fd(), operation | LOCK_NB) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}

fn read_owner_file(dir: &Path) -> io::Result<Option<SpillOwner>> {
    let path = dir.join(OWNER_FILE_NAME);
    #[cfg(unix)]
    let open_res = open_owner_no_follow(&path);
    #[cfg(windows)]
    let open_res = open_owner_no_follow(&path, false);
    let (file, opened_meta) = match open_res {
        Ok(pair) => pair,
        Err(e)
            if e.kind() == io::ErrorKind::NotFound || e.kind() == io::ErrorKind::InvalidInput =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    if opened_meta.len() > MAX_OWNER_JSON_BYTES as u64 {
        return Ok(None);
    }
    let mut content = String::new();
    let n = file
        .take(MAX_OWNER_JSON_BYTES as u64 + 1)
        .read_to_string(&mut content)?;
    if n > MAX_OWNER_JSON_BYTES {
        return Ok(None);
    }
    Ok(parse_owner_json(&content))
}

fn parse_mgr_pid(file_name: &str) -> Option<u32> {
    let rest = file_name
        .strip_prefix("mgr-")
        .or_else(|| file_name.strip_prefix(".new-mgr-"))?;
    let (pid_str, tail) = rest.split_once('-')?;
    if tail.is_empty() || pid_str.is_empty() || !pid_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let pid: u32 = pid_str.parse().ok()?;
    (pid > 0).then_some(pid)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProcStatus {
    Dead,
    Alive {
        start_secs: Option<u64>,
        start_ticks: Option<u64>,
    },
}

/// Tolerance for minor NTP clock adjustments between `owner.json` timestamps,
/// Linux `/proc/stat` `btime`, and process start times.
const CLOCK_SKEW_TOLERANCE_SECS: u64 = 5;

fn is_same_boot_epoch(recorded: u64, current: u64) -> bool {
    recorded.abs_diff(current) <= CLOCK_SKEW_TOLERANCE_SECS
}

/// Returns `true` when the live process occupying `owner.pid` started strictly
/// after `owner.started_at_secs` (with a 5-second tolerance), proving PID reuse.
fn is_pid_reused(proc_start_secs: u64, owner_started_at_secs: u64) -> bool {
    proc_start_secs > owner_started_at_secs.saturating_add(CLOCK_SKEW_TOLERANCE_SECS)
}

#[cfg(any(target_os = "linux", test))]
fn clock_ticks_per_sec() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let tck = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        if tck > 0 {
            return tck as u64;
        }
    }
    100
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_stat_start_ticks(stat: &str) -> Option<u64> {
    // Field 2 (comm) is parenthesized and may contain spaces or ')'; after the
    // last ')', field 3 (state) is index 0 so field 22 (starttime) is index 19.
    // Zombie ('Z') processes still appear in /proc/<pid>/stat and intentionally
    // fail safe to Alive so a still-reapable PID slot is never prematurely removed.
    let after_comm = stat.rsplit_once(')')?.1;
    after_comm.split_whitespace().nth(19)?.parse().ok()
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_stat_start_secs_with_tck(stat: &str, boot_epoch: u64, clk_tck: u64) -> Option<u64> {
    let ticks = parse_proc_stat_start_ticks(stat)?;
    Some(boot_epoch.saturating_add(ticks / clk_tck.max(1)))
}

#[cfg(any(target_os = "linux", test))]
fn parse_proc_stat_start_secs(stat: &str, boot_epoch: u64) -> Option<u64> {
    parse_proc_stat_start_secs_with_tck(stat, boot_epoch, clock_ticks_per_sec())
}

#[cfg(windows)]
mod win_proc {
    use std::ffi::c_void;

    use super::ProcStatus;

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_INVALID_PARAMETER: u32 = 87;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct FileTime {
        dw_low_date_time: u32,
        dw_high_date_time: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
        fn GetProcessTimes(
            h_process: *mut c_void,
            lp_creation_time: *mut FileTime,
            lp_exit_time: *mut FileTime,
            lp_kernel_time: *mut FileTime,
            lp_user_time: *mut FileTime,
        ) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    struct HandleGuard(*mut c_void);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    fn filetime_to_unix_secs(ft: FileTime) -> u64 {
        let ticks = ((ft.dw_high_date_time as u64) << 32) | (ft.dw_low_date_time as u64);
        (ticks / 10_000_000).saturating_sub(11_644_473_600)
    }

    pub(super) fn probe_pid(pid: u32) -> ProcStatus {
        let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if raw.is_null() {
            return match unsafe { GetLastError() } {
                ERROR_INVALID_PARAMETER => ProcStatus::Dead,
                ERROR_ACCESS_DENIED => ProcStatus::Alive {
                    start_secs: None,
                    start_ticks: None,
                },
                _ => ProcStatus::Alive {
                    start_secs: None,
                    start_ticks: None,
                },
            };
        }
        let handle = HandleGuard(raw);
        let mut exit_code: u32 = 0;
        if unsafe { GetExitCodeProcess(handle.0, &mut exit_code) } == 0 {
            return ProcStatus::Alive {
                start_secs: None,
                start_ticks: None,
            };
        }
        if exit_code != STILL_ACTIVE {
            return ProcStatus::Dead;
        }
        let zero = FileTime {
            dw_low_date_time: 0,
            dw_high_date_time: 0,
        };
        let mut creation = zero;
        let mut exit = zero;
        let mut kernel = zero;
        let mut user = zero;
        let start_secs = if unsafe {
            GetProcessTimes(handle.0, &mut creation, &mut exit, &mut kernel, &mut user)
        } != 0
        {
            Some(filetime_to_unix_secs(creation))
        } else {
            None
        };
        ProcStatus::Alive {
            start_secs,
            start_ticks: None,
        }
    }
}

struct LivenessCache {
    cur_boot_epoch: Option<u64>,
    cur_boot_id: Option<String>,
}

impl LivenessCache {
    fn new() -> Self {
        Self {
            cur_boot_epoch: current_boot_epoch(),
            cur_boot_id: current_boot_id(),
        }
    }

    fn probe_pid(&self, pid: u32) -> ProcStatus {
        #[cfg(target_os = "linux")]
        {
            if !Path::new("/proc").is_dir() {
                // Cannot verify liveness without procfs; fail safe to alive.
                return ProcStatus::Alive {
                    start_secs: None,
                    start_ticks: None,
                };
            }
            match fs::read_to_string(format!("/proc/{pid}/stat")) {
                // Zombie ('Z') entries still expose /proc/<pid>/stat; fail safe to Alive.
                Ok(stat) => {
                    let start_ticks = parse_proc_stat_start_ticks(&stat);
                    let start_secs = self
                        .cur_boot_epoch
                        .and_then(|b| parse_proc_stat_start_secs(&stat, b));
                    ProcStatus::Alive {
                        start_secs,
                        start_ticks,
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => ProcStatus::Dead,
                Err(_) => ProcStatus::Alive {
                    start_secs: None,
                    start_ticks: None,
                },
            }
        }
        #[cfg(windows)]
        {
            win_proc::probe_pid(pid)
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            let _ = pid;
            ProcStatus::Alive {
                start_secs: None,
                start_ticks: None,
            }
        }
    }

    fn is_pid_alive(&self, pid: u32) -> bool {
        if pid == std::process::id() {
            return true;
        }
        !matches!(self.probe_pid(pid), ProcStatus::Dead)
    }

    /// Returns `Some(same_boot_id)` if the owner could still belong to the current boot,
    /// or `None` if `boot_id` / `boot_epoch` proves it came from a prior boot.
    fn check_boot_match(&self, owner: &SpillOwner) -> Option<bool> {
        // Prefer kernel boot_id + monotonic start_ticks on Linux so NTP wall-clock steps
        // and VM pause/resume never falsely mark a live process dead or PID-reused.
        if let (Some(recorded_id), Some(cur_id)) = (&owner.boot_id, &self.cur_boot_id) {
            return (recorded_id == cur_id).then_some(true);
        }
        if let (Some(recorded), Some(current)) = (owner.boot_epoch, self.cur_boot_epoch) {
            if !is_same_boot_epoch(recorded, current) {
                return None;
            }
        }
        Some(false)
    }

    fn evaluate_boot_matched_status(
        owner: &SpillOwner,
        same_boot_id: bool,
        status: ProcStatus,
    ) -> bool {
        match status {
            ProcStatus::Dead => false,
            ProcStatus::Alive {
                start_ticks: Some(proc_ticks),
                ..
            } if same_boot_id && owner.start_ticks.is_some() => {
                Some(proc_ticks) == owner.start_ticks
            }
            ProcStatus::Alive {
                start_secs: Some(proc_start),
                ..
            } => {
                // When boot_id matched and start_ticks was recorded on the owner side,
                // keep alive if we could not read proc ticks; otherwise check wall-clock reuse.
                if same_boot_id && owner.start_ticks.is_some() {
                    true
                } else {
                    !is_pid_reused(proc_start, owner.started_at_secs)
                }
            }
            ProcStatus::Alive { .. } => true,
        }
    }

    #[cfg(test)]
    fn evaluate_owner_status(&self, owner: &SpillOwner, status: ProcStatus) -> bool {
        if owner.pid == std::process::id() {
            return true;
        }
        let Some(same_boot_id) = self.check_boot_match(owner) else {
            return false;
        };
        Self::evaluate_boot_matched_status(owner, same_boot_id, status)
    }

    fn is_owner_alive(&self, owner: &SpillOwner) -> bool {
        if owner.pid == std::process::id() {
            return true;
        }
        let Some(same_boot_id) = self.check_boot_match(owner) else {
            return false;
        };
        let status = self.probe_pid(owner.pid);
        Self::evaluate_boot_matched_status(owner, same_boot_id, status)
    }

    fn is_dir_alive(&self, dir_pid: u32, owner: Option<SpillOwner>) -> bool {
        match owner {
            Some(owner) if owner.pid == dir_pid => self.is_owner_alive(&owner),
            _ => self.is_pid_alive(dir_pid),
        }
    }
}

/// Remove orphaned `mgr-<pid>-*` and `.new-mgr-<pid>-*` spill directories under `nvme_dir`
/// whose owning PID is confirmed dead, reused by a newer process, or whose `owner.json` records
/// a previous boot epoch.
///
/// Skips symlinks, non-directories, non-matching names, directories of the current PID unless
/// their owner recorded a lock that is now free, any directory whose `owner.json` is still locked
/// by its owner, and any PID that is alive or whose liveness cannot be verified safely.
/// Directories that cannot be removed are logged and skipped.
/// Returns the number of directories removed.
pub fn reap_orphaned_spill_dirs(nvme_dir: &Path) -> BoltResult<usize> {
    super::verify_existing_default_spill_root(nvme_dir)?;
    let entries = match fs::read_dir(nvme_dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(e.into()),
    };
    let mut reaped = 0usize;
    let current_pid = std::process::id();
    let liveness = LivenessCache::new();
    for entry in entries {
        let entry = match entry {
            Ok(e) => e,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e.into()),
        };
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        let Some(dir_pid) = parse_mgr_pid(&name) else {
            continue;
        };
        let meta = match fs::symlink_metadata(&path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                // Windows denies access while another reaper is deleting the directory.
                tracing::warn!(path = %path.display(), error = %e, "skipping unreadable spill directory");
                continue;
            }
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        // Read before testing the lock: an owner that appears in between would otherwise look like
        // one that recorded a lock and lost it.
        let owner_res = read_owner_file(&path);
        let lock = probe_owner_lock(&path);
        let alive = match (owner_res, lock) {
            (_, OwnerLock::Held) | (Err(_), _) => true,
            (Ok(owner), OwnerLock::Free) => {
                if owner.as_ref().is_some_and(|o| o.locked && o.pid == dir_pid) {
                    false
                } else if dir_pid == current_pid {
                    // A container always running as PID 1 must still clean up after its own crashes.
                    true
                } else {
                    liveness.is_dir_alive(dir_pid, owner)
                }
            }
            (Ok(owner), OwnerLock::Unknown) => {
                if dir_pid == current_pid || owner.as_ref().is_some_and(|o| o.locked) {
                    true
                } else {
                    liveness.is_dir_alive(dir_pid, owner)
                }
            }
            (Ok(owner), OwnerLock::NotFound) => {
                if dir_pid == current_pid {
                    true
                } else {
                    liveness.is_dir_alive(dir_pid, owner)
                }
            }
        };
        if alive {
            continue;
        }
        match fs::remove_dir_all(&path) {
            Ok(()) => {
                reaped += 1;
                tracing::info!(pid = dir_pid, path = %path.display(), "reaped orphaned spill directory");
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(
                    pid = dir_pid,
                    path = %path.display(),
                    error = %e,
                    "failed to reap orphaned spill directory; continuing"
                );
            }
        }
    }
    Ok(reaped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_json_roundtrip_and_boot_epoch_mismatch_detection() {
        let with_boot = SpillOwner {
            pid: 4242,
            started_at_secs: 1_700_000_000,
            boot_epoch: Some(1_699_999_000),
            boot_id: Some("550e8400-e29b-41d4-a716-446655440000".into()),
            start_ticks: Some(54_321),
            locked: false,
        };
        let raw = format_owner_json(&with_boot);
        assert_eq!(parse_owner_json(&raw), Some(with_boot.clone()));
        let locked = SpillOwner {
            locked: true,
            ..with_boot.clone()
        };
        assert_eq!(parse_owner_json(&format_owner_json(&locked)), Some(locked));

        let without_boot = SpillOwner {
            pid: 99,
            started_at_secs: 123,
            boot_epoch: None,
            boot_id: None,
            start_ticks: None,
            locked: false,
        };
        let raw_null = format_owner_json(&without_boot);
        assert_eq!(parse_owner_json(&raw_null), Some(without_boot));

        // Legacy owner.json without boot_id/start_ticks still parses cleanly.
        let legacy = "{\"pid\":77,\"started_at_secs\":555,\"boot_epoch\":100}\n";
        assert_eq!(
            parse_owner_json(legacy),
            Some(SpillOwner {
                pid: 77,
                started_at_secs: 555,
                boot_epoch: Some(100),
                boot_id: None,
                start_ticks: None,
                locked: false,
            })
        );

        assert_eq!(parse_owner_json("{}"), None);
        assert_eq!(
            parse_owner_json("{\"pid\":\"bad\",\"started_at_secs\":1}"),
            None
        );
        assert_eq!(
            parse_owner_json("{\"pid\":123abc,\"started_at_secs\":1,\"boot_epoch\":null}"),
            None
        );
        assert_eq!(parse_u64_field("{\"pid\":123", "pid"), None);
        assert_eq!(
            parse_u64_field("{\"pid\": 123 ,\"started_at_secs\":1}", "pid"),
            Some(123)
        );
        // Ignore matches inside quoted string values or nested objects.
        assert_eq!(
            parse_u64_field("{\"pad\":\"\\\"pid\\\":999\",\"pid\":42}", "pid"),
            Some(42)
        );
        assert_eq!(
            parse_u64_field("{\"meta\":{\"pid\":999},\"pid\":42}", "pid"),
            Some(42)
        );
        // Reject duplicate top-level keys.
        assert_eq!(
            parse_owner_json(
                "{\"pid\":99999999,\"pid\":1234,\"started_at_secs\":1,\"boot_epoch\":null}"
            ),
            None
        );
        assert_eq!(
            parse_u64_field("{\"pid\":99999999,\"pid\":1234}", "pid"),
            None
        );
        assert_eq!(
            parse_u64_field("{\"pad\":\"\\\"pid\\\":999\"}", "pid"),
            None
        );
        assert_eq!(
            parse_id_string_field("{\"boot_id\":\"bad\\\"quote\"}", "boot_id"),
            None
        );
        assert_eq!(parse_id_string_field("{\"boot_id\":\"\"}", "boot_id"), None);

        // Previous boot epoch marks legacy owner dead even if PID matches a live unrelated process.
        let cache = LivenessCache {
            cur_boot_epoch: Some(1_700_000_500),
            cur_boot_id: None,
        };
        assert!(!cache.is_owner_alive(&with_boot));
        // Current process PID is always protected.
        assert!(cache.is_owner_alive(&SpillOwner {
            pid: std::process::id(),
            started_at_secs: 0,
            boot_epoch: Some(1),
            boot_id: Some("old-boot-id".into()),
            start_ticks: Some(1),
            locked: false,
        }));
    }

    #[test]
    fn boot_id_and_start_ticks_ignore_ntp_steps_and_detect_subsecond_pid_reuse() {
        let owner = SpillOwner {
            pid: 4242,
            started_at_secs: 1_700_000_000,
            boot_epoch: Some(1_699_999_000),
            boot_id: Some("550e8400-e29b-41d4-a716-446655440000".into()),
            start_ticks: Some(54_321),
            locked: false,
        };
        // Simulate a 60-second NTP clock jump while boot_id and start_ticks stay identical.
        let same_boot_ntp_shifted = LivenessCache {
            cur_boot_epoch: Some(1_699_999_060),
            cur_boot_id: Some("550e8400-e29b-41d4-a716-446655440000".into()),
        };
        assert!(same_boot_ntp_shifted.evaluate_owner_status(
            &owner,
            ProcStatus::Alive {
                start_secs: Some(1_700_000_060),
                start_ticks: Some(54_321),
            },
        ));
        // Sub-second PID reuse on same boot_id has a different start_ticks and IS detected.
        assert!(!same_boot_ntp_shifted.evaluate_owner_status(
            &owner,
            ProcStatus::Alive {
                start_secs: Some(1_700_000_000),
                start_ticks: Some(54_322),
            },
        ));
        // Different boot_id marks owner dead even if PID, boot_epoch, and start_ticks match.
        let rebooted = LivenessCache {
            cur_boot_epoch: Some(1_699_999_000),
            cur_boot_id: Some("11111111-2222-3333-4444-555555555555".into()),
        };
        assert!(!rebooted.evaluate_owner_status(
            &owner,
            ProcStatus::Alive {
                start_secs: Some(1_700_000_000),
                start_ticks: Some(54_321),
            },
        ));
    }

    #[test]
    fn pid_reuse_start_time_and_proc_stat_parsing() {
        // Long-lived original owner started before or near owner.json timestamp is NOT reused.
        assert!(!is_pid_reused(1_000, 2_000));
        assert!(!is_pid_reused(2_000, 2_000));
        assert!(!is_pid_reused(2_005, 2_000));
        // Strictly more than 5s newer indicates PID reuse.
        assert!(is_pid_reused(2_006, 2_000));
        // Saturating arithmetic avoids overflow near u64::MAX.
        assert!(!is_pid_reused(u64::MAX, u64::MAX));

        // comm field may contain spaces and ')'; field 22 (index 19 after last ')') is starttime in ticks.
        let stat =
            "1234 (weird (proc) name) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 54321 999";
        assert_eq!(
            parse_proc_stat_start_secs(stat, 1_700_000_000),
            Some(1_700_000_543)
        );
        assert_eq!(parse_proc_stat_start_secs("bad line", 1_700_000_000), None);
        assert_eq!(
            parse_proc_stat_start_secs("12 (x) S 1 2", 1_700_000_000),
            None
        );
        // Custom CLK_TCK scaling (and invalid 0 fallback guard).
        assert_eq!(
            parse_proc_stat_start_secs_with_tck(stat, 1_700_000_000, 1000),
            Some(1_700_000_054)
        );
        assert_eq!(
            parse_proc_stat_start_secs_with_tck(stat, 1_700_000_000, 0),
            Some(1_700_054_321)
        );
        assert!(clock_ticks_per_sec() > 0);
    }

    #[test]
    fn parse_mgr_pid_requires_ascii_digits_only() {
        assert_eq!(parse_mgr_pid("mgr-42-1-abcd"), Some(42));
        assert_eq!(parse_mgr_pid(".new-mgr-42-1-abcd"), Some(42));
        assert_eq!(parse_mgr_pid(".new-mgr-0-1-abcd"), None);
        assert_eq!(parse_mgr_pid(".new-mgr-+42-1-abcd"), None);
        assert_eq!(parse_mgr_pid(".new-mgr-42-"), None);
        assert_eq!(parse_mgr_pid("mgr-+42-1-abcd"), None);
        assert_eq!(parse_mgr_pid("mgr--42-1-abcd"), None);
        assert_eq!(parse_mgr_pid("mgr-0-1-abcd"), None);
        assert_eq!(parse_mgr_pid("mgr--1-abcd"), None);
        assert_eq!(parse_mgr_pid("mgr-42-"), None);
        assert_eq!(parse_mgr_pid("mgr-42abc-1-abcd"), None);
        assert_eq!(parse_mgr_pid("other-42-1-abcd"), None);
    }

    #[test]
    fn owner_json_rejects_zero_pid_and_reap_ignores_mismatched_owner_pid() {
        assert_eq!(
            parse_owner_json("{\"pid\":0,\"started_at_secs\":1,\"boot_epoch\":null}"),
            None
        );

        let cache = LivenessCache {
            cur_boot_epoch: Some(1_700_000_500),
            cur_boot_id: None,
        };
        let mismatched = SpillOwner {
            pid: 99_999_999,
            started_at_secs: 1,
            boot_epoch: Some(1),
            boot_id: None,
            start_ticks: None,
            locked: false,
        };
        // A mismatched owner.json pointing at a dead PID/old boot epoch must NOT reap a live dir_pid.
        assert!(cache.is_dir_alive(std::process::id(), Some(mismatched)));
        // Matching owner.json with an old boot epoch IS reaped.
        let stale_matching = SpillOwner {
            pid: 99_999_999,
            started_at_secs: 1,
            boot_epoch: Some(1),
            boot_id: None,
            start_ticks: None,
            locked: false,
        };
        assert!(!cache.is_dir_alive(99_999_999, Some(stale_matching)));
    }

    #[test]
    fn read_owner_file_rejects_oversized_json() {
        let dir = tempfile::tempdir().unwrap();
        let mut oversized = String::from("{\"pid\":42,\"started_at_secs\":1,\"pad\":\"");
        oversized.push_str(&"x".repeat(MAX_OWNER_JSON_BYTES));
        oversized.push_str("\"}");
        assert!(oversized.len() > MAX_OWNER_JSON_BYTES);
        fs::write(dir.path().join(OWNER_FILE_NAME), oversized).unwrap();
        assert_eq!(read_owner_file(dir.path()).unwrap(), None);
    }

    #[cfg(windows)]
    #[test]
    fn windows_probe_pid_reports_current_process_alive_with_start_time() {
        let status = win_proc::probe_pid(std::process::id());
        let ProcStatus::Alive {
            start_secs: Some(start),
            ..
        } = status
        else {
            panic!("expected current process alive with start time, got {status:?}");
        };
        assert!(start > 0);
        assert!(!is_pid_reused(start, start));
        assert!(is_pid_reused(start, start.saturating_sub(60)));
        assert_eq!(win_proc::probe_pid(99_999_999), ProcStatus::Dead);
    }

    #[test]
    fn boot_epoch_comparison_tolerates_minor_ntp_skew() {
        assert!(is_same_boot_epoch(1_700_000_000, 1_700_000_000));
        assert!(is_same_boot_epoch(1_700_000_000, 1_700_000_001));
        assert!(is_same_boot_epoch(1_700_000_001, 1_700_000_000));
        assert!(is_same_boot_epoch(1_700_000_000, 1_700_000_005));
        assert!(!is_same_boot_epoch(1_700_000_000, 1_700_000_006));
        assert!(!is_same_boot_epoch(0, u64::MAX));
    }

    #[test]
    fn write_owner_file_replaces_atomically_and_cleans_temp_on_failure() {
        let dir = tempfile::tempdir().unwrap();
        let owner_path = dir.path().join(OWNER_FILE_NAME);
        let tmp_path = dir.path().join("owner.json.tmp");

        fs::write(&owner_path, "{\"pid\":1,\"started_at_secs\":1}\n").unwrap();
        write_owner_file(dir.path()).unwrap();
        assert!(!tmp_path.exists());
        let written = read_owner_file(dir.path())
            .unwrap()
            .expect("valid owner.json");
        assert_eq!(written.pid, std::process::id());

        // Force rename failure by placing a directory at owner.json; temp file must be cleaned up.
        let fail_dir = tempfile::tempdir().unwrap();
        fs::create_dir(fail_dir.path().join(OWNER_FILE_NAME)).unwrap();
        assert!(write_owner_file(fail_dir.path()).is_err());
        assert!(!fail_dir.path().join("owner.json.tmp").exists());
    }

    #[test]
    fn find_top_level_value_ignores_matches_inside_arrays() {
        assert_eq!(
            parse_u64_field("{\"arr\":[0, \"pid\":999],\"pid\":42}", "pid"),
            Some(42)
        );
        assert_eq!(
            parse_u64_field("{\"arr\":[{\"pid\":999}],\"pid\":42}", "pid"),
            Some(42)
        );
        assert_eq!(parse_u64_field("{\"arr\":[0, \"pid\":999]}", "pid"), None);
    }

    #[test]
    fn reap_orphaned_spill_dirs_continues_past_unremovable_dead_dir() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        let stuck = root.join("mgr-99999997-1-1111111111111111");
        let removable = root.join("mgr-99999996-2-2222222222222222");
        fs::create_dir(&stuck).unwrap();
        fs::create_dir(&removable).unwrap();
        let lock_file = stuck.join("locked.bolt");
        fs::write(&lock_file, b"busy").unwrap();
        fs::write(removable.join("orphan.bolt"), b"bye").unwrap();

        #[cfg(windows)]
        let _guard = {
            use std::os::windows::fs::OpenOptionsExt;
            // Exclusive share_mode(0) prevents remove_dir_all from deleting the file on Windows.
            fs::OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&lock_file)
                .unwrap()
        };
        #[cfg(unix)]
        let _guard = {
            use std::os::unix::fs::PermissionsExt;
            let orig = fs::metadata(&stuck).unwrap().permissions();
            let mut ro = orig.clone();
            ro.set_mode(0o500);
            fs::set_permissions(&stuck, ro).unwrap();
            struct RestorePerms(std::path::PathBuf, fs::Permissions);
            impl Drop for RestorePerms {
                fn drop(&mut self) {
                    let _ = fs::set_permissions(&self.0, self.1.clone());
                }
            }
            RestorePerms(stuck.clone(), orig)
        };

        // As root on Unix chmod 0o500 still allows deletion, so assert accordingly.
        let reaped = reap_orphaned_spill_dirs(root).expect("must continue past unremovable dir");
        assert!(
            !removable.exists(),
            "removable dead dir must still be reaped"
        );
        if stuck.exists() {
            assert_eq!(reaped, 1);
        } else {
            assert_eq!(reaped, 2);
        }
    }

    #[test]
    fn reap_skips_dir_whose_owner_lock_is_held() {
        let root = tempfile::tempdir().unwrap();
        // PID looks dead here, as it does for an owner living in another PID namespace.
        let live = root.path().join("mgr-99999999-1-abcd");
        fs::create_dir(&live).unwrap();
        let owner_lock = write_owner_file(&live).unwrap();
        assert_eq!(reap_orphaned_spill_dirs(root.path()).unwrap(), 0);
        assert!(live.exists());

        drop(owner_lock);
        assert_eq!(reap_orphaned_spill_dirs(root.path()).unwrap(), 1);
        assert!(!live.exists());
    }

    #[test]
    fn reap_removes_own_pid_dir_left_by_a_crashed_predecessor() {
        let root = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        // Same PID as this process, as after a restart of a container that always runs as PID 1.
        let crashed = root.path().join(format!("mgr-{pid}-1-aaaa"));
        let live = root.path().join(format!("mgr-{pid}-2-bbbb"));
        let unlocked_version = root.path().join(format!("mgr-{pid}-3-cccc"));
        let foreign_owner = root.path().join(format!("mgr-{pid}-4-dddd"));
        for dir in [&crashed, &live, &unlocked_version, &foreign_owner] {
            fs::create_dir(dir).unwrap();
        }
        drop(write_owner_file(&crashed).unwrap());
        let _held = write_owner_file(&live).unwrap();
        fs::write(
            unlocked_version.join(OWNER_FILE_NAME),
            format!("{{\"pid\":{pid},\"started_at_secs\":1}}"),
        )
        .unwrap();
        fs::write(
            foreign_owner.join(OWNER_FILE_NAME),
            "{\"pid\":99999999,\"started_at_secs\":1,\"locked\":1}",
        )
        .unwrap();

        assert_eq!(reap_orphaned_spill_dirs(root.path()).unwrap(), 1);
        assert!(!crashed.exists());
        assert!(live.exists() && unlocked_version.exists() && foreign_owner.exists());
    }

    #[test]
    fn owners_starting_while_others_reap_keep_their_directories() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let root = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        reap_orphaned_spill_dirs(root.path()).unwrap();
                    }
                });
            }
            let owners: Vec<_> = (0..4)
                .map(|owner| {
                    let root = root.path();
                    scope.spawn(move || {
                        for i in 0..150 {
                            let dir = root.join(format!("mgr-{pid}-{owner}-{i:04x}"));
                            fs::create_dir(&dir).unwrap();
                            let lock = write_owner_file(&dir).map_err(|e| format!("start: {e}"))?;
                            std::thread::yield_now();
                            if !dir.join(OWNER_FILE_NAME).is_file() {
                                return Err("live directory was reaped".to_owned());
                            }
                            drop(lock);
                        }
                        Ok(())
                    })
                })
                .collect();
            let results: Vec<_> = owners.into_iter().map(|o| o.join().unwrap()).collect();
            done.store(true, Ordering::Relaxed);
            for result in results {
                result.unwrap();
            }
        });
    }

    #[test]
    fn reap_keeps_unreadable_or_readonly_owner_file_alive() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("mgr-99999998-1-abcd");
        fs::create_dir(&dir).unwrap();
        let owner_path = dir.join(OWNER_FILE_NAME);
        fs::write(
            &owner_path,
            "{\"pid\":99999998,\"started_at_secs\":1,\"locked\":1}",
        )
        .unwrap();

        let mut perms = fs::metadata(&owner_path).unwrap().permissions();
        #[cfg(windows)]
        {
            perms.set_readonly(true);
            fs::set_permissions(&owner_path, perms).unwrap();
            assert_eq!(reap_orphaned_spill_dirs(root.path()).unwrap(), 0);
            assert!(dir.exists());

            let mut writable = fs::metadata(&owner_path).unwrap().permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            writable.set_readonly(false);
            let _ = fs::set_permissions(&owner_path, writable);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            perms.set_mode(0o000);
            fs::set_permissions(&owner_path, perms).unwrap();
            // Skip strict assertion when running as root (chmod 0o000 stays readable).
            if read_owner_file(&dir).is_err() {
                assert_eq!(reap_orphaned_spill_dirs(root.path()).unwrap(), 0);
                assert!(dir.exists());
            }
            let mut restore = fs::metadata(&owner_path).unwrap().permissions();
            restore.set_mode(0o600);
            let _ = fs::set_permissions(&owner_path, restore);
        }
    }

    #[test]
    fn reap_removes_unlocked_locked_owner_dir_for_other_alive_pid() {
        const CHILD_ENV: &str = "BOLT_TEST_REAP_OTHER_ALIVE_PID_CHILD";
        const TEST_NAME: &str =
            "spill::reap::tests::reap_removes_unlocked_locked_owner_dir_for_other_alive_pid";
        if std::env::var_os(CHILD_ENV).is_some() {
            let mut buf = [0u8; 1];
            let _ = io::stdin().read(&mut buf);
            return;
        }

        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD_ENV, "1")
            .args(["--exact", TEST_NAME])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let child_pid = child.id();

        let root = tempfile::tempdir().unwrap();
        let stale = root.path().join(format!("mgr-{child_pid}-1-abcd"));
        fs::create_dir(&stale).unwrap();
        fs::write(
            stale.join(OWNER_FILE_NAME),
            format!("{{\"pid\":{child_pid},\"started_at_secs\":1,\"locked\":1}}"),
        )
        .unwrap();

        let reaped = reap_orphaned_spill_dirs(root.path()).unwrap();
        drop(child.stdin.take());
        let _ = child.wait();

        assert_eq!(reaped, 1);
        assert!(!stale.exists());
    }

    #[test]
    fn reap_handles_staging_dirs_by_owner_liveness() {
        const CHILD_ENV: &str = "BOLT_TEST_REAP_STAGING_DIR_ALIVE_CHILD";
        const TEST_NAME: &str = "spill::reap::tests::reap_handles_staging_dirs_by_owner_liveness";
        if std::env::var_os(CHILD_ENV).is_some() {
            let mut buf = [0u8; 1];
            let _ = io::stdin().read(&mut buf);
            return;
        }

        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .env(CHILD_ENV, "1")
            .args(["--exact", TEST_NAME])
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let child_pid = child.id();

        let root = tempfile::tempdir().unwrap();
        let own_staging = root
            .path()
            .join(format!(".new-mgr-{}-1-aaaa", std::process::id()));
        let live_child_staging = root.path().join(format!(".new-mgr-{child_pid}-2-bbbb"));
        let dead_staging = root.path().join(".new-mgr-99999998-3-cccc");
        for dir in [&own_staging, &live_child_staging, &dead_staging] {
            fs::create_dir(dir).unwrap();
        }

        let reaped = reap_orphaned_spill_dirs(root.path()).unwrap();
        drop(child.stdin.take());
        let _ = child.wait();

        assert!(own_staging.exists(), "must never reap own staging dir");
        assert!(
            live_child_staging.exists(),
            "must never reap a live process's staging dir"
        );
        #[cfg(any(target_os = "linux", windows))]
        {
            assert_eq!(reaped, 1);
            assert!(
                !dead_staging.exists(),
                "dead PID staging dir must be reaped"
            );
        }
        #[cfg(not(any(target_os = "linux", windows)))]
        {
            assert_eq!(reaped, 0);
            assert!(dead_staging.exists());
        }
    }
}
