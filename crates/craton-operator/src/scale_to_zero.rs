// SPDX-License-Identifier: BUSL-1.1

//! Scale-to-zero GPU gateway proxy coordinating idle suspension, PTX cubin
//! cache metadata persistence, and sub-300ms warm resume.

use std::collections::{HashSet, VecDeque};
use std::io::Read;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bolt_core_spi::{ptx_cache_key, BoltError, BoltResult, ExecutionTier};
use ed25519_dalek::{Signer, SigningKey, VerifyingKey};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::crds::WarehousePhase;

const MAX_HOT_PTX_ENTRIES: usize = 10_000;
/// Maximum permitted byte length for a PTX target architecture string (e.g. `"sm_90"`).
pub const MAX_PTX_ARCH_LEN: usize = 64;
/// Maximum permitted byte length for a PTX cache key (`"{arch}_{64-hex-sha256}"`).
const MAX_PTX_CACHE_KEY_LEN: usize = MAX_PTX_ARCH_LEN + 65;
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_HWM_BYTES: u64 = 1024;
const DEFAULT_MAX_QUEUED_REQUESTS: usize = 1024;
const DEFAULT_WAKE_TIMEOUT: Duration = Duration::from_secs(30);
const MANIFEST_SIGN_DOMAIN: &[u8] = b"craton-ptx-manifest-ed25519-v1\0";

mod arc_str_serde {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &Arc<str>, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(v)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<str>, D::Error> {
        String::deserialize(d).map(Arc::from)
    }
}

/// Metadata for a single compiled PTX cubin persisted across scale-to-zero cycles.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PtxCacheEntry {
    #[serde(with = "arc_str_serde")]
    pub cache_key: Arc<str>,
    pub arch: String,
    pub size_bytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PtxCacheManifest {
    warehouse: String,
    saved_at_ms: u64,
    entries: Vec<PtxCacheEntry>,
    manifest_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    signature_hex: Option<String>,
}

/// Outcome returned by [`ScaleToZeroGateway::tick_idle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuspendReport {
    pub suspended: bool,
    pub phase: WarehousePhase,
    pub replicas: u32,
    pub flushed_entries: usize,
    pub manifest_path: Option<PathBuf>,
}

/// Metadata returned to the gateway caller after [`ScaleToZeroGateway::handle_incoming_query`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeMetadata {
    pub was_suspended: bool,
    pub phase: WarehousePhase,
    pub replicas: u32,
    pub restored_entries: usize,
    pub restore_elapsed_ms: u128,
    pub query_timestamp_ms: u64,
    pub execution_tier: ExecutionTier,
}

/// A running query, returned by [`ScaleToZeroGateway::handle_incoming_query`].
///
/// Hold it until the query's last result is delivered: the warehouse is not suspended while one
/// exists, and its idle time starts when the last one drops, also on an error or a panic.
/// Dereferences to the [`ResumeMetadata`] of the query's arrival.
#[must_use = "dropping this ends the query, after which the warehouse may be suspended"]
pub struct ActiveQuery {
    state: Arc<Mutex<GatewayState>>,
    metadata: ResumeMetadata,
    started: Instant,
}

impl ActiveQuery {
    /// Counts the query as active; `state` is the locked content of `shared`.
    fn start(
        shared: &Arc<Mutex<GatewayState>>,
        state: &mut GatewayState,
        metadata: ResumeMetadata,
        entered: Instant,
    ) -> BoltResult<Self> {
        let next_active = state.active_queries.checked_add(1).ok_or_else(|| {
            BoltError::Conflict("ScaleToZeroGateway active_queries counter overflow".to_string())
        })?;
        let elapsed_ms = u64::try_from(entered.elapsed().as_millis()).unwrap_or(u64::MAX);
        let activity_ms = metadata.query_timestamp_ms.saturating_add(elapsed_ms);
        state.active_queries = next_active;
        state.last_query_ms = state.last_query_ms.max(activity_ms);
        Ok(Self {
            state: Arc::clone(shared),
            metadata,
            started: entered,
        })
    }
}

impl Deref for ActiveQuery {
    type Target = ResumeMetadata;

    fn deref(&self) -> &ResumeMetadata {
        &self.metadata
    }
}

impl std::fmt::Debug for ActiveQuery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ActiveQuery").field(&self.metadata).finish()
    }
}

impl Drop for ActiveQuery {
    fn drop(&mut self) {
        let ran_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let ended_ms = self.metadata.query_timestamp_ms.saturating_add(ran_ms);
        let mut state = self.state.lock();
        state.active_queries -= 1;
        // Skip advancing if a backwards clock step moved `last_query_ms` behind this query's start.
        if state.last_query_ms >= self.metadata.query_timestamp_ms {
            state.last_query_ms = state.last_query_ms.max(ended_ms);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestHighWaterState {
    last_saved_at_ms: u64,
}

#[derive(Clone)]
enum CachedResumeError {
    SecurityViolation(String),
    Serialization(String),
    Io(std::io::ErrorKind, String),
    Other(String),
}

impl CachedResumeError {
    fn from_bolt_error(err: &BoltError) -> Self {
        match err {
            BoltError::SecurityViolation(msg) => Self::SecurityViolation(msg.clone()),
            BoltError::Serialization(msg) => Self::Serialization(msg.clone()),
            BoltError::Io(io_err) => Self::Io(io_err.kind(), io_err.to_string()),
            other => Self::Other(other.to_string()),
        }
    }

    fn to_bolt_error(&self) -> BoltError {
        match self {
            Self::SecurityViolation(msg) => BoltError::SecurityViolation(msg.clone()),
            Self::Serialization(msg) => BoltError::Serialization(msg.clone()),
            Self::Io(kind, msg) => BoltError::Io(std::io::Error::new(*kind, msg.clone())),
            Self::Other(msg) => BoltError::Internal(msg.clone()),
        }
    }
}

struct GatewayState {
    phase: WarehousePhase,
    current_replicas: u32,
    active_queries: u32,
    /// Start of the idle time: the last moment a query was known to be running.
    last_query_ms: u64,
    /// A manifest from before this process started has not been merged into the hot cache yet.
    restore_pending: bool,
    last_saved_at_ms: Option<u64>,
    queued_requests: usize,
    resume_generation: u64,
    last_resume_failure: Option<(u64, CachedResumeError)>,
    hot_ptx_cache: VecDeque<PtxCacheEntry>,
    hot_ptx_keys: HashSet<Arc<str>>,
}

struct PhaseRollbackGuard<'a> {
    gateway: &'a ScaleToZeroGateway,
    rollback_phase: WarehousePhase,
    rollback_replicas: Option<u32>,
    armed: bool,
}

impl Drop for PhaseRollbackGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.gateway.state.lock();
            state.phase = self.rollback_phase;
            if let Some(replicas) = self.rollback_replicas {
                state.current_replicas = replicas;
            }
            self.gateway.phase_cv.notify_all();
        }
    }
}

struct QueueSlotGuard<'a> {
    gateway: &'a ScaleToZeroGateway,
    armed: bool,
}

impl Drop for QueueSlotGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            let mut state = self.gateway.state.lock();
            state.queued_requests = state.queued_requests.saturating_sub(1);
        }
    }
}

/// Always-on CPU gateway state machine managing GPU warehouse scale-to-zero.
///
/// # Restart and damaged manifests
///
/// A manifest left by an earlier process is loaded and verified on first use: by the first
/// query, or by the first [`Self::tick_idle`] that suspends, before it writes a new manifest.
///
/// A missing or unreadable manifest only costs a cold start; an unreadable one is renamed to
/// `<warehouse>.ptx_manifest.json.corrupt`. A manifest that fails its rollback check (even
/// without a key configured), or that parses and fails its digest, signature, or warehouse check
/// with a key configured, is an error on every use until an operator removes or repairs the file.
///
/// # Writable `cache_dir` Requirement
///
/// When `cache_dir` exists on disk, it must be mounted **writable** by the
/// operator process. [`Self::new`], [`Self::tick_idle`], and
/// [`Self::handle_incoming_query`] lock a cross-process high-water lockfile
/// (`.<warehouse>.ptx_manifest.hwm.json.lock`) inside `cache_dir` and
/// atomically persist manifest and high-water updates; a read-only mount will
/// fail with a `PermissionDenied` error stating that `cache_dir` must be
/// writable.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
/// use craton_operator::{ScaleToZeroGateway, WarehousePhase};
///
/// let dir = tempfile::tempdir()?;
/// let gw = ScaleToZeroGateway::new("wh-doc", 60, 0, 4, dir.path(), 0)?
///     .with_max_queued_requests(128)
///     .with_wake_timeout(Duration::from_secs(5));
/// gw.register_ptx_entry(".entry scan() {}", "sm_90", 512);
/// assert!(gw.tick_idle(60_000)?.suspended);
/// assert_eq!(gw.phase(), WarehousePhase::Suspended);
///
/// let resumed = gw.handle_incoming_query(65_000)?;
/// assert!(resumed.was_suspended);
/// assert_eq!(resumed.restored_entries, 1);
/// assert_eq!(gw.phase(), WarehousePhase::Running);
/// # Ok::<(), bolt_core_spi::BoltError>(())
/// ```
pub struct ScaleToZeroGateway {
    warehouse: String,
    idle_suspend_seconds: u64,
    min_replicas: u32,
    max_replicas: u32,
    cache_dir: PathBuf,
    max_queued_requests: usize,
    wake_timeout: Duration,
    manifest_signing_key: Option<SigningKey>,
    manifest_verifying_key: Option<VerifyingKey>,
    state: Arc<Mutex<GatewayState>>,
    phase_cv: Condvar,
    #[cfg(test)]
    manifest_read_attempts: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    manifest_read_gate: Mutex<Option<(Arc<std::sync::Barrier>, Arc<std::sync::Barrier>)>>,
}

impl ScaleToZeroGateway {
    pub fn new(
        warehouse: impl Into<String>,
        idle_suspend_seconds: u64,
        min_replicas: u32,
        max_replicas: u32,
        cache_dir: impl Into<PathBuf>,
        initial_timestamp_ms: u64,
    ) -> BoltResult<Self> {
        let warehouse = warehouse.into();
        validate_warehouse_filename(&warehouse)?;
        if idle_suspend_seconds == 0 {
            return Err(BoltError::InvalidArgument(
                "ScaleToZeroGateway idle_suspend_seconds must be >= 1".to_string(),
            ));
        }
        if max_replicas == 0 {
            return Err(BoltError::InvalidArgument(
                "ScaleToZeroGateway max_replicas must be >= 1".to_string(),
            ));
        }
        if min_replicas > max_replicas {
            return Err(BoltError::InvalidArgument(format!(
                "ScaleToZeroGateway min_replicas ({min_replicas}) exceeds max_replicas ({max_replicas})"
            )));
        }
        let cache_dir = cache_dir.into();
        let (last_saved_at_ms, restore_pending) = if cache_dir.is_dir() {
            let hwm_path = manifest_high_water_path_for(&cache_dir, &warehouse);
            let _lock = acquire_hwm_lock(&hwm_path)?;
            let last_saved_at_ms = load_manifest_high_water(&hwm_path)?;
            // When existence cannot be checked, let the first use report why.
            let restore_pending = manifest_path_for(&cache_dir, &warehouse)
                .try_exists()
                .unwrap_or(true);
            (last_saved_at_ms, restore_pending)
        } else {
            (None, false)
        };
        let initial_replicas = min_replicas.max(1);
        Ok(Self {
            warehouse,
            idle_suspend_seconds,
            min_replicas,
            max_replicas,
            cache_dir,
            max_queued_requests: DEFAULT_MAX_QUEUED_REQUESTS,
            wake_timeout: DEFAULT_WAKE_TIMEOUT,
            manifest_signing_key: None,
            manifest_verifying_key: None,
            state: Arc::new(Mutex::new(GatewayState {
                phase: WarehousePhase::Running,
                current_replicas: initial_replicas,
                active_queries: 0,
                last_query_ms: initial_timestamp_ms,
                restore_pending,
                last_saved_at_ms,
                queued_requests: 0,
                resume_generation: 0,
                last_resume_failure: None,
                hot_ptx_cache: VecDeque::new(),
                hot_ptx_keys: HashSet::new(),
            })),
            phase_cv: Condvar::new(),
            #[cfg(test)]
            manifest_read_attempts: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            manifest_read_gate: Mutex::new(None),
        })
    }

    /// Sets the maximum number of concurrent requests allowed to wait while the
    /// gateway transitions through [`WarehousePhase::Suspending`] or
    /// [`WarehousePhase::Resuming`]. Additional waiters receive
    /// [`BoltError::Conflict`]. Defaults to `1024`.
    pub fn with_max_queued_requests(mut self, max: usize) -> Self {
        self.max_queued_requests = max;
        self
    }

    /// Sets the maximum time a queued query waits for an in-flight suspend or
    /// resume transition before returning [`BoltError::Timeout`]. Defaults to
    /// 30 seconds.
    pub fn with_wake_timeout(mut self, timeout: Duration) -> Self {
        self.wake_timeout = timeout;
        self
    }

    /// Configures an Ed25519 signing seed used to sign persisted PTX cache
    /// manifests written during [`Self::tick_idle`]. Also derives and sets the
    /// matching verifying key if none was explicitly configured via
    /// [`Self::with_manifest_verifying_key`].
    pub fn with_manifest_signing_key(mut self, signing_seed: [u8; 32]) -> Self {
        let sk = SigningKey::from_bytes(&signing_seed);
        self.manifest_verifying_key
            .get_or_insert_with(|| sk.verifying_key());
        self.manifest_signing_key = Some(sk);
        self
    }

    /// Configures an Ed25519 public verifying key required to authenticate
    /// persisted PTX cache manifests on resume. When absent, unsigned manifests
    /// remain accepted and only SHA-256 integrity is verified.
    pub fn with_manifest_verifying_key(
        mut self,
        verifying_key_bytes: [u8; 32],
    ) -> BoltResult<Self> {
        let vk = VerifyingKey::from_bytes(&verifying_key_bytes).map_err(|_| {
            BoltError::SecurityViolation("invalid Ed25519 PTX manifest verifying key".to_string())
        })?;
        self.manifest_verifying_key = Some(vk);
        Ok(self)
    }

    pub fn warehouse(&self) -> &str {
        &self.warehouse
    }

    pub fn idle_suspend_seconds(&self) -> u64 {
        self.idle_suspend_seconds
    }

    pub fn max_replicas(&self) -> u32 {
        self.max_replicas
    }

    pub fn phase(&self) -> WarehousePhase {
        self.state.lock().phase
    }

    pub fn current_replicas(&self) -> u32 {
        self.state.lock().current_replicas
    }

    /// Last moment a query was known to be running, from which idle time counts.
    pub fn last_query_ms(&self) -> u64 {
        self.state.lock().last_query_ms
    }

    /// Queries whose [`ActiveQuery`] is still held.
    pub fn active_queries(&self) -> u32 {
        self.state.lock().active_queries
    }

    pub fn cached_entry_count(&self) -> usize {
        self.state.lock().hot_ptx_cache.len()
    }

    /// Registers a compiled PTX cubin entry in the bounded hot in-memory metadata cache (O(1) dedup).
    ///
    /// If `arch` exceeds [`MAX_PTX_ARCH_LEN`] bytes, it is truncated at a UTF-8 character
    /// boundary with a warning so oversized architecture strings cannot DoS manifest flushes.
    /// ASCII control characters are stripped; if the resulting `arch` is empty or
    /// contains path separators (`/`, `\`) or `..`, the entry is skipped with a warning
    /// so `tick_idle` never writes a manifest that resume rejects.
    pub fn register_ptx_entry(&self, ptx_source: &str, arch: &str, size_bytes: usize) -> String {
        let sanitized: String;
        let bounded_arch = if crate::has_ascii_control(arch) {
            let mut buf = String::with_capacity(arch.len().min(MAX_PTX_ARCH_LEN));
            for ch in arch.chars() {
                if ch.is_ascii_control() {
                    continue;
                }
                if buf.len() + ch.len_utf8() > MAX_PTX_ARCH_LEN {
                    break;
                }
                buf.push(ch);
            }
            tracing::warn!(
                warehouse = %self.warehouse,
                original_len = arch.len(),
                sanitized_len = buf.len(),
                "sanitizing control characters in PTX arch string in register_ptx_entry"
            );
            sanitized = buf;
            sanitized.as_str()
        } else if arch.len() > MAX_PTX_ARCH_LEN {
            let mut end = MAX_PTX_ARCH_LEN;
            while end > 0 && !arch.is_char_boundary(end) {
                end -= 1;
            }
            tracing::warn!(
                warehouse = %self.warehouse,
                original_len = arch.len(),
                max_len = MAX_PTX_ARCH_LEN,
                truncated_len = end,
                "truncating oversized PTX arch string in register_ptx_entry"
            );
            &arch[..end]
        } else {
            arch
        };
        if !is_valid_ptx_arch(bounded_arch) {
            tracing::warn!(
                warehouse = %self.warehouse,
                "skipping PTX cache entry with invalid arch in register_ptx_entry"
            );
            return ptx_cache_key(ptx_source, "");
        }
        self.insert_ptx_entry(ptx_source, bounded_arch, size_bytes)
    }

    /// Fallible variant of [`Self::register_ptx_entry`] that rejects empty `arch` values,
    /// ASCII control characters, path separators (`/`, `\`), parent traversal (`..`), or
    /// `arch` values exceeding [`MAX_PTX_ARCH_LEN`] bytes with [`BoltError::InvalidArgument`].
    pub fn try_register_ptx_entry(
        &self,
        ptx_source: &str,
        arch: &str,
        size_bytes: usize,
    ) -> BoltResult<String> {
        if arch.len() > MAX_PTX_ARCH_LEN {
            return Err(BoltError::InvalidArgument(format!(
                "PTX arch length ({}) exceeds MAX_PTX_ARCH_LEN ({MAX_PTX_ARCH_LEN})",
                arch.len()
            )));
        }
        if !is_valid_ptx_arch(arch) {
            return Err(BoltError::InvalidArgument(
                "PTX arch must be non-empty and must not contain ASCII control characters, '/', '\\', or '..'"
                    .to_string(),
            ));
        }
        Ok(self.insert_ptx_entry(ptx_source, arch, size_bytes))
    }

    fn insert_ptx_entry(&self, ptx_source: &str, arch: &str, size_bytes: usize) -> String {
        let cache_key = ptx_cache_key(ptx_source, arch);
        let key_arc: Arc<str> = Arc::from(cache_key.as_str());
        let mut state = self.state.lock();
        if state.hot_ptx_keys.insert(Arc::clone(&key_arc)) {
            if state.hot_ptx_cache.len() >= MAX_HOT_PTX_ENTRIES {
                if let Some(evicted) = state.hot_ptx_cache.pop_front() {
                    state.hot_ptx_keys.remove(&evicted.cache_key);
                }
            }
            state.hot_ptx_cache.push_back(PtxCacheEntry {
                cache_key: key_arc,
                arch: arch.to_string(),
                size_bytes,
            });
        }
        cache_key
    }

    pub fn manifest_path(&self) -> PathBuf {
        manifest_path_for(&self.cache_dir, &self.warehouse)
    }

    fn manifest_high_water_path(&self) -> PathBuf {
        manifest_high_water_path_for(&self.cache_dir, &self.warehouse)
    }

    /// Checks idle elapsed time; when no query is active, `idle >= idle_suspend_seconds` and
    /// `min_replicas == 0`, flushes PTX cache metadata to disk (outside the state lock)
    /// and scales to `0`.
    ///
    /// If the clock stepped back behind the last activity, the idle time restarts at `now_ms`.
    pub fn tick_idle(&self, now_ms: u64) -> BoltResult<SuspendReport> {
        self.tick_idle_with_writer(now_ms, crate::write_file_atomic)
    }

    fn tick_idle_with_writer(
        &self,
        now_ms: u64,
        write_manifest: impl FnOnce(&Path, &[u8]) -> BoltResult<()>,
    ) -> BoltResult<SuspendReport> {
        let (prev_phase, restore_pending, in_mem_hwm, idle_ms, mut entries, mut flushed_keys) = {
            let mut state = self.state.lock();
            // An active or queued query keeps the idle time at zero, below any threshold.
            if state.active_queries > 0 || state.queued_requests > 0 || now_ms < state.last_query_ms
            {
                state.last_query_ms = now_ms;
            }
            let idle_ms = now_ms.saturating_sub(state.last_query_ms);
            let threshold_ms = self.idle_suspend_seconds.saturating_mul(1000);

            if state.phase != WarehousePhase::Running
                || self.min_replicas > 0
                || idle_ms < threshold_ms
            {
                return Ok(SuspendReport {
                    suspended: false,
                    phase: state.phase,
                    replicas: state.current_replicas,
                    flushed_entries: 0,
                    manifest_path: None,
                });
            }

            let prev_phase = state.phase;
            state.phase = WarehousePhase::Suspending;
            state.last_resume_failure = None;
            let entries: Vec<PtxCacheEntry> = state.hot_ptx_cache.iter().cloned().collect();
            let flushed_keys: HashSet<Arc<str>> =
                entries.iter().map(|e| Arc::clone(&e.cache_key)).collect();
            (
                prev_phase,
                state.restore_pending,
                state.last_saved_at_ms,
                idle_ms,
                entries,
                flushed_keys,
            )
        };

        // Perform blocking serialization and fsync outside the state lock so
        // `Suspending` is observable and readers are never blocked on disk I/O.
        // A Drop rollback guard ensures panics during disk I/O cannot wedge `phase`.
        let mut rollback = PhaseRollbackGuard {
            gateway: self,
            rollback_phase: prev_phase,
            rollback_replicas: None,
            armed: true,
        };
        let hwm_path = self.manifest_high_water_path();
        // Hold one cross-process lock across merge -> save so two active instances
        // sharing `(cache_dir, warehouse)` cannot drop each other's entries.
        let lock = acquire_hwm_lock(&hwm_path)?;
        let disk_hwm = load_manifest_high_water(&hwm_path)?;
        if restore_pending || disk_hwm != in_mem_hwm {
            let (disk_entries, added_keys) = self.restore_manifest_entries_under_lock(disk_hwm)?;
            if !disk_entries.is_empty() {
                let cap = (entries.len() + disk_entries.len()).min(MAX_HOT_PTX_ENTRIES);
                let mut merged = Vec::with_capacity(cap);
                let mut seen = HashSet::with_capacity(cap);
                for entry in entries.iter().rev().chain(disk_entries.iter().rev()) {
                    if merged.len() >= MAX_HOT_PTX_ENTRIES {
                        break;
                    }
                    if seen.insert(Arc::clone(&entry.cache_key)) {
                        merged.push(entry.clone());
                    }
                }
                merged.reverse();
                entries = merged;
            }
            flushed_keys.extend(added_keys);
        }
        let flushed_entries = entries.len();
        let path = self.manifest_path();
        self.save_manifest_under_lock(&hwm_path, disk_hwm, now_ms, entries, |bytes| {
            write_manifest(&path, bytes)
        })?;
        drop(lock);

        let mut state = self.state.lock();
        rollback.armed = false;
        // Remove only the entries captured in the flushed snapshot so concurrent
        // `register_ptx_entry` calls made during disk I/O are preserved.
        state
            .hot_ptx_cache
            .retain(|e| !flushed_keys.contains(&e.cache_key));
        for key in &flushed_keys {
            state.hot_ptx_keys.remove(key);
        }
        state.current_replicas = 0;
        state.phase = WarehousePhase::Suspended;
        self.phase_cv.notify_all();

        let phase = state.phase;
        drop(state);

        tracing::info!(
            warehouse = %self.warehouse,
            flushed_entries,
            idle_ms,
            "suspended idle GPU warehouse to zero replicas"
        );

        Ok(SuspendReport {
            suspended: true,
            phase,
            replicas: 0,
            flushed_entries,
            manifest_path: Some(path),
        })
    }

    /// Signs `entries` into a manifest newer than every earlier one and writes it.
    /// Caller must hold `StateFileLock` for `hwm_path`.
    fn save_manifest_under_lock(
        &self,
        hwm_path: &Path,
        disk_hwm: Option<u64>,
        now_ms: u64,
        entries: Vec<PtxCacheEntry>,
        write: impl FnOnce(&[u8]) -> BoltResult<()>,
    ) -> BoltResult<()> {
        let last_saved_at_ms = self.state.lock().last_saved_at_ms.max(disk_hwm);
        let saved_at_ms =
            last_saved_at_ms.map_or(now_ms, |prev| prev.saturating_add(1).max(now_ms));
        let entries_json = serialize_entries_json(&entries)?;
        if entries_json.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(BoltError::Serialization(format!(
                "PTX cache manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes (entries={} bytes)",
                entries_json.len()
            )));
        }
        let digest =
            compute_manifest_sha256_from_entries_json(&self.warehouse, saved_at_ms, &entries_json);
        let signature_hex = self
            .manifest_signing_key
            .as_ref()
            .map(|sk| sign_manifest_digest(sk, &digest));
        let bytes = assemble_manifest_json(
            &self.warehouse,
            saved_at_ms,
            &entries_json,
            &digest,
            signature_hex.as_deref(),
        )?;
        // The new high-water mark outdates the old manifest, so remove it first: a crash
        // before the new manifest is written then means a cold start, not a rollback error.
        match std::fs::remove_file(self.manifest_path()) {
            Err(err) if err.kind() != std::io::ErrorKind::NotFound => return Err(err.into()),
            _ => {}
        }
        // Persist the monotonic high-water mark before writing the manifest so a crash
        // between the two writes never allows replay of an older manifest.
        write_manifest_high_water(hwm_path, saved_at_ms)?;
        // Advance the in-memory mark before `write`, so a failure or panic there
        // keeps it synchronized with disk.
        {
            let mut state = self.state.lock();
            state.last_saved_at_ms = state.last_saved_at_ms.max(Some(saved_at_ms));
        }
        write(&bytes)
    }

    /// Loads the manifest under the cross-process lock, merges it into the hot cache and
    /// returns how many entries were added.
    fn restore_manifest(&self) -> BoltResult<usize> {
        let hwm_path = self.manifest_high_water_path();
        // Serialize cross-process HWM reload + manifest read so a peer instance
        // cannot replay an older manifest or observe a torn (HWM, manifest) pair.
        let (_lock, disk_hwm) = if self.cache_dir.is_dir() {
            let lock = acquire_hwm_lock(&hwm_path)?;
            let disk_hwm = load_manifest_high_water(&hwm_path)?;
            (Some(lock), disk_hwm)
        } else {
            (None, None)
        };
        self.restore_manifest_entries_under_lock(disk_hwm)
            .map(|(_, added)| added.len())
    }

    /// Merges the on-disk manifest into the hot cache; caller holds `StateFileLock` when `cache_dir` exists.
    /// Returns all entries read from disk and the keys newly inserted into the hot cache.
    fn restore_manifest_entries_under_lock(
        &self,
        disk_hwm: Option<u64>,
    ) -> BoltResult<(Vec<PtxCacheEntry>, Vec<Arc<str>>)> {
        let min_saved_at_ms = {
            let mut state = self.state.lock();
            state.last_saved_at_ms = state.last_saved_at_ms.max(disk_hwm);
            state.last_saved_at_ms
        };
        let manifest = self.load_manifest(min_saved_at_ms)?;

        let mut state = self.state.lock();
        state.restore_pending = false;
        let Some(manifest) = manifest else {
            return Ok((Vec::new(), Vec::new()));
        };
        state.last_saved_at_ms = state.last_saved_at_ms.max(Some(manifest.saved_at_ms));
        // Merge older manifest entries at the front only while capacity remains so newer
        // entries registered while suspended are never evicted; count only new inserts.
        let mut added_keys = Vec::new();
        for entry in manifest.entries.iter().rev() {
            if state.hot_ptx_cache.len() >= MAX_HOT_PTX_ENTRIES {
                break;
            }
            if state.hot_ptx_keys.insert(Arc::clone(&entry.cache_key)) {
                added_keys.push(Arc::clone(&entry.cache_key));
                state.hot_ptx_cache.push_front(entry.clone());
            }
        }
        Ok((manifest.entries, added_keys))
    }

    /// Reads and verifies the manifest; `None` means a cold start (missing or corrupt file).
    fn load_manifest(&self, min_saved_at_ms: Option<u64>) -> BoltResult<Option<PtxCacheManifest>> {
        let path = self.manifest_path();
        let keyed = self.manifest_signing_key.is_some() || self.manifest_verifying_key.is_some();
        let err = match read_manifest(&path) {
            Ok(manifest) => {
                match verify_manifest(
                    &manifest,
                    &self.warehouse,
                    self.manifest_verifying_key.as_ref(),
                    min_saved_at_ms,
                ) {
                    Ok(()) => return Ok(Some(manifest)),
                    // Never quarantine rollback or signature/tamper errors as corrupt cold starts.
                    Err(err @ BoltError::SecurityViolation(_)) => return Err(err),
                    // Well-formed but wrong: with a key configured this is tampering.
                    Err(err) if keyed => return Err(err),
                    Err(err) => err,
                }
            }
            Err(BoltError::Io(io_err)) if io_err.kind() == std::io::ErrorKind::NotFound => {
                tracing::warn!(
                    warehouse = %self.warehouse,
                    path = %path.display(),
                    "PTX cache manifest missing; falling back to cold start"
                );
                return Ok(None);
            }
            Err(err @ BoltError::Io(_)) => return Err(err),
            Err(err) => err,
        };
        let quarantine = path.with_extension("json.corrupt");
        let renamed = std::fs::rename(&path, &quarantine);
        tracing::error!(
            warehouse = %self.warehouse,
            path = %path.display(),
            quarantine = %quarantine.display(),
            ?renamed,
            error = %err,
            "corrupt PTX cache manifest set aside; falling back to cold start"
        );
        Ok(None)
    }

    /// Handles an incoming query; if suspended, transitions to [`WarehousePhase::Resuming`],
    /// restores PTX cache metadata from disk outside the state lock (falling back to a cold
    /// resume if the manifest file is missing or corrupt), verifies the manifest SHA-256 (and
    /// Ed25519 signature when configured via [`Self::with_manifest_verifying_key`]), and
    /// transitions back to [`WarehousePhase::Running`]. The first query after a restart restores
    /// the manifest of the earlier process the same way.
    ///
    /// The query counts as active until the returned [`ActiveQuery`] is dropped.
    ///
    /// Callers arriving during an in-flight [`WarehousePhase::Suspending`] or
    /// [`WarehousePhase::Resuming`] transition share a bounded wait queue configured by
    /// [`Self::with_max_queued_requests`] and wait at most [`Self::with_wake_timeout`]:
    /// if the queue is full this returns [`BoltError::Conflict`], and if the deadline
    /// expires before the transition finishes this returns [`BoltError::Timeout`].
    pub fn handle_incoming_query(&self, now_ms: u64) -> BoltResult<ActiveQuery> {
        let entered = Instant::now();
        // Declare guard outside the mutex guard scope so on panic unwind `state`
        // unlocks before `QueueSlotGuard::drop` re-acquires it to release the slot.
        let mut queue_guard = QueueSlotGuard {
            gateway: self,
            armed: false,
        };
        let (prev_phase, my_gen) = {
            let mut state = self.state.lock();
            if matches!(
                state.phase,
                WarehousePhase::Resuming | WarehousePhase::Suspending
            ) {
                if state.queued_requests >= self.max_queued_requests {
                    return Err(BoltError::Conflict(format!(
                        "ScaleToZeroGateway '{}' wake queue full ({}/{})",
                        self.warehouse, state.queued_requests, self.max_queued_requests
                    )));
                }
                let observed_gen = state.resume_generation;
                let deadline = Instant::now().checked_add(self.wake_timeout);
                state.queued_requests += 1;
                queue_guard.armed = true;
                let mut timed_out = false;
                while matches!(
                    state.phase,
                    WarehousePhase::Resuming | WarehousePhase::Suspending
                ) {
                    match deadline {
                        Some(dl) => {
                            if self.phase_cv.wait_until(&mut state, dl).timed_out() {
                                timed_out = matches!(
                                    state.phase,
                                    WarehousePhase::Resuming | WarehousePhase::Suspending
                                );
                                break;
                            }
                        }
                        None => self.phase_cv.wait(&mut state),
                    }
                }
                state.queued_requests = state.queued_requests.saturating_sub(1);
                queue_guard.armed = false;
                if timed_out {
                    return Err(BoltError::Timeout(format!(
                        "ScaleToZeroGateway '{}' wake timed out after {:?}",
                        self.warehouse, self.wake_timeout
                    )));
                }
                if state.phase == WarehousePhase::Suspended || state.restore_pending {
                    if let Some((fail_gen, ref cached_err)) = state.last_resume_failure {
                        if fail_gen.wrapping_sub(observed_gen) < (u64::MAX / 2) {
                            return Err(cached_err.to_bolt_error());
                        }
                    }
                }
            }

            if state.phase != WarehousePhase::Suspended && !state.restore_pending {
                let metadata = ResumeMetadata {
                    was_suspended: false,
                    phase: state.phase,
                    replicas: state.current_replicas,
                    restored_entries: 0,
                    restore_elapsed_ms: 0,
                    query_timestamp_ms: now_ms,
                    execution_tier: tier_for_replicas(state.current_replicas),
                };
                return ActiveQuery::start(&self.state, &mut state, metadata, entered);
            }

            let prev_phase = state.phase;
            state.phase = WarehousePhase::Resuming;
            state.resume_generation = state.resume_generation.wrapping_add(1);
            state.last_resume_failure = None;
            (prev_phase, state.resume_generation)
        };

        let was_suspended = prev_phase == WarehousePhase::Suspended;

        // Perform blocking disk read & SHA-256 verification outside the state lock.
        // A Drop rollback guard ensures panics during disk I/O cannot wedge `phase`.
        let mut rollback = PhaseRollbackGuard {
            gateway: self,
            rollback_phase: prev_phase,
            rollback_replicas: was_suspended.then_some(0),
            armed: true,
        };
        let start = Instant::now();
        #[cfg(test)]
        {
            self.manifest_read_attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let gate = self.manifest_read_gate.lock().take();
            if let Some((entered, release)) = gate {
                entered.wait();
                release.wait();
            }
        }
        let restored_entries = match self.restore_manifest() {
            Ok(count) => count,
            Err(err) => {
                // Share the failure with concurrent waiters of this generation so queued queries
                // fail immediately without thundering-herd re-reads of the same bad manifest.
                // `rollback` then restores the phase and wakes them.
                self.state.lock().last_resume_failure =
                    Some((my_gen, CachedResumeError::from_bolt_error(&err)));
                return Err(err);
            }
        };

        let mut state = self.state.lock();
        rollback.armed = false;
        state.last_resume_failure = None;
        let target_replicas = self.min_replicas.clamp(1, self.max_replicas);
        state.current_replicas = target_replicas;
        state.phase = WarehousePhase::Running;
        let restore_elapsed_ms = start.elapsed().as_millis();
        self.phase_cv.notify_all();
        let metadata = ResumeMetadata {
            was_suspended,
            phase: state.phase,
            replicas: target_replicas,
            restored_entries,
            restore_elapsed_ms,
            query_timestamp_ms: now_ms,
            execution_tier: tier_for_replicas(target_replicas),
        };
        let query = ActiveQuery::start(&self.state, &mut state, metadata, entered)?;
        drop(state);

        tracing::info!(
            warehouse = %self.warehouse,
            restored_entries,
            restore_elapsed_ms,
            replicas = target_replicas,
            was_suspended,
            "restored GPU warehouse PTX cache"
        );

        Ok(query)
    }
}

fn tier_for_replicas(replicas: u32) -> ExecutionTier {
    if replicas > 1 {
        ExecutionTier::GpuDistributed
    } else {
        ExecutionTier::Gpu
    }
}

fn is_windows_reserved_name(name: &str) -> bool {
    matches!(name.len(), 3 | 4)
        && (name.eq_ignore_ascii_case("CON")
            || name.eq_ignore_ascii_case("PRN")
            || name.eq_ignore_ascii_case("AUX")
            || name.eq_ignore_ascii_case("NUL")
            || (name.len() == 4
                && (name.as_bytes()[..3].eq_ignore_ascii_case(b"COM")
                    || name.as_bytes()[..3].eq_ignore_ascii_case(b"LPT"))
                && matches!(name.as_bytes()[3], b'1'..=b'9')))
}

fn validate_warehouse_filename(name: &str) -> BoltResult<()> {
    let valid = !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        && !is_windows_reserved_name(name);
    if !valid {
        return Err(BoltError::InvalidArgument(format!(
            "invalid warehouse name '{name}': must be 1..=128 ASCII alphanumeric, '-', or '_' chars and not a Windows reserved device name"
        )));
    }
    Ok(())
}

fn serialize_entries_json(entries: &[PtxCacheEntry]) -> BoltResult<Vec<u8>> {
    serde_json::to_vec(entries)
        .map_err(|e| BoltError::Serialization(format!("failed to serialize PTX entries: {e}")))
}

fn compute_manifest_sha256_from_entries_json(
    warehouse: &str,
    saved_at_ms: u64,
    entries_json: &[u8],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"craton-ptx-manifest-v1\0");
    hasher.update(warehouse.as_bytes());
    hasher.update([0u8]);
    hasher.update(saved_at_ms.to_be_bytes());
    hasher.update(entries_json);
    hex::encode(hasher.finalize())
}

fn compute_manifest_sha256(
    warehouse: &str,
    saved_at_ms: u64,
    entries: &[PtxCacheEntry],
) -> BoltResult<String> {
    let canonical = serialize_entries_json(entries)?;
    Ok(compute_manifest_sha256_from_entries_json(
        warehouse,
        saved_at_ms,
        &canonical,
    ))
}

fn assemble_manifest_json(
    warehouse: &str,
    saved_at_ms: u64,
    entries_json: &[u8],
    manifest_sha256: &str,
    signature_hex: Option<&str>,
) -> BoltResult<Vec<u8>> {
    let mut buf = Vec::with_capacity(
        entries_json
            .len()
            .saturating_add(256)
            .min(MAX_MANIFEST_BYTES as usize),
    );
    let ser_err = |e: serde_json::Error| {
        BoltError::Serialization(format!("failed to serialize PTX manifest: {e}"))
    };
    buf.extend_from_slice(br#"{"warehouse":"#);
    serde_json::to_writer(&mut buf, warehouse).map_err(ser_err)?;
    buf.extend_from_slice(br#","saved_at_ms":"#);
    serde_json::to_writer(&mut buf, &saved_at_ms).map_err(ser_err)?;
    buf.extend_from_slice(br#","entries":"#);
    buf.extend_from_slice(entries_json);
    buf.extend_from_slice(br#","manifest_sha256":"#);
    serde_json::to_writer(&mut buf, manifest_sha256).map_err(ser_err)?;
    if let Some(sig) = signature_hex {
        buf.extend_from_slice(br#","signature_hex":"#);
        serde_json::to_writer(&mut buf, sig).map_err(ser_err)?;
    }
    buf.push(b'}');
    if buf.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes (got {})",
            buf.len()
        )));
    }
    Ok(buf)
}

fn manifest_sign_message(manifest_sha256: &str) -> Vec<u8> {
    let mut msg = Vec::with_capacity(MANIFEST_SIGN_DOMAIN.len() + manifest_sha256.len());
    msg.extend_from_slice(MANIFEST_SIGN_DOMAIN);
    msg.extend_from_slice(manifest_sha256.as_bytes());
    msg
}

fn sign_manifest_digest(signing_key: &SigningKey, manifest_sha256: &str) -> String {
    let msg = manifest_sign_message(manifest_sha256);
    hex::encode(signing_key.sign(&msg).to_bytes())
}

fn verify_manifest_signature(
    verifying_key: &VerifyingKey,
    manifest_sha256: &str,
    signature_hex: Option<&str>,
) -> BoltResult<()> {
    let sig_hex = signature_hex.ok_or_else(|| {
        BoltError::SecurityViolation(
            "PTX cache manifest is missing required Ed25519 signature".to_string(),
        )
    })?;
    let sig = crate::decode_ed25519_signature(sig_hex)
        .map_err(|msg| BoltError::SecurityViolation(format!("{msg} in PTX cache manifest")))?;
    let msg = manifest_sign_message(manifest_sha256);
    verifying_key.verify_strict(&msg, &sig).map_err(|_| {
        BoltError::SecurityViolation(
            "PTX cache manifest Ed25519 signature verification failed".to_string(),
        )
    })
}

fn acquire_hwm_lock(hwm_path: &Path) -> BoltResult<crate::StateFileLock> {
    crate::StateFileLock::acquire(
        hwm_path,
        "PTX manifest high-water",
        "cache_dir",
        BoltError::Internal,
    )
}

fn manifest_path_for(cache_dir: &Path, warehouse: &str) -> PathBuf {
    cache_dir.join(format!("{warehouse}.ptx_manifest.json"))
}

fn manifest_high_water_path_for(cache_dir: &Path, warehouse: &str) -> PathBuf {
    cache_dir.join(format!("{warehouse}.ptx_manifest.hwm.json"))
}

fn load_manifest_high_water(path: &Path) -> BoltResult<Option<u64>> {
    match crate::open_regular_file_no_follow(path) {
        Ok(file) => {
            let mut bytes = Vec::new();
            file.take(MAX_HWM_BYTES + 1).read_to_end(&mut bytes)?;
            if bytes.len() as u64 > MAX_HWM_BYTES {
                return Err(BoltError::Serialization(format!(
                    "PTX manifest high-water state {} exceeds maximum size of {MAX_HWM_BYTES} bytes",
                    path.display()
                )));
            }
            let hwm: ManifestHighWaterState = serde_json::from_slice(&bytes).map_err(|e| {
                BoltError::Serialization(format!(
                    "corrupt PTX manifest high-water state {}: {e}",
                    path.display()
                ))
            })?;
            Ok(Some(hwm.last_saved_at_ms))
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

fn write_manifest_high_water(path: &Path, last_saved_at_ms: u64) -> BoltResult<()> {
    let bytes = serde_json::to_vec(&ManifestHighWaterState { last_saved_at_ms }).map_err(|e| {
        BoltError::Serialization(format!("failed to serialize PTX manifest high-water: {e}"))
    })?;
    crate::write_file_atomic(path, &bytes)
}

#[cfg(test)]
fn serialize_manifest(manifest: &PtxCacheManifest) -> BoltResult<Vec<u8>> {
    let bytes = serde_json::to_vec(manifest)
        .map_err(|e| BoltError::Serialization(format!("failed to serialize PTX manifest: {e}")))?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes (got {})",
            bytes.len()
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
fn write_manifest_atomic(path: &Path, manifest: &PtxCacheManifest) -> BoltResult<()> {
    let bytes = serialize_manifest(manifest)?;
    crate::write_file_atomic(path, &bytes)
}

fn contains_path_sep_or_parent(s: &str) -> bool {
    s.contains(['/', '\\']) || s.contains("..")
}

fn is_valid_ptx_arch(arch: &str) -> bool {
    !arch.is_empty()
        && arch.len() <= MAX_PTX_ARCH_LEN
        && !crate::has_ascii_control(arch)
        && !contains_path_sep_or_parent(arch)
}

fn is_valid_ptx_cache_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= MAX_PTX_CACHE_KEY_LEN
        && !crate::has_ascii_control(key)
        && !contains_path_sep_or_parent(key)
}

fn read_manifest(path: &Path) -> BoltResult<PtxCacheManifest> {
    let file = crate::open_regular_file_no_follow(path)?;
    let mut bytes = Vec::new();
    file.take(MAX_MANIFEST_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MANIFEST_BYTES {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest exceeds maximum size of {MAX_MANIFEST_BYTES} bytes"
        )));
    }
    serde_json::from_slice(&bytes)
        .map_err(|e| BoltError::Serialization(format!("corrupt PTX cache manifest: {e}")))
}

fn verify_manifest_entry(entry: &PtxCacheEntry) -> BoltResult<()> {
    if !is_valid_ptx_arch(&entry.arch) {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest contains invalid entry arch (len={})",
            entry.arch.len()
        )));
    }
    if !is_valid_ptx_cache_key(entry.cache_key.as_ref()) {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest contains invalid entry cache_key (len={})",
            entry.cache_key.len()
        )));
    }
    Ok(())
}

fn verify_manifest(
    manifest: &PtxCacheManifest,
    expected_warehouse: &str,
    verifying_key: Option<&VerifyingKey>,
    min_saved_at_ms: Option<u64>,
) -> BoltResult<()> {
    if manifest.warehouse != expected_warehouse {
        return Err(BoltError::Serialization(format!(
            "PTX manifest warehouse mismatch: expected '{expected_warehouse}', got '{}'",
            manifest.warehouse
        )));
    }
    if manifest.entries.len() > MAX_HOT_PTX_ENTRIES {
        return Err(BoltError::Serialization(format!(
            "PTX cache manifest exceeds maximum entry count of {MAX_HOT_PTX_ENTRIES} (got {})",
            manifest.entries.len()
        )));
    }
    manifest
        .entries
        .iter()
        .try_for_each(verify_manifest_entry)?;
    let computed =
        compute_manifest_sha256(expected_warehouse, manifest.saved_at_ms, &manifest.entries)?;
    if computed != manifest.manifest_sha256 {
        return Err(BoltError::Serialization(
            "PTX cache manifest integrity check failed".to_string(),
        ));
    }
    if let Some(vk) = verifying_key {
        verify_manifest_signature(vk, &computed, manifest.signature_hex.as_deref())?;
    }
    if let Some(min_ts) = min_saved_at_ms {
        if manifest.saved_at_ms < min_ts {
            return Err(BoltError::SecurityViolation(format!(
                "PTX cache manifest rollback rejected: saved_at_ms ({}) < last_saved_at_ms ({min_ts})",
                manifest.saved_at_ms
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    fn read_and_verify_manifest(path: &Path, warehouse: &str) -> BoltResult<PtxCacheManifest> {
        let manifest = read_manifest(path)?;
        verify_manifest(&manifest, warehouse, None, None)?;
        Ok(manifest)
    }

    fn with_test_keys(gw: ScaleToZeroGateway) -> ScaleToZeroGateway {
        let seed = [0x5au8; 32];
        let vk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
        gw.with_manifest_signing_key(seed)
            .with_manifest_verifying_key(vk)
            .expect("vk")
    }

    #[test]
    fn ensure_parent_dir_skips_empty_parent_for_cwd_manifest() {
        crate::ensure_parent_dir(Path::new("wh-cwd.ptx_manifest.json"))
            .expect("empty parent directory should be a no-op");
    }

    #[test]
    fn bounded_wake_queue_rejects_overflow_and_times_out_cleanly() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = Arc::new(
            ScaleToZeroGateway::new("wh-queue", 10, 0, 2, dir.path(), 0)
                .expect("gw")
                .with_max_queued_requests(1)
                .with_wake_timeout(Duration::from_millis(80)),
        );
        // Hold the gateway in Resuming so incoming queries enter the bounded wait queue.
        gw.state.lock().phase = WarehousePhase::Resuming;

        let gw_waiter = Arc::clone(&gw);
        let waiter = thread::spawn(move || gw_waiter.handle_incoming_query(1_000));
        while gw.state.lock().queued_requests == 0 {
            thread::yield_now();
        }

        // Second concurrent waiter exceeds max_queued_requests (1) and receives Conflict.
        let overflow = gw.handle_incoming_query(1_001);
        assert!(
            matches!(overflow, Err(BoltError::Conflict(_))),
            "expected Conflict backpressure, got {overflow:?}"
        );

        // First waiter times out because phase stays Resuming past wake_timeout.
        let timed_out = waiter.join().expect("join waiter");
        assert!(
            matches!(timed_out, Err(BoltError::Timeout(_))),
            "expected Timeout, got {timed_out:?}"
        );
        assert_eq!(gw.state.lock().queued_requests, 0);

        // Once the transition finishes, subsequent queries succeed (slot was released).
        gw.state.lock().phase = WarehousePhase::Running;
        let ok = gw.handle_incoming_query(2_000).expect("query after finish");
        assert_eq!(ok.phase, WarehousePhase::Running);
    }

    #[test]
    fn zero_max_queued_requests_rejects_immediately_during_transition() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-zero-q", 10, 0, 2, dir.path(), 0)
            .expect("gw")
            .with_max_queued_requests(0);
        gw.state.lock().phase = WarehousePhase::Suspending;
        let err = gw.handle_incoming_query(1_000);
        assert!(matches!(err, Err(BoltError::Conflict(_))), "{err:?}");
        assert_eq!(gw.state.lock().queued_requests, 0);
    }

    #[test]
    fn oversized_manifest_write_is_rejected_and_rolls_back_phase() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-oversize-unit", 5, 0, 2, dir.path(), 0).expect("gw");
        let huge_key: Arc<str> = Arc::from("k".repeat(17 * 1024 * 1024));
        {
            let mut state = gw.state.lock();
            state.hot_ptx_keys.insert(Arc::clone(&huge_key));
            state.hot_ptx_cache.push_back(PtxCacheEntry {
                cache_key: huge_key,
                arch: "sm_90".to_string(),
                size_bytes: 128,
            });
        }
        assert!(gw.tick_idle(5_000).is_err());
        assert_eq!(gw.phase(), WarehousePhase::Running);
        assert!(!gw.manifest_path().exists());
    }

    #[test]
    fn ptx_arch_length_bounded_in_register_and_rejected_in_try_register() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-arch-cap", 5, 0, 2, dir.path(), 0).expect("gw");
        // Multi-byte UTF-8 boundary: 63 ASCII 'a' + 2-byte 'é' = 65 bytes -> truncates cleanly to 63 bytes.
        let mut oversized_utf8 = "a".repeat(MAX_PTX_ARCH_LEN - 1);
        oversized_utf8.push('é');
        assert_eq!(oversized_utf8.len(), MAX_PTX_ARCH_LEN + 1);

        let err = gw
            .try_register_ptx_entry(".entry k() {}", &oversized_utf8, 64)
            .expect_err("try_register_ptx_entry must reject oversized arch");
        assert!(matches!(err, BoltError::InvalidArgument(_)), "{err:?}");
        assert_eq!(gw.cached_entry_count(), 0);

        let key = gw.register_ptx_entry(".entry k() {}", &oversized_utf8, 64);
        assert_eq!(gw.cached_entry_count(), 1);
        let entry = gw.state.lock().hot_ptx_cache.front().cloned().unwrap();
        assert_eq!(entry.arch.len(), MAX_PTX_ARCH_LEN - 1);
        assert_eq!(entry.arch, "a".repeat(MAX_PTX_ARCH_LEN - 1));
        assert_eq!(entry.cache_key.as_ref(), key);

        // Exact boundary arch succeeds via try_register_ptx_entry.
        let exact = "b".repeat(MAX_PTX_ARCH_LEN);
        gw.try_register_ptx_entry(".entry k2() {}", &exact, 64)
            .expect("arch of exact MAX_PTX_ARCH_LEN must succeed");
        assert_eq!(gw.cached_entry_count(), 2);

        // Gateway suspends cleanly instead of rolling back on oversized arch.
        let report = gw.tick_idle(5_000).expect("suspend succeeds");
        assert!(report.suspended);
        assert_eq!(gw.phase(), WarehousePhase::Suspended);
    }

    #[test]
    fn read_and_verify_manifest_rejects_invalid_entry_arch() {
        let dir = tempfile::tempdir().expect("tempdir");
        for (case, bad_arch) in [
            ("empty", String::new()),
            ("oversized", "a".repeat(MAX_PTX_ARCH_LEN + 1)),
            ("ctrl_nl", "sm_90\n".to_string()),
            ("ctrl_nul", "sm_\090".to_string()),
            ("ctrl_del", "sm_90\x7f".to_string()),
        ] {
            let warehouse = format!("wh-bad-arch-{case}");
            let path = dir.path().join(format!("{warehouse}.ptx_manifest.json"));
            let entries = vec![PtxCacheEntry {
                cache_key: Arc::from("key-1"),
                arch: bad_arch,
                size_bytes: 64,
            }];
            let digest = compute_manifest_sha256(&warehouse, 100, &entries).expect("digest");
            let manifest = PtxCacheManifest {
                warehouse: warehouse.clone(),
                saved_at_ms: 100,
                entries,
                manifest_sha256: digest,
                signature_hex: None,
            };
            write_manifest_atomic(&path, &manifest).expect("write manifest");
            let err = read_and_verify_manifest(&path, &warehouse)
                .expect_err("invalid arch must be rejected");
            assert!(
                matches!(err, BoltError::Serialization(_)),
                "case={case}: expected Serialization error, got {err:?}"
            );
        }
    }

    #[test]
    fn queue_slot_guard_releases_slot_on_unwind() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-q-guard", 10, 0, 2, dir.path(), 0).expect("gw");
        gw.state.lock().queued_requests = 1;
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = QueueSlotGuard {
                gateway: &gw,
                armed: true,
            };
            panic!("simulated panic while waiting in queue");
        }));
        assert!(res.is_err());
        assert_eq!(gw.state.lock().queued_requests, 0);
    }

    #[test]
    fn invalid_ptx_arch_cannot_brick_suspend_resume_cycle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-arch-brick", 5, 0, 2, dir.path(), 0).expect("gw");

        // try_register_ptx_entry rejects empty and ASCII control-character arch values.
        for bad in ["", "sm_90\n", "sm_\090", "sm_90\x7f", "\r\t"] {
            let err = gw
                .try_register_ptx_entry(".entry bad() {}", bad, 64)
                .expect_err("try_register_ptx_entry must reject invalid arch");
            assert!(
                matches!(err, BoltError::InvalidArgument(_)),
                "{bad:?}: {err:?}"
            );
        }
        assert_eq!(gw.cached_entry_count(), 0);

        // register_ptx_entry skips empty/control-only entries and strips control chars.
        gw.register_ptx_entry(".entry empty() {}", "", 64);
        gw.register_ptx_entry(".entry ctrl_only() {}", "\0\n\x7f", 64);
        assert_eq!(gw.cached_entry_count(), 0);

        let key = gw.register_ptx_entry(".entry ok() {}", "sm_\090\n", 128);
        assert_eq!(gw.cached_entry_count(), 1);
        let stored = gw.state.lock().hot_ptx_cache.front().cloned().unwrap();
        assert_eq!(stored.arch, "sm_90");
        assert_eq!(stored.cache_key.as_ref(), key);

        // Full suspend -> resume round-trip succeeds instead of wedging in Suspended.
        let susp = gw.tick_idle(5_000).expect("suspend succeeds");
        assert!(susp.suspended);
        assert_eq!(susp.flushed_entries, 1);
        let resumed = gw.handle_incoming_query(6_000).expect("resume succeeds");
        assert!(resumed.was_suspended);
        assert_eq!(resumed.restored_entries, 1);
        assert_eq!(gw.phase(), WarehousePhase::Running);
    }

    #[test]
    fn warm_resume_rejects_rolled_back_manifest_timestamp() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = with_test_keys(
            ScaleToZeroGateway::new("wh-rollback", 5, 0, 2, dir.path(), 0).expect("gw"),
        );
        gw.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(gw.tick_idle(10_000).expect("first suspend").suspended);
        let old_manifest = std::fs::read(gw.manifest_path()).expect("save old manifest");

        drop(gw.handle_incoming_query(12_000).expect("first resume"));
        gw.register_ptx_entry(".entry v2() {}", "sm_90", 128);
        assert!(gw.tick_idle(20_000).expect("second suspend").suspended);
        let new_manifest = std::fs::read(gw.manifest_path()).expect("save new manifest");

        // Replace on-disk manifest with the older valid manifest and confirm rejection.
        std::fs::write(gw.manifest_path(), &old_manifest).expect("write old manifest");
        let err = gw
            .handle_incoming_query(25_000)
            .expect_err("older saved_at_ms manifest must be rejected");
        assert!(
            matches!(err, BoltError::SecurityViolation(ref msg) if msg.contains("rollback")),
            "unexpected error: {err:?}"
        );
        assert_eq!(gw.phase(), WarehousePhase::Suspended);
        assert_eq!(gw.current_replicas(), 0);

        // Restoring the latest manifest allows resume cleanly.
        std::fs::write(gw.manifest_path(), &new_manifest).expect("restore new manifest");
        let resumed = gw.handle_incoming_query(26_000).expect("resume latest");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 2);
    }

    #[test]
    fn backwards_clock_step_on_suspend_does_not_brick_resume() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-clock-step", 5, 0, 2, dir.path(), 0).expect("gw");
        gw.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(gw.tick_idle(20_000).expect("first suspend").suspended);

        // Resume with an earlier wall-clock timestamp (e.g. NTP step backwards).
        drop(gw.handle_incoming_query(1_000).expect("first resume"));
        gw.register_ptx_entry(".entry v2() {}", "sm_90", 128);
        assert!(gw.tick_idle(10_000).expect("second suspend").suspended);

        // Manifest saved_at_ms was clamped monotonically so resume must succeed.
        let resumed = gw.handle_incoming_query(11_000).expect("second resume");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 2);
    }

    #[test]
    fn signed_manifest_rollback_rejected_across_restart_and_same_ms_monotonic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seed = [0x91u8; 32];
        let sk = SigningKey::from_bytes(&seed);
        let vk = sk.verifying_key().to_bytes();

        let make_gw = || {
            ScaleToZeroGateway::new("wh-restart-hwm", 5, 0, 2, dir.path(), 0)
                .expect("gw")
                .with_manifest_signing_key(seed)
                .with_manifest_verifying_key(vk)
                .expect("vk")
        };

        let gw1 = make_gw();
        gw1.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(gw1.tick_idle(10_000).expect("first suspend").suspended);
        let m1_bytes = std::fs::read(gw1.manifest_path()).expect("read m1");
        let m1: PtxCacheManifest = serde_json::from_slice(&m1_bytes).expect("parse m1");

        // Second suspend at the EXACT same timestamp must produce strictly larger saved_at_ms.
        // Resume at 4_000 keeps idle_ms = 10_000 - 4_000 >= 5_000 so tick_idle(10_000) suspends.
        drop(gw1.handle_incoming_query(4_000).expect("resume 1"));
        gw1.register_ptx_entry(".entry v2() {}", "sm_90", 128);
        assert!(
            gw1.tick_idle(10_000)
                .expect("second same-ms suspend")
                .suspended
        );
        let m2_bytes = std::fs::read(gw1.manifest_path()).expect("read m2");
        let m2: PtxCacheManifest = serde_json::from_slice(&m2_bytes).expect("parse m2");
        assert!(
            m2.saved_at_ms > m1.saved_at_ms,
            "expected strictly increasing saved_at_ms for same-ms suspends: m1={}, m2={}",
            m1.saved_at_ms,
            m2.saved_at_ms
        );
        drop(gw1);

        // Restart gateway on same cache_dir; it must remember m2.saved_at_ms and reject m1 replay.
        let gw2 = make_gw();
        std::fs::write(gw2.manifest_path(), &m1_bytes).expect("replay old signed m1");
        gw2.state.lock().phase = WarehousePhase::Suspended;
        let err = gw2
            .handle_incoming_query(15_000)
            .expect_err("replayed older signed manifest must be rejected after restart");
        assert!(
            matches!(err, BoltError::SecurityViolation(ref msg) if msg.contains("rollback")),
            "unexpected error: {err:?}"
        );

        // Restoring m2 allows clean resume after restart.
        std::fs::write(gw2.manifest_path(), &m2_bytes).expect("restore m2");
        let resumed = gw2.handle_incoming_query(16_000).expect("resume m2");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 2);
        drop(gw2);

        // Even if restarted and suspended at an older wall-clock timestamp, saved_at_ms stays > m2.
        let gw3 = make_gw();
        gw3.register_ptx_entry(".entry v3() {}", "sm_90", 256);
        assert!(
            gw3.tick_idle(10_000)
                .expect("suspend after restart")
                .suspended
        );
        let m3_bytes = std::fs::read(gw3.manifest_path()).expect("read m3");
        let m3: PtxCacheManifest = serde_json::from_slice(&m3_bytes).expect("parse m3");
        assert!(m3.saved_at_ms > m2.saved_at_ms);
    }

    #[test]
    fn concurrent_waiters_share_resume_failure_without_rereading_manifest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));

        let gw = with_test_keys(
            ScaleToZeroGateway::new("wh-shared-fail", 5, 0, 2, dir.path(), 0).expect("gw"),
        );
        gw.register_ptx_entry(".entry ok() {}", "sm_90", 64);
        assert!(gw.tick_idle(10_000).expect("suspend").suspended);
        let valid_manifest = std::fs::read(gw.manifest_path()).expect("save valid manifest");
        let tampered = String::from_utf8(valid_manifest.clone())
            .expect("utf8")
            .replace("\"size_bytes\":64", "\"size_bytes\":65");
        std::fs::write(gw.manifest_path(), tampered).expect("tamper with manifest");

        *gw.manifest_read_gate.lock() = Some((Arc::clone(&entered), Arc::clone(&release)));
        let gw = Arc::new(gw);

        let gw_leader = Arc::clone(&gw);
        let leader = thread::spawn(move || gw_leader.handle_incoming_query(15_000));
        entered.wait();

        const WAITERS: usize = 4;
        let waiters: Vec<_> = (0..WAITERS)
            .map(|i| {
                let gw_w = Arc::clone(&gw);
                thread::spawn(move || gw_w.handle_incoming_query(15_001 + i as u64))
            })
            .collect();
        while gw.state.lock().queued_requests < WAITERS {
            thread::yield_now();
        }

        // Release the leader to read the tampered manifest and notify all waiters.
        release.wait();

        let leader_err = leader.join().expect("join leader").expect_err("must fail");
        assert!(
            matches!(leader_err, BoltError::Serialization(_)),
            "{leader_err:?}"
        );
        for w in waiters {
            let err = w
                .join()
                .expect("join waiter")
                .expect_err("waiter must fail");
            assert!(
                matches!(err, BoltError::Serialization(ref msg) if msg.contains("integrity check failed")),
                "unexpected waiter error: {err:?}"
            );
        }
        assert_eq!(
            gw.manifest_read_attempts
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "concurrent waiters must share failure instead of re-reading the tampered manifest"
        );
        assert_eq!(gw.phase(), WarehousePhase::Suspended);

        // Once the tampered file is fixed and a fresh query arrives after drain, the same gateway
        // clears the cached failure and resumes cleanly.
        std::fs::write(gw.manifest_path(), &valid_manifest).expect("restore valid manifest");
        let resumed = gw
            .handle_incoming_query(20_000)
            .expect("fresh resume succeeds");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 1);
        assert_eq!(
            gw.manifest_read_attempts
                .load(std::sync::atomic::Ordering::SeqCst),
            2
        );
    }

    #[test]
    fn shared_manifest_hwm_reloads_under_lock_and_never_rolls_back() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seed_gw =
            ScaleToZeroGateway::new("wh-shared-hwm", 5, 0, 2, dir.path(), 0).expect("seed");
        seed_gw.register_ptx_entry(".entry init() {}", "sm_90", 64);
        assert!(seed_gw.tick_idle(10_000).expect("seed suspend").suspended);

        let gw_a = ScaleToZeroGateway::new("wh-shared-hwm", 5, 0, 2, dir.path(), 0).expect("gw_a");
        let gw_b = ScaleToZeroGateway::new("wh-shared-hwm", 5, 0, 2, dir.path(), 0).expect("gw_b");
        assert_eq!(gw_a.state.lock().last_saved_at_ms, Some(10_000));
        assert_eq!(gw_b.state.lock().last_saved_at_ms, Some(10_000));

        // gw_b advances on-disk HWM to 50_000 while gw_a still holds stale in-memory 10_000.
        gw_b.register_ptx_entry(".entry b() {}", "sm_90", 128);
        assert!(gw_b.tick_idle(50_000).expect("gw_b suspend").suspended);

        // gw_a suspends at earlier wall-clock 20_000; it must reload 50_000 under lock and bump to 50_001.
        gw_a.register_ptx_entry(".entry a() {}", "sm_90", 256);
        assert!(gw_a.tick_idle(20_000).expect("gw_a suspend").suspended);

        let disk_hwm = load_manifest_high_water(&gw_a.manifest_high_water_path())
            .expect("load hwm")
            .expect("hwm present");
        let manifest: PtxCacheManifest =
            serde_json::from_slice(&std::fs::read(gw_a.manifest_path()).expect("read manifest"))
                .expect("parse manifest");
        assert_eq!(disk_hwm, 50_001);
        assert_eq!(manifest.saved_at_ms, 50_001);
        assert_eq!(gw_a.state.lock().last_saved_at_ms, Some(50_001));

        // gw_b can still resume cleanly from the manifest written by gw_a, which first merged
        // the entries that the seed gateway and gw_b had saved.
        let resumed = gw_b.handle_incoming_query(60_000).expect("gw_b resume");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 3);
    }

    #[test]
    fn tick_idle_panic_after_hwm_write_keeps_in_memory_hwm_in_sync() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-hwm-panic", 5, 0, 2, dir.path(), 0).expect("gw");
        gw.register_ptx_entry(".entry k() {}", "sm_90", 64);

        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            gw.tick_idle_with_writer(10_000, |_, _| {
                panic!("simulated panic during manifest atomic write")
            })
        }));
        assert!(res.is_err());
        assert_eq!(gw.phase(), WarehousePhase::Running);
        assert_eq!(gw.state.lock().last_saved_at_ms, Some(10_000));
        assert_eq!(
            load_manifest_high_water(&gw.manifest_high_water_path()).expect("load hwm"),
            Some(10_000)
        );
    }

    #[test]
    fn crash_between_high_water_and_manifest_write_cold_starts_signed_gateway() {
        let dir = tempfile::tempdir().expect("tempdir");
        let make = || {
            with_test_keys(ScaleToZeroGateway::new("wh-torn", 5, 0, 2, dir.path(), 0).expect("gw"))
        };
        let gw = make();
        gw.register_ptx_entry(".entry k() {}", "sm_90", 64);
        assert!(gw.tick_idle(10_000).expect("suspend").suspended);
        drop(gw.handle_incoming_query(11_000).expect("resume"));
        gw.tick_idle_with_writer(20_000, |_, _| Err(BoltError::Internal("disk full".into())))
            .expect_err("manifest write fails");
        assert_eq!(gw.cached_entry_count(), 1);
        drop(gw);

        let restarted = make();
        let query = restarted.handle_incoming_query(21_000).expect("cold start");
        assert_eq!(query.restored_entries, 0);
    }

    #[test]
    fn warm_resume_reloads_disk_hwm_and_rejects_cross_instance_rollback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seed = [0xa1u8; 32];
        let vk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();

        let make_gw = || {
            ScaleToZeroGateway::new("wh-resume-hwm", 5, 0, 2, dir.path(), 0)
                .expect("gw")
                .with_manifest_signing_key(seed)
                .with_manifest_verifying_key(vk)
                .expect("vk")
        };

        // Both instances start before any HWM exists so gw_a has stale in-memory None.
        let gw_a = make_gw();
        let gw_b = make_gw();
        assert_eq!(gw_a.state.lock().last_saved_at_ms, None);

        gw_b.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(gw_b.tick_idle(10_000).expect("suspend v1").suspended);
        let m1_bytes = std::fs::read(gw_b.manifest_path()).expect("read m1");

        drop(gw_b.handle_incoming_query(11_000).expect("resume v1"));
        gw_b.register_ptx_entry(".entry v2() {}", "sm_90", 128);
        assert!(gw_b.tick_idle(20_000).expect("suspend v2").suspended);
        let m2_bytes = std::fs::read(gw_b.manifest_path()).expect("read m2");

        // Replay the older valid signed manifest while disk HWM is 20_000.
        std::fs::write(gw_a.manifest_path(), &m1_bytes).expect("replay old manifest");
        gw_a.state.lock().phase = WarehousePhase::Suspended;
        let err = gw_a
            .handle_incoming_query(25_000)
            .expect_err("peer with stale in-memory HWM must reject rolled-back manifest");
        assert!(
            matches!(err, BoltError::SecurityViolation(ref msg) if msg.contains("rollback")),
            "unexpected error: {err:?}"
        );
        assert_eq!(gw_a.phase(), WarehousePhase::Suspended);
        assert_eq!(gw_a.current_replicas(), 0);
        assert_eq!(gw_a.state.lock().last_saved_at_ms, Some(20_000));

        // Restoring the latest manifest allows gw_a to resume cleanly.
        std::fs::write(gw_a.manifest_path(), &m2_bytes).expect("restore latest manifest");
        let resumed = gw_a.handle_incoming_query(26_000).expect("resume latest");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 2);
    }

    #[test]
    fn ptx_arch_rejects_path_separators_and_parent_traversal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-arch-path", 5, 0, 2, dir.path(), 0).expect("gw");

        for bad in [
            "../sm_90",
            "sm_90/evil",
            "sm_90\\evil",
            "..",
            "sm_.._90",
            "/abs",
            "a\\b",
        ] {
            let err = gw
                .try_register_ptx_entry(".entry k() {}", bad, 64)
                .expect_err("path separator or '..' must be rejected");
            assert!(
                matches!(err, BoltError::InvalidArgument(_)),
                "arch={bad:?}: expected InvalidArgument, got {err:?}"
            );
        }
        assert_eq!(gw.cached_entry_count(), 0);

        // register_ptx_entry also refuses to persist path traversal (including post-control-strip).
        for bad in ["../sm_90", "sm_90/evil", "sm_90\\evil", ".\0./evil"] {
            let key = gw.register_ptx_entry(".entry k() {}", bad, 64);
            assert!(!key.contains('/') && !key.contains('\\') && !key.contains(".."));
        }
        assert_eq!(gw.cached_entry_count(), 0);

        // Crafted manifest containing path-traversal arch or cache_key is rejected on read.
        for (case, arch, cache_key) in [
            ("slash_arch", "sm_90/evil", "key-1"),
            ("bslash_arch", "sm_90\\evil", "key-1"),
            ("dotdot_arch", "../sm_90", "key-1"),
            ("slash_key", "sm_90", "sm_90/evil_00"),
            ("bslash_key", "sm_90", "sm_90\\evil_00"),
            ("dotdot_key", "sm_90", "../evil_00"),
        ] {
            let warehouse = format!("wh-bad-path-{case}");
            let path = dir.path().join(format!("{warehouse}.ptx_manifest.json"));
            let entries = vec![PtxCacheEntry {
                cache_key: Arc::from(cache_key),
                arch: arch.to_string(),
                size_bytes: 64,
            }];
            let digest = compute_manifest_sha256(&warehouse, 100, &entries).expect("digest");
            let manifest = PtxCacheManifest {
                warehouse: warehouse.clone(),
                saved_at_ms: 100,
                entries,
                manifest_sha256: digest,
                signature_hex: None,
            };
            write_manifest_atomic(&path, &manifest).expect("write manifest");
            let err = read_and_verify_manifest(&path, &warehouse)
                .expect_err("manifest with path traversal must be rejected");
            assert!(
                matches!(err, BoltError::Serialization(_)),
                "case={case}: expected Serialization error, got {err:?}"
            );
        }

        // Valid architectures still pass.
        gw.try_register_ptx_entry(".entry ok() {}", "sm_90a", 128)
            .expect("valid arch must succeed");
        assert_eq!(gw.cached_entry_count(), 1);
    }

    #[test]
    fn handle_incoming_query_waits_on_state_file_lock_for_concurrent_suspend() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;

        let dir = tempfile::tempdir().expect("tempdir");
        let warehouse = "wh-lock-barrier";

        // Seed initial manifest at saved_at_ms = 10_000 (1 entry).
        let gw_suspend =
            ScaleToZeroGateway::new(warehouse, 5, 0, 2, dir.path(), 0).expect("gw_suspend");
        gw_suspend.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(
            gw_suspend
                .tick_idle(10_000)
                .expect("seed suspend")
                .suspended
        );

        // Second instance starts suspended with the initial HWM (10_000).
        let gw_resume = Arc::new(
            ScaleToZeroGateway::new(warehouse, 5, 0, 2, dir.path(), 0).expect("gw_resume"),
        );
        gw_resume.state.lock().phase = WarehousePhase::Suspended;

        let resume_entered = Arc::new(std::sync::Barrier::new(2));
        let resume_release = Arc::new(std::sync::Barrier::new(2));
        *gw_resume.manifest_read_gate.lock() =
            Some((Arc::clone(&resume_entered), Arc::clone(&resume_release)));

        let manifest_written = Arc::new(AtomicBool::new(false));
        let manifest_written_for_resume = Arc::clone(&manifest_written);
        let manifest_written_for_writer = Arc::clone(&manifest_written);

        // Prepare second suspend with 2 entries at saved_at_ms = 20_000.
        drop(gw_suspend.handle_incoming_query(11_000).expect("wake"));
        gw_suspend.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        gw_suspend.register_ptx_entry(".entry v2() {}", "sm_90", 128);

        let writer_ready = Arc::new(std::sync::Barrier::new(2));
        let writer_ready_for_main = Arc::clone(&writer_ready);
        let (writer_go_tx, writer_go_rx) = mpsc::channel::<()>();
        let hwm_path = gw_suspend.manifest_high_water_path();
        let manifest_path = gw_suspend.manifest_path();

        let suspend_handle = thread::spawn(move || {
            gw_suspend.tick_idle_with_writer(20_000, move |path, bytes| {
                // At this point StateFileLock is held and HWM is already 20_000 on disk,
                // while the outdated 10_000 manifest is gone and the new one is not written yet.
                assert_eq!(
                    load_manifest_high_water(&hwm_path).expect("load hwm"),
                    Some(20_000)
                );
                assert!(!manifest_path.exists());

                writer_ready.wait();
                writer_go_rx.recv().expect("writer proceed signal");

                crate::write_file_atomic(path, bytes)?;
                manifest_written_for_writer.store(true, Ordering::SeqCst);
                Ok(())
            })
        });

        // Wait until suspend has acquired StateFileLock and persisted HWM=20_000.
        writer_ready_for_main.wait();

        let (resume_done_tx, resume_done_rx) = mpsc::channel();
        let gw_r = Arc::clone(&gw_resume);
        let resume_handle = thread::spawn(move || {
            let res = gw_r.handle_incoming_query(25_000);
            let saw_manifest_written = manifest_written_for_resume.load(Ordering::SeqCst);
            resume_done_tx
                .send((res, saw_manifest_written))
                .expect("send resume result");
        });

        // Wait until resume passes manifest_read_gate and release it into StateFileLock::acquire.
        resume_entered.wait();
        resume_release.wait();

        // While suspend holds StateFileLock, resume must remain blocked and must NOT fail
        // with a torn-read rollback error.
        assert!(
            matches!(
                resume_done_rx.recv_timeout(Duration::from_millis(60)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "handle_incoming_query must wait on StateFileLock until suspend finishes writing"
        );

        // Allow suspend to write the manifest and release StateFileLock.
        writer_go_tx.send(()).expect("signal writer");
        let suspend_report = suspend_handle
            .join()
            .expect("join suspend")
            .expect("suspend succeeds");
        assert!(suspend_report.suspended);
        assert_eq!(suspend_report.flushed_entries, 2);

        let (resume_res, saw_manifest_written) = resume_done_rx.recv().expect("recv resume");
        resume_handle.join().expect("join resume");
        assert!(
            saw_manifest_written,
            "resume must observe the completed manifest write before returning"
        );
        let resumed = resume_res.expect("resume succeeds without false rollback error");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 2);
        assert_eq!(gw_resume.state.lock().last_saved_at_ms, Some(20_000));
    }

    #[test]
    fn read_and_verify_manifest_rejects_invalid_entry_cache_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let max_key_len = MAX_PTX_ARCH_LEN + 65;
        for (case, bad_key) in [
            ("empty", String::new()),
            ("oversized", "k".repeat(max_key_len + 1)),
            ("ctrl_nl", "sm_90_abc\n".to_string()),
            ("ctrl_nul", "sm_90_\0abc".to_string()),
            ("ctrl_del", "sm_90_abc\x7f".to_string()),
        ] {
            let warehouse = format!("wh-bad-key-{case}");
            let path = dir.path().join(format!("{warehouse}.ptx_manifest.json"));
            let entries = vec![PtxCacheEntry {
                cache_key: Arc::from(bad_key),
                arch: "sm_90".to_string(),
                size_bytes: 64,
            }];
            let digest = compute_manifest_sha256(&warehouse, 100, &entries).expect("digest");
            let manifest = PtxCacheManifest {
                warehouse: warehouse.clone(),
                saved_at_ms: 100,
                entries,
                manifest_sha256: digest,
                signature_hex: None,
            };
            write_manifest_atomic(&path, &manifest).expect("write manifest");
            let err = read_and_verify_manifest(&path, &warehouse)
                .expect_err("invalid cache_key must be rejected");
            assert!(
                matches!(err, BoltError::Serialization(_)),
                "case={case}: expected Serialization error, got {err:?}"
            );
        }

        // Exact boundary cache_key length (MAX_PTX_ARCH_LEN + 65) succeeds.
        let warehouse = "wh-max-key-ok";
        let path = dir.path().join(format!("{warehouse}.ptx_manifest.json"));
        let entries = vec![PtxCacheEntry {
            cache_key: Arc::from("k".repeat(max_key_len)),
            arch: "sm_90".to_string(),
            size_bytes: 64,
        }];
        let digest = compute_manifest_sha256(warehouse, 100, &entries).expect("digest");
        let manifest = PtxCacheManifest {
            warehouse: warehouse.to_string(),
            saved_at_ms: 100,
            entries,
            manifest_sha256: digest,
            signature_hex: None,
        };
        write_manifest_atomic(&path, &manifest).expect("write manifest");
        let loaded = read_and_verify_manifest(&path, warehouse)
            .expect("exact max cache_key length must succeed");
        assert_eq!(loaded.entries.len(), 1);
    }

    #[test]
    fn ptx_manifest_and_entry_reject_unknown_fields() {
        let entry_json = r#"{"cache_key":"sm_90_abc","arch":"sm_90","size_bytes":64,"extra":1}"#;
        assert!(
            serde_json::from_str::<PtxCacheEntry>(entry_json).is_err(),
            "PtxCacheEntry must reject unknown fields"
        );

        let manifest_json = r#"{
            "warehouse":"wh-unknown",
            "saved_at_ms":100,
            "entries":[],
            "manifest_sha256":"00",
            "extra_field":"boom"
        }"#;
        assert!(
            serde_json::from_str::<PtxCacheManifest>(manifest_json).is_err(),
            "PtxCacheManifest must reject unknown fields"
        );
    }

    #[test]
    fn concurrent_waiter_handles_resume_generation_wraparound() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw =
            Arc::new(ScaleToZeroGateway::new("wh-gen-wrap", 5, 0, 2, dir.path(), 0).expect("gw"));
        {
            let mut state = gw.state.lock();
            state.phase = WarehousePhase::Suspending;
            state.resume_generation = u64::MAX;
        }

        let gw_waiter = Arc::clone(&gw);
        let waiter = thread::spawn(move || gw_waiter.handle_incoming_query(15_001));
        while gw.state.lock().queued_requests == 0 {
            thread::yield_now();
        }

        // Simulate a resume generation wrapping from u64::MAX -> 0 and failing before waiter wakes.
        {
            let mut state = gw.state.lock();
            state.phase = WarehousePhase::Suspended;
            state.resume_generation = 0;
            state.last_resume_failure = Some((
                0,
                CachedResumeError::Serialization("wrapped cached failure".to_string()),
            ));
            gw.phase_cv.notify_all();
        }

        let waiter_err = waiter
            .join()
            .expect("join waiter")
            .expect_err("waiter must share wrapped-generation failure");
        assert!(
            matches!(waiter_err, BoltError::Serialization(ref msg) if msg == "wrapped cached failure"),
            "unexpected waiter error: {waiter_err:?}"
        );
        assert_eq!(
            gw.manifest_read_attempts
                .load(std::sync::atomic::Ordering::SeqCst),
            0,
            "waiter must not re-read manifest across u64::MAX -> 0 wraparound"
        );

        // Stale failure (observed_gen.wrapping_sub(1)) must NOT be returned; waiter proceeds to cold resume.
        {
            let mut state = gw.state.lock();
            state.phase = WarehousePhase::Suspending;
            state.resume_generation = 10;
            state.last_resume_failure = Some((
                9,
                CachedResumeError::Serialization("stale failure".to_string()),
            ));
        }
        let gw_stale = Arc::clone(&gw);
        let stale_waiter = thread::spawn(move || gw_stale.handle_incoming_query(15_002));
        while gw.state.lock().queued_requests == 0 {
            thread::yield_now();
        }
        {
            let mut state = gw.state.lock();
            state.phase = WarehousePhase::Suspended;
            gw.phase_cv.notify_all();
        }
        let resumed = stale_waiter
            .join()
            .expect("join stale waiter")
            .expect("stale failure must be ignored");
        assert_eq!(resumed.phase, WarehousePhase::Running);
        assert_eq!(resumed.restored_entries, 0);
    }

    #[test]
    fn signing_key_only_gateway_rejects_forged_unsigned_and_bad_sig_manifest() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seed = [0x4bu8; 32];
        let gw = ScaleToZeroGateway::new("wh-sign-only-forged", 5, 0, 2, dir.path(), 0)
            .expect("gw")
            .with_manifest_signing_key(seed);
        gw.register_ptx_entry(".entry k() {}", "sm_90", 128);
        assert!(gw.tick_idle(10_000).expect("suspend").suspended);

        let entries = vec![PtxCacheEntry {
            cache_key: Arc::from("forged_key"),
            arch: "sm_90".to_string(),
            size_bytes: 999,
        }];
        let forged_digest =
            compute_manifest_sha256("wh-sign-only-forged", 10_001, &entries).expect("digest");

        // Case 1: unsigned forged manifest with valid recomputed SHA-256.
        let unsigned = PtxCacheManifest {
            warehouse: "wh-sign-only-forged".to_string(),
            saved_at_ms: 10_001,
            entries: entries.clone(),
            manifest_sha256: forged_digest.clone(),
            signature_hex: None,
        };
        write_manifest_atomic(&gw.manifest_path(), &unsigned).expect("write unsigned");
        let err = gw
            .handle_incoming_query(11_000)
            .expect_err("unsigned forged manifest must be rejected on signing-key-only gateway");
        assert!(
            matches!(err, BoltError::SecurityViolation(_)),
            "expected SecurityViolation for unsigned forged manifest, got {err:?}"
        );

        // Case 2: forged manifest with valid recomputed SHA-256 and bad signature.
        let bad_sig = PtxCacheManifest {
            warehouse: "wh-sign-only-forged".to_string(),
            saved_at_ms: 10_001,
            entries,
            manifest_sha256: forged_digest,
            signature_hex: Some("ab".repeat(crate::ED25519_SIG_BYTES)),
        };
        write_manifest_atomic(&gw.manifest_path(), &bad_sig).expect("write bad_sig");
        let err = gw
            .handle_incoming_query(12_000)
            .expect_err("bad-sig forged manifest must be rejected on signing-key-only gateway");
        assert!(
            matches!(err, BoltError::SecurityViolation(_)),
            "expected SecurityViolation for bad-sig forged manifest, got {err:?}"
        );
    }

    #[test]
    fn unsigned_gateway_returns_security_violation_on_manifest_rollback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw =
            ScaleToZeroGateway::new("wh-unsigned-rollback", 5, 0, 2, dir.path(), 0).expect("gw");
        gw.register_ptx_entry(".entry v1() {}", "sm_90", 64);
        assert!(gw.tick_idle(10_000).expect("suspend 1").suspended);
        let old_manifest = std::fs::read(gw.manifest_path()).expect("read old");

        drop(gw.handle_incoming_query(11_000).expect("resume 1"));
        gw.register_ptx_entry(".entry v2() {}", "sm_90", 128);
        assert!(gw.tick_idle(20_000).expect("suspend 2").suspended);

        std::fs::write(gw.manifest_path(), &old_manifest).expect("replay old");
        let err = gw
            .handle_incoming_query(25_000)
            .expect_err("rollback on unsigned gateway must return SecurityViolation");
        assert!(
            matches!(err, BoltError::SecurityViolation(ref msg) if msg.contains("rollback")),
            "expected SecurityViolation rollback error, got {err:?}"
        );
        assert!(
            gw.manifest_path().exists(),
            "rollback manifest must not be quarantined as .json.corrupt"
        );
    }

    #[test]
    fn waiter_on_suspending_after_failed_restore_pending_does_not_see_stale_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw =
            Arc::new(ScaleToZeroGateway::new("wh-stale-err", 5, 0, 2, dir.path(), 0).expect("gw"));
        // Seed a prior failed restore_pending resume error, then enter Suspending.
        {
            let mut state = gw.state.lock();
            state.restore_pending = true;
            state.resume_generation = 1;
            state.last_resume_failure = Some((
                1,
                CachedResumeError::SecurityViolation("stale resume failure".to_string()),
            ));
            // Simulate tick_idle transitioning Running -> Suspending.
        }
        gw.register_ptx_entry(".entry k() {}", "sm_90", 64);
        // Set last_query_ms far enough behind so tick_idle suspends and clears last_resume_failure.
        gw.state.lock().last_query_ms = 0;
        // Direct check: after entering Suspending via tick_idle_with_writer, last_resume_failure is cleared.
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let entered_w = Arc::clone(&entered);
        let release_w = Arc::clone(&release);
        let gw_susp = Arc::clone(&gw);
        let susp_handle = thread::spawn(move || {
            gw_susp.tick_idle_with_writer(10_000, move |path, bytes| {
                entered_w.wait();
                release_w.wait();
                crate::write_file_atomic(path, bytes)
            })
        });

        entered.wait();
        assert!(
            gw.state.lock().last_resume_failure.is_none(),
            "tick_idle entering Suspending must clear stale last_resume_failure"
        );
        let gw_waiter = Arc::clone(&gw);
        let waiter = thread::spawn(move || gw_waiter.handle_incoming_query(10_001));
        while gw.state.lock().queued_requests == 0 {
            thread::yield_now();
        }
        release.wait();

        assert!(
            susp_handle
                .join()
                .expect("join susp")
                .expect("susp ok")
                .suspended
        );
        let resumed = waiter
            .join()
            .expect("join waiter")
            .expect("waiter must not fail with stale restore_pending error");
        assert_eq!(resumed.phase, WarehousePhase::Running);
    }

    #[test]
    fn active_query_drop_does_not_jump_last_query_ms_ahead_of_stepped_back_clock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-drop-clock", 5, 0, 2, dir.path(), 0).expect("gw");
        let q = gw.handle_incoming_query(100_000).expect("start query");
        assert_eq!(gw.last_query_ms(), 100_000);
        // NTP steps clock backwards while query is active; tick_idle resets last_query_ms.
        assert!(!gw.tick_idle(50_000).expect("tick while active").suspended);
        assert_eq!(gw.last_query_ms(), 50_000);
        drop(q);
        assert_eq!(
            gw.last_query_ms(),
            50_000,
            "ActiveQuery::drop must not jump last_query_ms ahead of stepped-back clock"
        );
    }

    #[test]
    fn two_active_gateways_merge_entries_without_dropping_on_suspend() {
        use std::sync::mpsc;

        let dir = tempfile::tempdir().expect("tempdir");
        let seed = [0x42u8; 32];
        let vk = SigningKey::from_bytes(&seed).verifying_key().to_bytes();
        let make_gw = || {
            ScaleToZeroGateway::new("wh-two-active", 5, 0, 2, dir.path(), 0)
                .expect("gw")
                .with_manifest_signing_key(seed)
                .with_manifest_verifying_key(vk)
                .expect("vk")
        };

        // Case 1: Both gateways start on a seeded manifest (restore_pending = true)
        // and suspend concurrently via a barrier inside gw_a's writer hook.
        let seeder = make_gw();
        let seed_key = seeder.register_ptx_entry(".entry seed() {}", "sm_90", 64);
        assert!(seeder.tick_idle(10_000).expect("seed suspend").suspended);

        let gw_a = make_gw();
        let gw_b = make_gw();
        let key_a = gw_a.register_ptx_entry(".entry alpha() {}", "sm_90", 128);
        let key_b = gw_b.register_ptx_entry(".entry beta() {}", "sm_90", 256);

        let a_in_writer = Arc::new(std::sync::Barrier::new(2));
        let a_in_writer_main = Arc::clone(&a_in_writer);
        let (a_go_tx, a_go_rx) = mpsc::channel::<()>();

        let h_a = thread::spawn(move || {
            gw_a.tick_idle_with_writer(20_000, move |path, bytes| {
                a_in_writer.wait();
                a_go_rx.recv().expect("release gw_a");
                crate::write_file_atomic(path, bytes)
            })
        });

        a_in_writer_main.wait();
        let h_b = thread::spawn(move || gw_b.tick_idle(25_000));
        // Give gw_b a moment to block on StateFileLock before releasing gw_a.
        thread::sleep(Duration::from_millis(50));
        a_go_tx.send(()).expect("send release");

        assert!(h_a.join().expect("join a").expect("gw_a suspend").suspended);
        assert!(h_b.join().expect("join b").expect("gw_b suspend").suspended);

        let reader = make_gw();
        let manifest = reader
            .load_manifest(None)
            .expect("load manifest")
            .expect("manifest present");
        let keys: HashSet<&str> = manifest
            .entries
            .iter()
            .map(|e| e.cache_key.as_ref())
            .collect();
        assert!(
            keys.contains(seed_key.as_str()),
            "missing seed key: {keys:?}"
        );
        assert!(keys.contains(key_a.as_str()), "missing gw_a key: {keys:?}");
        assert!(keys.contains(key_b.as_str()), "missing gw_b key: {keys:?}");
        assert_eq!(manifest.entries.len(), 3);

        // Case 2: Both gateways start on an empty directory (restore_pending = false);
        // gw_c suspends first, then gw_d suspends and must still preserve gw_c's entry.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let make_gw2 = || {
            ScaleToZeroGateway::new("wh-two-empty", 5, 0, 2, dir2.path(), 0)
                .expect("gw2")
                .with_manifest_signing_key(seed)
                .with_manifest_verifying_key(vk)
                .expect("vk")
        };
        let gw_c = make_gw2();
        let gw_d = make_gw2();
        let key_c = gw_c.register_ptx_entry(".entry gamma() {}", "sm_90", 64);
        let key_d = gw_d.register_ptx_entry(".entry delta() {}", "sm_90", 128);
        assert!(gw_c.tick_idle(10_000).expect("gw_c suspend").suspended);
        assert!(gw_d.tick_idle(15_000).expect("gw_d suspend").suspended);

        let reader2 = make_gw2();
        let manifest2 = reader2
            .load_manifest(None)
            .expect("load manifest2")
            .expect("manifest2 present");
        let keys2: HashSet<&str> = manifest2
            .entries
            .iter()
            .map(|e| e.cache_key.as_ref())
            .collect();
        assert!(
            keys2.contains(key_c.as_str()),
            "missing gw_c key: {keys2:?}"
        );
        assert!(
            keys2.contains(key_d.as_str()),
            "missing gw_d key: {keys2:?}"
        );
        assert_eq!(manifest2.entries.len(), 2);
    }

    #[test]
    fn slow_resume_hold_does_not_immediately_suspend_after_query_drops() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = Arc::new(
            ScaleToZeroGateway::new("wh-slow-resume", 1, 0, 2, dir.path(), 0).expect("gw"),
        );
        gw.register_ptx_entry(".entry slow() {}", "sm_90", 64);
        assert!(gw.tick_idle(2_000).expect("suspend").suspended);

        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        *gw.manifest_read_gate.lock() = Some((Arc::clone(&entered), Arc::clone(&release)));

        let gw_t = Arc::clone(&gw);
        let h = thread::spawn(move || gw_t.handle_incoming_query(3_000));

        entered.wait();
        thread::sleep(Duration::from_millis(1_100));
        release.wait();

        let query = h.join().expect("join").expect("resume query");
        drop(query);

        // Idle window is 1_000ms; query entered at 3_000ms and held >1_000ms, so ticking at
        // 4_001ms must not immediately suspend.
        assert!(gw.last_query_ms() >= 4_000);
        let report = gw.tick_idle(4_001).expect("tick after slow resume");
        assert!(!report.suspended);
        assert_eq!(report.phase, WarehousePhase::Running);
    }

    #[test]
    fn queued_requests_prevent_idle_suspend_without_active_queries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gw = ScaleToZeroGateway::new("wh-queued-idle", 5, 0, 2, dir.path(), 1_000).expect("gw");
        gw.state.lock().queued_requests = 1;
        assert_eq!(gw.active_queries(), 0);

        let report = gw.tick_idle(10_000).expect("tick with queued request");
        assert!(!report.suspended);
        assert_eq!(gw.last_query_ms(), 10_000);

        gw.state.lock().queued_requests = 0;
        assert!(
            !gw.tick_idle(14_999)
                .expect("still inside idle window")
                .suspended
        );
        assert!(gw.tick_idle(15_000).expect("suspend after idle").suspended);
    }

    #[test]
    fn gateway_new_waits_for_hwm_lock_so_restore_pending_sees_manifest() {
        use std::sync::mpsc;

        let dir = tempfile::tempdir().expect("tempdir");
        let gw1 = ScaleToZeroGateway::new("wh-new-lock", 5, 0, 2, dir.path(), 0).expect("gw1");
        gw1.register_ptx_entry(".entry locked() {}", "sm_90", 64);

        let in_writer = Arc::new(std::sync::Barrier::new(2));
        let in_writer_main = Arc::clone(&in_writer);
        let (go_tx, go_rx) = mpsc::channel::<()>();

        let h1 = thread::spawn(move || {
            gw1.tick_idle_with_writer(10_000, move |path, bytes| {
                in_writer.wait();
                go_rx.recv().expect("release writer");
                crate::write_file_atomic(path, bytes)
            })
        });

        in_writer_main.wait();
        let dir_path = dir.path().to_path_buf();
        let h2 =
            thread::spawn(move || ScaleToZeroGateway::new("wh-new-lock", 5, 0, 2, dir_path, 0));
        // Give ScaleToZeroGateway::new a moment to block on acquire_hwm_lock.
        thread::sleep(Duration::from_millis(50));
        go_tx.send(()).expect("release");

        assert!(h1.join().expect("join gw1").expect("gw1 suspend").suspended);
        let gw2 = h2.join().expect("join gw2").expect("gw2 new");
        assert!(gw2.state.lock().restore_pending);
        let q = gw2.handle_incoming_query(20_000).expect("restore query");
        assert_eq!(q.restored_entries, 1);
        assert_eq!(gw2.cached_entry_count(), 1);
    }
}
