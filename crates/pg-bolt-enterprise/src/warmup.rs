// SPDX-License-Identifier: BUSL-1.1

//! Warm manifest persistence, readiness tracking, and sidecar IPC handoff state machine.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use bolt_core_spi::{BoltError, BoltResult};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Default manifest filename stored on NVMe for live warm-up.
pub const WARM_MANIFEST_FILENAME: &str = "pg_bolt_warm_manifest.json";

/// Maximum serialized [`WarmManifest`] file size accepted by [`load_warm_manifest`] (16 MiB).
const MAX_WARM_MANIFEST_BYTES: usize = 16 * 1024 * 1024;

/// Current supported [`WarmManifest`] schema version.
pub const WARM_MANIFEST_SCHEMA_VERSION: u32 = 1;

fn default_schema_version() -> u32 {
    WARM_MANIFEST_SCHEMA_VERSION
}

/// Persisted manifest of cached relations and precompiled `KernelSpec` cubin keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WarmManifest {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub table_names: Vec<String>,
    pub cubin_keys: Vec<String>,
    pub generated_at_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checksum_sha256: Option<String>,
}

impl WarmManifest {
    /// Computes a canonical SHA-256 hex digest over the manifest's schema version,
    /// timestamp, table names, and cubin keys.
    pub fn compute_checksum_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"bolt-warm-manifest-v1");
        hasher.update(self.schema_version.to_be_bytes());
        hasher.update(self.generated_at_ms.to_be_bytes());
        hasher.update((self.table_names.len() as u64).to_be_bytes());
        for name in &self.table_names {
            hasher.update((name.len() as u64).to_be_bytes());
            hasher.update(name.as_bytes());
        }
        hasher.update((self.cubin_keys.len() as u64).to_be_bytes());
        for key in &self.cubin_keys {
            hasher.update((key.len() as u64).to_be_bytes());
            hasher.update(key.as_bytes());
        }
        hex::encode(hasher.finalize())
    }
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl BoundedVecWriter {
    fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if data.len() > self.limit - self.buf.len() {
            self.exceeded = true;
            return Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "serialized warm manifest exceeded size limit",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn is_windows_reserved_name(value: &str) -> bool {
    let stem = value
        .split('.')
        .next()
        .unwrap_or(value)
        .trim_end_matches(' ');
    if ["CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"]
        .iter()
        .any(|reserved| stem.eq_ignore_ascii_case(reserved))
    {
        return true;
    }
    let (Some(prefix), Some(rest)) = (stem.get(..3), stem.get(3..)) else {
        return false;
    };
    (prefix.eq_ignore_ascii_case("COM") || prefix.eq_ignore_ascii_case("LPT"))
        && matches!(
            rest,
            "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
        )
}

fn validate_manifest_entry(field: &str, value: &str) -> BoltResult<()> {
    if value.is_empty() || value == "." {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not be empty or '.'"
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not contain control characters"
        )));
    }
    if value.contains('/') || value.contains('\\') || value.contains("..") {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not contain path separators or '..': {value:?}"
        )));
    }
    if value.contains(':') {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not contain ':': {value:?}"
        )));
    }
    if value.ends_with(' ') || value.ends_with('.') {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not end with a space or '.': {value:?}"
        )));
    }
    if is_windows_reserved_name(value) {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest {field} entry must not use a Windows reserved device name: {value:?}"
        )));
    }
    Ok(())
}

fn validate_manifest_entries(manifest: &WarmManifest) -> BoltResult<()> {
    for name in &manifest.table_names {
        validate_manifest_entry("table_names", name)?;
    }
    for key in &manifest.cubin_keys {
        validate_manifest_entry("cubin_keys", key)?;
    }
    Ok(())
}

/// Atomically persist `manifest` as JSON to `path` using a unique temp file + `sync_all()`.
///
/// Populates `checksum_sha256` over the canonical manifest fields before writing.
pub fn save_warm_manifest(path: &Path, manifest: &WarmManifest) -> BoltResult<()> {
    if manifest.schema_version != WARM_MANIFEST_SCHEMA_VERSION {
        return Err(BoltError::InvalidArgument(format!(
            "unsupported warm manifest schema_version: {}",
            manifest.schema_version
        )));
    }
    if path.file_name().is_none() {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest path must include a file name: {}",
            path.display()
        )));
    }
    validate_manifest_entries(manifest)?;
    let raw_bytes = manifest
        .table_names
        .iter()
        .chain(&manifest.cubin_keys)
        .fold(0usize, |acc, s| {
            acc.saturating_add(s.len()).saturating_add(4)
        });
    if raw_bytes > MAX_WARM_MANIFEST_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest exceeds maximum size of {MAX_WARM_MANIFEST_BYTES} bytes"
        )));
    }
    // Serialize via borrowing view to avoid cloning large manifest vectors before size check.
    #[derive(Serialize)]
    struct WarmManifestRef<'a> {
        schema_version: u32,
        table_names: &'a [String],
        cubin_keys: &'a [String],
        generated_at_ms: u64,
        checksum_sha256: &'a str,
    }
    let checksum = manifest.compute_checksum_sha256();
    let to_save = WarmManifestRef {
        schema_version: manifest.schema_version,
        table_names: &manifest.table_names,
        cubin_keys: &manifest.cubin_keys,
        generated_at_ms: manifest.generated_at_ms,
        checksum_sha256: &checksum,
    };
    let mut writer = BoundedVecWriter::new(MAX_WARM_MANIFEST_BYTES);
    serde_json::to_writer_pretty(&mut writer, &to_save).map_err(|e| {
        if writer.exceeded {
            BoltError::InvalidArgument(format!(
                "warm manifest exceeds maximum size of {MAX_WARM_MANIFEST_BYTES} bytes"
            ))
        } else {
            BoltError::Serialization(format!("failed to encode warm manifest: {e}"))
        }
    })?;
    bolt_core_spi::write_file_atomic(path, &writer.buf)
}

/// Load a previously saved [`WarmManifest`] from `path`, verifying `schema_version`
/// and `checksum_sha256` whenever present (retaining legacy v1 compatibility when
/// `checksum_sha256` is omitted).
pub fn load_warm_manifest(path: &Path) -> BoltResult<WarmManifest> {
    load_warm_manifest_inner(path, false)
}

/// Strictly load a [`WarmManifest`] from `path`, requiring `checksum_sha256` to be
/// present and match the canonical digest of the manifest contents.
pub fn load_warm_manifest_strict(path: &Path) -> BoltResult<WarmManifest> {
    load_warm_manifest_inner(path, true)
}

fn load_warm_manifest_inner(path: &Path, require_checksum: bool) -> BoltResult<WarmManifest> {
    let file = File::open(path)?;
    let cap = match file.metadata() {
        Ok(meta) => {
            if meta.is_file() && meta.len() > MAX_WARM_MANIFEST_BYTES as u64 {
                return Err(BoltError::InvalidArgument(format!(
                    "warm manifest exceeds maximum size of {MAX_WARM_MANIFEST_BYTES} bytes"
                )));
            }
            meta.len().min((MAX_WARM_MANIFEST_BYTES + 1) as u64) as usize
        }
        Err(_) => 0,
    };
    let mut bytes = Vec::with_capacity(cap);
    file.take((MAX_WARM_MANIFEST_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_WARM_MANIFEST_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "warm manifest exceeds maximum size of {MAX_WARM_MANIFEST_BYTES} bytes"
        )));
    }
    let manifest: WarmManifest = serde_json::from_slice(&bytes)
        .map_err(|e| BoltError::Serialization(format!("failed to decode warm manifest: {e}")))?;
    if manifest.schema_version != WARM_MANIFEST_SCHEMA_VERSION {
        return Err(BoltError::InvalidArgument(format!(
            "unsupported warm manifest schema_version: {}",
            manifest.schema_version
        )));
    }
    validate_manifest_entries(&manifest)?;
    match manifest.checksum_sha256 {
        Some(ref expected) => {
            let actual = manifest.compute_checksum_sha256();
            if actual != *expected {
                return Err(BoltError::InvalidArgument(
                    "warm manifest checksum_sha256 mismatch".to_string(),
                ));
            }
        }
        None if require_checksum => {
            return Err(BoltError::InvalidArgument(
                "warm manifest is missing required checksum_sha256".to_string(),
            ));
        }
        None => {}
    }
    Ok(manifest)
}

/// Tracks async VRAM pre-warming progress for `SELECT bolt.is_warm()`.
#[derive(Debug, Clone, Default)]
pub struct WarmupState {
    expected_tables: HashSet<String>,
    expected_cubins: HashSet<String>,
    loaded_tables: HashSet<String>,
    loaded_cubins: HashSet<String>,
    explicitly_warm: bool,
}

impl WarmupState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initialize expected tables and cubin keys from a persisted manifest.
    /// A valid empty manifest requires no loads and is immediately warm.
    pub fn from_manifest(manifest: &WarmManifest) -> Self {
        let empty = manifest.table_names.is_empty() && manifest.cubin_keys.is_empty();
        Self {
            expected_tables: manifest.table_names.iter().cloned().collect(),
            expected_cubins: manifest.cubin_keys.iter().cloned().collect(),
            loaded_tables: HashSet::new(),
            loaded_cubins: HashSet::new(),
            explicitly_warm: empty,
        }
    }

    pub fn mark_table_loaded(&mut self, table_name: impl Into<String>) {
        let table_name = table_name.into();
        if self.expected_tables.contains(&table_name) {
            self.loaded_tables.insert(table_name);
        }
    }

    pub fn mark_cubin_loaded(&mut self, cubin_key: impl Into<String>) {
        let cubin_key = cubin_key.into();
        if self.expected_cubins.contains(&cubin_key) {
            self.loaded_cubins.insert(cubin_key);
        }
    }

    /// Explicitly mark the replica warm (e.g., when no warm manifest exists).
    pub fn mark_warm(&mut self) {
        self.explicitly_warm = true;
    }

    /// Number of distinct expected manifest tables marked loaded.
    /// Use [`Self::is_warm`] to check whether all expected manifest tables are loaded.
    pub fn loaded_table_count(&self) -> usize {
        self.loaded_tables.len()
    }

    /// Number of distinct expected manifest cubin keys marked loaded.
    /// Use [`Self::is_warm`] to check whether all expected manifest cubins are loaded.
    pub fn loaded_cubin_count(&self) -> usize {
        self.loaded_cubins.len()
    }

    /// Returns `true` when explicitly marked warm or once every table and cubin
    /// from the non-empty manifest has been loaded into VRAM.
    pub fn is_warm(&self) -> bool {
        if self.explicitly_warm {
            return true;
        }
        if self.expected_tables.is_empty() && self.expected_cubins.is_empty() {
            return false;
        }
        self.loaded_tables.len() == self.expected_tables.len()
            && self.loaded_cubins.len() == self.expected_cubins.len()
    }
}

/// Rolling-upgrade state machine for zero-copy `cuIpcMemHandle` sidecar handoff.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SidecarHandoffState {
    Idle,
    PreparingIpcHandles,
    SwappingSocket,
    DrainingOldDaemon,
    Completed,
}

impl SidecarHandoffState {
    /// Validate and apply a transition to `next`.
    ///
    /// Rollback to [`SidecarHandoffState::Idle`] is allowed while preparing IPC
    /// handles or swapping the Unix domain socket.
    pub fn transition_to(self, next: Self) -> BoltResult<Self> {
        let valid = matches!(
            (self, next),
            (Self::Idle, Self::PreparingIpcHandles)
                | (Self::PreparingIpcHandles, Self::SwappingSocket)
                | (Self::PreparingIpcHandles, Self::Idle)
                | (Self::SwappingSocket, Self::DrainingOldDaemon)
                | (Self::SwappingSocket, Self::Idle)
                | (Self::DrainingOldDaemon, Self::Completed)
                | (Self::Completed, Self::Idle)
        );
        if valid {
            Ok(next)
        } else {
            Err(BoltError::Conflict(format!(
                "invalid sidecar handoff transition: {self:?} -> {next:?}"
            )))
        }
    }

    /// Advance along the normal zero-downtime upgrade path.
    pub fn advance(self) -> BoltResult<Self> {
        let next = match self {
            Self::Idle => Self::PreparingIpcHandles,
            Self::PreparingIpcHandles => Self::SwappingSocket,
            Self::SwappingSocket => Self::DrainingOldDaemon,
            Self::DrainingOldDaemon => Self::Completed,
            Self::Completed => {
                return Err(BoltError::Conflict(
                    "sidecar handoff already completed; reset to Idle first".to_string(),
                ));
            }
        };
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn warm_manifest_checksum_generation_verification_and_tamper_rejection() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string(), "public.lineitem".to_string()],
            cubin_keys: vec!["sm_90_join".to_string()],
            generated_at_ms: 1_770_000_000_000,
            checksum_sha256: None,
        };

        save_warm_manifest(&path, &manifest).expect("save");
        let loaded = load_warm_manifest(&path).expect("load");
        assert_eq!(loaded.schema_version, WARM_MANIFEST_SCHEMA_VERSION);
        assert_eq!(
            loaded.checksum_sha256.as_deref(),
            Some(manifest.compute_checksum_sha256().as_str())
        );

        // Tamper with table_names on disk without updating checksum -> rejected.
        let raw = fs::read_to_string(&path).expect("read");
        let tampered = raw.replace("public.orders", "public.hacked");
        fs::write(&path, tampered).expect("write tampered");
        let err = load_warm_manifest(&path).expect_err("tampered manifest must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        // Unsupported schema_version -> rejected.
        let bad_ver = raw.replace("\"schema_version\": 1", "\"schema_version\": 99");
        fs::write(&path, bad_ver).expect("write bad version");
        let err = load_warm_manifest(&path).expect_err("unsupported schema_version must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        // Legacy manifest without schema_version/checksum_sha256 defaults to v1 and loads.
        let legacy = r#"{"table_names":["public.t1"],"cubin_keys":[],"generated_at_ms":42}"#;
        fs::write(&path, legacy).expect("write legacy");
        let loaded_legacy = load_warm_manifest(&path).expect("load legacy");
        assert_eq!(loaded_legacy.schema_version, WARM_MANIFEST_SCHEMA_VERSION);
        assert_eq!(loaded_legacy.checksum_sha256, None);
    }

    #[test]
    fn load_warm_manifest_strict_rejects_missing_checksum() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec!["sm_90_scan".to_string()],
            generated_at_ms: 99,
            checksum_sha256: None,
        };
        save_warm_manifest(&path, &manifest).expect("save");
        let strict_ok = load_warm_manifest_strict(&path).expect("signed manifest passes strict");
        assert_eq!(strict_ok.table_names, manifest.table_names);

        // Stripping checksum_sha256 still loads via v1-compatible loader, but fails strict.
        let stripped = r#"{"schema_version":1,"table_names":["public.orders"],"cubin_keys":["sm_90_scan"],"generated_at_ms":99}"#;
        fs::write(&path, stripped).expect("write stripped");
        assert!(load_warm_manifest(&path).is_ok());
        let err = load_warm_manifest_strict(&path)
            .expect_err("strict loader must reject missing checksum_sha256");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
    }

    #[test]
    fn save_warm_manifest_rejects_oversized_and_preserves_existing_file() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let valid = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec![],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        save_warm_manifest(&path, &valid).expect("save valid");

        // Oversized manifest must fail before touching the existing valid file.
        let oversized = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["a".repeat(MAX_WARM_MANIFEST_BYTES)],
            cubin_keys: vec![],
            generated_at_ms: 2,
            checksum_sha256: None,
        };
        let err = save_warm_manifest(&path, &oversized).expect_err("oversized save must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        let loaded = load_warm_manifest(&path).expect("existing manifest preserved");
        assert_eq!(loaded.table_names, valid.table_names);
    }

    #[test]
    fn save_warm_manifest_rejects_oversized_before_creating_parent_dir() {
        let dir = TempDir::new().expect("tempdir");
        let missing_parent = dir.path().join("must_not_exist");
        let path = missing_parent.join(WARM_MANIFEST_FILENAME);
        let oversized = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["x".repeat(MAX_WARM_MANIFEST_BYTES)],
            cubin_keys: vec![],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let err = save_warm_manifest(&path, &oversized).expect_err("oversized must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(
            !missing_parent.exists(),
            "oversized manifest must not create parent directories"
        );
    }

    #[test]
    fn save_warm_manifest_rejects_oversized_raw_sum_across_tables_and_cubins() {
        let dir = TempDir::new().expect("tempdir");
        let missing_parent = dir.path().join("must_not_exist_sum");
        let path = missing_parent.join(WARM_MANIFEST_FILENAME);
        let half_plus_one = MAX_WARM_MANIFEST_BYTES / 2 + 1;
        let oversized = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["t".repeat(half_plus_one)],
            cubin_keys: vec!["c".repeat(half_plus_one)],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let err = save_warm_manifest(&path, &oversized)
            .expect_err("combined raw length > MAX_WARM_MANIFEST_BYTES must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(!missing_parent.exists());
    }

    #[test]
    fn save_warm_manifest_rejects_control_char_expansion_during_serialization() {
        let dir = TempDir::new().expect("tempdir");
        let missing_parent = dir.path().join("must_not_exist_escaped");
        let path = missing_parent.join(WARM_MANIFEST_FILENAME);
        // Raw length is ~1/6 of MAX_WARM_MANIFEST_BYTES, but JSON escapes '\u0000' to 6 bytes.
        let escaped_overflow = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["\u{0000}".repeat(MAX_WARM_MANIFEST_BYTES / 6 + 64)],
            cubin_keys: vec![],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let err = save_warm_manifest(&path, &escaped_overflow)
            .expect_err("escaped manifest > MAX_WARM_MANIFEST_BYTES must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(!missing_parent.exists());

        // Verify BoundedVecWriter aborts serialization as soon as the limit would be exceeded.
        let mut writer = BoundedVecWriter::new(64);
        let payload = "\u{0000}".repeat(100);
        assert!(serde_json::to_writer_pretty(&mut writer, &payload).is_err());
        assert!(writer.exceeded);
        assert!(writer.buf.len() <= 64);

        // Single oversized write must not partially append.
        let mut exact = BoundedVecWriter::new(8);
        assert_eq!(exact.write(b"12345").unwrap(), 5);
        assert!(exact.write(b"6789").is_err());
        assert!(exact.exceeded);
        assert_eq!(exact.buf, b"12345");
    }

    #[test]
    fn save_warm_manifest_rejects_oversized_empty_string_list_before_creating_parent_dir() {
        let dir = TempDir::new().expect("tempdir");
        let missing_parent = dir.path().join("must_not_exist_empty_strings");
        let path = missing_parent.join(WARM_MANIFEST_FILENAME);
        let oversized = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec![String::new(); MAX_WARM_MANIFEST_BYTES / 4 + 1],
            cubin_keys: vec![],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let err = save_warm_manifest(&path, &oversized)
            .expect_err("oversized empty-string manifest must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(!missing_parent.exists());
    }

    #[test]
    fn warmup_state_unexpected_entries_do_not_satisfy_is_warm() {
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec!["sm_90_scan".to_string()],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let mut state = WarmupState::from_manifest(&manifest);
        state.mark_table_loaded("public.unexpected");
        state.mark_cubin_loaded("sm_90_unexpected");
        assert_eq!(state.loaded_table_count(), 0);
        assert_eq!(state.loaded_cubin_count(), 0);
        assert!(!state.is_warm());

        state.mark_table_loaded("public.orders");
        assert!(!state.is_warm());
        state.mark_cubin_loaded("sm_90_scan");
        assert_eq!(state.loaded_table_count(), 1);
        assert_eq!(state.loaded_cubin_count(), 1);
        assert!(state.is_warm());

        let mut empty = WarmupState::new();
        empty.mark_table_loaded("public.unexpected");
        empty.mark_cubin_loaded("sm_90_unexpected");
        assert_eq!(empty.loaded_table_count(), 0);
        assert_eq!(empty.loaded_cubin_count(), 0);
        assert!(!empty.is_warm());
    }

    #[test]
    fn save_warm_manifest_rejects_missing_filename() {
        let dir = TempDir::new().expect("tempdir");
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec![],
            cubin_keys: vec![],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        for bad in ["", "/", ".", "..", "dir/.."] {
            assert!(
                matches!(
                    save_warm_manifest(Path::new(bad), &manifest),
                    Err(BoltError::InvalidArgument(_))
                ),
                "bad path {bad:?} must fail"
            );
        }
        assert!(matches!(
            save_warm_manifest(dir.path().join("..").as_path(), &manifest),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn save_warm_manifest_avoids_preexisting_low_seq_temp_files() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let pid = std::process::id();
        let stale: Vec<_> = (1..=16u64)
            .map(|seq| {
                let p = bolt_core_spi::atomic_temp_path(&path, pid, seq).expect("temp path");
                fs::write(&p, b"stale").expect("write stale tmp");
                p
            })
            .collect();
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec![],
            generated_at_ms: 42,
            checksum_sha256: None,
        };

        save_warm_manifest(&path, &manifest).expect("seeded seq must skip stale 1..=16 slots");
        assert_eq!(
            load_warm_manifest(&path).unwrap().table_names,
            manifest.table_names
        );
        for p in stale {
            assert_eq!(fs::read(&p).expect("stale intact"), b"stale");
        }
    }

    #[test]
    fn manifest_rejects_control_chars_and_path_traversal() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let bad_entries = [
            "public.bad\nname",
            "public.bad\x00name",
            "",
            ".",
            "public.bad\u{0085}name",
            "../etc/passwd",
            "a/b",
            "a\\b",
            "tbl..x",
        ];
        for bad in bad_entries {
            let m_tbl = WarmManifest {
                schema_version: WARM_MANIFEST_SCHEMA_VERSION,
                table_names: vec![bad.to_string()],
                cubin_keys: vec![],
                generated_at_ms: 1,
                checksum_sha256: None,
            };
            assert!(
                matches!(
                    save_warm_manifest(&path, &m_tbl),
                    Err(BoltError::InvalidArgument(_))
                ),
                "save must reject table name {bad:?}"
            );
            let m_cub = WarmManifest {
                schema_version: WARM_MANIFEST_SCHEMA_VERSION,
                table_names: vec![],
                cubin_keys: vec![bad.to_string()],
                generated_at_ms: 1,
                checksum_sha256: None,
            };
            assert!(
                matches!(
                    save_warm_manifest(&path, &m_cub),
                    Err(BoltError::InvalidArgument(_))
                ),
                "save must reject cubin key {bad:?}"
            );

            // Also rejected when loaded from disk (e.g. legacy unsigned manifest).
            let json = serde_json::to_vec(&m_tbl).expect("json");
            fs::write(&path, json).expect("write");
            assert!(
                matches!(
                    load_warm_manifest(&path),
                    Err(BoltError::InvalidArgument(_))
                ),
                "load must reject table name {bad:?}"
            );
        }
    }

    #[test]
    fn warmup_state_ignores_unexpected_entries_to_bound_memory() {
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec!["sm_90_scan".to_string()],
            generated_at_ms: 1,
            checksum_sha256: None,
        };
        let mut state = WarmupState::from_manifest(&manifest);
        for i in 0..500 {
            state.mark_table_loaded(format!("public.noise_{i}"));
            state.mark_cubin_loaded(format!("cubin_noise_{i}"));
        }
        assert_eq!(state.loaded_table_count(), 0);
        assert_eq!(state.loaded_cubin_count(), 0);
        assert!(!state.is_warm());

        state.mark_table_loaded("public.orders");
        state.mark_cubin_loaded("sm_90_scan");
        assert_eq!(state.loaded_table_count(), 1);
        assert_eq!(state.loaded_cubin_count(), 1);
        assert!(state.is_warm());
    }

    #[test]
    fn load_warm_manifest_fails_fast_on_oversized_file() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let f = File::create(&path).expect("create");
        f.set_len(MAX_WARM_MANIFEST_BYTES as u64 + 1)
            .expect("set_len");
        drop(f);

        assert!(matches!(
            load_warm_manifest(&path),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            load_warm_manifest_strict(&path),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn manifest_rejects_windows_reserved_names_colons_and_trailing_space_or_dot() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let bad_entries = [
            "C:orders",
            "orders:stream",
            "public.orders ",
            "public.orders.",
            "CON",
            "con.orders",
            "CON .orders",
            "prn",
            "Aux",
            "nul.tbl",
            "CONIN$",
            "conout$",
            "CLOCK$",
            "COM1",
            "com9.cubin",
            "COM¹",
            "COM²",
            "COM³",
            "LPT1",
            "lpt9.tbl",
            "LPT¹",
            "LPT²",
            "LPT³",
        ];
        for bad in bad_entries {
            let m = WarmManifest {
                schema_version: WARM_MANIFEST_SCHEMA_VERSION,
                table_names: vec![bad.to_string()],
                cubin_keys: vec![],
                generated_at_ms: 1,
                checksum_sha256: None,
            };
            assert!(
                matches!(
                    save_warm_manifest(&path, &m),
                    Err(BoltError::InvalidArgument(_))
                ),
                "save must reject {bad:?}"
            );
            let json = serde_json::to_vec(&m).expect("json");
            fs::write(&path, json).expect("write");
            assert!(
                matches!(
                    load_warm_manifest(&path),
                    Err(BoltError::InvalidArgument(_))
                ),
                "load must reject {bad:?}"
            );
        }

        // Non-reserved lookalikes remain valid.
        for ok in [
            "COM0",
            "COM10",
            "COMA",
            "LPT0",
            "LPT10",
            "console",
            "public.orders",
        ] {
            assert!(
                validate_manifest_entry("table_names", ok).is_ok(),
                "must accept valid entry {ok:?}"
            );
        }
    }

    #[test]
    fn load_warm_manifest_rejects_uppercase_checksum_hex() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join(WARM_MANIFEST_FILENAME);
        let manifest = WarmManifest {
            schema_version: WARM_MANIFEST_SCHEMA_VERSION,
            table_names: vec!["public.orders".to_string()],
            cubin_keys: vec!["sm_90_join".to_string()],
            generated_at_ms: 1_770_000_000_000,
            checksum_sha256: None,
        };
        save_warm_manifest(&path, &manifest).expect("save");
        let lower = manifest.compute_checksum_sha256();
        let upper = lower.to_ascii_uppercase();
        assert_ne!(lower, upper, "digest must contain at least one hex letter");

        let raw = fs::read_to_string(&path).expect("read");
        fs::write(&path, raw.replace(&lower, &upper)).expect("write upper");

        assert!(matches!(
            load_warm_manifest(&path),
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            load_warm_manifest_strict(&path),
            Err(BoltError::InvalidArgument(_))
        ));
    }
}
