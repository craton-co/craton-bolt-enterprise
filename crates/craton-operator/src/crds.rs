// SPDX-License-Identifier: BUSL-1.1

//! Kubernetes Custom Resource Definitions (CRDs) and declarative reconcilers
//! for Craton Bolt Enterprise (`BoltCluster`, `BoltWarehouse`,
//! `BoltCatalogBinding`, and `BoltSecurityPolicy`).

use std::collections::BTreeMap;

use bolt_core_spi::{BoltError, BoltResult, DeviceId, ExecutionTier};
use serde::{Deserialize, Serialize};

pub const API_VERSION: &str = "bolt.craton.io/v1alpha1";
const MAX_ENDPOINT_URI_LEN: usize = 4096;
const MAX_METADATA_LABELS: usize = 64;
const MAX_LABEL_PREFIX_LEN: usize = 253;
const MAX_LABEL_NAME_LEN: usize = 63;
const MAX_LABEL_KEY_LEN: usize = MAX_LABEL_PREFIX_LEN + 1 + MAX_LABEL_NAME_LEN;
const MAX_LABEL_VALUE_LEN: usize = 63;
const DENIED_NVME_MOUNT_PREFIXES: &[&str] = &[
    "/etc", "/proc", "/sys", "/dev", "/bin", "/sbin", "/usr", "/lib", "/lib64", "/var/run", "/run",
    "/boot", "/root",
];

/// Standard Kubernetes object metadata subset used by Bolt CRDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ObjectMeta {
    pub name: String,
    pub namespace: String,
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<u64>,
}

/// Supported GPU worker pool hardware profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuInstanceType {
    L40S,
    H100,
    H200,
    B200,
    MI300X,
}

/// Specification for a homogeneous GPU worker pool inside a [`BoltCluster`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuWorkerPoolSpec {
    pub name: String,
    pub instance_type: GpuInstanceType,
    pub gpus_per_node: u32,
    pub replicas: u32,
    #[serde(default)]
    pub device_ids: Vec<DeviceId>,
    #[serde(default = "default_execution_tier")]
    pub default_tier: ExecutionTier,
}

fn default_execution_tier() -> ExecutionTier {
    ExecutionTier::GpuDistributed
}

/// Local NVMe scratch volume configuration for Tier-2 spill and cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NvmeScratchMount {
    pub mount_path: String,
    pub size_gib: u64,
    #[serde(default)]
    pub raid_level: Option<String>,
}

/// Desired state for a [`BoltCluster`] CRD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltClusterSpec {
    pub coordinator_replicas: u32,
    pub worker_pools: Vec<GpuWorkerPoolSpec>,
    #[serde(default)]
    pub nvme_scratch_mounts: Vec<NvmeScratchMount>,
    #[serde(default)]
    pub gds_host_driver_enabled: bool,
    #[serde(default)]
    pub ucx_rdma_multus_enabled: bool,
    #[serde(default)]
    pub multus_network_attachment: Option<String>,
}

/// Observed lifecycle phase of a [`BoltCluster`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ClusterPhase {
    #[default]
    Pending,
    Reconciling,
    Ready,
    Degraded,
}

/// Observed status for a [`BoltCluster`] CRD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct BoltClusterStatus {
    #[serde(default)]
    pub phase: ClusterPhase,
    #[serde(default)]
    pub ready_coordinators: u32,
    #[serde(default)]
    pub pool_replicas: BTreeMap<String, u32>,
    /// Spec last applied to each pool. A deployed pool without an entry is configured again.
    #[serde(default)]
    pub observed_worker_pools: BTreeMap<String, GpuWorkerPoolSpec>,
    #[serde(default)]
    pub configured_nvme_mounts: Vec<NvmeScratchMount>,
    #[serde(default)]
    pub gds_host_driver_mounted: bool,
    #[serde(default)]
    pub ucx_rdma_multus_attached: bool,
    #[serde(default)]
    pub multus_network_attachment: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<u64>,
}

/// Kubernetes CRD defining a distributed Craton Bolt cluster.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
/// use bolt_core_spi::ExecutionTier;
/// use craton_operator::{
///     reconcile_cluster, BoltCluster, BoltClusterSpec, BoltClusterStatus, GpuInstanceType,
///     GpuWorkerPoolSpec, ObjectMeta, ReconcileAction, API_VERSION,
/// };
///
/// let cluster = BoltCluster {
///     api_version: API_VERSION.to_string(),
///     kind: "BoltCluster".to_string(),
///     metadata: ObjectMeta {
///         name: "analytics-prod".to_string(),
///         namespace: "bolt-system".to_string(),
///         labels: BTreeMap::new(),
///         generation: None,
///     },
///     spec: BoltClusterSpec {
///         coordinator_replicas: 3,
///         worker_pools: vec![GpuWorkerPoolSpec {
///             name: "h100-pool".to_string(),
///             instance_type: GpuInstanceType::H100,
///             gpus_per_node: 8,
///             replicas: 2,
///             device_ids: vec![],
///             default_tier: ExecutionTier::GpuDistributed,
///         }],
///         nvme_scratch_mounts: vec![],
///         gds_host_driver_enabled: true,
///         ucx_rdma_multus_enabled: false,
///         multus_network_attachment: None,
///     },
///     status: BoltClusterStatus::default(),
/// };
/// cluster.validate()?;
/// let actions = reconcile_cluster(&cluster)?;
/// assert!(actions.contains(&ReconcileAction::ScaleCoordinators { from: 0, to: 3 }));
/// # Ok::<(), bolt_core_spi::BoltError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltCluster {
    pub api_version: String,
    pub kind: String,
    pub metadata: ObjectMeta,
    pub spec: BoltClusterSpec,
    #[serde(default)]
    pub status: BoltClusterStatus,
}

use crate::has_ascii_control;

fn is_dns1123_alnum(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

fn is_valid_dns1123_label(value: &str) -> bool {
    let bytes = value.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 63
        && is_dns1123_alnum(bytes[0])
        && is_dns1123_alnum(bytes[bytes.len() - 1])
        && bytes.iter().all(|&b| is_dns1123_alnum(b) || b == b'-')
}

fn is_valid_k8s_label_segment(value: &str, allow_empty: bool) -> bool {
    if value.is_empty() {
        return allow_empty;
    }
    let bytes = value.as_bytes();
    bytes.len() <= MAX_LABEL_VALUE_LEN
        && bytes[0].is_ascii_alphanumeric()
        && bytes[bytes.len() - 1].is_ascii_alphanumeric()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_k8s_label_key(key: &str) -> bool {
    if key.is_empty() || key.len() > MAX_LABEL_KEY_LEN {
        return false;
    }
    match key.split_once('/') {
        Some((prefix, name)) => {
            !prefix.is_empty()
                && prefix.len() <= MAX_LABEL_PREFIX_LEN
                && prefix.split('.').all(is_valid_dns1123_label)
                && is_valid_k8s_label_segment(name, false)
        }
        None => is_valid_k8s_label_segment(key, false),
    }
}

fn validate_dns1123_label(field: &str, value: &str) -> BoltResult<()> {
    if !is_valid_dns1123_label(value) {
        return Err(BoltError::InvalidArgument(format!(
            "{field} '{value}' must be a valid DNS-1123 label (1..=63 chars, [a-z0-9-], starting and ending with alphanumeric)"
        )));
    }
    Ok(())
}

fn validate_crd_meta(
    expected_kind: &str,
    actual_kind: &str,
    api_version: &str,
    metadata: &ObjectMeta,
) -> BoltResult<()> {
    if actual_kind != expected_kind {
        return Err(BoltError::InvalidArgument(format!(
            "{expected_kind} kind must be '{expected_kind}', got '{actual_kind}'"
        )));
    }
    if api_version != API_VERSION {
        return Err(BoltError::InvalidArgument(format!(
            "{expected_kind} api_version must be '{API_VERSION}', got '{api_version}'"
        )));
    }
    validate_dns1123_label(&format!("{expected_kind} metadata.name"), &metadata.name)?;
    validate_dns1123_label(
        &format!("{expected_kind} metadata.namespace"),
        &metadata.namespace,
    )?;
    if metadata.labels.len() > MAX_METADATA_LABELS {
        return Err(BoltError::InvalidArgument(format!(
            "{expected_kind} metadata.labels exceeds maximum of {MAX_METADATA_LABELS} entries (got {})",
            metadata.labels.len()
        )));
    }
    for (key, value) in &metadata.labels {
        if !is_valid_k8s_label_key(key) {
            return Err(BoltError::InvalidArgument(format!(
                "{expected_kind} metadata.labels contains invalid key '{key}' (must follow Kubernetes label key syntax, <= {MAX_LABEL_KEY_LEN} bytes)"
            )));
        }
        if !is_valid_k8s_label_segment(value, true) {
            return Err(BoltError::InvalidArgument(format!(
                "{expected_kind} metadata.labels value for key '{key}' is invalid (must follow Kubernetes label value syntax, <= {MAX_LABEL_VALUE_LEN} bytes)"
            )));
        }
    }
    Ok(())
}

fn normalize_nvme_mount_path(path: &str) -> String {
    let segs: Vec<&str> = path
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    format!("/{}", segs.join("/"))
}

fn is_same_or_subpath(path: &str, prefix: &str) -> bool {
    path == prefix
        || path
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with('/'))
}

impl BoltCluster {
    pub fn validate(&self) -> BoltResult<()> {
        validate_crd_meta("BoltCluster", &self.kind, &self.api_version, &self.metadata)?;
        if !matches!(self.spec.coordinator_replicas, 1 | 3 | 5) {
            return Err(BoltError::InvalidArgument(format!(
                "BoltCluster coordinator_replicas must be 1, 3, or 5 for Raft quorum, got {}",
                self.spec.coordinator_replicas
            )));
        }
        if let Some(ref attachment) = self.spec.multus_network_attachment {
            let valid = match attachment.split_once('/') {
                Some((ns, name)) => is_valid_dns1123_label(ns) && is_valid_dns1123_label(name),
                None => is_valid_dns1123_label(attachment),
            };
            if !valid {
                return Err(BoltError::InvalidArgument(format!(
                    "multus_network_attachment '{attachment}' must be a valid DNS-1123 label or '<namespace>/<name>'"
                )));
            }
        }
        if self.spec.ucx_rdma_multus_enabled
            && self
                .spec
                .multus_network_attachment
                .as_deref()
                .is_none_or(|s| s.trim().is_empty())
        {
            return Err(BoltError::InvalidArgument(
                "ucx_rdma_multus_enabled requires a non-empty multus_network_attachment"
                    .to_string(),
            ));
        }
        let mut seen_pools = std::collections::HashSet::new();
        for pool in &self.spec.worker_pools {
            validate_dns1123_label("BoltCluster worker pool name", &pool.name)?;
            if !seen_pools.insert(pool.name.as_str()) {
                return Err(BoltError::InvalidArgument(format!(
                    "duplicate GPU worker pool name: {}",
                    pool.name
                )));
            }
            if pool.gpus_per_node == 0 {
                return Err(BoltError::InvalidArgument(format!(
                    "worker pool '{}' gpus_per_node must be >= 1",
                    pool.name
                )));
            }
            if pool.device_ids.len() > pool.gpus_per_node as usize {
                return Err(BoltError::InvalidArgument(format!(
                    "worker pool '{}' device_ids length ({}) exceeds gpus_per_node ({})",
                    pool.name,
                    pool.device_ids.len(),
                    pool.gpus_per_node
                )));
            }
            let mut seen_devices = std::collections::HashSet::new();
            for &dev in &pool.device_ids {
                if !seen_devices.insert(dev) {
                    return Err(BoltError::InvalidArgument(format!(
                        "worker pool '{}' contains duplicate device_id {}",
                        pool.name, dev.0
                    )));
                }
            }
        }
        let mut seen_mounts: std::collections::HashSet<String> = std::collections::HashSet::new();
        for mount in &self.spec.nvme_scratch_mounts {
            if mount.mount_path.trim().is_empty() || mount.size_gib == 0 {
                return Err(BoltError::InvalidArgument(
                    "NVMe scratch mount requires non-empty mount_path and size_gib > 0".to_string(),
                ));
            }
            if mount.mount_path != mount.mount_path.trim() {
                return Err(BoltError::InvalidArgument(
                    "NVMe scratch mount_path must not have leading or trailing whitespace"
                        .to_string(),
                ));
            }
            if !mount.mount_path.starts_with('/')
                || mount.mount_path.contains('\\')
                || has_ascii_control(&mount.mount_path)
                || mount.mount_path.split('/').any(|seg| seg == "..")
            {
                return Err(BoltError::InvalidArgument(format!(
                    "NVMe scratch mount_path '{}' must be a non-root absolute path without '..' traversal or ASCII control characters",
                    mount.mount_path
                )));
            }
            if mount.raid_level.as_deref().is_some_and(has_ascii_control) {
                return Err(BoltError::InvalidArgument(
                    "NVMe scratch raid_level must not contain ASCII control characters".to_string(),
                ));
            }
            let normalized = normalize_nvme_mount_path(&mount.mount_path);
            if normalized == "/" {
                return Err(BoltError::InvalidArgument(format!(
                    "NVMe scratch mount_path '{}' must not target root '/'",
                    mount.mount_path
                )));
            }
            if DENIED_NVME_MOUNT_PREFIXES
                .iter()
                .any(|prefix| is_same_or_subpath(&normalized, prefix))
            {
                return Err(BoltError::InvalidArgument(format!(
                    "NVMe scratch mount_path '{}' must not target restricted system path",
                    mount.mount_path
                )));
            }
            if seen_mounts.contains(&normalized) {
                return Err(BoltError::InvalidArgument(format!(
                    "duplicate NVMe scratch mount_path: {}",
                    mount.mount_path
                )));
            }
            if seen_mounts.iter().any(|existing| {
                is_same_or_subpath(&normalized, existing)
                    || is_same_or_subpath(existing, &normalized)
            }) {
                return Err(BoltError::InvalidArgument(format!(
                    "NVMe scratch mount_path '{}' overlaps an existing scratch mount",
                    mount.mount_path
                )));
            }
            seen_mounts.insert(normalized);
        }
        Ok(())
    }
}

/// Serverless virtual warehouse lifecycle phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum WarehousePhase {
    Running,
    Suspending,
    #[default]
    Suspended,
    Resuming,
}

/// Mapping from a logical resource pool to a worker pool and VRAM quota.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResourcePoolMapping {
    pub pool_name: String,
    pub worker_pool: String,
    pub vram_share_percent: u8,
    pub max_concurrency: u32,
    #[serde(default = "default_execution_tier")]
    pub execution_tier: ExecutionTier,
}

/// Desired state for a serverless [`BoltWarehouse`] CRD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltWarehouseSpec {
    pub cluster_ref: String,
    #[serde(default)]
    pub min_replicas: u32,
    pub max_replicas: u32,
    pub idle_suspend_seconds: u64,
    #[serde(default)]
    pub resource_pools: Vec<ResourcePoolMapping>,
}

/// Observed state for a [`BoltWarehouse`] CRD.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct BoltWarehouseStatus {
    #[serde(default)]
    pub phase: WarehousePhase,
    #[serde(default)]
    pub current_replicas: u32,
    /// Last time a query was running, from [`ScaleToZeroGateway::last_query_ms`](crate::ScaleToZeroGateway::last_query_ms).
    #[serde(default)]
    pub last_query_ms: u64,
    /// Queries running now, from [`ScaleToZeroGateway::active_queries`](crate::ScaleToZeroGateway::active_queries).
    /// The warehouse is never suspended while this is above 0.
    #[serde(default)]
    pub active_queries: u32,
    #[serde(default)]
    pub ptx_cache_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed_generation: Option<u64>,
}

/// Kubernetes CRD representing a scale-to-zero virtual warehouse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltWarehouse {
    pub api_version: String,
    pub kind: String,
    pub metadata: ObjectMeta,
    pub spec: BoltWarehouseSpec,
    #[serde(default)]
    pub status: BoltWarehouseStatus,
}

impl BoltWarehouse {
    pub fn validate(&self) -> BoltResult<()> {
        validate_crd_meta(
            "BoltWarehouse",
            &self.kind,
            &self.api_version,
            &self.metadata,
        )?;
        validate_dns1123_label("BoltWarehouse spec.cluster_ref", &self.spec.cluster_ref)?;
        if self.spec.max_replicas == 0 {
            return Err(BoltError::InvalidArgument(
                "BoltWarehouse max_replicas must be >= 1".to_string(),
            ));
        }
        if self.spec.min_replicas > self.spec.max_replicas {
            return Err(BoltError::InvalidArgument(format!(
                "BoltWarehouse min_replicas ({}) exceeds max_replicas ({})",
                self.spec.min_replicas, self.spec.max_replicas
            )));
        }
        if self.spec.idle_suspend_seconds == 0 {
            return Err(BoltError::InvalidArgument(
                "BoltWarehouse idle_suspend_seconds must be >= 1".to_string(),
            ));
        }
        let mut seen_pools = std::collections::HashSet::new();
        let mut share_by_worker_pool: std::collections::HashMap<&str, u32> =
            std::collections::HashMap::new();
        for rp in &self.spec.resource_pools {
            let pool_name = rp.pool_name.trim();
            if pool_name.is_empty() || pool_name != rp.pool_name || has_ascii_control(&rp.pool_name)
            {
                return Err(BoltError::InvalidArgument(
                    "resource pool mapping requires non-empty pool_name without leading/trailing whitespace or ASCII control characters"
                        .to_string(),
                ));
            }
            validate_dns1123_label("BoltWarehouse resource pool worker_pool", &rp.worker_pool)?;
            if !seen_pools.insert(pool_name) {
                return Err(BoltError::InvalidArgument(format!(
                    "duplicate BoltWarehouse resource pool name: {pool_name}"
                )));
            }
            if rp.vram_share_percent == 0 {
                return Err(BoltError::InvalidArgument(format!(
                    "resource pool '{}' vram_share_percent must be >= 1",
                    rp.pool_name
                )));
            }
            if rp.max_concurrency == 0 {
                return Err(BoltError::InvalidArgument(format!(
                    "resource pool '{}' max_concurrency must be >= 1",
                    rp.pool_name
                )));
            }
            let total = share_by_worker_pool
                .entry(rp.worker_pool.as_str())
                .or_insert(0);
            *total += u32::from(rp.vram_share_percent);
            if *total > 100 {
                return Err(BoltError::InvalidArgument(format!(
                    "BoltWarehouse worker_pool '{}' vram_share_percent sum ({total}) exceeds 100",
                    rp.worker_pool
                )));
            }
        }
        Ok(())
    }
}

/// Supported enterprise lakehouse catalog backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CatalogKind {
    Unity,
    GlueLakeFormation,
    Polaris,
    Nessie,
}

/// Declarative GitOps binding between a cluster and an enterprise catalog.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltCatalogBindingSpec {
    pub cluster_ref: String,
    pub catalog_kind: CatalogKind,
    /// Catalog endpoint URI; `s3://`/`gs://` bucket URIs are exempt from HTTP host/IP SSRF blocking.
    pub endpoint_uri: String,
    pub secret_ref: String,
    #[serde(default)]
    pub default_namespace: Option<String>,
    #[serde(default)]
    pub vended_credentials: bool,
}

/// Kubernetes CRD for declarative lakehouse catalog binding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltCatalogBinding {
    pub api_version: String,
    pub kind: String,
    pub metadata: ObjectMeta,
    pub spec: BoltCatalogBindingSpec,
}

impl BoltCatalogBinding {
    /// Validates this binding with `allow_private = false`, rejecting RFC 1918
    /// private IPs by default. Use [`Self::validate_with_policy`] with
    /// `allow_private = true` for explicitly trusted private endpoints.
    pub fn validate(&self) -> BoltResult<()> {
        self.validate_with_policy(false)
    }

    /// Validates this binding, optionally rejecting RFC 1918 private network IPs
    /// (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`) when `allow_private` is `false`.
    ///
    /// Object-storage schemes (`s3://` and `gs://`) are intentionally exempt from
    /// HTTP host/IP SSRF blocking because their authority names a bucket rather than
    /// a network address connected to directly by the operator; authority syntax
    /// checks (control characters, backslashes, whitespace, and percent-encoding)
    /// still apply to all allowed schemes.
    pub fn validate_with_policy(&self, allow_private: bool) -> BoltResult<()> {
        validate_crd_meta(
            "BoltCatalogBinding",
            &self.kind,
            &self.api_version,
            &self.metadata,
        )?;
        validate_dns1123_label(
            "BoltCatalogBinding spec.cluster_ref",
            &self.spec.cluster_ref,
        )?;
        let endpoint_uri = &self.spec.endpoint_uri;
        if endpoint_uri.trim().is_empty() {
            return Err(BoltError::InvalidArgument(
                "BoltCatalogBinding spec.endpoint_uri must not be empty".to_string(),
            ));
        }
        if endpoint_uri != endpoint_uri.trim() {
            return Err(BoltError::InvalidArgument(
                "BoltCatalogBinding spec.endpoint_uri must not have leading or trailing whitespace"
                    .to_string(),
            ));
        }
        if endpoint_uri.len() > MAX_ENDPOINT_URI_LEN {
            return Err(BoltError::InvalidArgument(format!(
                "BoltCatalogBinding spec.endpoint_uri exceeds maximum length of {MAX_ENDPOINT_URI_LEN} bytes"
            )));
        }
        if self
            .spec
            .default_namespace
            .as_deref()
            .is_some_and(has_ascii_control)
        {
            return Err(BoltError::InvalidArgument(
                "BoltCatalogBinding spec.default_namespace must not contain ASCII control characters"
                    .to_string(),
            ));
        }
        validate_dns1123_label("BoltCatalogBinding spec.secret_ref", &self.spec.secret_ref)?;
        validate_catalog_endpoint_uri(endpoint_uri, allow_private)?;
        if endpoint_uri
            .split_once("://")
            .is_some_and(|(scheme, _)| scheme.eq_ignore_ascii_case("http"))
        {
            return Err(BoltError::SecurityViolation(
                "BoltCatalogBinding endpoint_uri must not use plaintext http:// when secret_ref or credentials are configured"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

fn is_blocked_ssrf_v4(v4: std::net::Ipv4Addr, allow_private: bool) -> bool {
    let octets = v4.octets();
    let is_this_network = octets[0] == 0;
    let is_cgnat = octets[0] == 100 && (octets[1] & 0xc0) == 64;
    // RFC 6890 IETF protocol assignments (includes Oracle Cloud legacy IMDS 192.0.0.192).
    let is_ietf_protocol_assignments = octets[0] == 192 && octets[1] == 0 && octets[2] == 0;
    // Deprecated 6to4 relay anycast prefix (RFC 7526).
    let is_6to4_relay_anycast = matches!(octets, [192, 88, 99, _]);
    // RFC 5737 documentation ranges (TEST-NET-1/2/3), matching IPv6 2001:db8::/32.
    let is_documentation = (octets[0] == 192 && octets[1] == 0 && octets[2] == 2)
        || (octets[0] == 198 && octets[1] == 51 && octets[2] == 100)
        || (octets[0] == 203 && octets[1] == 0 && octets[2] == 113);
    let is_benchmark = octets[0] == 198 && (octets[1] & 0xfe) == 18;
    let is_reserved = octets[0] >= 240;
    let blocked_private = !allow_private && v4.is_private();
    is_this_network
        || v4.is_loopback()
        || v4.is_unspecified()
        || v4.is_link_local()
        || v4.is_broadcast()
        || v4.is_multicast()
        || is_cgnat
        || is_ietf_protocol_assignments
        || is_6to4_relay_anycast
        || is_documentation
        || is_benchmark
        || is_reserved
        || blocked_private
}

fn ipv4_from_hextets(hi: u16, lo: u16) -> std::net::Ipv4Addr {
    std::net::Ipv4Addr::new((hi >> 8) as u8, hi as u8, (lo >> 8) as u8, lo as u8)
}

fn is_blocked_ssrf_ip(ip: std::net::IpAddr, allow_private: bool) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => is_blocked_ssrf_v4(v4, allow_private),
        std::net::IpAddr::V6(v6) => {
            let segs = v6.segments();
            // NAT64 well-known prefix (64:ff9b::/96, RFC 6052)
            let nat64_v4 = (segs[0] == 0x0064
                && segs[1] == 0xff9b
                && segs[2] == 0
                && segs[3] == 0
                && segs[4] == 0
                && segs[5] == 0)
                .then(|| ipv4_from_hextets(segs[6], segs[7]));
            // NAT64 local-use prefix (64:ff9b:1::/48, RFC 8215) is non-global internal translation space.
            let is_nat64_local = segs[0] == 0x0064 && segs[1] == 0xff9b && segs[2] == 1;
            // IPv4-translated addresses (::ffff:0:a.b.c.d, RFC 2765)
            let ipv4_translated = (segs[0] == 0
                && segs[1] == 0
                && segs[2] == 0
                && segs[3] == 0
                && segs[4] == 0xffff
                && segs[5] == 0)
                .then(|| ipv4_from_hextets(segs[6], segs[7]));
            // 6to4 (2002::/16, RFC 3056) embeds IPv4 in hextets 1..3.
            let six_to_four_v4 = (segs[0] == 0x2002).then(|| ipv4_from_hextets(segs[1], segs[2]));
            // Teredo (2001:0000::/32, RFC 4380) embeds server IPv4 in hextets 2..4
            // and bitwise-inverted client IPv4 in hextets 6..8.
            let is_teredo = segs[0] == 0x2001 && segs[1] == 0;
            let teredo_server_v4 = is_teredo.then(|| ipv4_from_hextets(segs[2], segs[3]));
            let teredo_v4 = is_teredo.then(|| ipv4_from_hextets(!segs[6], !segs[7]));
            // RFC 6666 discard-only prefix (0100::/64).
            let is_discard_only = segs[0] == 0x0100 && segs[1] == 0 && segs[2] == 0 && segs[3] == 0;
            // RFC 5180 benchmarking (2001:2::/48) and RFC 3849 documentation (2001:db8::/32).
            let is_ipv6_benchmark = segs[0] == 0x2001 && segs[1] == 0x0002 && segs[2] == 0;
            let is_ipv6_documentation = segs[0] == 0x2001 && segs[1] == 0x0db8;
            // ISATAP (RFC 5214) embeds IPv4 in hextets 6..8 after 0000:5efe or 0200:5efe.
            let isatap_v4 = ((segs[4] == 0x0000 || segs[4] == 0x0200) && segs[5] == 0x5efe)
                .then(|| ipv4_from_hextets(segs[6], segs[7]));
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_unicast_link_local()
                || v6.is_multicast()
                || (segs[0] & 0xfe00) == 0xfc00
                || (segs[0] & 0xffc0) == 0xfec0 // deprecated RFC 3879 site-local (fec0::/10)
                || is_discard_only
                || is_ipv6_benchmark
                || is_ipv6_documentation
                || is_nat64_local
                || nat64_v4.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || ipv4_translated.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || six_to_four_v4.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || teredo_server_v4.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || teredo_v4.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || isatap_v4.is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || v6
                    .to_ipv4_mapped()
                    .is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
                || v6
                    .to_ipv4()
                    .is_some_and(|v4| is_blocked_ssrf_v4(v4, allow_private))
        }
    }
}

/// Post-DNS SSRF validation hook for HTTP client connect callbacks.
///
/// Rejects empty resolution sets or any resolved IP blocked by SSRF policy:
/// - IPv4: `0.0.0.0/8`, loopback (`127.0.0.0/8`), unspecified (`0.0.0.0`),
///   link-local metadata (`169.254.0.0/16`, incl. `169.254.169.254`),
///   CGNAT (`100.64.0.0/10`), IETF protocol assignments (`192.0.0.0/24`,
///   incl. Oracle Cloud legacy IMDS `192.0.0.192`), deprecated 6to4 relay anycast
///   (`192.88.99.0/24`, RFC 7526), documentation
///   (`192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24`, RFC 5737),
///   benchmark (`198.18.0.0/15`), reserved (`240.0.0.0/4`), broadcast
///   (`255.255.255.255`), and multicast (`224.0.0.0/4`).
/// - IPv6: loopback (`::1`), unspecified (`::`), link-local (`fe80::/10`),
///   multicast (`ff00::/8`), ULA (`fc00::/7`), deprecated site-local (`fec0::/10`),
///   discard-only (`0100::/64`, RFC 6666), benchmarking (`2001:2::/48`, RFC 5180),
///   documentation (`2001:db8::/32`, RFC 3849), NAT64 local-use (`64:ff9b:1::/48`),
///   and IPv4-embedding prefixes (`::ffff:a.b.c.d`, `::ffff:0:a.b.c.d`,
///   `64:ff9b::/96`, `2002::/16`, `2001:0000::/32` server and client IPv4, ISATAP)
///   wrapping any blocked IPv4 range.
/// - Azure WireServer (`168.63.129.16`) is intentionally not blocked here because
///   Azure/AKS platform DNS and health probes rely on it; restrict it via deployment
///   egress policy when running outside Azure or forbidding platform virtual IPs.
/// - Allows RFC 1918 private ranges (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`);
///   use [`validate_resolved_ips_with_policy`] with `allow_private = false` to reject them.
pub fn validate_resolved_ips(ips: &[std::net::IpAddr]) -> BoltResult<()> {
    validate_resolved_ips_with_policy(ips, true)
}

/// Policy-aware post-DNS SSRF validation hook for HTTP client connect callbacks.
///
/// Identical to [`validate_resolved_ips`], and additionally rejects RFC 1918
/// private IPv4 ranges (including IPv6-embedded forms) when `allow_private` is `false`.
pub fn validate_resolved_ips_with_policy(
    ips: &[std::net::IpAddr],
    allow_private: bool,
) -> BoltResult<()> {
    if ips.is_empty() {
        return Err(BoltError::InvalidArgument(
            "DNS resolution returned no IP addresses".to_string(),
        ));
    }
    for &ip in ips {
        if is_blocked_ssrf_ip(ip, allow_private) {
            return Err(BoltError::SecurityViolation(format!(
                "resolved endpoint IP '{ip}' is blocked by SSRF policy"
            )));
        }
    }
    Ok(())
}

fn is_valid_port(port: &str) -> bool {
    port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok_and(|p| p > 0)
}

fn parse_non_canonical_ipv4(host: &str) -> Option<std::net::Ipv4Addr> {
    let mut vals = [0u32; 4];
    let mut len = 0usize;
    for part in host.split('.') {
        if len == 4 {
            return None;
        }
        let v = if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            // URL parsers read a bare `0x` as 0.
            if hex.is_empty() {
                0
            } else {
                u32::from_str_radix(hex, 16).ok()?
            }
        } else if part.len() > 1 && part.starts_with('0') {
            u32::from_str_radix(&part[1..], 8).ok()?
        } else {
            part.parse::<u32>().ok()?
        };
        vals[len] = v;
        len += 1;
    }
    if len == 0 {
        return None;
    }
    let last = vals[len - 1];
    let addr = match &vals[..len] {
        [a] => *a,
        [a, _] if *a <= 0xff && last <= 0xff_ffff => (a << 24) | last,
        [a, b, _] if *a <= 0xff && *b <= 0xff && last <= 0xffff => (a << 24) | (b << 16) | last,
        [a, b, c, d] if *a <= 0xff && *b <= 0xff && *c <= 0xff && *d <= 0xff => {
            (a << 24) | (b << 16) | (c << 8) | d
        }
        _ => return None,
    };
    Some(std::net::Ipv4Addr::from(addr))
}

fn is_invalid_octal_ipv4(host: &str) -> bool {
    let mut count = 0usize;
    let mut has_leading_zero = false;
    for part in host.split('.') {
        count += 1;
        if count > 4 || part.is_empty() {
            return false;
        }
        if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                return false;
            }
        } else if part.bytes().all(|b| b.is_ascii_digit()) {
            if part.len() > 1 && part.starts_with('0') {
                has_leading_zero = true;
            }
        } else {
            return false;
        }
    }
    has_leading_zero
}

fn hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_pass(bytes: &[u8], uri: &str, strict: bool) -> BoltResult<Vec<u8>> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let decoded = bytes
                .get(i + 1)
                .and_then(|&h| hex_digit(h))
                .zip(bytes.get(i + 2).and_then(|&l| hex_digit(l)))
                .map(|(hi, lo)| (hi << 4) | lo);
            let Some(val) = decoded else {
                if strict {
                    return Err(BoltError::SecurityViolation(format!(
                        "BoltCatalogBinding endpoint_uri contains malformed percent-encoding: {uri}"
                    )));
                }
                out.push(b'%');
                i += 1;
                continue;
            };
            if val <= 0x1f || val == 0x7f {
                return Err(BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri must not contain percent-encoded ASCII control characters: {uri}"
                )));
            }
            out.push(val);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn validate_catalog_endpoint_uri(uri: &str, allow_private: bool) -> BoltResult<()> {
    if uri.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(BoltError::SecurityViolation(format!(
            "BoltCatalogBinding endpoint_uri must not contain spaces or ASCII control characters: {uri}"
        )));
    }
    let (scheme, rest) = uri.split_once("://").ok_or_else(|| {
        BoltError::InvalidArgument(format!(
            "BoltCatalogBinding endpoint_uri must include an allowed scheme (https://, http://, s3://, gs://): {uri}"
        ))
    })?;
    let is_http = scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http");
    if !is_http && !scheme.eq_ignore_ascii_case("s3") && !scheme.eq_ignore_ascii_case("gs") {
        return Err(BoltError::InvalidArgument(format!(
            "BoltCatalogBinding endpoint_uri scheme '{scheme}' is not allowed"
        )));
    }
    let (path_and_authority, query_or_fragment) = match rest.find(['?', '#']) {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let mut decoded = path_and_authority.as_bytes().to_vec();
    loop {
        if decoded
            .split(|&b| b == b'/' || b == b'\\')
            .any(|seg| seg == b"..")
        {
            return Err(BoltError::SecurityViolation(format!(
                "BoltCatalogBinding endpoint_uri must not contain '..' path traversal: {uri}"
            )));
        }
        if !decoded.contains(&b'%') {
            break;
        }
        decoded = percent_decode_pass(&decoded, uri, true)?;
    }
    if query_or_fragment.contains('%') {
        // Strictly validate wire encoding on pass 1, then unwrap valid nested escapes
        // without rejecting literal `%` decoded from `%25` (e.g. `?q=100%25`).
        let mut tail = percent_decode_pass(query_or_fragment.as_bytes(), uri, true)?;
        while tail.contains(&b'%') {
            let next = percent_decode_pass(&tail, uri, false)?;
            if next == tail {
                break;
            }
            tail = next;
        }
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if !authority.is_ascii() || authority.bytes().any(|b| b == b'\\' || b == b'@') {
        return Err(BoltError::SecurityViolation(format!(
            "BoltCatalogBinding endpoint_uri authority must be ASCII without userinfo '@', backslash, whitespace, or control characters: {uri}"
        )));
    }
    let host_port = authority;
    let mut is_bracketed_ipv6 = false;
    let host = if let Some(after_open) = host_port.strip_prefix('[') {
        let (inner, after_close) = after_open.split_once(']').ok_or_else(|| {
            BoltError::InvalidArgument(format!(
                "BoltCatalogBinding endpoint_uri has unclosed IPv6 bracket: {uri}"
            ))
        })?;
        if !after_close.is_empty() && !after_close.strip_prefix(':').is_some_and(is_valid_port) {
            return Err(BoltError::SecurityViolation(format!(
                "BoltCatalogBinding endpoint_uri has invalid trailing IPv6 authority '{after_close}': {uri}"
            )));
        }
        if inner.contains('%') {
            return Err(BoltError::SecurityViolation(format!(
                "BoltCatalogBinding endpoint_uri must not contain IPv6 zone identifier: {uri}"
            )));
        }
        is_bracketed_ipv6 = true;
        inner
    } else if let Some((h, port)) = host_port.split_once(':') {
        if !is_valid_port(port) {
            return Err(BoltError::SecurityViolation(format!(
                "BoltCatalogBinding endpoint_uri has invalid port '{port}': {uri}"
            )));
        }
        h
    } else {
        host_port
    };
    if host.is_empty() {
        return Err(BoltError::InvalidArgument(format!(
            "BoltCatalogBinding endpoint_uri missing host: {uri}"
        )));
    }
    if host.contains('%') {
        return Err(BoltError::SecurityViolation(format!(
            "BoltCatalogBinding endpoint_uri host must not contain percent-encoding: {uri}"
        )));
    }
    if is_http {
        let lower = host.trim_end_matches('.').to_ascii_lowercase();
        if lower.is_empty() {
            return Err(BoltError::InvalidArgument(format!(
                "BoltCatalogBinding endpoint_uri missing host: {uri}"
            )));
        }
        if is_bracketed_ipv6 {
            let v6 = host.parse::<std::net::Ipv6Addr>().map_err(|_| {
                BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri has invalid bracketed IPv6 host '{host}': {uri}"
                ))
            })?;
            if is_blocked_ssrf_ip(std::net::IpAddr::V6(v6), allow_private) {
                return Err(BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri must not target restricted IP '{v6}'"
                )));
            }
        } else {
            if !lower
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            {
                return Err(BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri host contains invalid characters: {uri}"
                )));
            }
            if lower == "metadata.google.internal"
                || lower.ends_with(".metadata.google.internal")
                || lower == "metadata.goog"
                || lower.ends_with(".metadata.goog")
                || lower == "metadata"
                || lower == "instance-data"
                || lower == "instance-data.ec2.internal"
                || lower == "localhost"
                || lower == "localhost.localdomain"
                || lower.ends_with(".localhost")
                || lower.ends_with(".localhost.localdomain")
                || lower == "ip6-localhost"
                || lower == "ip6-loopback"
                || lower == "kubernetes"
                || lower == "kubernetes.default"
                || lower == "kubernetes.default.svc"
                || lower.starts_with("kubernetes.default.svc.")
            {
                return Err(BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri must not target restricted host '{host}'"
                )));
            }
            let parsed_ip = lower
                .parse::<std::net::IpAddr>()
                .ok()
                .or_else(|| parse_non_canonical_ipv4(&lower).map(std::net::IpAddr::V4));
            if let Some(ip) = parsed_ip {
                if is_blocked_ssrf_ip(ip, allow_private) {
                    return Err(BoltError::SecurityViolation(format!(
                        "BoltCatalogBinding endpoint_uri must not target restricted IP '{ip}'"
                    )));
                }
            }
            if is_invalid_octal_ipv4(&lower) {
                return Err(BoltError::SecurityViolation(format!(
                    "BoltCatalogBinding endpoint_uri contains ambiguous/invalid octal IPv4 host '{host}'"
                )));
            }
        }
    } else {
        let bytes = authority.as_bytes();
        let valid_bucket = (3..=63).contains(&bytes.len())
            && bytes[0].is_ascii_alphanumeric()
            && !bytes[0].is_ascii_uppercase()
            && bytes[bytes.len() - 1].is_ascii_alphanumeric()
            && !bytes[bytes.len() - 1].is_ascii_uppercase()
            && bytes
                .iter()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-'))
            && !authority.contains("..");
        if !valid_bucket {
            return Err(BoltError::InvalidArgument(format!(
                "BoltCatalogBinding endpoint_uri has invalid object-store bucket '{authority}': {uri}"
            )));
        }
    }
    Ok(())
}

/// Row-level security predicate applied declaratively via GitOps policy.
///
/// Downstream query planners are responsible for SQL parsing and sanitization of `predicate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RowFilterRule {
    pub table_pattern: String,
    pub predicate: String,
}

/// Dynamic column masking rule applied inside GPU registers.
///
/// Downstream query planners are responsible for SQL identifier/expression sanitization of `column` and `mask_fn`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnMaskRule {
    pub table_pattern: String,
    pub column: String,
    pub mask_fn: String,
}

/// Declarative GitOps security and compliance policy specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltSecurityPolicySpec {
    pub cluster_ref: String,
    pub rbac_enabled: bool,
    #[serde(default)]
    pub allowed_principals: Vec<String>,
    #[serde(default)]
    pub row_filters: Vec<RowFilterRule>,
    #[serde(default)]
    pub column_masks: Vec<ColumnMaskRule>,
    #[serde(default)]
    pub encryption_at_rest: bool,
    #[serde(default)]
    pub audit_fail_closed: bool,
    #[serde(default)]
    pub fips_required: bool,
}

/// Kubernetes CRD for declarative security, RLS, masking, and compliance rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BoltSecurityPolicy {
    pub api_version: String,
    pub kind: String,
    pub metadata: ObjectMeta,
    pub spec: BoltSecurityPolicySpec,
}

impl BoltSecurityPolicy {
    pub fn validate(&self) -> BoltResult<()> {
        validate_crd_meta(
            "BoltSecurityPolicy",
            &self.kind,
            &self.api_version,
            &self.metadata,
        )?;
        validate_dns1123_label(
            "BoltSecurityPolicy spec.cluster_ref",
            &self.spec.cluster_ref,
        )?;
        for principal in &self.spec.allowed_principals {
            if principal.trim().is_empty() || has_ascii_control(principal) {
                return Err(BoltError::InvalidArgument(
                    "BoltSecurityPolicy allowed_principals entries must not be blank or contain ASCII control characters".to_string(),
                ));
            }
        }
        for rule in &self.spec.row_filters {
            if rule.table_pattern.trim().is_empty()
                || rule.predicate.trim().is_empty()
                || has_ascii_control(&rule.table_pattern)
                || has_ascii_control(&rule.predicate)
            {
                return Err(BoltError::InvalidArgument(
                    "row filter rule requires non-empty table_pattern and predicate without ASCII control characters".to_string(),
                ));
            }
        }
        for rule in &self.spec.column_masks {
            if rule.table_pattern.trim().is_empty()
                || rule.column.trim().is_empty()
                || rule.mask_fn.trim().is_empty()
                || has_ascii_control(&rule.table_pattern)
                || has_ascii_control(&rule.column)
                || has_ascii_control(&rule.mask_fn)
            {
                return Err(BoltError::InvalidArgument(
                    "column mask rule requires non-empty table_pattern, column, and mask_fn without ASCII control characters"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }
}

/// Declarative action emitted by CRD reconcilers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReconcileAction {
    ScaleCoordinators {
        from: u32,
        to: u32,
    },
    ScaleWorkerPool {
        pool: String,
        instance_type: Option<GpuInstanceType>,
        from: u32,
        to: u32,
    },
    ConfigureWorkerPool {
        pool: String,
        spec: GpuWorkerPoolSpec,
    },
    ConfigureNvmeScratch {
        mounts: Vec<NvmeScratchMount>,
    },
    ConfigureGdsHostDriver {
        enabled: bool,
    },
    ConfigureUcxRdmaMultus {
        enabled: bool,
        network_attachment: Option<String>,
    },
    ScaleWarehouse {
        warehouse: String,
        from: u32,
        to: u32,
    },
    TransitionWarehousePhase {
        warehouse: String,
        from: WarehousePhase,
        to: WarehousePhase,
    },
    FlushPtxCache {
        warehouse: String,
    },
    RestorePtxCache {
        warehouse: String,
    },
    NoOp {
        resource: String,
    },
}

/// Compares everything but `replicas`, treating `device_ids` as a set.
fn same_pool_config(a: &GpuWorkerPoolSpec, b: &GpuWorkerPoolSpec) -> bool {
    let sorted_ids = |pool: &GpuWorkerPoolSpec| {
        let mut ids = pool.device_ids.clone();
        ids.sort_unstable();
        ids
    };
    (a.instance_type, a.gpus_per_node, a.default_tier)
        == (b.instance_type, b.gpus_per_node, b.default_tier)
        && sorted_ids(a) == sorted_ids(b)
}

/// Computes the declarative reconciliation diff for a [`BoltCluster`].
pub fn reconcile_cluster(cluster: &BoltCluster) -> BoltResult<Vec<ReconcileAction>> {
    cluster.validate()?;
    let mut actions = Vec::new();

    if cluster.status.ready_coordinators != cluster.spec.coordinator_replicas {
        actions.push(ReconcileAction::ScaleCoordinators {
            from: cluster.status.ready_coordinators,
            to: cluster.spec.coordinator_replicas,
        });
    }

    let mut desired_names = std::collections::HashSet::new();
    for pool in &cluster.spec.worker_pools {
        desired_names.insert(pool.name.as_str());
        let current = cluster
            .status
            .pool_replicas
            .get(&pool.name)
            .copied()
            .unwrap_or(0);
        let needs_configure = match cluster.status.observed_worker_pools.get(&pool.name) {
            Some(observed) => pool.replicas > 0 && !same_pool_config(observed, pool),
            // Configure on initial creation (current == 0 && replicas > 0) and when a deployed
            // pool lacks an observed spec; skip configuring pools scaled to zero.
            None => pool.replicas > 0,
        };
        if needs_configure {
            actions.push(ReconcileAction::ConfigureWorkerPool {
                pool: pool.name.clone(),
                spec: pool.clone(),
            });
        }
        if current != pool.replicas {
            let instance_type = if pool.replicas == 0 {
                cluster
                    .status
                    .observed_worker_pools
                    .get(&pool.name)
                    .map(|o| o.instance_type)
                    .or(Some(pool.instance_type))
            } else {
                Some(pool.instance_type)
            };
            actions.push(ReconcileAction::ScaleWorkerPool {
                pool: pool.name.clone(),
                instance_type,
                from: current,
                to: pool.replicas,
            });
        }
    }

    for (existing_pool, &current) in &cluster.status.pool_replicas {
        if !desired_names.contains(existing_pool.as_str()) && current > 0 {
            actions.push(ReconcileAction::ScaleWorkerPool {
                pool: existing_pool.clone(),
                instance_type: None,
                from: current,
                to: 0,
            });
        }
    }

    let configured_mounts: std::collections::BTreeSet<(String, u64, Option<&str>)> = cluster
        .status
        .configured_nvme_mounts
        .iter()
        .map(|m| {
            (
                normalize_nvme_mount_path(&m.mount_path),
                m.size_gib,
                m.raid_level.as_deref(),
            )
        })
        .collect();
    let desired_mounts: std::collections::BTreeSet<(String, u64, Option<&str>)> = cluster
        .spec
        .nvme_scratch_mounts
        .iter()
        .map(|m| {
            (
                normalize_nvme_mount_path(&m.mount_path),
                m.size_gib,
                m.raid_level.as_deref(),
            )
        })
        .collect();
    if cluster.status.configured_nvme_mounts.len() != cluster.spec.nvme_scratch_mounts.len()
        || configured_mounts != desired_mounts
    {
        actions.push(ReconcileAction::ConfigureNvmeScratch {
            mounts: cluster.spec.nvme_scratch_mounts.clone(),
        });
    }

    if cluster.status.gds_host_driver_mounted != cluster.spec.gds_host_driver_enabled {
        actions.push(ReconcileAction::ConfigureGdsHostDriver {
            enabled: cluster.spec.gds_host_driver_enabled,
        });
    }

    let desired_attachment = if cluster.spec.ucx_rdma_multus_enabled {
        cluster.spec.multus_network_attachment.as_deref()
    } else {
        None
    };
    if cluster.status.ucx_rdma_multus_attached != cluster.spec.ucx_rdma_multus_enabled
        || cluster.status.multus_network_attachment.as_deref() != desired_attachment
    {
        actions.push(ReconcileAction::ConfigureUcxRdmaMultus {
            enabled: cluster.spec.ucx_rdma_multus_enabled,
            network_attachment: desired_attachment.map(str::to_string),
        });
    }

    if actions.is_empty() {
        actions.push(ReconcileAction::NoOp {
            resource: format!("BoltCluster/{}", cluster.metadata.name),
        });
    }

    Ok(actions)
}

/// Computes the declarative reconciliation diff for a [`BoltWarehouse`].
///
/// With `desired_replicas == 0` the warehouse is suspended once no query is active and
/// `idle_suspend_seconds` have passed since `status.last_query_ms`.
pub fn reconcile_warehouse(
    warehouse: &BoltWarehouse,
    desired_replicas: u32,
    now_ms: u64,
) -> BoltResult<Vec<ReconcileAction>> {
    warehouse.validate()?;
    let mut actions = Vec::new();
    let name = &warehouse.metadata.name;
    let desired_replicas = if desired_replicas == 0 && warehouse.status.active_queries > 0 {
        warehouse.status.current_replicas.max(1)
    } else {
        desired_replicas
    };
    let clamped = desired_replicas.clamp(warehouse.spec.min_replicas, warehouse.spec.max_replicas);
    let idle_ms = now_ms.saturating_sub(warehouse.status.last_query_ms);
    let idle_threshold_ms = warehouse.spec.idle_suspend_seconds.saturating_mul(1000);

    let should_suspend = warehouse.spec.min_replicas == 0
        && clamped == 0
        && !matches!(
            warehouse.status.phase,
            WarehousePhase::Suspended | WarehousePhase::Resuming
        )
        && (idle_ms >= idle_threshold_ms || warehouse.status.phase == WarehousePhase::Suspending);

    if should_suspend {
        if warehouse.status.phase != WarehousePhase::Suspending {
            actions.push(ReconcileAction::TransitionWarehousePhase {
                warehouse: name.clone(),
                from: warehouse.status.phase,
                to: WarehousePhase::Suspending,
            });
        }
        actions.push(ReconcileAction::FlushPtxCache {
            warehouse: name.clone(),
        });
        if warehouse.status.current_replicas != 0 {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: warehouse.status.current_replicas,
                to: 0,
            });
        }
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Suspending,
            to: WarehousePhase::Suspended,
        });
    } else if clamped == 0 && warehouse.status.phase == WarehousePhase::Resuming {
        // Complete an in-flight resume before suspending so FlushPtxCache never overwrites an unrestored cache.
        let target = warehouse
            .spec
            .min_replicas
            .clamp(1, warehouse.spec.max_replicas);
        if warehouse.status.current_replicas == 0 {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: 0,
                to: target,
            });
        } else if warehouse.status.current_replicas > warehouse.spec.max_replicas {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: warehouse.status.current_replicas,
                to: warehouse.spec.max_replicas,
            });
        }
        actions.push(ReconcileAction::RestorePtxCache {
            warehouse: name.clone(),
        });
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Resuming,
            to: WarehousePhase::Running,
        });
    } else if clamped == 0
        && warehouse.status.phase == WarehousePhase::Suspended
        && warehouse.status.current_replicas > 0
    {
        // Reconcile leaked pods on a warehouse already marked Suspended.
        actions.push(ReconcileAction::ScaleWarehouse {
            warehouse: name.clone(),
            from: warehouse.status.current_replicas,
            to: 0,
        });
    } else if clamped > 0 && warehouse.status.phase == WarehousePhase::Suspending {
        // Abort an in-progress suspend when new demand arrives so the warehouse never wedges.
        if warehouse.status.current_replicas != clamped {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: warehouse.status.current_replicas,
                to: clamped,
            });
        }
        actions.push(ReconcileAction::RestorePtxCache {
            warehouse: name.clone(),
        });
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Suspending,
            to: WarehousePhase::Running,
        });
    } else if clamped > 0 && warehouse.status.phase == WarehousePhase::Suspended {
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Suspended,
            to: WarehousePhase::Resuming,
        });
        if warehouse.status.current_replicas != clamped {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: warehouse.status.current_replicas,
                to: clamped,
            });
        }
        actions.push(ReconcileAction::RestorePtxCache {
            warehouse: name.clone(),
        });
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Resuming,
            to: WarehousePhase::Running,
        });
    } else if clamped > 0 && warehouse.status.phase == WarehousePhase::Resuming {
        if warehouse.status.current_replicas != clamped {
            actions.push(ReconcileAction::ScaleWarehouse {
                warehouse: name.clone(),
                from: warehouse.status.current_replicas,
                to: clamped,
            });
        }
        actions.push(ReconcileAction::RestorePtxCache {
            warehouse: name.clone(),
        });
        actions.push(ReconcileAction::TransitionWarehousePhase {
            warehouse: name.clone(),
            from: WarehousePhase::Resuming,
            to: WarehousePhase::Running,
        });
    } else if clamped == 0
        && warehouse.status.phase == WarehousePhase::Running
        && warehouse.status.current_replicas > warehouse.spec.max_replicas
    {
        actions.push(ReconcileAction::ScaleWarehouse {
            warehouse: name.clone(),
            from: warehouse.status.current_replicas,
            to: warehouse.spec.max_replicas,
        });
    } else if clamped > 0 && warehouse.status.current_replicas != clamped {
        // Never scale a Running warehouse down to 0 via the generic scale branch before
        // `idle_suspend_seconds` has elapsed (scale-to-zero must go through `should_suspend`).
        actions.push(ReconcileAction::ScaleWarehouse {
            warehouse: name.clone(),
            from: warehouse.status.current_replicas,
            to: clamped,
        });
    }

    if actions.is_empty() {
        actions.push(ReconcileAction::NoOp {
            resource: format!("BoltWarehouse/{name}"),
        });
    }

    Ok(actions)
}

fn crd_manifest(
    kind: &str,
    plural: &str,
    singular: &str,
    short_name: &str,
    spec_schema: serde_json::Value,
    status_schema: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut properties = serde_json::Map::new();
    properties.insert("spec".to_string(), spec_schema);
    let mut version = serde_json::json!({
        "name": "v1alpha1",
        "served": true,
        "storage": true,
        "schema": {
            "openAPIV3Schema": {
                "type": "object",
                "required": ["spec"],
                "properties": {}
            }
        }
    });
    if let Some(status) = status_schema {
        properties.insert("status".to_string(), status);
        version["subresources"] = serde_json::json!({ "status": {} });
    }
    version["schema"]["openAPIV3Schema"]["properties"] = serde_json::Value::Object(properties);

    serde_json::json!({
        "apiVersion": "apiextensions.k8s.io/v1",
        "kind": "CustomResourceDefinition",
        "metadata": {
            "name": format!("{plural}.bolt.craton.io")
        },
        "spec": {
            "group": "bolt.craton.io",
            "names": {
                "plural": plural,
                "singular": singular,
                "kind": kind,
                "shortNames": [short_name]
            },
            "scope": "Namespaced",
            "versions": [version]
        }
    })
}

/// Exports Kubernetes `apiextensions.k8s.io/v1` `CustomResourceDefinition`
/// manifests with OpenAPI v3 schemas for all four Craton Bolt CRDs.
pub fn export_crd_manifests() -> Vec<serde_json::Value> {
    const MAX_U32: u32 = u32::MAX;
    // Kubernetes integers are signed 64-bit, so `u64` fields stop at `i64::MAX`.
    const MAX_U64: i64 = i64::MAX;
    let worker_pool_schema = serde_json::json!({
        "type": "object",
        "required": ["name", "instanceType", "gpusPerNode", "replicas"],
        "properties": {
            "name": { "type": "string", "minLength": 1 },
            "instanceType": { "type": "string", "enum": ["L40S", "H100", "H200", "B200", "MI300X"] },
            "gpusPerNode": { "type": "integer", "minimum": 1, "maximum": MAX_U32 },
            "replicas": { "type": "integer", "minimum": 0, "maximum": MAX_U32 },
            "deviceIds": { "type": "array", "items": { "type": "integer", "minimum": 0, "maximum": MAX_U32 } },
            "defaultTier": {
                "type": "string",
                "enum": ["Gpu", "GpuDistributed", "GpuOutOfCore", "Hybrid", "Host"]
            }
        }
    });
    let cluster_spec = serde_json::json!({
        "type": "object",
        "required": ["coordinatorReplicas", "workerPools"],
        "properties": {
            "coordinatorReplicas": { "type": "integer", "enum": [1, 3, 5] },
            "workerPools": {
                "type": "array",
                "items": worker_pool_schema.clone()
            },
            "nvmeScratchMounts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["mountPath", "sizeGib"],
                    "properties": {
                        "mountPath": { "type": "string", "minLength": 1 },
                        "sizeGib": { "type": "integer", "minimum": 1, "maximum": MAX_U64 },
                        "raidLevel": { "type": "string", "nullable": true }
                    }
                }
            },
            "gdsHostDriverEnabled": { "type": "boolean" },
            "ucxRdmaMultusEnabled": { "type": "boolean" },
            "multusNetworkAttachment": { "type": "string", "nullable": true }
        }
    });
    let cluster_status = serde_json::json!({
        "type": "object",
        "properties": {
            "phase": { "type": "string", "enum": ["Pending", "Reconciling", "Ready", "Degraded"] },
            "readyCoordinators": { "type": "integer", "minimum": 0, "maximum": MAX_U32 },
            "poolReplicas": { "type": "object", "additionalProperties": { "type": "integer", "minimum": 0, "maximum": MAX_U32 } },
            "observedWorkerPools": {
                "type": "object",
                "additionalProperties": worker_pool_schema
            },
            "configuredNvmeMounts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["mountPath", "sizeGib"],
                    "properties": {
                        "mountPath": { "type": "string", "minLength": 1 },
                        "sizeGib": { "type": "integer", "minimum": 1, "maximum": MAX_U64 },
                        "raidLevel": { "type": "string", "nullable": true }
                    }
                }
            },
            "gdsHostDriverMounted": { "type": "boolean" },
            "ucxRdmaMultusAttached": { "type": "boolean" },
            "multusNetworkAttachment": { "type": "string", "nullable": true },
            "observedGeneration": { "type": "integer", "minimum": 0, "maximum": MAX_U64, "nullable": true }
        }
    });

    let warehouse_spec = serde_json::json!({
        "type": "object",
        "required": ["clusterRef", "maxReplicas", "idleSuspendSeconds"],
        "properties": {
            "clusterRef": { "type": "string", "minLength": 1 },
            "minReplicas": { "type": "integer", "minimum": 0, "maximum": MAX_U32 },
            "maxReplicas": { "type": "integer", "minimum": 1, "maximum": MAX_U32 },
            "idleSuspendSeconds": { "type": "integer", "minimum": 1, "maximum": MAX_U64 },
            "resourcePools": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["poolName", "workerPool", "vramSharePercent", "maxConcurrency"],
                    "properties": {
                        "poolName": { "type": "string", "minLength": 1 },
                        "workerPool": { "type": "string", "minLength": 1 },
                        "vramSharePercent": { "type": "integer", "minimum": 1, "maximum": 100 },
                        "maxConcurrency": { "type": "integer", "minimum": 1, "maximum": MAX_U32 },
                        "executionTier": {
                            "type": "string",
                            "enum": ["Gpu", "GpuDistributed", "GpuOutOfCore", "Hybrid", "Host"]
                        }
                    }
                }
            }
        }
    });
    let warehouse_status = serde_json::json!({
        "type": "object",
        "properties": {
            "phase": { "type": "string", "enum": ["Running", "Suspending", "Suspended", "Resuming"] },
            "currentReplicas": { "type": "integer", "minimum": 0, "maximum": MAX_U32 },
            "lastQueryMs": { "type": "integer", "minimum": 0, "maximum": MAX_U64 },
            "activeQueries": { "type": "integer", "minimum": 0, "maximum": MAX_U32 },
            "ptxCachePath": { "type": "string", "nullable": true },
            "observedGeneration": { "type": "integer", "minimum": 0, "maximum": MAX_U64, "nullable": true }
        }
    });

    let catalog_binding_spec = serde_json::json!({
        "type": "object",
        "required": ["clusterRef", "catalogKind", "endpointUri", "secretRef"],
        "properties": {
            "clusterRef": { "type": "string", "minLength": 1 },
            "catalogKind": { "type": "string", "enum": ["Unity", "GlueLakeFormation", "Polaris", "Nessie"] },
            "endpointUri": { "type": "string", "minLength": 1 },
            "secretRef": { "type": "string", "minLength": 1 },
            "defaultNamespace": { "type": "string", "nullable": true },
            "vendedCredentials": { "type": "boolean" }
        }
    });

    let security_policy_spec = serde_json::json!({
        "type": "object",
        "required": ["clusterRef", "rbacEnabled"],
        "properties": {
            "clusterRef": { "type": "string", "minLength": 1 },
            "rbacEnabled": { "type": "boolean" },
            "allowedPrincipals": { "type": "array", "items": { "type": "string" } },
            "rowFilters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["tablePattern", "predicate"],
                    "properties": {
                        "tablePattern": { "type": "string", "minLength": 1 },
                        "predicate": { "type": "string", "minLength": 1 }
                    }
                }
            },
            "columnMasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["tablePattern", "column", "maskFn"],
                    "properties": {
                        "tablePattern": { "type": "string", "minLength": 1 },
                        "column": { "type": "string", "minLength": 1 },
                        "maskFn": { "type": "string", "minLength": 1 }
                    }
                }
            },
            "encryptionAtRest": { "type": "boolean" },
            "auditFailClosed": { "type": "boolean" },
            "fipsRequired": { "type": "boolean" }
        }
    });

    vec![
        crd_manifest(
            "BoltCluster",
            "boltclusters",
            "boltcluster",
            "bc",
            cluster_spec,
            Some(cluster_status),
        ),
        crd_manifest(
            "BoltWarehouse",
            "boltwarehouses",
            "boltwarehouse",
            "bw",
            warehouse_spec,
            Some(warehouse_status),
        ),
        crd_manifest(
            "BoltCatalogBinding",
            "boltcatalogbindings",
            "boltcatalogbinding",
            "bcb",
            catalog_binding_spec,
            None,
        ),
        crd_manifest(
            "BoltSecurityPolicy",
            "boltsecuritypolicies",
            "boltsecuritypolicy",
            "bsp",
            security_policy_spec,
            None,
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta_with_labels(labels: BTreeMap<String, String>) -> ObjectMeta {
        ObjectMeta {
            name: "valid-name".to_string(),
            namespace: "bolt-system".to_string(),
            labels,
            generation: None,
        }
    }

    #[test]
    fn validate_crd_meta_enforces_label_bounds_and_control_chars() {
        // Exact boundary: 64 labels with max key/value lengths succeeds.
        let mut ok_labels = BTreeMap::new();
        for i in 0..MAX_METADATA_LABELS {
            ok_labels.insert(format!("k{i}"), "v".repeat(MAX_LABEL_VALUE_LEN));
        }
        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(ok_labels.clone())
        )
        .is_ok());

        // 65 labels rejected.
        ok_labels.insert("overflow".to_string(), "v".to_string());
        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(ok_labels)
        )
        .is_err());

        // Empty key, oversized key, oversized value, and control chars rejected.
        for bad in [
            BTreeMap::from([(String::new(), "val".to_string())]),
            BTreeMap::from([("k".repeat(MAX_LABEL_KEY_LEN + 1), "val".to_string())]),
            BTreeMap::from([("k".to_string(), "v".repeat(MAX_LABEL_VALUE_LEN + 1))]),
            BTreeMap::from([("bad\nkey".to_string(), "val".to_string())]),
            BTreeMap::from([("key".to_string(), "bad\x7fval".to_string())]),
            BTreeMap::from([("bad\0key".to_string(), "val".to_string())]),
        ] {
            assert!(
                validate_crd_meta(
                    "BoltCluster",
                    "BoltCluster",
                    API_VERSION,
                    &meta_with_labels(bad.clone())
                )
                .is_err(),
                "expected invalid labels rejected: {bad:?}"
            );
        }

        // Empty label value is allowed (valid in Kubernetes).
        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(BTreeMap::from([("flag".to_string(), String::new())]))
        )
        .is_ok());

        // Valid K8s prefixed label key and punctuation-containing value succeed.
        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(BTreeMap::from([(
                "app.kubernetes.io/part-of".to_string(),
                "bolt_v1.0-rc1".to_string(),
            )]))
        )
        .is_ok());

        // Invalid K8s label charset/syntax rejected.
        for bad in [
            BTreeMap::from([("bad key".to_string(), "val".to_string())]),
            BTreeMap::from([("-lead".to_string(), "val".to_string())]),
            BTreeMap::from([("trail-".to_string(), "val".to_string())]),
            BTreeMap::from([("a/b/c".to_string(), "val".to_string())]),
            BTreeMap::from([("Upper.Prefix/name".to_string(), "val".to_string())]),
            BTreeMap::from([("key".to_string(), ".bad".to_string())]),
            BTreeMap::from([("key".to_string(), "bad$val".to_string())]),
            BTreeMap::from([("key".to_string(), "bad.".to_string())]),
        ] {
            assert!(
                validate_crd_meta(
                    "BoltCluster",
                    "BoltCluster",
                    API_VERSION,
                    &meta_with_labels(bad.clone())
                )
                .is_err(),
                "expected invalid K8s label rejected: {bad:?}"
            );
        }
    }

    #[test]
    fn wave3c_ssrf_whitespace_and_control_char_validation() {
        use std::net::IpAddr;

        // #93 + nice-to-have: Oracle Cloud IMDS (192.0.0.0/24), RFC 6666 discard-only (0100::/64),
        // and Teredo server IPv4 (segs[2..4]) are blocked.
        for ip_str in [
            "192.0.0.192",
            "192.0.0.1",
            "0100::1",
            "2001:0000:a9fe:a9fe:8000:63bf:a254:5454",
            "2001:0000:7f00:0001:8000:63bf:a254:5454",
        ] {
            let ip: IpAddr = ip_str.parse().unwrap();
            assert!(
                validate_resolved_ips(&[ip]).is_err(),
                "expected SSRF IP rejected: {ip_str}"
            );
        }
        assert!(validate_resolved_ips(&["192.0.1.1".parse().unwrap()]).is_ok());

        // #94 + nice-to-have: leading/trailing whitespace and localhost.localdomain rejected.
        for uri in [
            " https://catalog.example.com/v1",
            "https://catalog.example.com/v1 ",
            "\thttps://catalog.example.com/v1",
            "http://localhost.localdomain/api",
            "https://sub.localhost.localdomain./api",
            "http://192.0.0.192/opc/v2/instance/",
            "http://[0100::1]/api",
            "http://[2001:0000:a9fe:a9fe:8000:63bf:a254:5454]/meta",
        ] {
            let binding = BoltCatalogBinding {
                api_version: API_VERSION.to_string(),
                kind: "BoltCatalogBinding".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltCatalogBindingSpec {
                    cluster_ref: "prod".to_string(),
                    catalog_kind: CatalogKind::Polaris,
                    endpoint_uri: uri.to_string(),
                    secret_ref: "sec".to_string(),
                    default_namespace: None,
                    vended_credentials: false,
                },
            };
            assert!(
                binding.validate().is_err(),
                "expected catalog binding rejected: {uri:?}"
            );
        }

        // #95: ASCII control characters rejected in default_namespace, raid_level,
        // resource pool names, allowed_principals, row_filters, and column_masks.
        let bad_ns = BoltCatalogBinding {
            api_version: API_VERSION.to_string(),
            kind: "BoltCatalogBinding".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltCatalogBindingSpec {
                cluster_ref: "prod".to_string(),
                catalog_kind: CatalogKind::Polaris,
                endpoint_uri: "https://catalog.example.com/v1".to_string(),
                secret_ref: "sec".to_string(),
                default_namespace: Some("analytics\n".to_string()),
                vended_credentials: false,
            },
        };
        assert!(bad_ns.validate().is_err());

        let bad_raid = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![],
                nvme_scratch_mounts: vec![NvmeScratchMount {
                    mount_path: "/mnt/nvme0".to_string(),
                    size_gib: 100,
                    raid_level: Some("raid0\x00".to_string()),
                }],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus::default(),
        };
        assert!(bad_raid.validate().is_err());

        for (pool_name, worker_pool) in [("rt\n", "wp"), ("rt", "wp\x7f")] {
            let bad_wh = BoltWarehouse {
                api_version: API_VERSION.to_string(),
                kind: "BoltWarehouse".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltWarehouseSpec {
                    cluster_ref: "prod".to_string(),
                    min_replicas: 0,
                    max_replicas: 2,
                    idle_suspend_seconds: 10,
                    resource_pools: vec![ResourcePoolMapping {
                        pool_name: pool_name.to_string(),
                        worker_pool: worker_pool.to_string(),
                        vram_share_percent: 50,
                        max_concurrency: 1,
                        execution_tier: ExecutionTier::Gpu,
                    }],
                },
                status: BoltWarehouseStatus::default(),
            };
            assert!(bad_wh.validate().is_err());
        }

        let base_policy = BoltSecurityPolicy {
            api_version: API_VERSION.to_string(),
            kind: "BoltSecurityPolicy".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltSecurityPolicySpec {
                cluster_ref: "prod".to_string(),
                rbac_enabled: true,
                allowed_principals: vec!["role:analysts".to_string()],
                row_filters: vec![RowFilterRule {
                    table_pattern: "db.*".to_string(),
                    predicate: "tenant = 1".to_string(),
                }],
                column_masks: vec![ColumnMaskRule {
                    table_pattern: "db.*".to_string(),
                    column: "ssn".to_string(),
                    mask_fn: "HASH".to_string(),
                }],
                encryption_at_rest: true,
                audit_fail_closed: true,
                fips_required: false,
            },
        };
        assert!(base_policy.validate().is_ok());

        let mut p = base_policy.clone();
        p.spec.allowed_principals[0] = "role:analysts\r".to_string();
        assert!(p.validate().is_err());

        let mut p = base_policy.clone();
        p.spec.row_filters[0].table_pattern = "db.\0*".to_string();
        assert!(p.validate().is_err());
        let mut p = base_policy.clone();
        p.spec.row_filters[0].predicate = "tenant = 1\n".to_string();
        assert!(p.validate().is_err());

        let mut p = base_policy.clone();
        p.spec.column_masks[0].table_pattern = "db.\t*".to_string();
        assert!(p.validate().is_err());
        let mut p = base_policy.clone();
        p.spec.column_masks[0].column = "ssn\x7f".to_string();
        assert!(p.validate().is_err());
        let mut p = base_policy;
        p.spec.column_masks[0].mask_fn = "HASH\n".to_string();
        assert!(p.validate().is_err());
    }

    #[test]
    fn reconcile_warehouse_completes_in_flight_resume_even_when_idle_exceeds_threshold() {
        let wh = BoltWarehouse {
            api_version: API_VERSION.to_string(),
            kind: "BoltWarehouse".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltWarehouseSpec {
                cluster_ref: "prod".to_string(),
                min_replicas: 0,
                max_replicas: 4,
                idle_suspend_seconds: 60,
                resource_pools: vec![],
            },
            status: BoltWarehouseStatus {
                phase: WarehousePhase::Resuming,
                current_replicas: 0,
                last_query_ms: 0,
                active_queries: 0,
                ptx_cache_path: None,
                observed_generation: None,
            },
        };
        let actions = reconcile_warehouse(&wh, 0, 120_000).expect("reconcile resuming");
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, ReconcileAction::FlushPtxCache { .. })),
            "must not flush unrestored cache while Resuming: {actions:?}"
        );
        assert!(actions.contains(&ReconcileAction::RestorePtxCache {
            warehouse: "valid-name".to_string(),
        }));
        assert!(
            actions.contains(&ReconcileAction::TransitionWarehousePhase {
                warehouse: "valid-name".to_string(),
                from: WarehousePhase::Resuming,
                to: WarehousePhase::Running,
            })
        );
    }

    #[test]
    fn validate_catalog_endpoint_uri_accepts_uppercase_scheme() {
        validate_catalog_endpoint_uri("HTTPS://catalog.example.com/v1", true)
            .expect("RFC 3986 uppercase HTTPS scheme must be accepted");
        validate_catalog_endpoint_uri("HTTP://catalog.example.com/v1", true)
            .expect("RFC 3986 uppercase HTTP scheme must be accepted");
        validate_catalog_endpoint_uri("S3://bucket/prefix", true)
            .expect("RFC 3986 uppercase S3 scheme must be accepted");
        validate_catalog_endpoint_uri("Gs://bucket/prefix", true)
            .expect("RFC 3986 mixed-case GS scheme must be accepted");
        assert!(
            validate_catalog_endpoint_uri("HTTPS://169.254.169.254/latest/meta-data/", true)
                .is_err(),
            "uppercase HTTPS must still enforce SSRF blocking"
        );
    }

    #[test]
    fn ssrf_blocks_gcp_metadata_goog_alias() {
        for uri in [
            "http://metadata.goog/computeMetadata/v1/",
            "http://metadata.goog./computeMetadata/v1/",
            "https://METADATA.GOOG/computeMetadata/v1/",
        ] {
            let binding = BoltCatalogBinding {
                api_version: API_VERSION.to_string(),
                kind: "BoltCatalogBinding".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltCatalogBindingSpec {
                    cluster_ref: "prod".to_string(),
                    catalog_kind: CatalogKind::Polaris,
                    endpoint_uri: uri.to_string(),
                    secret_ref: "sec".to_string(),
                    default_namespace: None,
                    vended_credentials: false,
                },
            };
            assert!(
                binding.validate().is_err(),
                "expected metadata.goog alias rejected: {uri}"
            );
        }
    }

    #[test]
    fn reconcile_cluster_detects_duplicate_nvme_mounts_in_status() {
        let mount = NvmeScratchMount {
            mount_path: "/mnt/nvme0".to_string(),
            size_gib: 1024,
            raid_level: Some("raid0".to_string()),
        };
        let mut cluster = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![],
                nvme_scratch_mounts: vec![mount.clone()],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus {
                phase: ClusterPhase::Ready,
                ready_coordinators: 1,
                pool_replicas: BTreeMap::new(),
                observed_worker_pools: BTreeMap::new(),
                configured_nvme_mounts: vec![
                    mount.clone(),
                    NvmeScratchMount {
                        mount_path: "/mnt/nvme0/".to_string(),
                        size_gib: 1024,
                        raid_level: Some("raid0".to_string()),
                    },
                ],
                gds_host_driver_mounted: false,
                ucx_rdma_multus_attached: false,
                multus_network_attachment: None,
                observed_generation: None,
            },
        };
        let actions = reconcile_cluster(&cluster).expect("reconcile duplicate status mounts");
        assert_eq!(
            actions,
            vec![ReconcileAction::ConfigureNvmeScratch {
                mounts: vec![mount],
            }]
        );

        cluster.status.configured_nvme_mounts.pop();
        assert_eq!(
            reconcile_cluster(&cluster).expect("reconcile converged"),
            vec![ReconcileAction::NoOp {
                resource: "BoltCluster/valid-name".to_string(),
            }]
        );
    }

    #[test]
    fn bolt_cluster_rejects_mount_path_leading_or_trailing_whitespace() {
        for bad_path in [" /mnt/nvme0", "/mnt/nvme0 ", "/mnt/nvme0\t", " /mnt/nvme0 "] {
            let cluster = BoltCluster {
                api_version: API_VERSION.to_string(),
                kind: "BoltCluster".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltClusterSpec {
                    coordinator_replicas: 1,
                    worker_pools: vec![],
                    nvme_scratch_mounts: vec![NvmeScratchMount {
                        mount_path: bad_path.to_string(),
                        size_gib: 100,
                        raid_level: None,
                    }],
                    gds_host_driver_enabled: false,
                    ucx_rdma_multus_enabled: false,
                    multus_network_attachment: None,
                },
                status: BoltClusterStatus::default(),
            };
            assert!(
                cluster.validate().is_err(),
                "expected mount_path with surrounding whitespace rejected: {bad_path:?}"
            );
        }
    }

    #[test]
    fn reconcile_cluster_treats_worker_pool_device_ids_as_set() {
        let pool = GpuWorkerPoolSpec {
            name: "h100-pool".to_string(),
            instance_type: GpuInstanceType::H100,
            gpus_per_node: 4,
            replicas: 2,
            device_ids: vec![DeviceId(0), DeviceId(1)],
            default_tier: ExecutionTier::GpuDistributed,
        };
        let mut obs = pool.clone();
        obs.device_ids = vec![DeviceId(1), DeviceId(0)];

        let mut cluster = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![pool.clone()],
                nvme_scratch_mounts: vec![],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus {
                phase: ClusterPhase::Ready,
                ready_coordinators: 1,
                pool_replicas: BTreeMap::from([("h100-pool".to_string(), 2)]),
                observed_worker_pools: BTreeMap::from([("h100-pool".to_string(), obs)]),
                configured_nvme_mounts: vec![],
                gds_host_driver_mounted: false,
                ucx_rdma_multus_attached: false,
                multus_network_attachment: None,
                observed_generation: None,
            },
        };

        // Reordered identical device_ids must converge to NoOp.
        assert_eq!(
            reconcile_cluster(&cluster).expect("reconcile reordered device_ids"),
            vec![ReconcileAction::NoOp {
                resource: "BoltCluster/valid-name".to_string(),
            }]
        );

        // Different device_ids set must emit ConfigureWorkerPool.
        cluster
            .status
            .observed_worker_pools
            .get_mut("h100-pool")
            .unwrap()
            .device_ids = vec![DeviceId(0), DeviceId(2)];
        assert_eq!(
            reconcile_cluster(&cluster).expect("reconcile drifted device_ids"),
            vec![ReconcileAction::ConfigureWorkerPool {
                pool: "h100-pool".to_string(),
                spec: pool.clone(),
            }]
        );

        // Duplicate device_ids in observed status must emit ConfigureWorkerPool.
        cluster
            .status
            .observed_worker_pools
            .get_mut("h100-pool")
            .unwrap()
            .device_ids = vec![DeviceId(0), DeviceId(0), DeviceId(1)];
        assert_eq!(
            reconcile_cluster(&cluster).expect("reconcile duplicate observed device_ids"),
            vec![ReconcileAction::ConfigureWorkerPool {
                pool: "h100-pool".to_string(),
                spec: pool,
            }]
        );
    }

    #[test]
    fn ssrf_blocks_invalid_octal_hostnames_ipv6_ranges_traversal_and_plaintext_http() {
        use std::net::IpAddr;

        // Invalid-octal leading-zero IPv4 strings must be rejected instead of falling through.
        for uri in [
            "https://0169.254.169.254/latest/meta-data/",
            "https://127.0.0.08/admin",
            "https://08.08.08.08/api",
            "https://0x7f.0.0.08/api",
        ] {
            let binding = BoltCatalogBinding {
                api_version: API_VERSION.to_string(),
                kind: "BoltCatalogBinding".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltCatalogBindingSpec {
                    cluster_ref: "prod".to_string(),
                    catalog_kind: CatalogKind::Polaris,
                    endpoint_uri: uri.to_string(),
                    secret_ref: "sec".to_string(),
                    default_namespace: None,
                    vended_credentials: false,
                },
            };
            assert!(
                binding.validate().is_err(),
                "expected invalid-octal IPv4 rejected: {uri}"
            );
        }

        // Expanded SSRF hostname blocklist.
        for uri in [
            "https://instance-data/latest/meta-data/",
            "https://instance-data.ec2.internal/latest/meta-data/",
            "https://ip6-localhost/api",
            "https://ip6-loopback/api",
            "https://kubernetes.default.svc/api",
            "https://kubernetes.default.svc.cluster.local/api",
            "https://foo.metadata.google.internal/computeMetadata/v1/",
            "https://FOO.METADATA.GOOGLE.INTERNAL./computeMetadata/v1/",
        ] {
            let binding = BoltCatalogBinding {
                api_version: API_VERSION.to_string(),
                kind: "BoltCatalogBinding".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltCatalogBindingSpec {
                    cluster_ref: "prod".to_string(),
                    catalog_kind: CatalogKind::Polaris,
                    endpoint_uri: uri.to_string(),
                    secret_ref: "sec".to_string(),
                    default_namespace: None,
                    vended_credentials: false,
                },
            };
            assert!(
                binding.validate().is_err(),
                "expected expanded SSRF hostname rejected: {uri}"
            );
        }

        // Expanded IPv6 SSRF ranges: 2001:2::/48 (benchmarking) and 2001:db8::/32 (documentation).
        // RFC 5737 IPv4 documentation ranges: 192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24.
        for ip_str in [
            "2001:2::1",
            "2001:2:0:ffff::1",
            "2001:db8::1",
            "192.0.2.0",
            "192.0.2.1",
            "192.0.2.255",
            "192.88.99.0",
            "192.88.99.1",
            "192.88.99.255",
            "::ffff:192.88.99.1",
            "198.51.100.1",
            "203.0.113.1",
            "::ffff:203.0.113.1",
        ] {
            let ip: IpAddr = ip_str.parse().unwrap();
            assert!(
                validate_resolved_ips(&[ip]).is_err(),
                "expected documentation/benchmark SSRF range rejected: {ip_str}"
            );
        }
        for allowed in [
            "192.0.3.1",
            "192.88.98.1",
            "192.88.100.1",
            "198.51.101.1",
            "203.0.114.1",
        ] {
            let ip: IpAddr = allowed.parse().unwrap();
            assert!(
                validate_resolved_ips(&[ip]).is_ok(),
                "expected non-documentation neighbor allowed: {allowed}"
            );
        }

        // Traversal (..), space (0x20), and control-char checks apply to s3:// and gs:// URIs.
        for uri in [
            "s3://bucket/../secret",
            "gs://bucket/a/../b",
            "s3://bucket/path with space",
            "gs://bucket/path\tctrl",
        ] {
            assert!(
                validate_catalog_endpoint_uri(uri, false).is_err(),
                "expected object-store URI rejected: {uri:?}"
            );
        }

        // Plaintext http:// rejected when secret_ref or credentials are configured.
        let plaintext = BoltCatalogBinding {
            api_version: API_VERSION.to_string(),
            kind: "BoltCatalogBinding".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltCatalogBindingSpec {
                cluster_ref: "prod".to_string(),
                catalog_kind: CatalogKind::Polaris,
                endpoint_uri: "http://catalog.example.com/v1".to_string(),
                secret_ref: "sec".to_string(),
                default_namespace: None,
                vended_credentials: false,
            },
        };
        assert!(
            matches!(plaintext.validate(), Err(BoltError::SecurityViolation(_))),
            "expected plaintext http:// with secret_ref rejected"
        );

        // validate() defaults to allow_private = false.
        let priv_binding = BoltCatalogBinding {
            api_version: API_VERSION.to_string(),
            kind: "BoltCatalogBinding".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltCatalogBindingSpec {
                cluster_ref: "prod".to_string(),
                catalog_kind: CatalogKind::Polaris,
                endpoint_uri: "https://10.0.0.5/v1".to_string(),
                secret_ref: "sec".to_string(),
                default_namespace: None,
                vended_credentials: false,
            },
        };
        assert!(
            priv_binding.validate().is_err(),
            "validate() must default allow_private to false"
        );
        assert!(
            priv_binding.validate_with_policy(true).is_ok(),
            "validate_with_policy(true) must allow private IP"
        );
    }

    #[test]
    fn ssrf_blocks_ambiguous_valid_octal_ipv4_literals() {
        for uri in [
            "https://0127.0.0.1/v1",   // octal 87.0.0.1, decimal 127.0.0.1 (loopback)
            "https://0100.064.0.1/v1", // octal 64.52.0.1, decimal 100.64.0.1 (CGNAT)
            "https://010.0.0.1/v1",    // octal 8.0.0.1, decimal 10.0.0.1 (RFC 1918)
        ] {
            let binding = BoltCatalogBinding {
                api_version: API_VERSION.to_string(),
                kind: "BoltCatalogBinding".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltCatalogBindingSpec {
                    cluster_ref: "prod".to_string(),
                    catalog_kind: CatalogKind::Polaris,
                    endpoint_uri: uri.to_string(),
                    secret_ref: "sec".to_string(),
                    default_namespace: None,
                    vended_credentials: false,
                },
            };
            assert!(
                matches!(
                    binding.validate(),
                    Err(BoltError::SecurityViolation(ref msg)) if msg.contains("octal IPv4")
                ),
                "expected ambiguous octal IPv4 rejected: {uri}"
            );
        }
    }

    #[test]
    fn reconcile_cluster_configures_before_scaling_initial_pool_and_skips_zero_replicas() {
        let pool_active = GpuWorkerPoolSpec {
            name: "h100-init".to_string(),
            instance_type: GpuInstanceType::H100,
            gpus_per_node: 8,
            replicas: 2,
            device_ids: vec![],
            default_tier: ExecutionTier::GpuDistributed,
        };
        let pool_zero = GpuWorkerPoolSpec {
            name: "l40s-zero".to_string(),
            instance_type: GpuInstanceType::L40S,
            gpus_per_node: 4,
            replicas: 0,
            device_ids: vec![],
            default_tier: ExecutionTier::Gpu,
        };
        let cluster = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![pool_active.clone(), pool_zero],
                nvme_scratch_mounts: vec![],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus {
                phase: ClusterPhase::Pending,
                ready_coordinators: 1,
                pool_replicas: BTreeMap::from([("l40s-zero".to_string(), 1)]),
                observed_worker_pools: BTreeMap::new(),
                configured_nvme_mounts: vec![],
                gds_host_driver_mounted: false,
                ucx_rdma_multus_attached: false,
                multus_network_attachment: None,
                observed_generation: None,
            },
        };
        let actions = reconcile_cluster(&cluster).expect("reconcile");
        assert_eq!(
            actions,
            vec![
                ReconcileAction::ConfigureWorkerPool {
                    pool: "h100-init".to_string(),
                    spec: pool_active,
                },
                ReconcileAction::ScaleWorkerPool {
                    pool: "h100-init".to_string(),
                    instance_type: Some(GpuInstanceType::H100),
                    from: 0,
                    to: 2,
                },
                ReconcileAction::ScaleWorkerPool {
                    pool: "l40s-zero".to_string(),
                    instance_type: Some(GpuInstanceType::L40S),
                    from: 1,
                    to: 0,
                },
            ]
        );
    }

    #[test]
    fn object_store_uris_validate_bucket_names() {
        for ok in [
            "s3://lakehouse-bucket.v1/catalog",
            "gs://my-lakehouse/catalog",
            "s3://abc/prefix",
        ] {
            validate_catalog_endpoint_uri(ok, false).unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in [
            "s3://bad$bucket/prefix",
            "gs://bucket;cmd/prefix",
            "s3://ab/prefix",
            "s3://-bad/prefix",
            "s3://bad-/prefix",
            "s3://bad..bucket/prefix",
            "s3://UPPER/prefix",
            "gs://bucket:8080/prefix",
        ] {
            assert!(
                validate_catalog_endpoint_uri(bad, false).is_err(),
                "expected invalid bucket rejection for {bad}"
            );
        }
    }

    #[test]
    fn reconcile_warehouse_clamps_above_max_replicas_when_desired_is_zero() {
        for phase in [WarehousePhase::Running, WarehousePhase::Resuming] {
            let wh = BoltWarehouse {
                api_version: API_VERSION.to_string(),
                kind: "BoltWarehouse".to_string(),
                metadata: meta_with_labels(BTreeMap::new()),
                spec: BoltWarehouseSpec {
                    cluster_ref: "prod".to_string(),
                    min_replicas: 0,
                    max_replicas: 4,
                    idle_suspend_seconds: 60,
                    resource_pools: vec![],
                },
                status: BoltWarehouseStatus {
                    phase,
                    current_replicas: 8,
                    active_queries: 0,
                    last_query_ms: 10_000,
                    ptx_cache_path: None,
                    observed_generation: None,
                },
            };
            let actions = reconcile_warehouse(&wh, 0, 20_000).expect("reconcile");
            assert!(
                actions.contains(&ReconcileAction::ScaleWarehouse {
                    warehouse: wh.metadata.name.clone(),
                    from: 8,
                    to: 4,
                }),
                "expected ScaleWarehouse 8 -> 4 in phase {phase:?}, got {actions:?}"
            );
        }
    }

    #[test]
    fn catalog_endpoint_uri_rejects_octal_hex_traversal_and_metadata_subdomains() {
        for bad in [
            "https://127.0x.0.08/v1",
            "https://0127.0x.0.1/v1",
            "https://010.0x.0.1/v1",
            "s3://lakehouse-bucket/%2e%2e/secret",
            "s3://lakehouse-bucket/%25252e%25252e/secret",
            "gs://my-lakehouse/a%2f..%2fb",
            "https://catalog.example.com/v1/%252e%252e/admin",
            "https://catalog.example.com/v1/%25252e%25252e/admin",
            "https://catalog.example.com/v1/%25252500/admin",
            "https://catalog.example.com/v1/%00",
            "https://catalog.example.com/v1?k=%00",
            "https://catalog.example.com/v1?k=%2500",
            "https://catalog.example.com/v1?k=%2",
            "https://catalog.example.com/v1#frag=%ZZ",
            "https://catalog.example.com/v1#frag=%250a",
            "https://sub.metadata.goog/computeMetadata/v1/",
            "https://kubernetes.default.svc.custom.domain/api",
        ] {
            assert!(
                matches!(
                    validate_catalog_endpoint_uri(bad, false),
                    Err(BoltError::SecurityViolation(_))
                ),
                "expected SecurityViolation for {bad}"
            );
        }
        // Traversal check stays scoped to path; clean percent-encoding in query/fragment is allowed.
        for ok in [
            "https://catalog.example.com/v1?prefix=a/../b",
            "https://catalog.example.com/v1?filter=a%20b#sec%21",
            "https://catalog.example.com/v1?q=100%25",
            "https://catalog.example.com/v1?q=50%25off",
        ] {
            validate_catalog_endpoint_uri(ok, false)
                .unwrap_or_else(|e| panic!("expected valid URI {ok}: {e}"));
        }
    }

    #[test]
    fn bolt_cluster_validates_multus_network_attachment_format() {
        let make = |attachment: &str| BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![],
                nvme_scratch_mounts: vec![],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: true,
                multus_network_attachment: Some(attachment.to_string()),
            },
            status: BoltClusterStatus::default(),
        };
        for ok in ["rdma-sriov", "bolt-system/rdma-sriov"] {
            make(ok).validate().unwrap_or_else(|e| panic!("{ok}: {e}"));
        }
        for bad in [
            r#"[{"name":"rdma-sriov","interface":"eth0"}]"#,
            "bolt-system/rdma@eth0",
            "../kube-system/net",
            "ns/net\u{2028}x",
            "",
        ] {
            assert!(
                make(bad).validate().is_err(),
                "expected invalid multus_network_attachment rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn reconcile_cluster_emits_observed_instance_type_when_scaling_pool_to_zero() {
        let observed = GpuWorkerPoolSpec {
            name: "gpu-pool".to_string(),
            instance_type: GpuInstanceType::H100,
            gpus_per_node: 8,
            replicas: 2,
            device_ids: vec![],
            default_tier: ExecutionTier::GpuDistributed,
        };
        let spec_pool = GpuWorkerPoolSpec {
            name: "gpu-pool".to_string(),
            instance_type: GpuInstanceType::H200,
            gpus_per_node: 8,
            replicas: 0,
            device_ids: vec![],
            default_tier: ExecutionTier::GpuDistributed,
        };
        let cluster = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![spec_pool],
                nvme_scratch_mounts: vec![],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus {
                phase: ClusterPhase::Ready,
                ready_coordinators: 1,
                pool_replicas: BTreeMap::from([("gpu-pool".to_string(), 2)]),
                observed_worker_pools: BTreeMap::from([("gpu-pool".to_string(), observed)]),
                ..BoltClusterStatus::default()
            },
        };
        let actions = reconcile_cluster(&cluster).expect("reconcile scale-to-zero");
        assert_eq!(
            actions,
            vec![ReconcileAction::ScaleWorkerPool {
                pool: "gpu-pool".to_string(),
                instance_type: Some(GpuInstanceType::H100),
                from: 2,
                to: 0,
            }]
        );
    }

    #[test]
    fn bolt_warehouse_rejects_non_dns1123_worker_pool() {
        let wh = BoltWarehouse {
            api_version: API_VERSION.to_string(),
            kind: "BoltWarehouse".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltWarehouseSpec {
                cluster_ref: "prod".to_string(),
                min_replicas: 0,
                max_replicas: 2,
                idle_suspend_seconds: 60,
                resource_pools: vec![ResourcePoolMapping {
                    pool_name: "interactive".to_string(),
                    worker_pool: "Upper_Pool$!".to_string(),
                    vram_share_percent: 50,
                    max_concurrency: 4,
                    execution_tier: ExecutionTier::Gpu,
                }],
            },
            status: BoltWarehouseStatus::default(),
        };
        assert!(wh.validate().is_err());
    }

    #[test]
    fn bolt_cluster_rejects_system_and_overlapping_nvme_mounts() {
        let make = |paths: &[&str]| BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![],
                nvme_scratch_mounts: paths
                    .iter()
                    .map(|p| NvmeScratchMount {
                        mount_path: (*p).to_string(),
                        size_gib: 100,
                        raid_level: None,
                    })
                    .collect(),
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus::default(),
        };

        for denied in [
            "/etc",
            "/etc/bolt",
            "/proc/self",
            "/sys/fs",
            "/dev/shm",
            "/bin/sh",
            "/sbin",
            "/usr/local",
            "/lib/modules",
            "/lib64/ld",
            "/var/run",
            "/var/run/bolt",
            "/run",
            "/run/secrets",
            "/boot",
            "/boot/efi",
            "/root",
            "/root/.ssh",
            "//etc/./bolt/",
        ] {
            assert!(
                make(&[denied]).validate().is_err(),
                "expected system path rejected: {denied}"
            );
        }

        // Prefix-similar non-system paths and sibling mounts remain valid.
        make(&[
            "/etcetera",
            "/var/runtime",
            "/runtime",
            "/bootstrap",
            "/rootdir",
            "/mnt/nvme",
            "/mnt/nvme0",
        ])
        .validate()
        .expect("non-overlapping non-system mounts should succeed");

        // Nested/overlapping mounts rejected in either order.
        assert!(make(&["/mnt/nvme", "/mnt/nvme/sub"]).validate().is_err());
        assert!(make(&["/mnt/nvme/sub", "/mnt/nvme"]).validate().is_err());
        assert!(make(&["/mnt/nvme/", "/mnt/./nvme/sub"]).validate().is_err());
    }

    #[test]
    fn validate_crd_meta_allows_317_byte_prefixed_label_key_and_caps_unprefixed_at_63() {
        // 253-byte DNS subdomain prefix: four 62-char labels + 3 dots = 251, plus ".a" = 253.
        let prefix_253 = format!(
            "{}.{}.{}.{}.a",
            "a".repeat(62),
            "b".repeat(62),
            "c".repeat(62),
            "d".repeat(62)
        );
        assert_eq!(prefix_253.len(), MAX_LABEL_PREFIX_LEN);
        let name_63 = "n".repeat(MAX_LABEL_NAME_LEN);
        let max_key = format!("{prefix_253}/{name_63}");
        assert_eq!(max_key.len(), 317);

        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(BTreeMap::from([(max_key, "ok".to_string())]))
        )
        .is_ok());

        // 254-byte prefix rejected even though total <= 317.
        let prefix_254 = format!(
            "{}.{}.{}.{}.ab",
            "a".repeat(62),
            "b".repeat(62),
            "c".repeat(62),
            "d".repeat(62)
        );
        assert_eq!(prefix_254.len(), MAX_LABEL_PREFIX_LEN + 1);
        assert!(validate_crd_meta(
            "BoltCluster",
            "BoltCluster",
            API_VERSION,
            &meta_with_labels(BTreeMap::from([(
                format!("{prefix_254}/a"),
                "ok".to_string(),
            )]))
        )
        .is_err());

        // 64-byte name on prefixed or unprefixed key rejected.
        for bad_key in [
            format!("{prefix_253}/{}", "n".repeat(MAX_LABEL_NAME_LEN + 1)),
            "n".repeat(MAX_LABEL_NAME_LEN + 1),
        ] {
            assert!(
                validate_crd_meta(
                    "BoltCluster",
                    "BoltCluster",
                    API_VERSION,
                    &meta_with_labels(BTreeMap::from([(bad_key.clone(), "ok".to_string())]))
                )
                .is_err(),
                "expected oversized label key rejected (len={})",
                bad_key.len()
            );
        }
    }

    #[test]
    fn crd_generation_and_observed_generation_json_roundtrip() {
        let mut cluster = BoltCluster {
            api_version: API_VERSION.to_string(),
            kind: "BoltCluster".to_string(),
            metadata: meta_with_labels(BTreeMap::new()),
            spec: BoltClusterSpec {
                coordinator_replicas: 1,
                worker_pools: vec![],
                nvme_scratch_mounts: vec![],
                gds_host_driver_enabled: false,
                ucx_rdma_multus_enabled: false,
                multus_network_attachment: None,
            },
            status: BoltClusterStatus::default(),
        };

        let without_gen = serde_json::to_string(&cluster).expect("serialize without generation");
        assert!(!without_gen.contains("generation"));
        assert!(!without_gen.contains("observedGeneration"));
        assert_eq!(
            serde_json::from_str::<BoltCluster>(&without_gen).expect("deserialize"),
            cluster
        );

        cluster.metadata.generation = Some(7);
        cluster.status.observed_generation = Some(6);
        let with_gen = serde_json::to_string(&cluster).expect("serialize with generation");
        assert!(with_gen.contains("\"generation\":7"));
        assert!(with_gen.contains("\"observedGeneration\":6"));
        assert_eq!(
            serde_json::from_str::<BoltCluster>(&with_gen).expect("deserialize"),
            cluster
        );

        let mut wh = BoltWarehouse {
            api_version: API_VERSION.to_string(),
            kind: "BoltWarehouse".to_string(),
            metadata: ObjectMeta {
                generation: Some(3),
                ..meta_with_labels(BTreeMap::new())
            },
            spec: BoltWarehouseSpec {
                cluster_ref: "prod".to_string(),
                min_replicas: 0,
                max_replicas: 2,
                idle_suspend_seconds: 60,
                resource_pools: vec![],
            },
            status: BoltWarehouseStatus {
                observed_generation: Some(3),
                ..BoltWarehouseStatus::default()
            },
        };
        let wh_json = serde_json::to_string(&wh).expect("serialize warehouse");
        assert!(wh_json.contains("\"generation\":3"));
        assert!(wh_json.contains("\"observedGeneration\":3"));
        assert_eq!(
            serde_json::from_str::<BoltWarehouse>(&wh_json).expect("deserialize warehouse"),
            wh
        );
        wh.metadata.generation = None;
        wh.status.observed_generation = None;
        let wh_no_gen = serde_json::to_string(&wh).expect("serialize warehouse without gen");
        assert!(!wh_no_gen.contains("generation"));
        assert!(!wh_no_gen.contains("observedGeneration"));
    }
}
