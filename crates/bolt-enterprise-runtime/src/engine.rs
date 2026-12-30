// SPDX-License-Identifier: BUSL-1.1

//! Top-level [`EnterpriseEngine`] builder and query planning/governance entrypoint.

use std::borrow::Cow;
#[cfg(test)]
use std::collections::HashSet;
use std::collections::VecDeque;
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bolt_core_spi::{
    BoltError, BoltResult, CatalogProviderSpi, ClusterTopology, DeviceAllocatorSpi, DeviceContext,
    DeviceId, DistributedExecutionPlan, ExecutionTier, FastHashMap, FastHashSet, LogicalPlan,
    QueryId, QueryMemoryContext, ReservationPermit, SessionContext, StageId, StreamPriority,
    TenantId,
};
use bolt_dist_cache::DistributedBlockCache;
use bolt_distributed::{Coordinator, DistributedPhysicalPlanner, StageDag, WfqScheduler};
use bolt_gds::{CuFileDriver, GdsDirectStorage};
use bolt_ha::{GpuHealthWatchdog, LineageRecoveryCoordinator, StageAttempt};
use bolt_multi_gpu::{MorselScheduler, TopologyMatrix};
use bolt_observability::{EnterpriseMetrics, EnterpriseProfiler, SpillTier};
use bolt_out_of_core::{
    Aes256GcmSpillCipher, SpillBudgetReservation, SpillConfig, SpillManager, Watermark,
    WatermarkedAllocator,
};
use bolt_security::{
    verify_fips_mode, AuditRecordRef, FipsStatus, KeyManagementProvider, MerkleAuditLog,
    UnifiedPolicyEngine,
};
use bolt_shuffle_ucx::{ShuffleBackendKind, UcxEndpoint, UcxTransport, UcxTransportConfig};
use craton_operator::{
    verify_crl, LicenseRevocationList, OfflineLicenseVerifier, StatefulCrlTracker,
};
use parking_lot::{Condvar, Mutex, RwLock};
use pg_bolt_enterprise::{decode_tenant_id, RoleQuotaCatalog};
use serde::{Deserialize, Serialize};
use tokio::sync::Notify;
use tracing::{error, info, warn};

use crate::license::{
    check_cert_not_revoked, require_cert_and_key, seconds_remaining, verify_cert_with_crl_max_age,
    verify_crl_at_with_max_age, verify_runtime_license, verify_runtime_license_with_crl_max_age,
    LicenseMode, LicenseStatus, RuntimeLicenseConfig, DEFAULT_MAX_CRL_AGE_MS,
};

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub type StageTestHook = Arc<dyn Fn(StageId, DeviceId) -> BoltResult<()> + Send + Sync>;

const DEFAULT_DEVICE_CAPACITY_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_DEVICE_ARCH: &str = "sm_90";
const DEFAULT_STAGE_SCRATCH_BYTES: usize = 4096;
const MAX_COMPLETED_LINEAGE_QUERIES: usize = 4_096;
const MAX_RETIRED_CRL_KEYS: usize = 16;
/// Queries refresh the gauges of all roles at most this often.
const FULL_VRAM_SYNC_INTERVAL: Duration = Duration::from_secs(1);
const SYNC_VRAM_SPIN_TRIES: usize = 16;
const SYNC_VRAM_MAX_RETRIES: usize = 64;

/// Result of authorizing, rewriting, and planning a logical query.
///
/// Only [`EnterpriseEngine::plan_and_authorize`] creates one, and it cannot be changed afterwards.
/// It is bound to the session identity (tenant, user, roles, attributes) and to the policy version
/// it was authorized under; [`EnterpriseEngine::execute_planned`] rejects any other. The
/// [`QueryId`] is not bound, so one plan can be executed many times.
///
/// ```compile_fail
/// fn alter(planned: &mut bolt_enterprise_runtime::PlannedQuery) {
///     planned.stage_count = 0;
/// }
/// ```
#[derive(Clone)]
pub struct PlannedQuery {
    rewritten_plan: LogicalPlan,
    execution_plan: Option<Arc<dyn DistributedExecutionPlan>>,
    stage_dag: Option<Arc<StageDag>>,
    execution_tier: ExecutionTier,
    stage_count: usize,
    estimated_cost: f64,
    estimated_vram_bytes: usize,
    description: String,
    authorization: PlanAuthorization,
}

/// Who a plan was authorized for, and under which rules.
#[derive(Clone)]
struct PlanAuthorization {
    // `source_ip` is left out: no policy rule reads it.
    tenant_id: TenantId,
    user: String,
    roles: Box<[String]>,
    attributes: Box<[(String, String)]>,
    // Versions are counted per policy engine, so the version alone does not identify the rules.
    policy_engine: Arc<UnifiedPolicyEngine>,
    policy_version: u64,
    cluster_gpus: usize,
}

impl PlanAuthorization {
    fn from_session(
        session: &SessionContext,
        policy_engine: Arc<UnifiedPolicyEngine>,
        policy_version: u64,
        cluster_gpus: usize,
    ) -> Self {
        let attributes: Box<[(String, String)]> = if session.attributes.is_empty() {
            Box::from([])
        } else {
            session
                .attributes
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect()
        };
        let roles: Box<[String]> = if session.roles.is_empty() {
            Box::from([])
        } else {
            session.roles.iter().cloned().collect()
        };
        Self {
            tenant_id: session.tenant_id,
            user: session.user.clone(),
            roles,
            attributes,
            policy_engine,
            policy_version,
            cluster_gpus,
        }
    }

    fn check(
        &self,
        session: &SessionContext,
        policy_engine: &Arc<UnifiedPolicyEngine>,
    ) -> BoltResult<()> {
        let attrs_match = self.attributes.len() == session.attributes.len()
            && self
                .attributes
                .iter()
                .zip(session.attributes.iter())
                .all(|((k1, v1), (k2, v2))| k1 == k2 && v1 == v2);
        if self.tenant_id != session.tenant_id
            || self.user != session.user
            || self.roles.as_ref() != session.roles.as_slice()
            || !attrs_match
        {
            return Err(BoltError::PermissionDenied(format!(
                "plan was authorized for a different session identity than user '{}'; re-plan the query",
                session.user
            )));
        }
        if !Arc::ptr_eq(&self.policy_engine, policy_engine)
            || self.policy_version != policy_engine.policy_version()
        {
            return Err(BoltError::PermissionDenied(
                "security policy changed since the plan was authorized; re-plan the query"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl PlannedQuery {
    /// The logical plan after row filters and column masks were applied.
    pub fn rewritten_plan(&self) -> &LogicalPlan {
        &self.rewritten_plan
    }

    /// The physical plan, or `None` for a host fallback.
    pub fn execution_plan(&self) -> Option<&Arc<dyn DistributedExecutionPlan>> {
        self.execution_plan.as_ref()
    }

    pub fn execution_tier(&self) -> ExecutionTier {
        self.execution_tier
    }

    pub fn stage_count(&self) -> usize {
        self.stage_count
    }

    pub fn estimated_cost(&self) -> f64 {
        self.estimated_cost
    }

    pub fn estimated_vram_bytes(&self) -> usize {
        self.estimated_vram_bytes
    }

    pub fn description(&self) -> &str {
        &self.description
    }
}

impl fmt::Debug for PlannedQuery {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PlannedQuery")
            .field("rewritten_plan", &self.rewritten_plan)
            .field("has_execution_plan", &self.execution_plan.is_some())
            .field("execution_tier", &self.execution_tier)
            .field("stage_count", &self.stage_count)
            .field("estimated_cost", &self.estimated_cost)
            .field("estimated_vram_bytes", &self.estimated_vram_bytes)
            .field("description", &self.description)
            .finish()
    }
}

/// Result of executing a [`PlannedQuery`] through the runtime pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutedQuery {
    pub query_id: QueryId,
    pub execution_tier: ExecutionTier,
    pub stages_executed: usize,
    pub partitions_executed: usize,
}

/// Point-in-time operational snapshot of an [`EnterpriseEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatusSnapshot {
    pub device_count: usize,
    pub healthy_devices: usize,
    pub cordoned_devices: usize,
    pub license: LicenseStatus,
    pub fips: FipsStatus,
    pub shuffle_backend: ShuffleBackendKind,
    pub queries_planned: u64,
    pub audit_entries: usize,
    pub shutting_down: bool,
}

/// Builder assembling all Craton Bolt Enterprise subsystems into a single engine.
pub struct EnterpriseEngineBuilder {
    devices: Vec<Arc<DeviceContext>>,
    local_node_id: Option<String>,
    allocator: Option<Arc<WatermarkedAllocator>>,
    policy_engine: Option<Arc<UnifiedPolicyEngine>>,
    audit_sealer: Option<AuditSealer>,
    audit_checkpoint_path: Option<PathBuf>,
    planner: Option<Arc<DistributedPhysicalPlanner>>,
    coordinator: Option<Arc<Coordinator>>,
    wfq_scheduler: Option<Arc<WfqScheduler>>,
    shuffle_transport: Option<Arc<UcxTransport>>,
    direct_storage: Option<Arc<GdsDirectStorage>>,
    block_cache: Option<Arc<DistributedBlockCache>>,
    profiler: Option<Arc<EnterpriseProfiler>>,
    metrics: Option<Arc<EnterpriseMetrics>>,
    watchdog: Option<Arc<GpuHealthWatchdog>>,
    recovery_coordinator: Option<Arc<LineageRecoveryCoordinator>>,
    role_quotas: Option<Arc<RoleQuotaCatalog>>,
    catalog_provider: Option<Arc<dyn CatalogProviderSpi>>,
    license_config: RuntimeLicenseConfig,
    license_crl: Option<LicenseRevocationList>,
    crl_state_path: Option<PathBuf>,
    max_crl_age_ms: u64,
    #[cfg(any(test, feature = "test-support"))]
    clock_ms: Option<u64>,
}

impl Default for EnterpriseEngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EnterpriseEngineBuilder {
    pub fn new() -> Self {
        Self {
            devices: Vec::new(),
            local_node_id: None,
            allocator: None,
            policy_engine: None,
            audit_sealer: None,
            audit_checkpoint_path: None,
            planner: None,
            coordinator: None,
            wfq_scheduler: None,
            shuffle_transport: None,
            direct_storage: None,
            block_cache: None,
            profiler: None,
            metrics: None,
            watchdog: None,
            recovery_coordinator: None,
            role_quotas: None,
            catalog_provider: None,
            license_config: RuntimeLicenseConfig::default(),
            license_crl: None,
            crl_state_path: None,
            max_crl_age_ms: DEFAULT_MAX_CRL_AGE_MS,
            #[cfg(any(test, feature = "test-support"))]
            clock_ms: None,
        }
    }

    /// Scope watchdog GPU cordon filtering to a specific node ID in multi-node clusters
    /// where each node numbers its GPUs `0..N-1`.
    ///
    /// Must equal a [`bolt_core_spi::NodeInfo::node_id`] of the topology given to
    /// [`EnterpriseEngine::plan_and_authorize`]; otherwise no GPU is filtered and a warning is logged.
    pub fn with_local_node_id(mut self, node_id: impl Into<String>) -> Self {
        self.local_node_id = Some(node_id.into());
        self
    }

    pub fn with_coordinator(mut self, coordinator: Arc<Coordinator>) -> Self {
        self.coordinator = Some(coordinator);
        self
    }

    pub fn with_wfq_scheduler(mut self, scheduler: Arc<WfqScheduler>) -> Self {
        self.wfq_scheduler = Some(scheduler);
        self
    }

    pub fn with_device(mut self, device: Arc<DeviceContext>) -> Self {
        self.devices.push(device);
        self
    }

    pub fn with_devices(mut self, devices: Vec<Arc<DeviceContext>>) -> Self {
        self.devices = devices;
        self
    }

    pub fn with_allocator(mut self, allocator: Arc<WatermarkedAllocator>) -> Self {
        self.allocator = Some(allocator);
        self
    }

    pub fn with_policy_engine(mut self, policy_engine: Arc<UnifiedPolicyEngine>) -> Self {
        self.policy_engine = Some(policy_engine);
        self
    }

    /// Seal the audit log with `kek_id` of `kms` whenever half of its buffer is unsealed.
    ///
    /// A fail-closed WORM audit log evicts only sealed entries, so without this it denies every
    /// query once [`bolt_security::AuditConfig::max_buffered_entries`] events were recorded.
    /// Combine with [`Self::with_audit_checkpoint_path`] to durably persist signed checkpoints
    /// before eviction proceeds; otherwise checkpoints are only emitted via `tracing::info!`.
    pub fn with_audit_checkpoints(
        mut self,
        kms: Arc<dyn KeyManagementProvider>,
        kek_id: impl Into<String>,
    ) -> Self {
        self.audit_sealer = Some(AuditSealer::new(kms, kek_id.into(), None));
        self
    }

    /// Append signed audit checkpoints and inclusion proof summaries as fsynced JSONL records
    /// at `path` (created with mode `0o600` on Unix, refusing symlinks).
    ///
    /// Requires [`Self::with_audit_checkpoints`]. Persisting fails closed if writing or syncing
    /// the checkpoint file fails so sealed entries are never treated as durable without a record.
    pub fn with_audit_checkpoint_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.audit_checkpoint_path = Some(path.into());
        self
    }

    pub fn with_planner(mut self, planner: Arc<DistributedPhysicalPlanner>) -> Self {
        self.planner = Some(planner);
        self
    }

    pub fn with_shuffle_transport(mut self, shuffle_transport: Arc<UcxTransport>) -> Self {
        self.shuffle_transport = Some(shuffle_transport);
        self
    }

    pub fn with_direct_storage(mut self, direct_storage: Arc<GdsDirectStorage>) -> Self {
        self.direct_storage = Some(direct_storage);
        self
    }

    pub fn with_block_cache(mut self, block_cache: Arc<DistributedBlockCache>) -> Self {
        self.block_cache = Some(block_cache);
        self
    }

    pub fn with_profiler(mut self, profiler: Arc<EnterpriseProfiler>) -> Self {
        self.profiler = Some(profiler);
        self
    }

    pub fn with_metrics(mut self, metrics: Arc<EnterpriseMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    pub fn with_watchdog(mut self, watchdog: Arc<GpuHealthWatchdog>) -> Self {
        self.watchdog = Some(watchdog);
        self
    }

    pub fn with_recovery_coordinator(
        mut self,
        recovery_coordinator: Arc<LineageRecoveryCoordinator>,
    ) -> Self {
        self.recovery_coordinator = Some(recovery_coordinator);
        self
    }

    pub fn with_role_quotas(mut self, role_quotas: Arc<RoleQuotaCatalog>) -> Self {
        self.role_quotas = Some(role_quotas);
        self
    }

    pub fn with_catalog_provider(mut self, provider: Arc<dyn CatalogProviderSpi>) -> Self {
        self.catalog_provider = Some(provider);
        self
    }

    pub fn with_license(mut self, license_config: RuntimeLicenseConfig) -> Self {
        self.license_config = license_config;
        self
    }

    pub fn with_license_crl(mut self, crl: LicenseRevocationList) -> Self {
        self.license_crl = Some(crl);
        self
    }

    /// Persist CRL high-water state at `path` via [`StatefulCrlTracker`] so CRL
    /// rollbacks and same-timestamp conflicts remain rejected across engine restarts.
    ///
    /// Key rotation works as without a path: a CRL with the timestamp of the previous one is
    /// accepted when a different key signed it. A state file written before the key was recorded
    /// counts as the same key, so there the first CRL after a rotation needs a newer timestamp.
    pub fn with_crl_state_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.crl_state_path = Some(path.into());
        self
    }

    /// Override the maximum accepted age of a signed CRL in milliseconds.
    ///
    /// Defaults to [`DEFAULT_MAX_CRL_AGE_MS`] (30 days). Setting `0` requires an exact timestamp
    /// match (`crl.issued_at_unix_ms == now_ms`), matching [`StatefulCrlTracker::record_crl`].
    pub fn with_max_crl_age_ms(mut self, max_age_ms: u64) -> Self {
        self.max_crl_age_ms = max_age_ms;
        self
    }

    /// Override the Unix timestamp (ms) used for deterministic license verification in tests.
    ///
    /// Only compiled when `cfg(test)` or `--features test-support` is enabled.
    #[cfg(any(test, feature = "test-support"))]
    pub fn with_clock_ms(mut self, now_ms: u64) -> Self {
        self.clock_ms = Some(now_ms);
        self
    }

    /// Verifies FIPS self-tests (when `--features fips` is enabled) and runtime
    /// licensing, wires default subsystems for any omitted hooks, and returns an
    /// initialized [`EnterpriseEngine`].
    pub fn build(self) -> BoltResult<EnterpriseEngine> {
        let fips = verify_fips_mode()?;

        let devices = if self.devices.is_empty() {
            vec![DeviceContext::new(
                DeviceId(0),
                DEFAULT_DEVICE_CAPACITY_BYTES,
                DEFAULT_DEVICE_ARCH,
            )]
        } else {
            let mut seen = FastHashSet::default();
            seen.reserve(self.devices.len());
            for dev in &self.devices {
                if !seen.insert(dev.device()) {
                    return Err(BoltError::InvalidArgument(format!(
                        "duplicate device id {:?} in EnterpriseEngineBuilder",
                        dev.device()
                    )));
                }
            }
            self.devices
        };

        #[cfg(any(test, feature = "test-support"))]
        let now_ms = match self.clock_ms {
            Some(ts) => ts,
            None => now_unix_ms()?,
        };
        #[cfg(not(any(test, feature = "test-support")))]
        let now_ms = now_unix_ms()?;
        let mut effective_license = self.license_config;
        let device_count = u32::try_from(devices.len())
            .map_err(|_| BoltError::InvalidArgument("too many devices configured".to_string()))?;
        effective_license.requested_gpus = effective_license.requested_gpus.max(device_count);
        let license = verify_runtime_license(&effective_license, now_ms)?;
        let is_production = license.mode != LicenseMode::NonProductionBsl;
        let (license_crl, crl_tracker) = if is_production {
            let (cert, key) = require_cert_and_key(&effective_license)?;
            let mut tracker = match self.crl_state_path.as_deref() {
                Some(path) => Some(StatefulCrlTracker::with_persistence(
                    OfflineLicenseVerifier::new(key)?,
                    path,
                )?),
                None => None,
            };
            let crl = match self.license_crl {
                Some(crl) => {
                    if let Some(ref mut t) = tracker {
                        t.verify_with_crl(cert, &crl, now_ms, self.max_crl_age_ms)?;
                    } else {
                        verify_cert_with_crl_max_age(cert, &crl, key, now_ms, self.max_crl_age_ms)?;
                    }
                    Some(Arc::new(crl))
                }
                None => {
                    if tracker
                        .as_ref()
                        .is_some_and(StatefulCrlTracker::has_recorded_crl)
                    {
                        return Err(BoltError::LicenseError(
                            "CRL is required because persisted CRL high-water state already exists"
                                .to_string(),
                        ));
                    }
                    None
                }
            };
            (crl, tracker)
        } else {
            if self.license_crl.is_some() {
                warn!(
                    "ignoring unverified CRL in NonProductionBsl mode (no verification key configured)"
                );
            }
            (None, None)
        };

        let allocator = match self.allocator {
            Some(a) => {
                require_fips_spill_encryption(fips.enabled, license.mode, &a)?;
                for dev in &devices {
                    a.register_device_if_absent(dev.device(), dev.pool().capacity_bytes());
                }
                a
            }
            None => {
                // Under FIPS mode, encrypt NVMe spill blocks by default with AES-256-GCM.
                let cipher = if fips.enabled {
                    Some(Arc::new(Aes256GcmSpillCipher::generate()?)
                        as Arc<dyn bolt_out_of_core::BlockCipherHook>)
                } else {
                    None
                };
                let spill_mgr =
                    Arc::new(SpillManager::new_and_reap(SpillConfig::default(), cipher)?);
                let alloc = Arc::new(WatermarkedAllocator::new(
                    DEFAULT_DEVICE_CAPACITY_BYTES,
                    spill_mgr,
                ));
                for dev in &devices {
                    alloc.register_device(dev.device(), dev.pool().capacity_bytes());
                }
                alloc
            }
        };

        let policy_engine = match self.policy_engine {
            Some(p) => p,
            None => {
                if is_production {
                    warn!(
                        license_mode = ?license.mode,
                        "production license mode using default ephemeral audit log (with_ephemeral_audit); configure a persistent WORM policy engine for production"
                    );
                }
                Arc::new(UnifiedPolicyEngine::with_ephemeral_audit()?)
            }
        };

        let audit_sealer = match (self.audit_sealer, self.audit_checkpoint_path) {
            (Some(mut sealer), Some(path)) => {
                sealer.checkpoint_path = Some(path);
                Some(sealer)
            }
            (Some(sealer), None) => Some(sealer),
            (None, Some(_)) => {
                return Err(BoltError::InvalidArgument(
                    "with_audit_checkpoint_path requires with_audit_checkpoints".to_string(),
                ));
            }
            (None, None) => None,
        };

        if is_production && policy_engine.audit_log().is_fail_closed() {
            match &audit_sealer {
                None => {
                    warn!(
                        license_mode = ?license.mode,
                        capacity = policy_engine.audit_log().capacity(),
                        "fail-closed audit log has no KMS for checkpoints and will deny every query once full; configure with_audit_checkpoints"
                    );
                }
                Some(sealer) if sealer.checkpoint_path.is_none() => {
                    warn!(
                        license_mode = ?license.mode,
                        "signed audit checkpoints are only logged via tracing; configure with_audit_checkpoint_path for durable persistence"
                    );
                }
                Some(_) => {}
            }
        }

        let planner = self
            .planner
            .unwrap_or_else(|| Arc::new(DistributedPhysicalPlanner::default()));

        let shuffle_transport = match self.shuffle_transport {
            Some(t) => t,
            None => {
                let ep_bytes: Vec<u8> = devices
                    .iter()
                    .flat_map(|d| d.device().0.to_le_bytes())
                    .collect();
                let ep_name = format!("local-{}", devices[0].device().0);
                let local_ep = UcxEndpoint::new(ep_name, ep_bytes);
                Arc::new(UcxTransport::new(
                    Arc::clone(&devices[0]),
                    local_ep,
                    UcxTransportConfig::default(),
                )?)
            }
        };

        let coordinator = match self.coordinator {
            Some(c) => c,
            None => {
                if is_production {
                    warn!(
                        license_mode = ?license.mode,
                        "production license mode using default unauthenticated Coordinator::new(); configure an authenticated Coordinator for production"
                    );
                }
                Arc::new(Coordinator::new())
            }
        };
        let wfq_scheduler = self.wfq_scheduler.unwrap_or_else(|| {
            let total_vram: u64 = devices
                .iter()
                .map(|d| d.pool().capacity_bytes() as u64)
                .fold(0u64, u64::saturating_add);
            Arc::new(WfqScheduler::new(total_vram.max(1)))
        });
        let topology = Arc::new(TopologyMatrix::discover(devices.clone())?);
        let morsel_scheduler = Arc::new(MorselScheduler::from_topology(
            &topology,
            StreamPriority::Normal,
        )?);

        let direct_storage = self
            .direct_storage
            .unwrap_or_else(|| Arc::new(GdsDirectStorage::new(CuFileDriver::open())));

        let profiler = self
            .profiler
            .unwrap_or_else(|| Arc::new(EnterpriseProfiler::new()));

        let metrics = self
            .metrics
            .unwrap_or_else(|| Arc::new(EnterpriseMetrics::new()));

        let (watchdog, recovery_coordinator) = match (self.watchdog, self.recovery_coordinator) {
            (Some(wd), Some(rc)) => {
                if !Arc::ptr_eq(&wd, rc.watchdog()) {
                    return Err(BoltError::InvalidArgument(
                        "watchdog and recovery_coordinator must share the same GpuHealthWatchdog instance".to_string(),
                    ));
                }
                (wd, rc)
            }
            (None, Some(rc)) => (Arc::clone(rc.watchdog()), rc),
            (Some(wd), None) => {
                let workers = devices.iter().map(|d| d.device()).collect();
                let rc = Arc::new(LineageRecoveryCoordinator::new(workers, Arc::clone(&wd)));
                (wd, rc)
            }
            (None, None) => {
                let wd = Arc::new(GpuHealthWatchdog::new());
                let workers = devices.iter().map(|d| d.device()).collect();
                let rc = Arc::new(LineageRecoveryCoordinator::new(workers, Arc::clone(&wd)));
                (wd, rc)
            }
        };
        let registered: FastHashSet<DeviceId> = devices.iter().map(|d| d.device()).collect();
        if let Some(unknown) = recovery_coordinator
            .workers()
            .iter()
            .find(|id| !registered.contains(id))
        {
            return Err(BoltError::InvalidArgument(format!(
                "recovery_coordinator references unregistered device {unknown:?}"
            )));
        }

        let role_quotas = self
            .role_quotas
            .unwrap_or_else(|| Arc::new(RoleQuotaCatalog::new()));
        for dev in &devices {
            if role_quotas.device_capacity(dev.device()).is_none() {
                let cap = dev
                    .pool()
                    .capacity_bytes()
                    .min(allocator.device_stats(dev.device()).capacity_bytes);
                role_quotas.set_device_capacity(dev.device(), cap);
            }
        }

        info!(
            device_count = devices.len(),
            license_mode = ?license.mode,
            fips_enabled = fips.enabled,
            shuffle_backend = ?shuffle_transport.backend(),
            "initialized EnterpriseEngine"
        );

        let device_ids: Vec<DeviceId> = devices.iter().map(|d| d.device()).collect();
        let device_by_id: FastHashMap<DeviceId, Arc<DeviceContext>> = devices
            .iter()
            .map(|d| (d.device(), Arc::clone(d)))
            .collect();
        let stage_pool = if devices.len() > 1 {
            Some(StageWorkerPool::new(devices.len())?)
        } else {
            None
        };

        let synced_spill_bytes: FastHashMap<DeviceId, AtomicU64> = devices
            .iter()
            .map(|d| (d.device(), AtomicU64::new(0)))
            .collect();
        let initial_crl_hwm_ms = license_crl.as_ref().map(|c| c.issued_at_unix_ms);
        let initial_crl_key = license_crl
            .as_ref()
            .and_then(|_| effective_license.verification_key.as_deref().cloned());
        Ok(EnterpriseEngine {
            devices,
            device_ids,
            device_by_id,
            stage_pool,
            local_node_id: self.local_node_id,
            unknown_local_node_warned: AtomicBool::new(false),
            allocator,
            policy_engine,
            audit_sealer,
            planner,
            coordinator,
            wfq_scheduler,
            topology,
            morsel_scheduler,
            shuffle_transport,
            direct_storage,
            block_cache: self.block_cache,
            profiler,
            metrics,
            watchdog,
            recovery_coordinator,
            in_flight_query_ids: Mutex::new(FastHashMap::default()),
            completed_lineage: Mutex::new(BoundedLineageCache::new(MAX_COMPLETED_LINEAGE_QUERIES)),
            tenant_gauges: Mutex::new(TenantGauges::default()),
            shadow_quota_vram: Mutex::new(FastHashMap::default()),
            shadow_vram_seq: AtomicU64::new(0),
            role_quotas,
            catalog_provider: self.catalog_provider,
            crl_state_path: self.crl_state_path,
            max_crl_age_ms: self.max_crl_age_ms,
            // Lock order: always acquire `license_reload_lock` before `license`.
            license_reload_lock: Mutex::new(()),
            license_fast: LicenseFastSummary::from_status(&license),
            license: RwLock::new(LicenseState {
                status: license,
                config: effective_license,
                crl: license_crl,
                crl_tracker,
                crl_high_water_ms: initial_crl_hwm_ms,
                last_crl_key: initial_crl_key,
                retired_crl_keys: Vec::new(),
            }),
            boot_unix_ms: now_ms,
            boot_instant: Instant::now(),
            #[cfg(any(test, feature = "test-support"))]
            clock_ms: self.clock_ms.map(AtomicU64::new),
            #[cfg(any(test, feature = "test-support"))]
            stage_hook: Mutex::new(None),
            #[cfg(test)]
            last_stage_priorities: Arc::new(Mutex::new(Vec::new())),
            fips,
            queries_planned: AtomicU64::new(0),
            synced_rdma_bytes: AtomicU64::new(0),
            synced_spill_bytes,
            in_flight_queries: AtomicUsize::new(0),
            wfq_admit_lock: Mutex::new(()),
            drain_notify: Notify::new(),
            shutting_down: AtomicBool::new(false),
        })
    }
}

/// Top-level Craton Bolt Enterprise runtime uniting governance, planning,
/// out-of-core memory, GDS storage, UCX shuffle, HA, and observability.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
/// use std::sync::Arc;
/// use bolt_core_spi::{
///     ClusterTopology, DeviceId, ExecutionTier, LogicalPlan, NodeInfo, QueryId, SessionContext,
///     TableIdent, TenantId,
/// };
/// use bolt_enterprise_runtime::EnterpriseEngine;
/// use bolt_security::{AbacPolicy, UnifiedPolicyEngine};
///
/// # fn main() -> bolt_core_spi::BoltResult<()> {
/// let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit()?);
/// policy.try_add_abac_policy(AbacPolicy::allow("allow-analysts", "orders").with_role("analyst")).expect("valid policy");
/// let engine = EnterpriseEngine::builder().with_policy_engine(policy).build()?;
///
/// let session = SessionContext {
///     query_id: QueryId(1),
///     tenant_id: TenantId(1),
///     user: "alice".to_string(),
///     roles: vec!["analyst".to_string()],
///     attributes: BTreeMap::new(),
///     source_ip: None,
/// };
/// let cluster = ClusterTopology {
///     nodes: vec![NodeInfo {
///         node_id: "node-0".to_string(),
///         endpoint: "127.0.0.1:50051".to_string(),
///         gpus: vec![DeviceId(0)],
///         vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
///         rdma_capable: false,
///         nvlink_bandwidth_gbps: 0.0,
///     }],
/// };
/// let plan = LogicalPlan::TableScan {
///     table: TableIdent::new("orders"),
///     projection: Some(vec!["id".to_string()]),
///     snapshot: None,
///     branch: None,
/// };
/// let planned = engine.plan_and_authorize(&session, plan, &cluster)?;
/// assert_eq!(planned.execution_tier(), ExecutionTier::Gpu);
/// let executed = engine.execute_planned(&session, &planned)?;
/// assert_eq!(executed.stages_executed, planned.stage_count());
/// # Ok(())
/// # }
/// ```
pub struct EnterpriseEngine {
    devices: Vec<Arc<DeviceContext>>,
    device_ids: Vec<DeviceId>,
    device_by_id: FastHashMap<DeviceId, Arc<DeviceContext>>,
    stage_pool: Option<StageWorkerPool>,
    local_node_id: Option<String>,
    unknown_local_node_warned: AtomicBool,
    allocator: Arc<WatermarkedAllocator>,
    policy_engine: Arc<UnifiedPolicyEngine>,
    audit_sealer: Option<AuditSealer>,
    planner: Arc<DistributedPhysicalPlanner>,
    coordinator: Arc<Coordinator>,
    wfq_scheduler: Arc<WfqScheduler>,
    topology: Arc<TopologyMatrix>,
    morsel_scheduler: Arc<MorselScheduler>,
    shuffle_transport: Arc<UcxTransport>,
    direct_storage: Arc<GdsDirectStorage>,
    block_cache: Option<Arc<DistributedBlockCache>>,
    profiler: Arc<EnterpriseProfiler>,
    metrics: Arc<EnterpriseMetrics>,
    watchdog: Arc<GpuHealthWatchdog>,
    recovery_coordinator: Arc<LineageRecoveryCoordinator>,
    in_flight_query_ids: Mutex<FastHashMap<QueryId, &'static str>>,
    completed_lineage: Mutex<BoundedLineageCache>,
    tenant_gauges: Mutex<TenantGauges>,
    // Tracks allocator VRAM reserved on behalf of quota'd `execute_planned` runs so
    // `sync_vram_metrics` does not double-count shared physical capacity.
    shadow_quota_vram: Mutex<FastHashMap<DeviceId, usize>>,
    // Bumped under `shadow_quota_vram` on every mutation so `sync_vram_metrics` retries
    // instead of pairing a stale allocator snapshot with a mismatched shadow map.
    shadow_vram_seq: AtomicU64,
    role_quotas: Arc<RoleQuotaCatalog>,
    catalog_provider: Option<Arc<dyn CatalogProviderSpi>>,
    crl_state_path: Option<PathBuf>,
    max_crl_age_ms: u64,
    // Serializes license/CRL reloads and disk persistence outside `license.write()`.
    // Lock order: always `license_reload_lock` -> `license`.
    license_reload_lock: Mutex<()>,
    license_fast: LicenseFastSummary,
    license: RwLock<LicenseState>,
    // Anchors the monotonic license clock floor; if NTP steps the wall clock backward
    // after a future-skewed boot, `mono_now` stays ahead until process restart.
    boot_unix_ms: u64,
    boot_instant: Instant,
    #[cfg(any(test, feature = "test-support"))]
    clock_ms: Option<AtomicU64>,
    #[cfg(any(test, feature = "test-support"))]
    stage_hook: Mutex<Option<StageTestHook>>,
    #[cfg(test)]
    last_stage_priorities: Arc<Mutex<Vec<(StageId, DeviceId, StreamPriority)>>>,
    fips: FipsStatus,
    queries_planned: AtomicU64,
    synced_rdma_bytes: AtomicU64,
    synced_spill_bytes: FastHashMap<DeviceId, AtomicU64>,
    in_flight_queries: AtomicUsize,
    // Serializes `enqueue` + `try_admit` so concurrent `execute_planned` calls never steal each other's slot.
    wfq_admit_lock: Mutex<()>,
    drain_notify: Notify,
    shutting_down: AtomicBool,
}

impl fmt::Debug for EnterpriseEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnterpriseEngine")
            .field("device_count", &self.devices.len())
            .field("license", &self.license.read().status)
            .field("fips", &self.fips)
            .field("shuffle_backend", &self.shuffle_transport.backend())
            .field(
                "queries_planned",
                &self.queries_planned.load(Ordering::Relaxed),
            )
            .field(
                "in_flight_queries",
                &self.in_flight_queries.load(Ordering::Acquire),
            )
            .field("shutting_down", &self.shutting_down.load(Ordering::Acquire))
            .finish_non_exhaustive()
    }
}

impl EnterpriseEngine {
    pub fn builder() -> EnterpriseEngineBuilder {
        EnterpriseEngineBuilder::new()
    }

    pub fn devices(&self) -> &[Arc<DeviceContext>] {
        &self.devices
    }

    pub fn allocator(&self) -> &Arc<WatermarkedAllocator> {
        &self.allocator
    }

    pub fn policy_engine(&self) -> &Arc<UnifiedPolicyEngine> {
        &self.policy_engine
    }

    pub fn planner(&self) -> &Arc<DistributedPhysicalPlanner> {
        &self.planner
    }

    /// Passive assembly slot for cluster control-plane stage dispatch.
    /// [`Self::execute_planned`] does not invoke it: local stages run directly on healthy devices.
    pub fn coordinator(&self) -> &Arc<Coordinator> {
        &self.coordinator
    }

    pub fn wfq_scheduler(&self) -> &Arc<WfqScheduler> {
        &self.wfq_scheduler
    }

    /// Discovered intra-node GPU interconnect matrix used to build [`Self::morsel_scheduler`]
    /// with topology-weighted work-stealing. [`Self::execute_planned`] does not consult it directly.
    pub fn topology(&self) -> &Arc<TopologyMatrix> {
        &self.topology
    }

    /// Scheduler over this engine's devices for callers that run their own morsels.
    /// [`Self::execute_planned`] does not use it: it runs one task per GPU and stage.
    pub fn morsel_scheduler(&self) -> &Arc<MorselScheduler> {
        &self.morsel_scheduler
    }

    pub fn shuffle_transport(&self) -> &Arc<UcxTransport> {
        &self.shuffle_transport
    }

    /// Passive assembly slot for GPUDirect Storage (GDS) I/O.
    /// [`Self::execute_planned`] does not invoke it directly.
    pub fn direct_storage(&self) -> &Arc<GdsDirectStorage> {
        &self.direct_storage
    }

    /// Optional distributed L1/L2 block cache.
    /// [`Self::execute_planned`] orchestrates pressure-driven L1 eviction via
    /// [`DistributedBlockCache::evict_l1_for_pressure`] when VRAM enters Yellow/Red watermark
    /// pressure; block reads and prefetching are driven by callers.
    pub fn block_cache(&self) -> Option<&Arc<DistributedBlockCache>> {
        self.block_cache.as_ref()
    }

    pub fn profiler(&self) -> &Arc<EnterpriseProfiler> {
        &self.profiler
    }

    /// Returns the metrics registry after refreshing the VRAM gauges of all roles, so that a
    /// scrape through this method is exact. A scraper that keeps the `Arc` should call
    /// [`Self::sync_vram_metrics`] first: queries refresh other roles only about once per second.
    pub fn metrics(&self) -> &Arc<EnterpriseMetrics> {
        self.sync_vram_metrics();
        self.sync_rdma_metrics();
        self.sync_spill_metrics();
        &self.metrics
    }

    pub fn watchdog(&self) -> &Arc<GpuHealthWatchdog> {
        &self.watchdog
    }

    pub fn recovery_coordinator(&self) -> &Arc<LineageRecoveryCoordinator> {
        &self.recovery_coordinator
    }

    /// Returns `true` if `query_id` has completed all recorded stage attempts in the
    /// engine's runtime lineage coordinator.
    pub fn is_query_lineage_completed(&self, query_id: QueryId) -> bool {
        self.completed_lineage
            .lock()
            .get(&query_id)
            .is_some_and(|c| c.is_query_completed(query_id))
    }

    /// Snapshot all recorded runtime lineage attempts for `(query_id, stage_id, partition_id)`.
    pub fn lineage_attempts_for(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
    ) -> Vec<StageAttempt> {
        self.completed_lineage
            .lock()
            .get(&query_id)
            .map(|c| c.attempts_for(query_id, stage_id, partition_id).to_vec())
            .unwrap_or_default()
    }

    /// Evict retained runtime lineage metadata for a completed query.
    pub fn evict_query_lineage(&self, query_id: QueryId) {
        self.completed_lineage.lock().remove(&query_id);
    }

    pub fn role_quotas(&self) -> &Arc<RoleQuotaCatalog> {
        &self.role_quotas
    }

    /// Passive assembly slot for external catalog metadata lookups.
    /// Neither [`Self::plan_and_authorize`] nor [`Self::execute_planned`] invokes it directly.
    pub fn catalog_provider(&self) -> Option<&Arc<dyn CatalogProviderSpi>> {
        self.catalog_provider.as_ref()
    }

    pub fn license_status(&self) -> LicenseStatus {
        let mut status = self.license.read().status.clone();
        self.refresh_license_status(&mut status);
        status
    }

    /// Hot-reload the signed [`LicenseRevocationList`] without restarting the engine.
    ///
    /// Rejects forged signatures and timestamp rollbacks without modifying state. If a valid,
    /// newer CRL revokes the active certificate, the CRL is retained (marking the active license
    /// invalid and blocking rollback to older unrevoked CRLs) before returning [`BoltError::LicenseError`].
    pub fn reload_license_crl(&self, crl: LicenseRevocationList) -> BoltResult<LicenseStatus> {
        let (wall_now, effective_now) = self.current_clock_now_ms()?;
        let _reload = self.license_reload_lock.lock();
        let (snapshot_key, mut pending_tracker, prev_hwm_ms, prev_retired_keys) = {
            let guard = self.license.read();
            if guard.status.mode == LicenseMode::NonProductionBsl {
                return Err(BoltError::LicenseError(
                    "NonProductionBsl mode cannot verify or install a CRL without a license verification key"
                        .to_string(),
                ));
            }
            let (_, key) = require_cert_and_key(&guard.config)?;
            (
                zeroize::Zeroizing::new(key.to_vec()),
                guard.crl_tracker.clone(),
                guard.crl_high_water_ms,
                guard.retired_crl_keys.clone(),
            )
        };
        // Verify CRL signature, freshness, and disk persistence outside `license.write()`
        // so concurrent query readers never block on crypto or filesystem I/O.
        verify_crl_at_with_max_age(&crl, &snapshot_key, effective_now, self.max_crl_age_ms)?;
        let (next_hwm_ms, next_retired_keys) = check_crl_key_hwm(
            prev_hwm_ms,
            &prev_retired_keys,
            Some(&snapshot_key),
            &snapshot_key,
            crl.issued_at_unix_ms,
        )?;
        if pending_tracker.is_none() {
            if let Some(ref path) = self.crl_state_path {
                pending_tracker = Some(StatefulCrlTracker::with_persistence(
                    OfflineLicenseVerifier::new(&snapshot_key)?,
                    path,
                )?);
            }
        }
        if let Some(ref mut tracker) = pending_tracker {
            tracker.record_crl(&crl, effective_now, self.max_crl_age_ms)?;
        }

        let mut guard = self.license.write();
        if guard.status.mode == LicenseMode::NonProductionBsl {
            return Err(BoltError::LicenseError(
                "NonProductionBsl mode cannot verify or install a CRL without a license verification key"
                    .to_string(),
            ));
        }
        let state = &mut *guard;
        let (cert, key) = require_cert_and_key(&state.config)?;
        // Defense-in-depth re-verify under `license_reload_lock` in case key material ever differs.
        if key != snapshot_key.as_slice() {
            verify_crl(&crl, key)?;
        }
        if pending_tracker.is_none() {
            validate_crl_monotonicity(state.crl.as_deref(), &crl, true)?;
        } else {
            state.crl_tracker = pending_tracker;
        }
        // Update revocation validity independently of transient clock/expiry errors so
        // temporary clock skew during a non-revoking CRL reload never permanently bricks the engine.
        let check = match check_cert_not_revoked(cert, &crl) {
            Ok(()) => {
                state.status.valid = true;
                check_license_expiry_at(&state.status, wall_now, effective_now)
            }
            Err(err) => {
                state.status.valid = false;
                Err(err)
            }
        };
        state.crl = Some(Arc::new(crl));
        state.crl_high_water_ms = next_hwm_ms;
        state.last_crl_key = Some(key.to_vec());
        state.retired_crl_keys = next_retired_keys;
        self.license_fast.sync_from(&state.status);
        match check {
            Ok(()) => {
                state.status.license_seconds_remaining =
                    seconds_remaining(state.status.expires_at_ms, effective_now);
                Ok(state.status.clone())
            }
            Err(err) => Err(err),
        }
    }

    /// Hot-reload the runtime license certificate without restarting the engine.
    ///
    /// Validates the candidate certificate against the current clock and local device count
    /// before atomically swapping it in; if validation fails, the existing license remains intact.
    ///
    /// # Active-CRL key pinning
    ///
    /// When an active [`LicenseRevocationList`] is already installed, the candidate certificate
    /// is verified against that CRL using the candidate's `verification_key`. Rotating to a new
    /// CA verification key therefore fails here because the active CRL is signed by the old key;
    /// use [`Self::reload_license_with_crl`] to atomically rotate the key and install a fresh CRL
    /// signed by the new key.
    ///
    /// # Downgrade policy
    ///
    /// Refuses downgrades from [`LicenseMode::Commercial`] or [`LicenseMode::AirGappedOffline`]
    /// to [`LicenseMode::NonProductionBsl`] with [`BoltError::SecurityViolation`]. Use
    /// [`Self::reload_license_allow_downgrade`] only for intentional administrative downgrades.
    pub fn reload_license(&self, new_config: RuntimeLicenseConfig) -> BoltResult<LicenseStatus> {
        self.reload_license_inner(new_config, false)
    }

    /// Atomically hot-reload both the runtime license certificate (including CA verification
    /// key rotation) and a fresh [`LicenseRevocationList`] signed by the new key.
    ///
    /// Both the certificate and CRL are validated against the current clock, local device count,
    /// and each other before swapping engine state; if validation fails, the previously active
    /// license, verification key, and CRL remain unchanged.
    ///
    /// Rejects [`LicenseMode::NonProductionBsl`] (no verification key to authenticate `new_crl`),
    /// CRL timestamp rollbacks, and same-key conflicting CRL replays at the same millisecond.
    pub fn reload_license_with_crl(
        &self,
        mut new_config: RuntimeLicenseConfig,
        new_crl: LicenseRevocationList,
    ) -> BoltResult<LicenseStatus> {
        let (wall_now, effective_now) = self.current_clock_now_ms()?;
        if new_config.mode == LicenseMode::NonProductionBsl {
            return Err(BoltError::LicenseError(
                "NonProductionBsl mode cannot verify or install a CRL without a license verification key"
                    .to_string(),
            ));
        }
        require_fips_spill_encryption(self.fips.enabled, new_config.mode, &self.allocator)?;
        let device_count = u32::try_from(self.devices.len())
            .map_err(|_| BoltError::InvalidArgument("too many devices configured".to_string()))?;
        new_config.requested_gpus = new_config.requested_gpus.max(device_count);
        let status = verify_runtime_license(&new_config, effective_now)?;
        if let Some(issued_at_ms) = status.issued_at_ms {
            if wall_now < issued_at_ms {
                return Err(BoltError::LicenseError(
                    "system clock predates license issuance (clock rollback detected)".to_string(),
                ));
            }
        }
        let (new_cert, new_key) = require_cert_and_key(&new_config)?;
        verify_cert_with_crl_max_age(
            new_cert,
            &new_crl,
            new_key,
            effective_now,
            self.max_crl_age_ms,
        )?;
        let new_verifier = self
            .crl_state_path
            .is_some()
            .then(|| OfflineLicenseVerifier::new(new_key))
            .transpose()?;
        let _reload = self.license_reload_lock.lock();
        let (prev_crl, prev_key, prev_hwm_ms, prev_retired_keys) = {
            let guard = self.license.read();
            (
                guard.crl.clone(),
                guard
                    .last_crl_key
                    .clone()
                    .or_else(|| guard.config.verification_key.as_deref().cloned()),
                guard.crl_high_water_ms,
                guard.retired_crl_keys.clone(),
            )
        };
        let same_key = prev_key.as_deref() == Some(new_key)
            || (prev_key.is_none()
                && prev_crl.as_deref().is_some_and(|prev| {
                    prev.issued_at_unix_ms == new_crl.issued_at_unix_ms
                        && verify_crl(prev, new_key).is_ok()
                }));
        let (next_hwm_ms, next_retired_keys) = check_crl_key_hwm(
            prev_hwm_ms,
            &prev_retired_keys,
            prev_key.as_deref(),
            new_key,
            new_crl.issued_at_unix_ms,
        )?;
        validate_crl_monotonicity(prev_crl.as_deref(), &new_crl, same_key)?;
        let next_tracker = match (self.crl_state_path.as_deref(), new_verifier) {
            (Some(path), Some(verifier)) => {
                let mut tracker = StatefulCrlTracker::with_persistence(verifier, path)?;
                tracker.record_crl(&new_crl, effective_now, self.max_crl_age_ms)?;
                Some(tracker)
            }
            _ => None,
        };
        {
            let mut guard = self.license.write();
            guard.last_crl_key = Some(new_key.to_vec());
            guard.status = status.clone();
            guard.config = new_config;
            guard.crl = Some(Arc::new(new_crl));
            guard.crl_tracker = next_tracker;
            guard.crl_high_water_ms = next_hwm_ms;
            guard.retired_crl_keys = next_retired_keys;
            self.license_fast.sync_from(&guard.status);
        }
        info!(
            license_mode = ?status.mode,
            license_id = ?status.license_id,
            max_gpus = ?status.max_gpus,
            expires_at_ms = ?status.expires_at_ms,
            "hot-reloaded EnterpriseEngine license and CRL"
        );
        Ok(status)
    }

    /// Hot-reload the runtime license certificate, explicitly permitting downgrades from
    /// [`LicenseMode::Commercial`] or [`LicenseMode::AirGappedOffline`] to
    /// [`LicenseMode::NonProductionBsl`].
    pub fn reload_license_allow_downgrade(
        &self,
        next: RuntimeLicenseConfig,
    ) -> BoltResult<LicenseStatus> {
        self.reload_license_inner(next, true)
    }

    fn reload_license_inner(
        &self,
        mut new_config: RuntimeLicenseConfig,
        allow_downgrade: bool,
    ) -> BoltResult<LicenseStatus> {
        let (wall_now, effective_now) = self.current_clock_now_ms()?;
        require_fips_spill_encryption(self.fips.enabled, new_config.mode, &self.allocator)?;
        let device_count = u32::try_from(self.devices.len())
            .map_err(|_| BoltError::InvalidArgument("too many devices configured".to_string()))?;
        new_config.requested_gpus = new_config.requested_gpus.max(device_count);
        let _reload = self.license_reload_lock.lock();
        let (prev_mode, prev_crl) = {
            let guard = self.license.read();
            (guard.status.mode, guard.crl.clone())
        };
        let status = verify_runtime_license_with_crl_max_age(
            &new_config,
            prev_crl.as_deref(),
            effective_now,
            self.max_crl_age_ms,
        )?;
        if let Some(issued_at_ms) = status.issued_at_ms {
            if wall_now < issued_at_ms {
                return Err(BoltError::LicenseError(
                    "system clock predates license issuance (clock rollback detected)".to_string(),
                ));
            }
        }
        let is_downgrade = matches!(
            prev_mode,
            LicenseMode::Commercial | LicenseMode::AirGappedOffline
        ) && status.mode == LicenseMode::NonProductionBsl;
        if !allow_downgrade && is_downgrade {
            return Err(BoltError::SecurityViolation(format!(
                "refusing license downgrade from {prev_mode:?} to {:?}",
                status.mode
            )));
        }
        let next_tracker = if status.mode != LicenseMode::NonProductionBsl {
            if let Some(ref path) = self.crl_state_path {
                let (_, key) = require_cert_and_key(&new_config)?;
                let mut tracker =
                    StatefulCrlTracker::with_persistence(OfflineLicenseVerifier::new(key)?, path)?;
                if let Some(ref crl) = prev_crl {
                    tracker.record_crl(crl, effective_now, self.max_crl_age_ms)?;
                } else if tracker.has_recorded_crl() {
                    return Err(BoltError::LicenseError(
                        "CRL is required because persisted CRL high-water state already exists"
                            .to_string(),
                    ));
                }
                Some(tracker)
            } else {
                None
            }
        } else {
            None
        };
        {
            let mut guard = self.license.write();
            if let Some(tracker) = next_tracker {
                guard.crl_tracker = Some(tracker);
            }
            // Intentionally preserve `guard.crl` and `guard.crl_tracker` across downgrade to
            // NonProductionBsl so re-upgrading cannot bypass verified revocation or rollback state.
            guard.status = status.clone();
            guard.config = new_config;
            self.license_fast.sync_from(&guard.status);
        }
        info!(
            license_mode = ?status.mode,
            license_id = ?status.license_id,
            max_gpus = ?status.max_gpus,
            expires_at_ms = ?status.expires_at_ms,
            allow_downgrade,
            "hot-reloaded EnterpriseEngine license"
        );
        Ok(status)
    }

    pub fn in_flight_queries(&self) -> usize {
        self.in_flight_queries.load(Ordering::Acquire)
    }

    /// Acquire an in-flight query guard for deterministic graceful-drain tests.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn enter_in_flight_for_test(&self) -> BoltResult<impl Drop + '_> {
        self.acquire_query_guard()
    }

    pub fn fips_status(&self) -> &FipsStatus {
        &self.fips
    }

    /// Update the test clock override (Unix ms) on an engine built with
    /// [`EnterpriseEngineBuilder::with_clock_ms`]. No-op on engines using the real system clock.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn set_clock_ms_for_test(&self, now_ms: u64) {
        if let Some(clock) = &self.clock_ms {
            clock.store(now_ms, Ordering::Release);
        }
    }

    /// Install or clear an injectable hook invoked for each `(stage_id, device_id)` task
    /// dispatched by `execute_planned`, enabling deterministic error/gauge-sync tests.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn set_stage_hook_for_test(&self, hook: Option<StageTestHook>) {
        *self.stage_hook.lock() = hook;
    }

    /// Enforces RBAC/ABAC, RLS, and column masking via [`UnifiedPolicyEngine`]
    /// strictly *before* lowering the rewritten plan through [`DistributedPhysicalPlanner`],
    /// then records profiler phases and refreshes live telemetry metrics.
    pub fn plan_and_authorize(
        &self,
        session: &SessionContext,
        plan: LogicalPlan,
        cluster: &ClusterTopology,
    ) -> BoltResult<PlannedQuery> {
        let _in_flight = self.acquire_query_guard()?;
        let _planning_query =
            Self::acquire_query_id(&self.in_flight_query_ids, session.query_id, "planning")?;

        let cluster_gpus = cluster.total_gpus();
        self.validate_active_license_for_gpus(cluster_gpus)?;

        // Before authorizing, because denied queries fill the audit log too.
        let audit_guard = if let Some(sealer) = &self.audit_sealer {
            sealer.seal_if_due(&self.policy_engine.audit_log())?
        } else {
            None
        };

        let auth_start = Instant::now();
        let (rewritten_plan, policy_version) = self
            .policy_engine
            .authorize_and_rewrite_versioned(session, plan)?;
        drop(audit_guard);
        let auth_ns = elapsed_ns_u64(auth_start);
        self.profiler
            .record_phase(session.query_id, "Security Rewrite", auth_ns);

        self.warn_if_local_node_unknown(cluster);

        // Exclude watchdog-cordoned GPUs before physical planning and drop any node left with
        // 0 healthy GPUs so queries never target faulted nodes or GPUs. Borrow `cluster` directly
        // when no GPUs are cordoned to avoid locking `watchdog` or cloning `ClusterTopology`.
        let filtered_cluster: Cow<'_, ClusterTopology> = if !self.watchdog.has_cordoned() {
            Cow::Borrowed(cluster)
        } else {
            let cordoned = self.watchdog.cordoned_devices();
            if cordoned.is_empty() {
                Cow::Borrowed(cluster)
            } else {
                let cordoned_set: FastHashSet<DeviceId> =
                    cordoned.into_iter().map(|(d, _)| d).collect();
                if self.local_node_id.is_none() && cluster.nodes.len() > 1 {
                    warn!(
                        node_count = cluster.nodes.len(),
                        "local_node_id is unset on a multi-node cluster; cordoned GPU ordinals will be filtered on every node"
                    );
                }
                Cow::Owned(ClusterTopology {
                    nodes: cluster
                        .nodes
                        .iter()
                        .filter_map(|n| {
                            let mut copy = n.clone();
                            let applies_to_node = self
                                .local_node_id
                                .as_deref()
                                .is_none_or(|local| local == n.node_id);
                            if applies_to_node {
                                copy.gpus.retain(|g| !cordoned_set.contains(g));
                            }
                            (!copy.gpus.is_empty()).then_some(copy)
                        })
                        .collect(),
                })
            }
        };

        let plan_start = Instant::now();
        let stage_dag = if filtered_cluster
            .as_ref()
            .nodes
            .iter()
            .any(|n| !n.gpus.is_empty())
        {
            Some(Arc::new(self.planner.build_stage_dag(
                &rewritten_plan,
                filtered_cluster.as_ref(),
            )?))
        } else {
            None
        };
        let distributed = stage_dag
            .as_ref()
            .map(|dag| Arc::clone(dag) as Arc<dyn DistributedExecutionPlan>);
        let plan_ns = elapsed_ns_u64(plan_start);
        self.profiler
            .record_phase(session.query_id, "Distributed Plan", plan_ns);

        let (execution_tier, stage_count, estimated_cost, description) = match &distributed {
            Some(exec_plan) => (
                exec_plan.execution_tier(),
                exec_plan.stage_count(),
                exec_plan.estimated_cost(),
                exec_plan.describe(),
            ),
            None => (
                ExecutionTier::Host,
                0,
                0.0,
                "HostFallback(no healthy GPU nodes)".to_string(),
            ),
        };

        // Reject only a role that may never use scratch VRAM: a budget that is merely in use now
        // makes `execute_planned` spill. Checked after authorization so denied requests always
        // return PermissionDenied (audited), and skipped for Host fallbacks.
        if execution_tier != ExecutionTier::Host {
            let (role_oid, db_oid) = decode_tenant_id(session.tenant_id);
            let quota = self.role_quotas.get_quota(role_oid, db_oid);
            if quota.is_some_and(|q| q.max_query_scratch_vram_bytes == 0) {
                return Err(BoltError::OutOfMemory {
                    device: self.devices.first().map_or(0, |d| d.device().0),
                    requested: 1,
                    available: 0,
                });
            }
        }

        self.queries_planned.fetch_add(1, Ordering::Relaxed);

        let estimated_vram_bytes = if execution_tier == ExecutionTier::Host {
            0
        } else {
            stage_count.saturating_mul(DEFAULT_STAGE_SCRATCH_BYTES)
        };

        Ok(PlannedQuery {
            rewritten_plan,
            execution_plan: distributed,
            stage_dag,
            execution_tier,
            stage_count,
            estimated_cost,
            estimated_vram_bytes,
            description,
            authorization: PlanAuthorization::from_session(
                session,
                Arc::clone(&self.policy_engine),
                policy_version,
                cluster_gpus,
            ),
        })
    }

    /// The engine has one `local_node_id`, so warning once per engine is once per id.
    fn warn_if_local_node_unknown(&self, cluster: &ClusterTopology) {
        let Some(local) = self.local_node_id.as_deref() else {
            return;
        };
        if cluster.nodes.iter().all(|n| n.node_id != local)
            && !self.unknown_local_node_warned.swap(true, Ordering::Relaxed)
        {
            warn!(
                local_node_id = local,
                "local_node_id matches no node in the cluster topology; faulty local GPUs will not be excluded from planning"
            );
        }
    }

    /// Runs stage-level lineage recovery orchestration for a [`PlannedQuery`] across healthy
    /// local devices, enforcing WFQ admission (when pools are configured) and scratch-VRAM
    /// reservations via [`RoleQuotaCatalog`] or [`WatermarkedAllocator`], recording execution
    /// phases in the profiler, and refreshing live metrics.
    ///
    /// WFQ admission is non-blocking: saturated pools or higher-priority queued queries fail
    /// fast with [`BoltError::Conflict`], and callers should apply backoff/retry.
    ///
    /// Callers must supply globally unique [`QueryId`] values on [`SessionContext`] across
    /// concurrent executions (concurrent duplicates fail with [`BoltError::Conflict`], and
    /// sequential reuse clears any prior completed lineage for that ID).
    ///
    /// Fails with [`BoltError::PermissionDenied`] when `session` has another tenant, user, roles,
    /// or attributes than the session the plan was authorized for, or when any policy, rule, or
    /// table schema changed since. Call [`Self::plan_and_authorize`] again in that case.
    pub fn execute_planned(
        &self,
        session: &SessionContext,
        planned: &PlannedQuery,
    ) -> BoltResult<ExecutedQuery> {
        let _in_flight = self.acquire_query_guard()?;
        // Before anything keyed by QueryId, so a rejected caller cannot clear another's lineage.
        if let Err(err) = planned.authorization.check(session, &self.policy_engine) {
            self.record_execute_audit(
                session,
                &planned.rewritten_plan,
                false,
                "DENY:re-plan-required",
            )?;
            return Err(err);
        }
        let _active_query =
            Self::acquire_query_id(&self.in_flight_query_ids, session.query_id, "executing")?;
        // Clear any completed lineage from an earlier sequential run of this QueryId once
        // this execution owns the ID, so early admission failures never leave stale lineage.
        self.completed_lineage.lock().remove(&session.query_id);
        self.validate_active_license_for_gpus(planned.authorization.cluster_gpus)?;
        if let Some(sealer) = &self.audit_sealer {
            // Intentionally drop the guard before GPU execution so long stages do not block
            // unrelated audit appends; post-execution `record_execute_audit` enforces fail-closed
            // integrity and clears completed lineage if the buffer fills meanwhile.
            let _ = sealer.seal_if_due(&self.policy_engine.audit_log())?;
        }
        self.policy_engine
            .audit_log_ref()
            .ensure_append_capacity()?;
        let exec_res = self.execute_planned_stages(session, planned);
        let decision = if exec_res.is_ok() {
            "EXECUTE"
        } else {
            "EXECUTE_FAILED"
        };
        if let Err(err) =
            self.record_execute_audit(session, &planned.rewritten_plan, exec_res.is_ok(), decision)
        {
            self.completed_lineage.lock().remove(&session.query_id);
            return Err(err);
        }
        exec_res
    }

    fn execute_planned_stages(
        &self,
        session: &SessionContext,
        planned: &PlannedQuery,
    ) -> BoltResult<ExecutedQuery> {
        let exec_start = Instant::now();
        let gpu_stage_count = if planned.execution_tier == ExecutionTier::Host {
            0
        } else {
            planned.stage_count
        };
        let healthy = if gpu_stage_count > 0 {
            self.recovery_coordinator.healthy_workers()
        } else {
            Vec::new()
        };
        if gpu_stage_count > 0 && healthy.is_empty() {
            return Err(BoltError::Internal(
                "all GPU devices are cordoned; cannot execute GPU stages".to_string(),
            ));
        }

        let mut total_partitions = 0usize;
        let mut execution_tier = planned.execution_tier;

        if gpu_stage_count > 0 {
            let max_partitions_per_stage = self.recovery_coordinator.max_partitions_per_stage();
            let initial_partitions = healthy.len().max(1);
            if initial_partitions > max_partitions_per_stage {
                return Err(BoltError::InvalidArgument(format!(
                    "partition_count {initial_partitions} exceeds max_partitions_per_stage ({max_partitions_per_stage}) for query {} stage 0",
                    session.query_id.0
                )));
            }
            let scratch_bytes = planned
                .estimated_vram_bytes
                .max(DEFAULT_STAGE_SCRATCH_BYTES);

            // 1. WFQ admission when a matching pool is registered on `wfq_scheduler`.
            //    Explicit unknown `resource_pool`/`pool` attributes fail closed with NotFound.
            let (wfq_priority, _wfq_guard) = if let Some((pool_name, pool_priority)) =
                self.resolve_wfq_pool(session)?
            {
                let _admit_lock = self.wfq_admit_lock.lock();
                self.wfq_scheduler.enqueue(
                    session.query_id,
                    session.tenant_id,
                    pool_name,
                    scratch_bytes as u64,
                )?;
                let mut guard = WfqAdmissionGuard {
                    scheduler: &self.wfq_scheduler,
                    query_id: session.query_id,
                    admitted: false,
                };
                match self.wfq_scheduler.try_admit_id(session.query_id) {
                    Some(_) => {
                        guard.admitted = true;
                        (Some(pool_priority), Some(guard))
                    }
                    None => {
                        return Err(BoltError::Conflict(format!(
                                "WFQ scheduler pool '{pool_name}' did not admit {:?} (capacity exhausted or higher-priority query queued)",
                                session.query_id
                            )));
                    }
                }
            } else {
                (None, None)
            };

            // 2. Reserve scratch VRAM evenly across all healthy participating workers through
            //    RoleQuotaCatalog (if role has a quota) or WatermarkedAllocator.
            //    Declaration order guarantees `reservation_guard` drops before `vram_sync`.
            let mem_ctx = QueryMemoryContext {
                query_id: session.query_id,
                tenant_id: session.tenant_id,
                operator_name: "execute_planned".to_string(),
                spillable: true,
            };
            let (role_oid, db_oid) = decode_tenant_id(session.tenant_id);
            let role_quota = self.role_quotas.get_quota(role_oid, db_oid);
            if role_quota
                .as_ref()
                .is_some_and(|q| q.max_query_scratch_vram_bytes == 0)
            {
                return Err(BoltError::OutOfMemory {
                    device: healthy[0].0,
                    requested: 1,
                    available: 0,
                });
            }
            let has_role_quota = role_quota.is_some();
            let stream_priority = wfq_priority
                .or_else(|| role_quota.as_ref().map(|q| q.priority))
                .unwrap_or(StreamPriority::Normal);
            let mut vram_sync = SyncVramOnDrop {
                engine: self,
                tenant: session.tenant_id,
                armed: true,
            };
            let mut reservation_guard = MultiReservationGuard {
                role_quotas: self.role_quotas.as_ref(),
                allocator: self.allocator.as_ref(),
                spill_manager: self.allocator.spill_manager(),
                shadow_quota_vram: &self.shadow_quota_vram,
                shadow_vram_seq: &self.shadow_vram_seq,
                quota_permits: Vec::with_capacity(if has_role_quota { healthy.len() } else { 0 }),
                allocator_permits: Vec::with_capacity(healthy.len()),
                spill_reservations: Vec::new(),
                shadow_entries: Vec::with_capacity(if has_role_quota { healthy.len() } else { 0 }),
            };
            let base_share = scratch_bytes / healthy.len();
            let remainder = scratch_bytes % healthy.len();
            for (idx, &dev_id) in healthy.iter().enumerate() {
                let share = base_share + usize::from(idx < remainder);
                if share > 0 {
                    if has_role_quota {
                        let quota_permit =
                            match self.role_quotas.reserve_or_spill(dev_id, share, &mem_ctx) {
                                Ok(permit) => permit,
                                Err(err @ BoltError::OutOfMemory { .. }) => {
                                    if let Some(cache) = &self.block_cache {
                                        cache.evict_l1_for_pressure(share);
                                    }
                                    return Err(err);
                                }
                                Err(err) => return Err(err),
                            };
                        let vram_share = quota_permit.vram_bytes;
                        let initial_quota_spilled = quota_permit.spilled_bytes;
                        if quota_permit.tier == ExecutionTier::GpuOutOfCore {
                            execution_tier = ExecutionTier::GpuOutOfCore;
                        }
                        reservation_guard.quota_permits.push(quota_permit);
                        if initial_quota_spilled > 0 {
                            let spill_res = self
                                .allocator
                                .spill_manager()
                                .reserve_spill_budget(initial_quota_spilled)
                                .map_err(|err| match err {
                                    BoltError::OutOfMemory { available, .. } => {
                                        BoltError::OutOfMemory {
                                            device: dev_id.0,
                                            requested: initial_quota_spilled,
                                            available,
                                        }
                                    }
                                    other => other,
                                })?;
                            reservation_guard.spill_reservations.push(spill_res);
                        }
                        if vram_share > 0 {
                            let evicted_on_pressure =
                                self.evict_block_cache_if_pressured(dev_id, vram_share);
                            // Pre-record shadow VRAM before allocator reservation so concurrent
                            // `sync_vram_metrics` cannot observe a 2x double-count during spill I/O.
                            // During in-flight spill I/O before `shrink_reservation` adjusts both
                            // quota and shadow entries, `shadow_quota_vram` briefly holds the
                            // pre-spill `vram_share` and may transiently subtract concurrent
                            // allocator-only bytes on this device until `shadow_vram_seq` advances.
                            let added_shadow = {
                                let mut shadow_map = self.shadow_quota_vram.lock();
                                let entry = shadow_map.entry(dev_id).or_insert(0);
                                let next = entry.saturating_add(vram_share);
                                let added = next - *entry;
                                *entry = next;
                                if added > 0 {
                                    self.shadow_vram_seq.fetch_add(1, Ordering::Release);
                                }
                                added
                            };
                            if added_shadow > 0 {
                                reservation_guard
                                    .shadow_entries
                                    .push((dev_id, added_shadow));
                            }
                            let alloc_permit = match self
                                .allocator
                                .reserve_or_spill(dev_id, vram_share, &mem_ctx)
                            {
                                Ok(permit) => permit,
                                Err(err @ BoltError::OutOfMemory { .. }) => {
                                    if !evicted_on_pressure {
                                        if let Some(cache) = &self.block_cache {
                                            cache.evict_l1_for_pressure(vram_share);
                                        }
                                    }
                                    return Err(err);
                                }
                                Err(err) => return Err(err),
                            };
                            let alloc_vram = alloc_permit.vram_bytes;
                            if alloc_permit.tier == ExecutionTier::GpuOutOfCore {
                                execution_tier = ExecutionTier::GpuOutOfCore;
                            }
                            reservation_guard.allocator_permits.push(alloc_permit);
                            let excess = vram_share.saturating_sub(alloc_vram);
                            if excess > 0 {
                                // Lock order: `shadow_quota_vram` -> `role_quotas.state` (matches
                                // `sync_vram_metrics` fallback) so quota shrink and shadow
                                // decrement stay atomic with respect to fallback snapshots.
                                let mut shadow_map = self.shadow_quota_vram.lock();
                                if let Some(last_quota) = reservation_guard.quota_permits.last_mut()
                                {
                                    self.role_quotas
                                        .shrink_reservation(last_quota, alloc_vram)?;
                                }
                                if added_shadow > 0 {
                                    let drop_excess = excess.min(added_shadow);
                                    if let Some(entry) = shadow_map.get_mut(&dev_id) {
                                        *entry = entry.saturating_sub(drop_excess);
                                        if *entry == 0 {
                                            shadow_map.remove(&dev_id);
                                        }
                                    }
                                    self.shadow_vram_seq.fetch_add(1, Ordering::Release);
                                    if let Some(last) = reservation_guard.shadow_entries.last_mut()
                                    {
                                        last.1 = last.1.saturating_sub(drop_excess);
                                        if last.1 == 0 {
                                            reservation_guard.shadow_entries.pop();
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let evicted_on_pressure =
                            self.evict_block_cache_if_pressured(dev_id, share);
                        let permit = match self.allocator.reserve_or_spill(dev_id, share, &mem_ctx)
                        {
                            Ok(permit) => permit,
                            Err(err @ BoltError::OutOfMemory { .. }) => {
                                if !evicted_on_pressure {
                                    if let Some(cache) = &self.block_cache {
                                        cache.evict_l1_for_pressure(share);
                                    }
                                }
                                return Err(err);
                            }
                            Err(err) => return Err(err),
                        };
                        if permit.tier == ExecutionTier::GpuOutOfCore {
                            execution_tier = ExecutionTier::GpuOutOfCore;
                        }
                        reservation_guard.allocator_permits.push(permit);
                    }
                }
            }
            self.sync_query_vram_metrics(session.tenant_id);

            #[cfg(any(test, feature = "test-support"))]
            let stage_hook = self.stage_hook.lock().clone();

            // Per-query coordinator avoids serializing concurrent queries on a shared mutex
            // and drops partial stage state automatically if any later stage fails or panics.
            // Restrict lineage recovery to the initially reserved worker set so a mid-query
            // uncordon never dispatches unreserved stages onto a newly joined GPU.
            let single_reserved = (healthy.len() == 1).then(|| healthy[0]);
            let reserved_set: Option<FastHashSet<DeviceId>> =
                if gpu_stage_count > 1 && healthy.len() > 1 {
                    Some(healthy.iter().copied().collect())
                } else {
                    None
                };
            let mut query_lineage =
                LineageRecoveryCoordinator::new(healthy.clone(), Arc::clone(&self.watchdog))
                    .with_max_retries(self.recovery_coordinator.max_retries())
                    .with_max_partitions_per_stage(max_partitions_per_stage);
            let mut prev_stage: Option<StageId> = None;
            let mut stage_healthy = healthy;
            for stage_idx in 0..gpu_stage_count {
                let stage_id = planned
                    .stage_dag
                    .as_ref()
                    .and_then(|dag| dag.stages.get(stage_idx))
                    .map_or(StageId(stage_idx as u64), |s| s.stage_id);
                let upstream: Vec<StageId> = match &planned.stage_dag {
                    Some(dag) => dag
                        .edges
                        .iter()
                        .filter_map(|&(src, dst)| (dst == stage_id).then_some(src))
                        .collect(),
                    None => prev_stage.into_iter().collect(),
                };
                if stage_idx > 0 {
                    stage_healthy = self
                        .recovery_coordinator
                        .healthy_workers()
                        .into_iter()
                        .filter(|dev| match (&reserved_set, single_reserved) {
                            (Some(set), _) => set.contains(dev),
                            (None, Some(only)) => *dev == only,
                            (None, None) => false,
                        })
                        .collect();
                    if stage_healthy.is_empty() {
                        return Err(BoltError::Internal(
                            "all GPU devices are cordoned; cannot execute GPU stages".to_string(),
                        ));
                    }
                }
                let stage_partitions =
                    u32::try_from(stage_healthy.len().max(1)).unwrap_or(u32::MAX);

                // Dispatch each stage partition directly on its matching healthy GPU context
                // and stream so cordoned devices are never touched or synchronized.
                let dev_outcomes: Vec<BoltResult<Result<(), (DeviceId, String)>>> =
                    match &self.stage_pool {
                        Some(pool) if stage_healthy.len() > 1 => {
                            let tasks = stage_healthy.iter().copied().map(|assigned| {
                                let ctx = self.device_by_id.get(&assigned).cloned();
                                let watchdog = Arc::clone(&self.watchdog);
                                #[cfg(any(test, feature = "test-support"))]
                                let hook = stage_hook.clone();
                                #[cfg(test)]
                                let priorities = Arc::clone(&self.last_stage_priorities);
                                move || -> BoltResult<Result<(), (DeviceId, String)>> {
                                    let Some(ctx) = ctx else {
                                        return Err(BoltError::Internal(format!(
                                            "healthy device {assigned:?} not registered in engine"
                                        )));
                                    };
                                    run_stage_on_ctx(
                                        &ctx,
                                        &watchdog,
                                        stage_id,
                                        stream_priority,
                                        #[cfg(test)]
                                        &priorities,
                                        #[cfg(any(test, feature = "test-support"))]
                                        hook.as_ref(),
                                    )
                                }
                            });
                            pool.run_all(tasks.collect())
                                .into_iter()
                                .map(|res| {
                                    res.unwrap_or_else(|_| {
                                        Err(BoltError::Internal(
                                            "stage worker thread panicked".to_string(),
                                        ))
                                    })
                                })
                                .collect()
                        }
                        _ => stage_healthy
                            .iter()
                            .copied()
                            .map(|assigned| {
                                self.run_stage_on_device(
                                    stage_id,
                                    assigned,
                                    stream_priority,
                                    #[cfg(any(test, feature = "test-support"))]
                                    stage_hook.as_ref(),
                                )
                            })
                            .collect(),
                    };

                // Keep single-GPU and fault-free fast paths free of HashMap/HashSet allocations.
                let mut dev_failures: Option<FastHashMap<DeviceId, String>> = None;
                let mut single_succeeded: Option<DeviceId> = None;
                let mut multi_succeeded: Option<FastHashSet<DeviceId>> = None;
                let mut first_err: Option<BoltError> = None;
                for (&dev, res) in stage_healthy.iter().zip(dev_outcomes) {
                    match res {
                        Ok(Ok(())) => {
                            if let Some(set) = multi_succeeded.as_mut() {
                                set.insert(dev);
                            } else if let Some(prev) = single_succeeded.take() {
                                let mut set = FastHashSet::default();
                                set.reserve(stage_healthy.len());
                                set.insert(prev);
                                set.insert(dev);
                                multi_succeeded = Some(set);
                            } else {
                                single_succeeded = Some(dev);
                            }
                        }
                        Ok(Err((failed_dev, reason))) => {
                            dev_failures
                                .get_or_insert_with(FastHashMap::default)
                                .entry(failed_dev)
                                .or_insert(reason);
                        }
                        Err(err) => {
                            first_err.get_or_insert(err);
                        }
                    }
                }

                let mut retry_err: Option<BoltError> = None;
                let results_res = match first_err {
                    Some(err) => Err(err),
                    None => query_lineage.execute_stage_with_recovery(
                        session.query_id,
                        stage_id,
                        stage_partitions,
                        &upstream,
                        |attempt| {
                            if retry_err.is_some() {
                                return Ok(());
                            }
                            if let Some(reason) = dev_failures
                                .as_mut()
                                .and_then(|m| m.remove(&attempt.assigned_device))
                            {
                                return Err((attempt.assigned_device, reason));
                            }
                            if self.watchdog.is_cordoned(attempt.assigned_device) {
                                return Err((
                                    attempt.assigned_device,
                                    "device cordoned during stage execution".to_string(),
                                ));
                            }
                            let already_succeeded = if let Some(set) = multi_succeeded.as_mut() {
                                set.remove(&attempt.assigned_device)
                            } else if single_succeeded == Some(attempt.assigned_device) {
                                single_succeeded = None;
                                true
                            } else {
                                false
                            };
                            // Re-run on retries, when a concurrent uncordon assigns a GPU that
                            // did not execute this stage, or when a surviving GPU absorbs a
                            // partition from a concurrently cordoned sibling.
                            if attempt.attempt > 1 || !already_succeeded {
                                match self.run_stage_on_device(
                                    stage_id,
                                    attempt.assigned_device,
                                    stream_priority,
                                    #[cfg(any(test, feature = "test-support"))]
                                    stage_hook.as_ref(),
                                ) {
                                    Ok(Ok(())) => return Ok(()),
                                    Ok(Err((failed_dev, reason))) => {
                                        dev_failures
                                            .get_or_insert_with(FastHashMap::default)
                                            .entry(failed_dev)
                                            .or_insert_with(|| reason.clone());
                                        return Err((failed_dev, reason));
                                    }
                                    Err(err) => {
                                        // Return Ok so lineage does not cordon a healthy retry GPU
                                        // on a fatal BoltError; propagate `retry_err` right after.
                                        retry_err.get_or_insert(err);
                                        return Ok(());
                                    }
                                }
                            }
                            Ok(())
                        },
                    ),
                };
                // Always cordon failed devices even when a sibling thread returned a fatal
                // BoltError or a concurrent uncordon shifted lineage off that device.
                if let Some(failures) = dev_failures {
                    for (failed_dev, reason) in failures {
                        if !self.watchdog.is_cordoned(failed_dev) {
                            self.watchdog.cordon(failed_dev, reason);
                        }
                    }
                }
                if let Some(err) = retry_err {
                    return Err(err);
                }
                let results = results_res?;
                if stage_idx + 1 < gpu_stage_count {
                    let outputs: Vec<String> = results
                        .iter()
                        .map(|a| {
                            format!(
                                "q{}-s{}-p{}",
                                session.query_id.0, stage_id.0, a.partition_id
                            )
                        })
                        .collect();
                    query_lineage.record_shuffle_outputs(session.query_id, stage_id, outputs);
                }
                total_partitions += results.len();
                prev_stage = Some(stage_id);
            }
            self.completed_lineage
                .lock()
                .insert(session.query_id, query_lineage);
            drop(reservation_guard);
            // `sync_metrics` below refreshes VRAM gauges on the success path.
            vram_sync.armed = false;
        }

        let exec_ns = elapsed_ns_u64(exec_start);
        self.profiler
            .record_phase(session.query_id, "Stage Execution", exec_ns);
        self.sync_metrics(session.tenant_id);

        Ok(ExecutedQuery {
            query_id: session.query_id,
            execution_tier,
            stages_executed: gpu_stage_count,
            partitions_executed: total_partitions,
        })
    }

    /// Marks the engine as shutting down so new queries are rejected cleanly, then
    /// awaits all active in-flight queries to drain to zero before returning.
    pub async fn shutdown_graceful(&self) {
        let already = self.shutting_down.swap(true, Ordering::SeqCst);
        if !already {
            info!(
                device_count = self.devices.len(),
                queries_planned = self.queries_planned.load(Ordering::Relaxed),
                in_flight_queries = self.in_flight_queries.load(Ordering::SeqCst),
                audit_entries = self.policy_engine.audit_log().len(),
                "EnterpriseEngine graceful shutdown initiated"
            );
        }
        loop {
            let mut notified = std::pin::pin!(self.drain_notify.notified());
            notified.as_mut().enable();
            if self.in_flight_queries.load(Ordering::SeqCst) == 0 {
                break;
            }
            notified.await;
        }
    }

    /// Returns a point-in-time health, licensing, FIPS, and governance snapshot.
    pub fn status_snapshot(&self) -> EngineStatusSnapshot {
        let mut license = self.license.read().status.clone();
        self.refresh_license_status(&mut license);
        let device_count = self.device_ids.len();
        // Single atomic watchdog read over engine devices so healthy + cordoned == device_count.
        let healthy_devices = self.watchdog.count_healthy(&self.device_ids);
        let cordoned_devices = device_count - healthy_devices;
        EngineStatusSnapshot {
            device_count,
            healthy_devices,
            cordoned_devices,
            license,
            fips: self.fips.clone(),
            shuffle_backend: self.shuffle_transport.backend(),
            queries_planned: self.queries_planned.load(Ordering::Relaxed),
            audit_entries: self.policy_engine.audit_log().len(),
            shutting_down: self.shutting_down.load(Ordering::Acquire),
        }
    }

    fn run_stage_on_device(
        &self,
        stage_id: StageId,
        assigned: DeviceId,
        stream_priority: StreamPriority,
        #[cfg(any(test, feature = "test-support"))] stage_hook: Option<&StageTestHook>,
    ) -> BoltResult<Result<(), (DeviceId, String)>> {
        let ctx = self.device_by_id.get(&assigned).ok_or_else(|| {
            BoltError::Internal(format!(
                "healthy device {assigned:?} not registered in engine"
            ))
        })?;
        catch_unwind(AssertUnwindSafe(|| {
            run_stage_on_ctx(
                ctx,
                &self.watchdog,
                stage_id,
                stream_priority,
                #[cfg(test)]
                &self.last_stage_priorities,
                #[cfg(any(test, feature = "test-support"))]
                stage_hook,
            )
        }))
        .unwrap_or_else(|_| Err(BoltError::Internal("stage execution panicked".to_string())))
    }

    fn acquire_query_guard(&self) -> BoltResult<InFlightQueryGuard<'_>> {
        if self.shutting_down.load(Ordering::Acquire) {
            return Err(BoltError::Internal("engine is shutting down".to_string()));
        }
        self.in_flight_queries.fetch_add(1, Ordering::SeqCst);
        let guard = InFlightQueryGuard { engine: self };
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(BoltError::Internal("engine is shutting down".to_string()));
        }
        Ok(guard)
    }

    fn acquire_query_id<'a>(
        set: &'a Mutex<FastHashMap<QueryId, &'static str>>,
        query_id: QueryId,
        phase: &'static str,
    ) -> BoltResult<ActiveQueryIdGuard<'a>> {
        let mut active = set.lock();
        if let Some(existing) = active.get(&query_id) {
            return Err(BoltError::Conflict(format!(
                "query {query_id:?} is already {existing}"
            )));
        }
        active.insert(query_id, phase);
        Ok(ActiveQueryIdGuard {
            active_query_ids: set,
            query_id,
        })
    }

    fn validate_active_license_for_gpus(&self, cluster_gpus: usize) -> BoltResult<()> {
        let (valid, issued_at_ms, expires_at_ms, max_gpus) = self.license_fast.snapshot();
        let (wall_now, effective_now) = if expires_at_ms.is_some() || issued_at_ms.is_some() {
            self.current_clock_now_ms()?
        } else {
            (0, 0)
        };
        if let Some(iat) = issued_at_ms {
            if wall_now < iat {
                return Err(BoltError::LicenseError(
                    "system clock predates license issuance (clock rollback detected)".to_string(),
                ));
            }
        }
        if let Some(exp) = expires_at_ms {
            if effective_now >= exp {
                return Err(BoltError::LicenseError(
                    "license certificate has expired".to_string(),
                ));
            }
        }
        if !valid {
            return Err(BoltError::LicenseError(
                "active license certificate is invalid or revoked".to_string(),
            ));
        }
        if let Some(cap) = max_gpus {
            if cluster_gpus > cap as usize {
                return Err(BoltError::LicenseError(format!(
                    "cluster GPU count ({cluster_gpus}) exceeds licensed cap ({cap})"
                )));
            }
        }
        Ok(())
    }

    fn resolve_wfq_pool<'a>(
        &self,
        session: &'a SessionContext,
    ) -> BoltResult<Option<(&'a str, StreamPriority)>> {
        if let Some(explicit) = session
            .attributes
            .get("resource_pool")
            .or_else(|| session.attributes.get("pool"))
        {
            return if let Some(priority) = self.wfq_scheduler.pool_priority(explicit) {
                Ok(Some((explicit.as_str(), priority)))
            } else {
                Err(BoltError::NotFound(format!(
                    "unknown WFQ resource pool '{explicit}'"
                )))
            };
        }
        for role in &session.roles {
            if let Some(priority) = self.wfq_scheduler.pool_priority(role) {
                return Ok(Some((role.as_str(), priority)));
            }
        }
        if let Some(priority) = self.wfq_scheduler.pool_priority("default") {
            return Ok(Some(("default", priority)));
        }
        Ok(None)
    }

    fn refresh_license_status(&self, license: &mut LicenseStatus) {
        if license.expires_at_ms.is_some() || license.issued_at_ms.is_some() {
            apply_clock_to_license_status(license, self.current_clock_now_ms());
        }
    }

    fn current_clock_now_ms(&self) -> BoltResult<(u64, u64)> {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(ts) = &self.clock_ms {
            let t = ts.load(Ordering::Acquire);
            return Ok((t, t));
        }
        self.real_clock_now_ms()
    }

    /// Returns `(wall_now_ms, monotonic_floor_now_ms)` so freezing or stepping back
    /// the OS wall clock cannot extend a commercial license past its monotonic TTL.
    fn real_clock_now_ms(&self) -> BoltResult<(u64, u64)> {
        let wall_now = now_unix_ms()?;
        let elapsed_ms = u64::try_from(self.boot_instant.elapsed().as_millis()).unwrap_or(u64::MAX);
        let mono_now = self.boot_unix_ms.saturating_add(elapsed_ms);
        Ok((wall_now, wall_now.max(mono_now)))
    }

    /// Evict a completed query's profile data from the attached profiler.
    /// Returns `true` if a profile entry was present and removed.
    pub fn evict_query_profile(&self, query_id: QueryId) -> bool {
        self.profiler.evict_query(query_id)
    }

    /// Return a drop-safe RAII scope that evicts `query_id`'s profile when dropped
    /// (including on early error returns or panics).
    pub fn profile_query_scope(&self, query_id: QueryId) -> QueryProfileScope<'_> {
        QueryProfileScope {
            profiler: &self.profiler,
            query_id,
        }
    }

    /// Refresh per-device unified VRAM pool gauges (`bolt.vram.pool.allocated_bytes`
    /// under `TenantId(0)`, tier `"pool"`) from both [`WatermarkedAllocator`] and
    /// [`RoleQuotaCatalog`], plus per-tenant quota attribution (cache + scratch,
    /// recorded once against `devices.first()` rather than duplicated across all GPUs),
    /// under a single batched metrics lock acquisition.
    ///
    /// Note: `RoleQuotaCatalog` role/database pair `(0, 0)` encodes to `TenantId(0)`,
    /// which is reserved as the per-device unified gauge sentinel and therefore omitted
    /// from per-tenant gauge series.
    pub fn sync_vram_metrics(&self) {
        let mut gauges = self.tenant_gauges.lock();
        self.sync_all_vram_gauges(&mut gauges);
    }

    /// Refreshes the device gauges and only `tenant`'s own gauge, so a query does not pay for every
    /// registered role; all roles follow once per [`FULL_VRAM_SYNC_INTERVAL`].
    fn sync_query_vram_metrics(&self, tenant: TenantId) {
        let mut gauges = self.tenant_gauges.lock();
        if gauges
            .last_full_sync
            .is_none_or(|at| at.elapsed() >= FULL_VRAM_SYNC_INTERVAL)
        {
            self.sync_all_vram_gauges(&mut gauges);
            return;
        }
        let (role_oid, db_oid) = decode_tenant_id(tenant);
        let (mut batch, tenant_used) = self.vram_gauge_snapshot(|| {
            let device_usage = self
                .device_ids
                .iter()
                .map(|&d| (d, self.role_quotas.device_used_bytes(d)))
                .collect();
            let tenant_used = self.role_quotas.total_used_bytes(role_oid, db_oid);
            (device_usage, tenant_used)
        });
        if tenant != TenantId(0) {
            let was_exported = match tenant_used {
                Some(_) => !gauges.exported.insert(tenant),
                None => gauges.exported.remove(&tenant),
            };
            if tenant_used.is_some() || was_exported {
                batch.push((self.device_ids[0], tenant, "pool", tenant_used.unwrap_or(0)));
            }
        }
        self.metrics.set_vram_allocated_batch(&batch);
    }

    fn sync_all_vram_gauges(&self, gauges: &mut TenantGauges) {
        let (mut batch, tenant_usage) = self.vram_gauge_snapshot(|| {
            self.role_quotas
                .snapshot_device_and_tenant_usage(&self.device_ids)
        });
        let primary_id = self.device_ids[0];
        let mut current = FastHashSet::default();
        current.reserve(tenant_usage.len());
        for (tenant_id, tenant_used) in tenant_usage {
            // `TenantId(0)` is reserved for the per-device unified gauge.
            if tenant_id != TenantId(0) {
                current.insert(tenant_id);
                batch.push((primary_id, tenant_id, "pool", tenant_used));
            }
        }
        for &stale in gauges.exported.difference(&current) {
            batch.push((primary_id, stale, "pool", 0));
        }
        self.metrics.set_vram_allocated_batch(&batch);
        gauges.exported = current;
        gauges.last_full_sync = Some(Instant::now());
    }

    /// Returns the unified per-device gauges and the tenant part of `read_quotas`, all taken from
    /// one consistent state of `shadow_quota_vram`.
    ///
    /// Call with `tenant_gauges` locked: a snapshot taken before the lock could overwrite the gauges
    /// of a newer one, leaving a finished query's bytes exported until the next refresh.
    fn vram_gauge_snapshot<T>(
        &self,
        read_quotas: impl Fn() -> (Vec<(DeviceId, usize)>, T),
    ) -> (Vec<VramGauge>, T) {
        let mut attempt = 0usize;
        let (alloc_stats, shadow_quota, (device_usage, tenant_usage)) = loop {
            let seq_before = self.shadow_vram_seq.load(Ordering::Acquire);
            let alloc_stats = self.allocator.all_device_stats();
            let shadow_quota = self.shadow_quota_vram.lock().clone();
            let quotas = read_quotas();
            if self.shadow_vram_seq.load(Ordering::Acquire) == seq_before {
                break (alloc_stats, shadow_quota, quotas);
            }
            attempt += 1;
            if attempt >= SYNC_VRAM_MAX_RETRIES {
                // Bounded fallback: hold `shadow_quota_vram` -> `allocator` -> `role_quotas`
                // (matching #55's `shadow_quota_vram` -> `role_quotas` order) to guarantee
                // prompt progress without livelock or double-counting.
                let shadow_guard = self.shadow_quota_vram.lock();
                let alloc_stats = self.allocator.all_device_stats();
                let quotas = read_quotas();
                break (alloc_stats, shadow_guard.clone(), quotas);
            }
            if attempt <= SYNC_VRAM_SPIN_TRIES {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        };
        let alloc_by_device: FastHashMap<DeviceId, usize> = alloc_stats
            .into_iter()
            .map(|(id, st)| (id, st.allocated_bytes))
            .collect();
        let batch = device_usage
            .into_iter()
            .map(|(dev_id, quota_used)| {
                let alloc_used = alloc_by_device.get(&dev_id).copied().unwrap_or(0);
                let shadow_used = shadow_quota.get(&dev_id).copied().unwrap_or(0);
                let unified_used = alloc_used
                    .saturating_sub(shadow_used)
                    .saturating_add(quota_used) as u64;
                (dev_id, TenantId(0), "pool", unified_used)
            })
            .collect();
        (batch, tenant_usage)
    }

    fn record_execute_audit(
        &self,
        session: &SessionContext,
        plan: &LogicalPlan,
        succeeded: bool,
        decision: &str,
    ) -> BoltResult<()> {
        let fail_closed = self.policy_engine.audit_log_ref().is_fail_closed();
        let timestamp_ms = resolve_audit_timestamp_ms(
            self.current_clock_now_ms().map(|(wall, _)| wall),
            fail_closed,
        )?;
        let audit_guard = if let Some(sealer) = &self.audit_sealer {
            sealer.seal_if_due(&self.policy_engine.audit_log())?
        } else {
            None
        };
        let mut tables = Vec::new();
        collect_plan_tables(plan, &mut tables);
        let decisions = [decision];
        let res = self
            .policy_engine
            .audit_log_ref()
            .append_record_ref_discard(AuditRecordRef {
                timestamp_ms,
                query_id: session.query_id,
                tenant_id: session.tenant_id,
                user: session.user.as_str(),
                action: "EXECUTE_PLANNED",
                tables: &tables,
                columns: &[],
                policy_decisions: &decisions,
                sanitized_sql: None,
                succeeded,
            });
        drop(audit_guard);
        match res {
            Err(err) if fail_closed => Err(err),
            _ => Ok(()),
        }
    }

    fn evict_block_cache_if_pressured(&self, dev_id: DeviceId, needed_bytes: usize) -> bool {
        let Some(cache) = &self.block_cache else {
            return false;
        };
        let stats = self.allocator.device_stats(dev_id);
        let projected = stats.allocated_bytes.saturating_add(needed_bytes);
        let wm = Watermark::classify(projected, stats.capacity_bytes);
        if wm == Watermark::Green {
            return false;
        }
        let evicted = cache.evict_l1_for_pressure(needed_bytes);
        if evicted > 0 {
            tracing::debug!(
                device = dev_id.0,
                needed_bytes,
                evicted,
                watermark = ?wm,
                "evicted L1 block cache entries under VRAM pressure"
            );
        }
        true
    }

    fn sync_rdma_metrics(&self) {
        let current_rdma = self.shuffle_transport.rdma_bytes();
        let prev_rdma = self
            .synced_rdma_bytes
            .fetch_max(current_rdma, Ordering::AcqRel);
        if current_rdma > prev_rdma {
            self.metrics.add_ucx_rdma_bytes(current_rdma - prev_rdma);
        }
    }

    /// Sync cumulative spill bytes only for devices registered with this engine (`self.device_ids`)
    /// so sharing a `WatermarkedAllocator` across engines never double-counts foreign devices.
    fn sync_spill_metrics(&self) {
        for (dev_id, stats) in self.allocator.all_device_stats() {
            let current = stats.bytes_spilled;
            if current == 0 {
                continue;
            }
            if let Some(synced) = self.synced_spill_bytes.get(&dev_id) {
                let prev = synced.fetch_max(current, Ordering::AcqRel);
                if current > prev {
                    self.metrics
                        .add_spill_bytes_written(dev_id, SpillTier::Nvme, current - prev);
                }
            }
        }
    }

    fn sync_metrics(&self, tenant: TenantId) {
        self.sync_query_vram_metrics(tenant);
        self.sync_rdma_metrics();
        self.sync_spill_metrics();
    }
}

fn require_fips_spill_encryption(
    fips_enabled: bool,
    mode: LicenseMode,
    allocator: &WatermarkedAllocator,
) -> BoltResult<()> {
    if mode != LicenseMode::NonProductionBsl
        && fips_enabled
        && !allocator.spill_manager().is_encrypted()
    {
        return Err(BoltError::SecurityViolation(
            "FIPS production mode requires encrypted spill storage".to_string(),
        ));
    }
    Ok(())
}

fn check_license_expiry_at(
    license: &LicenseStatus,
    wall_now: u64,
    effective_now: u64,
) -> BoltResult<()> {
    if let Some(issued_at_ms) = license.issued_at_ms {
        if wall_now < issued_at_ms {
            return Err(BoltError::LicenseError(
                "system clock predates license issuance (clock rollback detected)".to_string(),
            ));
        }
    }
    if let Some(expires_at_ms) = license.expires_at_ms {
        if effective_now >= expires_at_ms {
            return Err(BoltError::LicenseError(
                "license certificate has expired".to_string(),
            ));
        }
    }
    Ok(())
}

fn same_crl(a: &LicenseRevocationList, b: &LicenseRevocationList) -> bool {
    std::ptr::eq(a, b)
        || (a.issuer == b.issuer
            && a.issued_at_unix_ms == b.issued_at_unix_ms
            && a.revoked_license_ids == b.revoked_license_ids
            && a.signature_hex == b.signature_hex)
}

fn check_crl_key_hwm(
    hwm: Option<u64>,
    retired_keys: &[Vec<u8>],
    prev_key: Option<&[u8]>,
    new_key: &[u8],
    new_issued_at_ms: u64,
) -> BoltResult<(Option<u64>, Vec<Vec<u8>>)> {
    if let Some(hwm_ms) = hwm {
        if new_issued_at_ms < hwm_ms {
            return Err(BoltError::LicenseError(format!(
                "CRL rollback rejected: issued_at_unix_ms ({new_issued_at_ms}) < high-water mark ({hwm_ms})"
            )));
        }
        if new_issued_at_ms == hwm_ms {
            if retired_keys.iter().any(|k| k.as_slice() == new_key) {
                return Err(BoltError::LicenseError(format!(
                    "CRL rollback rejected: retired signing key at issued_at_unix_ms ({new_issued_at_ms})"
                )));
            }
            let mut next_retired = retired_keys.to_vec();
            if let Some(pk) = prev_key {
                if pk != new_key && !next_retired.iter().any(|k| k.as_slice() == pk) {
                    if next_retired.len() >= MAX_RETIRED_CRL_KEYS {
                        return Err(BoltError::LicenseError(format!(
                            "CRL same-timestamp key rotation limit ({MAX_RETIRED_CRL_KEYS}) exceeded at issued_at_unix_ms ({new_issued_at_ms})"
                        )));
                    }
                    next_retired.push(pk.to_vec());
                }
            }
            return Ok((Some(hwm_ms), next_retired));
        }
    }
    Ok((Some(new_issued_at_ms), Vec::new()))
}

fn validate_crl_monotonicity(
    prev: Option<&LicenseRevocationList>,
    next: &LicenseRevocationList,
    same_key: bool,
) -> BoltResult<()> {
    if let Some(prev) = prev {
        if next.issued_at_unix_ms < prev.issued_at_unix_ms {
            return Err(BoltError::LicenseError(format!(
                "CRL rollback rejected: issued_at_unix_ms ({}) < active CRL issued_at_unix_ms ({})",
                next.issued_at_unix_ms, prev.issued_at_unix_ms
            )));
        }
        if same_key && next.issued_at_unix_ms == prev.issued_at_unix_ms && !same_crl(prev, next) {
            return Err(BoltError::LicenseError(format!(
                "CRL same-timestamp conflict rejected: different CRL at issued_at_unix_ms ({})",
                next.issued_at_unix_ms
            )));
        }
    }
    Ok(())
}

struct BoundedLineageCache {
    entries: FastHashMap<QueryId, (u64, LineageRecoveryCoordinator)>,
    order: VecDeque<(QueryId, u64)>,
    next_gen: u64,
    max_entries: usize,
}

impl BoundedLineageCache {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: FastHashMap::default(),
            order: VecDeque::new(),
            next_gen: 0,
            max_entries: max_entries.max(1),
        }
    }

    fn get(&self, query_id: &QueryId) -> Option<&LineageRecoveryCoordinator> {
        self.entries.get(query_id).map(|(_, coord)| coord)
    }

    fn insert(&mut self, query_id: QueryId, coordinator: LineageRecoveryCoordinator) {
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.entries.insert(query_id, (gen, coordinator));
        self.order.push_back((query_id, gen));
        while self.entries.len() > self.max_entries {
            let Some((oldest_id, oldest_gen)) = self.order.pop_front() else {
                break;
            };
            if self
                .entries
                .get(&oldest_id)
                .is_some_and(|(cur_gen, _)| *cur_gen == oldest_gen)
            {
                self.entries.remove(&oldest_id);
            }
        }
        // Amortized compaction prevents unbounded stale-tag growth under remove/update churn.
        if self.order.len() > self.max_entries.saturating_mul(2) {
            self.order
                .retain(|(id, g)| self.entries.get(id).is_some_and(|(cur, _)| cur == g));
        }
    }

    fn remove(&mut self, query_id: &QueryId) -> Option<LineageRecoveryCoordinator> {
        self.entries.remove(query_id).map(|(_, coord)| coord)
    }
}

fn apply_clock_to_license_status(license: &mut LicenseStatus, clock: BoltResult<(u64, u64)>) {
    match clock {
        Ok((wall_now, effective_now)) => {
            let rolled_back = license.issued_at_ms.is_some_and(|iat| wall_now < iat);
            let expired = license
                .expires_at_ms
                .is_some_and(|exp| effective_now >= exp);
            license.valid = license.valid && !rolled_back && !expired;
            license.license_seconds_remaining =
                seconds_remaining(license.expires_at_ms, effective_now);
        }
        Err(_) => {
            license.valid = false;
            license.license_seconds_remaining = None;
        }
    }
}

fn elapsed_ns_u64(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

fn now_unix_ms() -> BoltResult<u64> {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| BoltError::LicenseError("system clock is prior to UNIX_EPOCH".to_string()))?;
    u64::try_from(dur.as_millis())
        .map_err(|_| BoltError::LicenseError("system clock timestamp overflow".to_string()))
}

fn resolve_audit_timestamp_ms(clock_now: BoltResult<u64>, fail_closed: bool) -> BoltResult<u64> {
    match clock_now {
        Ok(ts) => Ok(ts),
        Err(err) if fail_closed => Err(err),
        Err(err) => {
            tracing::warn!(
                error = %err,
                "audit timestamp falling back to 0 because system clock is unavailable"
            );
            Ok(0)
        }
    }
}

/// Drop-safe RAII guard that evicts a query's profile from [`EnterpriseProfiler`]
/// when the scope exits, preventing profile retention leaks on early returns or panics.
#[must_use = "dropping QueryProfileScope immediately evicts the query profile"]
#[derive(Debug)]
pub struct QueryProfileScope<'a> {
    profiler: &'a EnterpriseProfiler,
    query_id: QueryId,
}

impl QueryProfileScope<'_> {
    pub fn query_id(&self) -> QueryId {
        self.query_id
    }
}

impl Drop for QueryProfileScope<'_> {
    fn drop(&mut self) {
        self.profiler.evict_query(self.query_id);
    }
}

type VramGauge = (DeviceId, TenantId, &'static str, u64);

/// Per-tenant VRAM gauges exported so far, all recorded against the first device.
#[derive(Default)]
struct TenantGauges {
    exported: FastHashSet<TenantId>,
    last_full_sync: Option<Instant>,
}

fn collect_plan_tables(root: &LogicalPlan, out: &mut Vec<String>) {
    let mut stack = vec![root];
    while let Some(plan) = stack.pop() {
        match plan {
            LogicalPlan::TableScan { table, .. } => {
                out.push(table.full_name());
            }
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Projection { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => stack.push(input),
            LogicalPlan::Join { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            LogicalPlan::ExchangeScan { .. } => {}
        }
    }
    out.sort();
    out.dedup();
}

struct AuditSealState {
    pending_checkpoints: VecDeque<String>,
}

struct AuditAppendGuard<'a> {
    state: &'a (Mutex<usize>, Condvar),
}

impl Drop for AuditAppendGuard<'_> {
    fn drop(&mut self) {
        let mut pending = self.state.0.lock();
        *pending = pending.saturating_sub(1);
        self.state.1.notify_all();
    }
}

/// Signs audit checkpoints so that a fail-closed WORM log can evict the sealed entries.
struct AuditSealer {
    kms: Arc<dyn KeyManagementProvider>,
    kek_id: String,
    checkpoint_path: Option<PathBuf>,
    has_pending_checkpoint: AtomicBool,
    pending_appends: (Mutex<usize>, Condvar),
    sealing: Mutex<AuditSealState>,
}

impl AuditSealer {
    fn new(
        kms: Arc<dyn KeyManagementProvider>,
        kek_id: String,
        checkpoint_path: Option<PathBuf>,
    ) -> Self {
        Self {
            kms,
            kek_id,
            checkpoint_path,
            has_pending_checkpoint: AtomicBool::new(false),
            pending_appends: (Mutex::new(0), Condvar::new()),
            sealing: Mutex::new(AuditSealState {
                pending_checkpoints: VecDeque::new(),
            }),
        }
    }

    /// Seals once half of the buffer is unsealed, waiting on the active seal when the buffer is
    /// full or a burst fills the remaining half.
    ///
    /// KMS signing errors are logged as warnings so queries proceed until a fail-closed log fills.
    /// Durable checkpoint persistence errors fail closed immediately with
    /// [`BoltError::SecurityViolation`].
    fn seal_if_due(&self, log: &MerkleAuditLog) -> BoltResult<Option<AuditAppendGuard<'_>>> {
        let capacity = log.capacity();
        if capacity == 0 {
            return Ok(None);
        }
        loop {
            let needs_flush = self.checkpoint_path.is_some()
                && self.has_pending_checkpoint.load(Ordering::Acquire);
            let unsealed = log.unsealed_len();
            let pending_now = *self.pending_appends.0.lock();
            let pressure = unsealed >= capacity || unsealed.saturating_add(pending_now) >= capacity;

            if needs_flush || pressure {
                let mut state = self.sealing.lock();
                self.flush_pending_locked(&mut state)?;
                let unsealed_after = log.unsealed_len();
                let seal_ok = if unsealed_after.saturating_mul(2) >= capacity
                    || (unsealed_after > 0
                        && unsealed_after.saturating_add(*self.pending_appends.0.lock())
                            >= capacity)
                {
                    self.seal_and_persist_locked(log, &mut state)?
                } else {
                    true
                };
                drop(state);

                // Reserve an append slot only once capacity allows, preventing concurrent bursts
                // from racing past sealing into a false `audit log buffer full` denial.
                if !seal_ok {
                    let mut pending = self.pending_appends.0.lock();
                    *pending += 1;
                    return Ok(Some(AuditAppendGuard {
                        state: &self.pending_appends,
                    }));
                }
                let mut pending = self.pending_appends.0.lock();
                if self.checkpoint_path.is_some()
                    && self.has_pending_checkpoint.load(Ordering::Acquire)
                {
                    drop(pending);
                    continue;
                }
                if *pending < capacity && log.unsealed_len().saturating_add(*pending) < capacity {
                    *pending += 1;
                    return Ok(Some(AuditAppendGuard {
                        state: &self.pending_appends,
                    }));
                }
                if *pending > 0 {
                    self.pending_appends.1.wait(&mut pending);
                }
                continue;
            }

            if unsealed.saturating_mul(2) >= capacity {
                if let Some(mut state) = self.sealing.try_lock() {
                    self.flush_pending_locked(&mut state)?;
                    if log.unsealed_len().saturating_mul(2) >= capacity {
                        let _ = self.seal_and_persist_locked(log, &mut state)?;
                    }
                }
            }
            let mut pending = self.pending_appends.0.lock();
            if self.checkpoint_path.is_some() && self.has_pending_checkpoint.load(Ordering::Acquire)
            {
                drop(pending);
                continue;
            }
            if *pending < capacity && log.unsealed_len().saturating_add(*pending) < capacity {
                *pending += 1;
                return Ok(Some(AuditAppendGuard {
                    state: &self.pending_appends,
                }));
            }
        }
    }

    fn flush_pending_locked(&self, state: &mut AuditSealState) -> BoltResult<()> {
        let Some(path) = self.checkpoint_path.as_deref() else {
            return Ok(());
        };
        if state.pending_checkpoints.is_empty() {
            self.has_pending_checkpoint.store(false, Ordering::Release);
            return Ok(());
        }
        match append_checkpoint_lines_synced(path, &state.pending_checkpoints) {
            Ok(()) => {
                state.pending_checkpoints.clear();
                self.has_pending_checkpoint.store(false, Ordering::Release);
                Ok(())
            }
            Err(err) => {
                error!(
                    error = %err,
                    path = %path.display(),
                    pending = state.pending_checkpoints.len(),
                    "failed to durably persist signed audit checkpoint"
                );
                Err(BoltError::SecurityViolation(format!(
                    "failed to persist signed audit checkpoint to {}: {err}",
                    path.display()
                )))
            }
        }
    }

    /// Returns `true` if sealing succeeded (or was not needed), `false` if the KMS call failed.
    fn seal_and_persist_locked(
        &self,
        log: &MerkleAuditLog,
        state: &mut AuditSealState,
    ) -> BoltResult<bool> {
        struct PendingFlagGuard<'a> {
            flag: &'a AtomicBool,
            clear_on_drop: bool,
        }
        impl Drop for PendingFlagGuard<'_> {
            fn drop(&mut self) {
                if self.clear_on_drop {
                    self.flag.store(false, Ordering::Release);
                }
            }
        }
        let mut flag_guard = PendingFlagGuard {
            flag: &self.has_pending_checkpoint,
            clear_on_drop: false,
        };
        // Raise the pending flag before advancing `last_checkpointed_index` so concurrent
        // callers never observe `unsealed_len() == 0` while persistence is still in flight.
        if self.checkpoint_path.is_some() {
            self.has_pending_checkpoint.store(true, Ordering::Release);
            flag_guard.clear_on_drop = state.pending_checkpoints.is_empty();
        }
        match log.seal_checkpoint_before_evict(self.kms.as_ref(), &self.kek_id) {
            Ok(Some((checkpoint, proofs))) => {
                if self.checkpoint_path.is_some() {
                    let line = format_checkpoint_jsonl(&checkpoint, &proofs);
                    state.pending_checkpoints.push_back(line);
                    flag_guard.clear_on_drop = false;
                    self.flush_pending_locked(state)?;
                } else {
                    info!(?checkpoint, "sealed audit log checkpoint");
                }
                Ok(true)
            }
            Ok(None) => Ok(true),
            Err(err) => {
                warn!(
                    error = %err,
                    kek_id = %self.kek_id,
                    unsealed = log.unsealed_len(),
                    capacity = log.capacity(),
                    "sealing the audit log failed; a fail-closed log denies every query once full"
                );
                Ok(false)
            }
        }
    }
}

fn format_checkpoint_jsonl(
    checkpoint: &bolt_security::MerkleCheckpoint,
    proofs: &[bolt_security::MerkleInclusionProof],
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"start_index\":");
    out.push_str(&checkpoint.start_index.to_string());
    out.push_str(",\"end_index\":");
    out.push_str(&checkpoint.end_index.to_string());
    out.push_str(",\"tree_size\":");
    out.push_str(&checkpoint.tree_size.to_string());
    out.push_str(",\"root_hex\":\"");
    push_json_escaped(&mut out, &checkpoint.root_hex);
    out.push_str("\",\"kms_key_id\":\"");
    push_json_escaped(&mut out, &checkpoint.kms_key_id);
    out.push_str("\",\"kms_signature_hex\":\"");
    push_hex(&mut out, &checkpoint.kms_signature);
    out.push_str("\",\"proof_count\":");
    out.push_str(&proofs.len().to_string());
    if let (Some(first), Some(last)) = (proofs.first(), proofs.last()) {
        out.push_str(",\"first_entry_index\":");
        out.push_str(&first.entry_index.to_string());
        out.push_str(",\"last_entry_index\":");
        out.push_str(&last.entry_index.to_string());
        out.push_str(",\"first_leaf_hash_hex\":\"");
        push_json_escaped(&mut out, &first.leaf_hash_hex);
        out.push_str("\",\"last_leaf_hash_hex\":\"");
        push_json_escaped(&mut out, &last.leaf_hash_hex);
        out.push('"');
    }
    out.push('}');
    out
}

fn push_json_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}

fn push_hex(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
}

// shortcut: `libc` is not a dependency; mirrors `craton-operator`'s `O_NOFOLLOW | O_NONBLOCK` constants.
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
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0o400_000 | 0o4_000;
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
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0o100_000 | 0o4_000;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "mips", target_arch = "mips64")
))]
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x80;
#[cfg(all(
    unix,
    any(target_os = "linux", target_os = "android"),
    any(target_arch = "sparc", target_arch = "sparc64")
))]
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x4000;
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
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
#[cfg(all(unix, any(target_os = "solaris", target_os = "illumos")))]
const CHECKPOINT_O_NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x80;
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
compile_error!("Unsupported Unix target for CHECKPOINT_O_NOFOLLOW_NONBLOCK");

#[cfg(windows)]
const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
#[cfg(windows)]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

fn open_checkpoint_write_no_follow(path: &Path, append: bool) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    if append {
        opts.create(true).read(true).append(true);
    } else {
        opts.write(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if append {
            opts.mode(0o600);
        }
        opts.custom_flags(CHECKPOINT_O_NOFOLLOW_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    let file = opts.open(path)?;
    let meta = file.metadata()?;
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing to write audit checkpoints through a reparse point",
            ));
        }
    }
    #[cfg(not(any(unix, windows)))]
    if meta.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing to write audit checkpoints through a symlink",
        ));
    }
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "audit checkpoint target is not a regular file",
        ));
    }
    Ok(file)
}

fn open_checkpoint_append_no_follow(path: &Path) -> std::io::Result<File> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut created = false;
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "refusing to write audit checkpoints through a symlink",
                ));
            }
            if !meta.is_file() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "audit checkpoint path is not a regular file",
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            created = true;
        }
        Err(err) => return Err(err),
    }
    let file = open_checkpoint_write_no_follow(path, true)?;
    #[cfg(unix)]
    if created {
        let dir_to_sync = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::File::open(dir_to_sync)?.sync_all()?;
    }
    #[cfg(not(unix))]
    let _ = created;
    Ok(file)
}

fn append_buf_with_rollback(
    path: &Path,
    file: &mut File,
    orig_len: u64,
    write_fn: impl FnOnce(&mut File) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let res = (|| {
        write_fn(file)?;
        file.flush()?;
        file.sync_all()
    })();
    if res.is_err() {
        if file.set_len(orig_len).is_ok() {
            let _ = file.sync_all();
        } else if let Ok(trunc) = open_checkpoint_write_no_follow(path, false) {
            // Windows append-only handles lack FILE_WRITE_DATA needed for set_len().
            if trunc.set_len(orig_len).is_ok() {
                let _ = trunc.sync_all();
            }
        }
    }
    res
}

fn append_checkpoint_lines_synced(path: &Path, lines: &VecDeque<String>) -> std::io::Result<()> {
    let mut file = open_checkpoint_append_no_follow(path)?;
    let orig_len = file.metadata()?.len();
    let mut buf = Vec::with_capacity(
        lines
            .iter()
            .map(|l| l.len().saturating_add(1))
            .fold(1usize, usize::saturating_add),
    );
    // A torn earlier write must not swallow the next record into its unfinished line.
    if orig_len > 0 {
        let mut last = [0u8; 1];
        file.seek(SeekFrom::End(-1))?;
        file.read_exact(&mut last)?;
        if last != *b"\n" {
            buf.push(b'\n');
        }
    }
    for line in lines {
        buf.extend_from_slice(line.as_bytes());
        buf.push(b'\n');
    }
    file.seek(SeekFrom::End(0))?;
    append_buf_with_rollback(path, &mut file, orig_len, |f| f.write_all(&buf))
}

/// Seqlock-protected atomic mirror of the hot fields checked on every query,
/// avoiding `license.read()` and `Option<String>` clones in `plan_and_authorize` / `execute_planned`.
struct LicenseFastSummary {
    seq: AtomicU64,
    flags: AtomicU8,
    issued_at_ms: AtomicU64,
    expires_at_ms: AtomicU64,
    max_gpus: AtomicU32,
}

impl LicenseFastSummary {
    const FLAG_VALID: u8 = 1;
    const FLAG_HAS_ISSUED: u8 = 2;
    const FLAG_HAS_EXPIRES: u8 = 4;
    const FLAG_HAS_MAX_GPUS: u8 = 8;

    fn pack_flags(status: &LicenseStatus) -> u8 {
        let mut f = 0u8;
        if status.valid {
            f |= Self::FLAG_VALID;
        }
        if status.issued_at_ms.is_some() {
            f |= Self::FLAG_HAS_ISSUED;
        }
        if status.expires_at_ms.is_some() {
            f |= Self::FLAG_HAS_EXPIRES;
        }
        if status.max_gpus.is_some() {
            f |= Self::FLAG_HAS_MAX_GPUS;
        }
        f
    }

    fn from_status(status: &LicenseStatus) -> Self {
        Self {
            seq: AtomicU64::new(0),
            flags: AtomicU8::new(Self::pack_flags(status)),
            issued_at_ms: AtomicU64::new(status.issued_at_ms.unwrap_or(0)),
            expires_at_ms: AtomicU64::new(status.expires_at_ms.unwrap_or(0)),
            max_gpus: AtomicU32::new(status.max_gpus.unwrap_or(0)),
        }
    }

    fn sync_from(&self, status: &LicenseStatus) {
        let s = self.seq.fetch_add(1, Ordering::AcqRel);
        debug_assert!(s % 2 == 0, "LicenseFastSummary writer must be serialized");
        self.flags
            .store(Self::pack_flags(status), Ordering::Relaxed);
        self.issued_at_ms
            .store(status.issued_at_ms.unwrap_or(0), Ordering::Relaxed);
        self.expires_at_ms
            .store(status.expires_at_ms.unwrap_or(0), Ordering::Relaxed);
        self.max_gpus
            .store(status.max_gpus.unwrap_or(0), Ordering::Relaxed);
        self.seq.fetch_add(1, Ordering::Release);
    }

    fn snapshot(&self) -> (bool, Option<u64>, Option<u64>, Option<u32>) {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let flags = self.flags.load(Ordering::Relaxed);
            let issued = self.issued_at_ms.load(Ordering::Relaxed);
            let expires = self.expires_at_ms.load(Ordering::Relaxed);
            let max_gpus = self.max_gpus.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return (
                    flags & Self::FLAG_VALID != 0,
                    (flags & Self::FLAG_HAS_ISSUED != 0).then_some(issued),
                    (flags & Self::FLAG_HAS_EXPIRES != 0).then_some(expires),
                    (flags & Self::FLAG_HAS_MAX_GPUS != 0).then_some(max_gpus),
                );
            }
        }
    }
}

struct LicenseState {
    status: LicenseStatus,
    config: RuntimeLicenseConfig,
    crl: Option<Arc<LicenseRevocationList>>,
    crl_tracker: Option<StatefulCrlTracker>,
    crl_high_water_ms: Option<u64>,
    last_crl_key: Option<Vec<u8>>,
    retired_crl_keys: Vec<Vec<u8>>,
}

fn run_stage_on_ctx(
    ctx: &DeviceContext,
    watchdog: &GpuHealthWatchdog,
    stage_id: StageId,
    stream_priority: StreamPriority,
    #[cfg(test)] last_stage_priorities: &Mutex<Vec<(StageId, DeviceId, StreamPriority)>>,
    #[cfg(any(test, feature = "test-support"))] stage_hook: Option<&StageTestHook>,
) -> BoltResult<Result<(), (DeviceId, String)>> {
    let assigned = ctx.device();
    if watchdog.is_cordoned(assigned) {
        return Ok(Err((
            assigned,
            "device cordoned before stage stream creation".to_string(),
        )));
    }
    let stream = ctx.create_stream(stream_priority);
    #[cfg(test)]
    last_stage_priorities
        .lock()
        .push((stage_id, assigned, stream.priority()));
    struct SyncOnDrop<'a> {
        stream: &'a bolt_core_spi::CudaStream,
        armed: bool,
    }
    impl Drop for SyncOnDrop<'_> {
        fn drop(&mut self) {
            if self.armed {
                if let Err(err) = self.stream.synchronize() {
                    warn!(
                        error = %err,
                        stream_id = self.stream.id(),
                        "stage stream synchronize failed in drop"
                    );
                }
            }
        }
    }
    let mut sync_guard = SyncOnDrop {
        stream: &stream,
        armed: true,
    };
    #[cfg(any(test, feature = "test-support"))]
    if let Some(hook) = stage_hook {
        hook(stage_id, assigned)?;
    }
    #[cfg(not(any(test, feature = "test-support")))]
    let _ = stage_id;
    sync_guard.armed = false;
    if let Err(err) = stream.synchronize() {
        return Ok(Err((assigned, err.to_string())));
    }
    if watchdog.is_cordoned(assigned) {
        Ok(Err((
            assigned,
            "device cordoned during stage execution".to_string(),
        )))
    } else {
        Ok(Ok(()))
    }
}

type StageTask = Box<dyn FnOnce() + Send + 'static>;

struct StagePoolState {
    queue: VecDeque<StageTask>,
    shutdown: bool,
}

/// Reusable, panic-safe thread pool for multi-GPU stage dispatch.
struct StageWorkerPool {
    shared: Arc<(Mutex<StagePoolState>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl StageWorkerPool {
    fn new(num_workers: usize) -> BoltResult<Self> {
        let shared = Arc::new((
            Mutex::new(StagePoolState {
                queue: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut threads: Vec<JoinHandle<()>> = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let worker_shared = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("bolt-stage-{worker_idx}"))
                .spawn(move || {
                    let (lock, work_cv) = &*worker_shared;
                    loop {
                        let task = {
                            let mut state = lock.lock();
                            loop {
                                if let Some(task) = state.queue.pop_front() {
                                    break Some(task);
                                }
                                if state.shutdown {
                                    break None;
                                }
                                work_cv.wait(&mut state);
                            }
                        };
                        let Some(task) = task else {
                            break;
                        };
                        task();
                    }
                })
                .map_err(|e| {
                    {
                        let mut state = shared.0.lock();
                        state.shutdown = true;
                        shared.1.notify_all();
                    }
                    for h in threads.drain(..) {
                        let _ = h.join();
                    }
                    BoltError::Internal(format!(
                        "failed to spawn stage worker thread {worker_idx}: {e}"
                    ))
                })?;
            threads.push(handle);
        }
        Ok(Self { shared, threads })
    }

    fn run_all<R, F>(&self, tasks: Vec<F>) -> Vec<std::thread::Result<R>>
    where
        R: Send + 'static,
        F: FnOnce() -> R + Send + 'static,
    {
        let total = tasks.len();
        if total == 0 {
            return Vec::new();
        }
        let slots: Vec<Option<std::thread::Result<R>>> = (0..total).map(|_| None).collect();
        let done = Arc::new((Mutex::new((slots, 0usize)), Condvar::new()));
        {
            let (lock, work_cv) = &*self.shared;
            let mut state = lock.lock();
            for (idx, task) in tasks.into_iter().enumerate() {
                let done = Arc::clone(&done);
                state.queue.push_back(Box::new(move || {
                    let outcome = catch_unwind(AssertUnwindSafe(task));
                    let (res_lock, res_cv) = &*done;
                    let mut guard = res_lock.lock();
                    guard.0[idx] = Some(outcome);
                    guard.1 += 1;
                    if guard.1 == total {
                        res_cv.notify_one();
                    }
                }));
            }
            work_cv.notify_all();
        }
        let (res_lock, res_cv) = &*done;
        let mut guard = res_lock.lock();
        while guard.1 < total {
            res_cv.wait(&mut guard);
        }
        guard
            .0
            .drain(..)
            .map(|slot| slot.unwrap_or_else(|| Err(Box::new("stage worker dropped task"))))
            .collect()
    }
}

impl Drop for StageWorkerPool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.0.lock();
            state.shutdown = true;
            self.shared.1.notify_all();
        }
        for handle in self.threads.drain(..) {
            let _ = handle.join();
        }
    }
}

struct ActiveQueryIdGuard<'a> {
    active_query_ids: &'a Mutex<FastHashMap<QueryId, &'static str>>,
    query_id: QueryId,
}

impl Drop for ActiveQueryIdGuard<'_> {
    fn drop(&mut self) {
        self.active_query_ids.lock().remove(&self.query_id);
    }
}

struct InFlightQueryGuard<'a> {
    engine: &'a EnterpriseEngine,
}

impl Drop for InFlightQueryGuard<'_> {
    fn drop(&mut self) {
        if self.engine.in_flight_queries.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.engine.drain_notify.notify_waiters();
        }
    }
}

struct WfqAdmissionGuard<'a> {
    scheduler: &'a WfqScheduler,
    query_id: QueryId,
    admitted: bool,
}

impl Drop for WfqAdmissionGuard<'_> {
    fn drop(&mut self) {
        if self.admitted {
            self.scheduler.release(self.query_id);
        } else {
            self.scheduler.cancel_queued(self.query_id);
        }
    }
}

struct MultiReservationGuard<'a> {
    role_quotas: &'a dyn DeviceAllocatorSpi,
    allocator: &'a dyn DeviceAllocatorSpi,
    spill_manager: &'a SpillManager,
    shadow_quota_vram: &'a Mutex<FastHashMap<DeviceId, usize>>,
    shadow_vram_seq: &'a AtomicU64,
    quota_permits: Vec<ReservationPermit>,
    allocator_permits: Vec<ReservationPermit>,
    spill_reservations: Vec<SpillBudgetReservation>,
    shadow_entries: Vec<(DeviceId, usize)>,
}

impl Drop for MultiReservationGuard<'_> {
    fn drop(&mut self) {
        // Release quota permits and decrement shadow entries together under `shadow_quota_vram`
        // (matching `shadow_quota_vram` -> `role_quotas` lock order) before releasing allocator
        // permits so `sync_vram_metrics` never observes a transient 2x gauge window or undercount.
        if !self.shadow_entries.is_empty() {
            let mut shadow = self.shadow_quota_vram.lock();
            for permit in self.quota_permits.drain(..) {
                self.role_quotas.release_reservation(permit);
            }
            for (dev_id, bytes) in self.shadow_entries.drain(..) {
                if let Some(entry) = shadow.get_mut(&dev_id) {
                    *entry = entry.saturating_sub(bytes);
                    if *entry == 0 {
                        shadow.remove(&dev_id);
                    }
                }
            }
            self.shadow_vram_seq.fetch_add(1, Ordering::Release);
        } else {
            for permit in self.quota_permits.drain(..) {
                self.role_quotas.release_reservation(permit);
            }
        }
        for permit in self.allocator_permits.drain(..) {
            self.allocator.release_reservation(permit);
        }
        for res in self.spill_reservations.drain(..) {
            self.spill_manager.release_spill_budget(res);
        }
    }
}

struct SyncVramOnDrop<'a> {
    engine: &'a EnterpriseEngine,
    tenant: TenantId,
    armed: bool,
}

impl Drop for SyncVramOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.engine.sync_query_vram_metrics(self.tenant);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pg_bolt_enterprise::{encode_tenant_id, RoleQuota};

    fn dummy_lineage(watchdog: &Arc<GpuHealthWatchdog>) -> LineageRecoveryCoordinator {
        LineageRecoveryCoordinator::new(vec![DeviceId(0)], Arc::clone(watchdog))
    }

    #[test]
    fn bounded_lineage_cache_evicts_oldest_and_deduplicates_reinserts() {
        assert_eq!(MAX_COMPLETED_LINEAGE_QUERIES, 4_096);
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut cache = BoundedLineageCache::new(3);
        let live_order = |c: &BoundedLineageCache| -> Vec<QueryId> {
            c.order
                .iter()
                .filter(|(id, g)| c.entries.get(id).is_some_and(|(cur, _)| cur == g))
                .map(|(id, _)| *id)
                .collect()
        };

        cache.insert(QueryId(1), dummy_lineage(&wd));
        cache.insert(QueryId(2), dummy_lineage(&wd));
        cache.insert(QueryId(3), dummy_lineage(&wd));
        assert_eq!(cache.entries.len(), 3);
        assert_eq!(live_order(&cache), vec![QueryId(1), QueryId(2), QueryId(3)]);

        // Re-inserting an existing QueryId moves it to the tail via a new generation tag.
        cache.insert(QueryId(1), dummy_lineage(&wd));
        assert_eq!(cache.entries.len(), 3);
        assert_eq!(live_order(&cache), vec![QueryId(2), QueryId(3), QueryId(1)]);

        // Exceeding the cap lazily skips stale (1, gen0) and evicts QueryId(2), not QueryId(1).
        cache.insert(QueryId(4), dummy_lineage(&wd));
        assert!(cache.get(&QueryId(2)).is_none());
        assert!(cache.get(&QueryId(1)).is_some());
        assert!(cache.get(&QueryId(3)).is_some());
        assert!(cache.get(&QueryId(4)).is_some());
        assert_eq!(cache.entries.len(), 3);
        assert_eq!(live_order(&cache), vec![QueryId(3), QueryId(1), QueryId(4)]);

        // Explicit removal + re-insert leaves a stale tag that must not evict the new entry.
        assert!(cache.remove(&QueryId(99)).is_none());
        assert!(cache.remove(&QueryId(3)).is_some());
        assert_eq!(cache.entries.len(), 2);
        cache.insert(QueryId(3), dummy_lineage(&wd));
        assert_eq!(live_order(&cache), vec![QueryId(1), QueryId(4), QueryId(3)]);
        cache.insert(QueryId(5), dummy_lineage(&wd));
        assert!(cache.get(&QueryId(1)).is_none());
        assert!(cache.get(&QueryId(3)).is_some());
        assert_eq!(live_order(&cache), vec![QueryId(4), QueryId(3), QueryId(5)]);

        // Repeated updates keep the queue bounded via amortized compaction.
        for _ in 0..20 {
            cache.insert(QueryId(5), dummy_lineage(&wd));
        }
        assert!(
            cache.order.len() <= cache.max_entries * 2,
            "stale queue entries must stay bounded, len={}",
            cache.order.len()
        );
        assert_eq!(live_order(&cache), vec![QueryId(4), QueryId(3), QueryId(5)]);
    }

    #[test]
    fn sync_vram_metrics_zeros_gauges_for_removed_tenants() {
        let quotas = Arc::new(RoleQuotaCatalog::new());
        let active_tenant = encode_tenant_id(10, 1);
        let removed_tenant = encode_tenant_id(20, 2);
        quotas.upsert_quota(RoleQuota {
            role_oid: 10,
            database_oid: 1,
            max_cache_vram_bytes: 64 * 1024,
            max_query_scratch_vram_bytes: 64 * 1024,
            priority: StreamPriority::Normal,
        });

        let engine = EnterpriseEngine::builder()
            .with_devices(vec![
                DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90"),
                DeviceContext::new(DeviceId(1), 64 * 1024, "sm_90"),
            ])
            .with_role_quotas(Arc::clone(&quotas))
            .build()
            .expect("engine build");

        let active_alloc = quotas
            .allocate(DeviceId(0), 2048, 64, active_tenant)
            .expect("active tenant alloc");

        // Simulate a previously exported tenant gauge that is no longer present in RoleQuotaCatalog.
        engine.tenant_gauges.lock().exported.insert(removed_tenant);
        engine
            .metrics
            .set_vram_allocated_batch(&[(DeviceId(0), removed_tenant, "pool", 8192)]);

        engine.sync_vram_metrics();
        let prom = engine.metrics().render_prometheus();
        assert!(
            prom.contains(&format!(
                "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 2048",
                active_tenant.0
            )),
            "active tenant gauge must remain live, got:\n{prom}"
        );
        assert!(
            prom.contains(&format!(
                "{{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"{}\",tier=\"pool\"}} 0",
                removed_tenant.0
            )),
            "removed tenant gauge must reset to 0, got:\n{prom}"
        );

        let gauges = engine.tenant_gauges.lock();
        assert!(gauges.exported.contains(&active_tenant));
        assert!(!gauges.exported.contains(&removed_tenant));
        drop(gauges);

        quotas.release_allocation(active_alloc);
    }

    #[test]
    fn forged_crl_rejected_without_acquiring_license_write_lock() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };
        use std::sync::mpsc;
        use std::time::Duration;

        let seed_a = [0x70u8; 32];
        let key_a = derive_license_verifying_key(&seed_a).unwrap().to_vec();
        let seed_b = [0x71u8; 32];
        let key_b = derive_license_verifying_key(&seed_b).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let state_dir = tempfile::tempdir().expect("tempdir");
        let state_path = state_dir.path().join("crl-state.json");

        let cert_a = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-70-a".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "a".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed_a,
        )
        .expect("sign cert_a");
        let cert_b = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-70-b".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "b".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed_b,
        )
        .expect("sign cert_b");
        let valid_crl_a = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca-a".to_string(),
                issued_at_unix_ms: now - 1_000,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed_a,
        )
        .expect("sign valid crl_a");
        let mut forged_crl_a = valid_crl_a.clone();
        forged_crl_a
            .revoked_license_ids
            .push("tampered".to_string());

        let engine = Arc::new(
            EnterpriseEngine::builder()
                .with_license(RuntimeLicenseConfig::commercial(cert_a, key_a, 1))
                .with_license_crl(valid_crl_a)
                .with_crl_state_path(&state_path)
                .with_clock_ms(now)
                .build()
                .expect("engine build"),
        );

        // Hold `license.read()` to prove forged CRLs never block on `license.write()`.
        let read_guard = engine.license.read();

        let (tx1, rx1) = mpsc::channel();
        let eng1 = Arc::clone(&engine);
        let bad1 = forged_crl_a.clone();
        std::thread::spawn(move || {
            let _ = tx1.send(eng1.reload_license_crl(bad1));
        });
        let err1 = rx1
            .recv_timeout(Duration::from_secs(2))
            .expect("reload_license_crl must reject forged CRL without waiting for write lock")
            .expect_err("forged CRL must fail");
        assert!(matches!(err1, BoltError::LicenseError(_)));

        let (tx2, rx2) = mpsc::channel();
        let eng2 = Arc::clone(&engine);
        let bad2 = forged_crl_a;
        let cfg_b = RuntimeLicenseConfig::commercial(cert_b.clone(), key_b.clone(), 1);
        std::thread::spawn(move || {
            let _ = tx2.send(eng2.reload_license_with_crl(cfg_b, bad2));
        });
        let err2 = rx2
            .recv_timeout(Duration::from_secs(2))
            .expect("reload_license_with_crl must reject forged CRL without waiting for write lock")
            .expect_err("forged CRL must fail");
        assert!(matches!(err2, BoltError::LicenseError(_)));

        drop(read_guard);
        assert_eq!(
            engine.license_status().license_id.as_deref(),
            Some("lic-70-a")
        );
        assert!(engine.license_status().valid);

        // Rotate to key B with a valid CRL signed by key B; old-key CRL must now fail.
        let valid_crl_b = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca-b".to_string(),
                issued_at_unix_ms: now,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed_b,
        )
        .expect("sign valid crl_b");
        let rotated = engine
            .reload_license_with_crl(
                RuntimeLicenseConfig::commercial(cert_b, key_b, 1),
                valid_crl_b,
            )
            .expect("rotate to key B");
        assert_eq!(rotated.license_id.as_deref(), Some("lic-70-b"));

        let stale_key_crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca-a".to_string(),
                issued_at_unix_ms: now,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed_a,
        )
        .expect("sign stale key crl");
        assert!(matches!(
            engine.reload_license_crl(stale_key_crl),
            Err(BoltError::LicenseError(_))
        ));
        assert!(engine.license_status().valid);
    }

    #[test]
    fn sync_vram_metrics_never_double_counts_shadow_quota_vram() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let cap = 64 * 1024;
        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant = encode_tenant_id(71, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 71,
            database_oid: 1,
            max_cache_vram_bytes: cap,
            max_query_scratch_vram_bytes: cap,
            priority: StreamPriority::Normal,
        });
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = Arc::new(
            EnterpriseEngine::builder()
                .with_devices(vec![DeviceContext::new(DeviceId(0), cap, "sm_90")])
                .with_role_quotas(quotas)
                .with_policy_engine(policy)
                .build()
                .expect("engine build"),
        );
        let session = SessionContext {
            query_id: QueryId(7100),
            tenant_id: tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: cap as u64,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");
        let max_expected = planned
            .estimated_vram_bytes
            .max(DEFAULT_STAGE_SCRATCH_BYTES) as u64;

        let stop = Arc::new(AtomicBool::new(false));
        let eng_exec = Arc::clone(&engine);
        let stop_exec = Arc::clone(&stop);
        let exec_handle = std::thread::spawn(move || {
            for iter in 0..400u64 {
                let mut s = session.clone();
                s.query_id = QueryId(7100 + iter);
                eng_exec
                    .execute_planned(&s, &planned)
                    .expect("execute_planned");
            }
            stop_exec.store(true, Ordering::Release);
        });

        let prefix =
            "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} ";
        let mut max_seen = 0u64;
        while !stop.load(Ordering::Acquire) {
            engine.sync_vram_metrics();
            let prom = engine.metrics().render_prometheus();
            for line in prom.lines() {
                if let Some(rest) = line.strip_prefix(prefix) {
                    if let Ok(val) = rest.trim().parse::<u64>() {
                        max_seen = max_seen.max(val);
                    }
                }
            }
        }
        exec_handle.join().expect("exec thread panicked");

        assert!(
            max_seen <= max_expected,
            "sync_vram_metrics double-counted shadow quota VRAM: max_seen={max_seen}, expected<={max_expected}"
        );
    }

    #[test]
    fn plan_and_authorize_rejects_duplicate_concurrent_query_id_and_cleans_up() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(policy)
            .build()
            .expect("engine build");
        let session = SessionContext {
            query_id: QueryId(9700),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };

        let planning_guard = EnterpriseEngine::acquire_query_id(
            &engine.in_flight_query_ids,
            session.query_id,
            "planning",
        )
        .expect("acquire planning guard");
        let err = engine
            .plan_and_authorize(&session, plan.clone(), &cluster)
            .expect_err("duplicate concurrent QueryId in plan_and_authorize must fail");
        assert!(
            matches!(err, BoltError::Conflict(ref msg) if msg.contains("already planning")),
            "expected Conflict(already planning), got {err:?}"
        );

        drop(planning_guard);
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan_and_authorize succeeds once concurrent planner finishes");
        assert!(engine.in_flight_query_ids.lock().is_empty());
        engine
            .execute_planned(&session, &planned)
            .expect("execute_planned with same QueryId succeeds after planning");
    }

    #[test]
    fn execute_planned_cordons_sibling_hw_fault_when_other_thread_returns_err() {
        use bolt_core_spi::{DeviceBackend, NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        #[derive(Debug)]
        struct FailDev1SyncBackend;

        impl DeviceBackend for FailDev1SyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if device == DeviceId(1) {
                    return Err(BoltError::HardwareFault {
                        device: device.0,
                        message: "simulated sibling Xid 79".to_string(),
                    });
                }
                Ok(())
            }
        }

        let backend = Arc::new(FailDev1SyncBackend);
        let devices = vec![
            DeviceContext::with_backend(DeviceId(0), 64 * 1024, "sm_90", backend.clone()),
            DeviceContext::with_backend(DeviceId(1), 64 * 1024, "sm_90", backend),
        ];
        let wd = Arc::new(GpuHealthWatchdog::new());
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(devices)
            .with_watchdog(Arc::clone(&wd))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let session = SessionContext {
            query_id: QueryId(9801),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");

        // GPU 0 returns a fatal BoltError while GPU 1 fails stream sync with HardwareFault.
        engine.set_stage_hook_for_test(Some(Arc::new(|_stage, dev| {
            if dev == DeviceId(0) {
                Err(BoltError::InvalidArgument(
                    "hook abort on gpu 0".to_string(),
                ))
            } else {
                Ok(())
            }
        })));

        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("fatal stage hook error must propagate");
        assert!(matches!(err, BoltError::InvalidArgument(_)));
        assert!(
            wd.is_cordoned(DeviceId(1)),
            "sibling GPU 1 HardwareFault must still be cordoned even when GPU 0 returns Err"
        );
    }

    #[test]
    fn execute_planned_retries_failed_partition_after_concurrent_cordon_and_runs_mid_stage_uncordon(
    ) {
        use bolt_core_spi::{DeviceBackend, Expr, NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        #[derive(Debug)]
        struct CordonOnFailBackend {
            watchdog: Arc<GpuHealthWatchdog>,
            fail_dev0_and_cordon: AtomicBool,
            uncordon_dev0_on_dev1: AtomicBool,
        }

        impl DeviceBackend for CordonOnFailBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                if device == DeviceId(0) && self.fail_dev0_and_cordon.swap(false, Ordering::AcqRel)
                {
                    self.watchdog
                        .cordon(DeviceId(0), "external watchdog Xid 79");
                    return Err(BoltError::HardwareFault {
                        device: 0,
                        message: "gpu 0 hardware fault".to_string(),
                    });
                }
                if device == DeviceId(1) && self.uncordon_dev0_on_dev1.swap(false, Ordering::AcqRel)
                {
                    self.watchdog.uncordon(DeviceId(0));
                }
                Ok(())
            }
        }

        let scan_plan = || LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let agg_plan = || LogicalPlan::Aggregate {
            group_by: vec![Expr::Column("region".to_string())],
            aggr_exprs: vec![Expr::AggCall {
                func: "SUM".to_string(),
                arg: Box::new(Expr::Column("amount".to_string())),
            }],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("orders"),
                projection: Some(vec!["region".into(), "amount".into()]),
                snapshot: None,
                branch: None,
            }),
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };

        // Case 1: GPU 0 fails and is concurrently cordoned before execute_stage_with_recovery.
        // GPU 1 must re-run GPU 0's failed partition (2 calls total, not 1).
        let wd1 = Arc::new(GpuHealthWatchdog::new());
        let backend1 = Arc::new(CordonOnFailBackend {
            watchdog: Arc::clone(&wd1),
            fail_dev0_and_cordon: AtomicBool::new(true),
            uncordon_dev0_on_dev1: AtomicBool::new(false),
        });
        let policy1 = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy1
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine1 = EnterpriseEngine::builder()
            .with_devices(vec![
                DeviceContext::with_backend(DeviceId(0), 64 * 1024, "sm_90", backend1.clone()),
                DeviceContext::with_backend(DeviceId(1), 64 * 1024, "sm_90", backend1),
            ])
            .with_watchdog(Arc::clone(&wd1))
            .with_policy_engine(policy1)
            .build()
            .expect("engine1 build");
        let session1 = SessionContext {
            query_id: QueryId(9910),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned1 = engine1
            .plan_and_authorize(&session1, scan_plan(), &cluster)
            .expect("plan1");
        let gpu1_calls = Arc::new(AtomicUsize::new(0));
        let gpu1_log = Arc::clone(&gpu1_calls);
        engine1.set_stage_hook_for_test(Some(Arc::new(move |_stage, dev| {
            if dev == DeviceId(1) {
                gpu1_log.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        })));
        let exec1 = engine1
            .execute_planned(&session1, &planned1)
            .expect("surviving GPU 1 must complete stage after concurrent cordon of GPU 0");
        assert_eq!(exec1.partitions_executed, 2);
        assert_eq!(
            gpu1_calls.load(Ordering::Acquire),
            2,
            "surviving GPU 1 must re-execute failed GPU 0 partition even when GPU 0 was concurrently cordoned"
        );
        assert!(wd1.is_cordoned(DeviceId(0)));

        // Case 2: GPU 0 is reserved on stage 0, cordoned before stage 1, then uncordoned
        // between stage 1's initial dispatch (only GPU 1 ran) and lineage registration.
        // When lineage assigns stage 1 to GPU 0, GPU 0 must actually execute stage 1.
        let wd2 = Arc::new(GpuHealthWatchdog::new());
        let backend2 = Arc::new(CordonOnFailBackend {
            watchdog: Arc::clone(&wd2),
            fail_dev0_and_cordon: AtomicBool::new(false),
            uncordon_dev0_on_dev1: AtomicBool::new(false),
        });
        let policy2 = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy2"));
        policy2
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine2 = EnterpriseEngine::builder()
            .with_devices(vec![
                DeviceContext::with_backend(DeviceId(0), 64 * 1024, "sm_90", backend2.clone()),
                DeviceContext::with_backend(DeviceId(1), 64 * 1024, "sm_90", backend2.clone()),
            ])
            .with_watchdog(Arc::clone(&wd2))
            .with_policy_engine(policy2)
            .build()
            .expect("engine2 build");
        let session2 = SessionContext {
            query_id: QueryId(9911),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned2 = engine2
            .plan_and_authorize(&session2, agg_plan(), &cluster)
            .expect("plan2");
        assert!(planned2.stage_count() >= 2);
        let stage1_gpu0_calls = Arc::new(AtomicUsize::new(0));
        let s1_log = Arc::clone(&stage1_gpu0_calls);
        let wd2_hook = Arc::clone(&wd2);
        let backend2_hook = Arc::clone(&backend2);
        engine2.set_stage_hook_for_test(Some(Arc::new(move |stage_id, dev| {
            if stage_id == StageId(0) && dev == DeviceId(0) {
                wd2_hook.cordon(DeviceId(0), "brief fault before stage 1");
            }
            if stage_id == StageId(1) && dev == DeviceId(1) {
                backend2_hook
                    .uncordon_dev0_on_dev1
                    .store(true, Ordering::Release);
            }
            if stage_id == StageId(1) && dev == DeviceId(0) {
                s1_log.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        })));
        engine2
            .execute_planned(&session2, &planned2)
            .expect("stage 1 must complete after mid-stage uncordon");
        assert_eq!(
            stage1_gpu0_calls.load(Ordering::Acquire),
            1,
            "uncordoned GPU 0 assigned stage 1 by lineage must actually execute stage 1"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_graceful_does_not_lose_wakeup_under_immediate_drain() {
        use std::time::Duration;

        for _ in 0..200 {
            let engine = Arc::new(EnterpriseEngine::builder().build().expect("engine build"));
            let guard = engine
                .enter_in_flight_for_test()
                .expect("acquire in-flight guard");
            let eng_bg = Arc::clone(&engine);
            let handle = tokio::spawn(async move {
                eng_bg.shutdown_graceful().await;
            });
            drop(guard);
            tokio::time::timeout(Duration::from_secs(2), handle)
                .await
                .expect("shutdown_graceful lost in-flight drain wakeup")
                .expect("shutdown task panicked");
            assert_eq!(engine.in_flight_queries(), 0);
        }
    }

    #[test]
    fn reload_license_reloads_persisted_crl_hwm_even_when_key_unchanged() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0x82u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let state_dir = tempfile::tempdir().expect("tempdir");
        let state_path = state_dir.path().join("crl-state.json");

        let make_cert = |id: &str| {
            sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "c".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign cert")
        };

        let engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-82-1"),
                key.clone(),
                1,
            ))
            .with_crl_state_path(&state_path)
            .with_clock_ms(now)
            .build()
            .expect("engine build without initial CRL state");

        // Another instance persists a CRL high-water mark to the shared state path.
        let crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now - 1_000,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl");
        let mut external_tracker = StatefulCrlTracker::with_persistence(
            OfflineLicenseVerifier::new(&key).expect("verifier"),
            &state_path,
        )
        .expect("external tracker");
        external_tracker
            .record_crl(&crl, now, DEFAULT_MAX_CRL_AGE_MS)
            .expect("persist CRL HWM");

        // Same key, guard.crl == None: must reload persisted HWM and reject CRL-less reload.
        let err = engine
            .reload_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-82-2"),
                key,
                1,
            ))
            .expect_err("CRL-less reload must fail once persisted CRL HWM exists");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("persisted CRL high-water state")),
            "expected persisted CRL HWM LicenseError, got {err:?}"
        );
    }

    #[test]
    fn execute_planned_threads_wfq_and_quota_stream_priority_to_stage_streams() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_distributed::ResourcePool;
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let cap = 64 * 1024;
        let quotas = Arc::new(RoleQuotaCatalog::new());
        let quota_tenant = encode_tenant_id(83, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 83,
            database_oid: 1,
            max_cache_vram_bytes: cap,
            max_query_scratch_vram_bytes: cap,
            priority: StreamPriority::Low,
        });
        let wfq = Arc::new(WfqScheduler::new(cap as u64));
        wfq.register_pool(ResourcePool {
            name: "urgent".to_string(),
            vram_fraction: 1.0,
            priority: StreamPriority::High,
            max_concurrency: 4,
            preemptible: false,
        })
        .expect("register urgent pool");
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), cap, "sm_90")])
            .with_role_quotas(quotas)
            .with_wfq_scheduler(wfq)
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: cap as u64,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };

        // 1. WFQ pool High overrides RoleQuota Low.
        let mut attrs = BTreeMap::new();
        attrs.insert("resource_pool".to_string(), "urgent".to_string());
        let s_wfq = SessionContext {
            query_id: QueryId(8301),
            tenant_id: quota_tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: attrs,
            source_ip: None,
        };
        let p_wfq = engine
            .plan_and_authorize(&s_wfq, plan.clone(), &cluster)
            .expect("plan wfq");
        engine.last_stage_priorities.lock().clear();
        engine.execute_planned(&s_wfq, &p_wfq).expect("exec wfq");
        assert_eq!(
            *engine.last_stage_priorities.lock(),
            vec![(StageId(0), DeviceId(0), StreamPriority::High)]
        );

        // 2. RoleQuota Low applies when no WFQ pool matches.
        let s_quota = SessionContext {
            query_id: QueryId(8302),
            tenant_id: quota_tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let p_quota = engine
            .plan_and_authorize(&s_quota, plan.clone(), &cluster)
            .expect("plan quota");
        engine.last_stage_priorities.lock().clear();
        engine
            .execute_planned(&s_quota, &p_quota)
            .expect("exec quota");
        assert_eq!(
            *engine.last_stage_priorities.lock(),
            vec![(StageId(0), DeviceId(0), StreamPriority::Low)]
        );

        // 3. Normal fallback when neither WFQ pool nor RoleQuota matches.
        let s_default = SessionContext {
            query_id: QueryId(8303),
            tenant_id: TenantId(9999),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let p_default = engine
            .plan_and_authorize(&s_default, plan, &cluster)
            .expect("plan default");
        engine.last_stage_priorities.lock().clear();
        engine
            .execute_planned(&s_default, &p_default)
            .expect("exec default");
        assert_eq!(
            *engine.last_stage_priorities.lock(),
            vec![(StageId(0), DeviceId(0), StreamPriority::Normal)]
        );
    }

    #[test]
    fn refresh_license_status_clears_seconds_remaining_on_clock_error() {
        let mut status = LicenseStatus {
            mode: LicenseMode::Commercial,
            entitlement: craton_operator::LicenseEntitlement::CommercialSigned,
            valid: true,
            license_id: Some("lic-clock".to_string()),
            max_gpus: Some(4),
            issued_at_ms: Some(1_000),
            expires_at_ms: Some(61_000),
            license_seconds_remaining: Some(60),
        };
        apply_clock_to_license_status(
            &mut status,
            Err(BoltError::LicenseError(
                "system clock is prior to UNIX_EPOCH".to_string(),
            )),
        );
        assert!(!status.valid);
        assert_eq!(status.license_seconds_remaining, None);
    }

    #[test]
    fn execute_planned_clears_prior_completed_lineage_on_early_admission_failure() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let wd = Arc::new(GpuHealthWatchdog::new());
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_watchdog(Arc::clone(&wd))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let session = SessionContext {
            query_id: QueryId(8401),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");
        engine
            .execute_planned(&session, &planned)
            .expect("initial execute succeeds");
        assert!(engine.is_query_lineage_completed(session.query_id));

        // Cordon the only GPU so re-executing the same QueryId fails early at admission.
        wd.cordon(DeviceId(0), "simulated Xid 79");
        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("all-cordoned execute_planned must fail");
        assert!(matches!(err, BoltError::Internal(_)));
        assert!(
            !engine.is_query_lineage_completed(session.query_id),
            "prior completed lineage must be cleared on early admission failure"
        );
        assert!(engine
            .lineage_attempts_for(session.query_id, StageId(0), 0)
            .is_empty());
    }

    #[test]
    fn plan_and_authorize_skips_gpu_scratch_quota_on_host_fallback() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant = encode_tenant_id(85, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 85,
            database_oid: 1,
            max_cache_vram_bytes: 1024,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        let wd = Arc::new(GpuHealthWatchdog::new());
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_watchdog(Arc::clone(&wd))
            .with_role_quotas(quotas)
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let session = SessionContext {
            query_id: QueryId(8501),
            tenant_id: tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };

        // Healthy GPU plan still hits GPU scratch quota OOM.
        let oom = engine
            .plan_and_authorize(&session, plan.clone(), &cluster)
            .expect_err("GPU-backed plan with zero scratch quota must fail with OOM");
        assert!(matches!(oom, BoltError::OutOfMemory { .. }));

        // Cordoning all GPUs falls back to ExecutionTier::Host and skips GPU scratch quota check.
        wd.cordon(DeviceId(0), "simulated Xid 79");
        let host_planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("Host fallback plan must skip GPU scratch quota check");
        assert_eq!(host_planned.execution_tier(), ExecutionTier::Host);
        assert_eq!(host_planned.stage_count(), 0);
    }

    #[test]
    fn reload_license_with_crl_verifies_crl_before_revocation_check() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0x91u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let make_cert = |id: &str| {
            sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "a".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign cert")
        };

        let cert_a = make_cert("lic-91-a");
        let cert_b = make_cert("lic-91-b");
        let engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(cert_a, key.clone(), 1))
            .with_clock_ms(now)
            .build()
            .expect("engine build");

        // Forged CRL listing cert_b must fail signature verification, not echo attacker revocation.
        let forged_crl = LicenseRevocationList {
            issuer: "attacker-ca".to_string(),
            issued_at_unix_ms: now,
            revoked_license_ids: vec![cert_b.license_id.clone()],
            signature_hex: "00".repeat(64),
        };
        let forged_err = engine
            .reload_license_with_crl(
                RuntimeLicenseConfig::commercial(cert_b.clone(), key.clone(), 1),
                forged_crl,
            )
            .expect_err("forged CRL must be rejected");
        assert!(
            matches!(forged_err, BoltError::LicenseError(ref msg) if msg.contains("signature") && !msg.contains("attacker-ca")),
            "expected signature error without echoing unverified CRL fields, got {forged_err:?}"
        );

        // Future-dated valid CRL listing cert_b must fail future-timestamp check, not revocation.
        let future_crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now + 10_000,
                revoked_license_ids: vec![cert_b.license_id.clone()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign future crl");
        let future_err = engine
            .reload_license_with_crl(RuntimeLicenseConfig::commercial(cert_b, key, 1), future_crl)
            .expect_err("future-dated CRL must be rejected");
        assert!(
            matches!(future_err, BoltError::LicenseError(ref msg) if msg.contains("future")),
            "expected future-dated CRL error before revocation check, got {future_err:?}"
        );
        assert_eq!(
            engine.license_status().license_id.as_deref(),
            Some("lic-91-a")
        );
        assert!(engine.license_status().valid);
    }

    #[test]
    fn plan_and_authorize_conflicts_with_concurrent_execute_planned_same_query_id() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;
        use std::sync::mpsc;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = Arc::new(
            EnterpriseEngine::builder()
                .with_policy_engine(policy)
                .build()
                .expect("engine build"),
        );
        let session = SessionContext {
            query_id: QueryId(24001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan.clone(), &cluster)
            .expect("initial plan");

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let release_rx = Arc::new(Mutex::new(release_rx));
        let entered_tx = Mutex::new(Some(entered_tx));
        engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
            if let Some(tx) = entered_tx.lock().take() {
                let _ = tx.send(());
                let _ = release_rx.lock().recv();
            }
            Ok(())
        })));

        let eng_bg = Arc::clone(&engine);
        let sess_bg = session.clone();
        let plan_bg = planned.clone();
        let exec_handle = std::thread::spawn(move || eng_bg.execute_planned(&sess_bg, &plan_bg));

        entered_rx.recv().expect("execute_planned entered stage");
        let conflict = engine.plan_and_authorize(&session, plan.clone(), &cluster);
        release_tx.send(()).expect("release executing query");
        exec_handle
            .join()
            .expect("exec thread panicked")
            .expect("execute_planned succeeds");
        engine.set_stage_hook_for_test(None);

        let err = conflict.expect_err(
            "concurrent plan_and_authorize with executing QueryId must return Conflict",
        );
        assert!(
            matches!(err, BoltError::Conflict(ref msg) if msg.contains("already executing")),
            "expected Conflict(already executing), got {err:?}"
        );

        let replanned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("sequential reuse after execution completes must succeed");
        engine
            .execute_planned(&session, &replanned)
            .expect("sequential execute must succeed");
    }

    #[test]
    fn sync_vram_metrics_completes_under_multi_tenant_churn_without_double_counting() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;
        use std::time::{Duration, Instant};

        let cap = 8 * 1024;
        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant_count = 4u32;
        for role_oid in 1..=tenant_count {
            quotas.upsert_quota(RoleQuota {
                role_oid: 220 + role_oid,
                database_oid: 1,
                max_cache_vram_bytes: cap,
                max_query_scratch_vram_bytes: cap,
                priority: StreamPriority::Normal,
            });
        }
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = Arc::new(
            EnterpriseEngine::builder()
                .with_devices(vec![
                    DeviceContext::new(DeviceId(0), cap, "sm_90"),
                    DeviceContext::new(DeviceId(1), cap, "sm_90"),
                ])
                .with_role_quotas(quotas)
                .with_policy_engine(policy)
                .build()
                .expect("engine build"),
        );
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: cap as u64,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let base_session = SessionContext {
            query_id: QueryId(22000),
            tenant_id: encode_tenant_id(221, 1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&base_session, plan, &cluster)
            .expect("plan");

        let stop = Arc::new(AtomicBool::new(false));
        let mut workers = Vec::new();
        for idx in 0..tenant_count {
            let eng = Arc::clone(&engine);
            let plan = planned.clone();
            let stop = Arc::clone(&stop);
            workers.push(std::thread::spawn(move || {
                let tenant = encode_tenant_id(221 + idx, 1);
                for iter in 0..150u64 {
                    let session = SessionContext {
                        query_id: QueryId(22100 + u64::from(idx) * 1000 + iter),
                        tenant_id: tenant,
                        user: "alice".to_string(),
                        roles: vec!["analyst".to_string()],
                        attributes: BTreeMap::new(),
                        source_ip: None,
                    };
                    let _ = eng.execute_planned(&session, &plan);
                }
                stop.store(true, Ordering::Release);
            }));
        }

        let start = Instant::now();
        let mut sync_calls = 0usize;
        let p0 = "{\"bolt.vram.pool.allocated_bytes\",device=\"0\",tenant=\"0\",tier=\"pool\"} ";
        let p1 = "{\"bolt.vram.pool.allocated_bytes\",device=\"1\",tenant=\"0\",tier=\"pool\"} ";
        let mut max_seen = 0u64;
        while !stop.load(Ordering::Acquire) {
            engine.sync_vram_metrics();
            sync_calls += 1;
            let prom = engine.metrics().render_prometheus();
            for line in prom.lines() {
                let rest = line.strip_prefix(p0).or_else(|| line.strip_prefix(p1));
                if let Some(val) = rest.and_then(|s| s.trim().parse::<u64>().ok()) {
                    max_seen = max_seen.max(val);
                }
            }
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "sync_vram_metrics livelocked under multi-tenant churn after {sync_calls} calls"
            );
        }
        for h in workers {
            h.join().expect("churn worker panicked");
        }
        assert!(sync_calls > 0);
        assert!(
            max_seen <= cap as u64,
            "sync_vram_metrics double-counted VRAM under churn: max_seen={max_seen}, cap={cap}"
        );
    }

    #[test]
    fn stage_worker_pool_survives_task_panic_and_reuses_threads() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![
                DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90"),
                DeviceContext::new(DeviceId(1), 64 * 1024, "sm_90"),
            ])
            .with_policy_engine(policy)
            .build()
            .expect("engine build");
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0), DeviceId(1)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = SessionContext {
            query_id: QueryId(23001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");

        // Record worker thread IDs across two runs with a barrier to verify both threads are reused.
        let run1_threads = Arc::new(Mutex::new(HashSet::new()));
        let t1 = Arc::clone(&run1_threads);
        let b1 = Arc::new(std::sync::Barrier::new(2));
        engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
            t1.lock().insert(std::thread::current().id());
            b1.wait();
            Ok(())
        })));
        engine
            .execute_planned(&session, &planned)
            .expect("first multi-GPU execute");

        // Trigger a panic on GPU 1 and verify it becomes a clean Internal error without poisoning the pool.
        engine.set_stage_hook_for_test(Some(Arc::new(|_stage, dev| {
            if dev == DeviceId(1) {
                panic!("simulated stage hook panic");
            }
            Ok(())
        })));
        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("panicking stage hook must return Internal error");
        assert!(
            matches!(err, BoltError::Internal(ref msg) if msg.contains("panicked")),
            "expected Internal(panicked), got {err:?}"
        );

        let run2_threads = Arc::new(Mutex::new(HashSet::new()));
        let t2 = Arc::clone(&run2_threads);
        let b2 = Arc::new(std::sync::Barrier::new(2));
        engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
            t2.lock().insert(std::thread::current().id());
            b2.wait();
            Ok(())
        })));
        engine
            .execute_planned(&session, &planned)
            .expect("pool must remain healthy after task panic");

        assert_eq!(run1_threads.lock().len(), 2);
        assert_eq!(*run1_threads.lock(), *run2_threads.lock());
    }

    #[test]
    fn audit_sealer_waits_for_slow_kms_instead_of_false_buffer_full() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::{
            AbacPolicy, AuditConfig, KmsProviderKind, PlaintextDek, WrappedDataKey,
        };
        use std::collections::BTreeMap;
        use std::sync::Barrier;

        struct SlowKms {
            delay: Duration,
            calls: AtomicUsize,
        }

        impl KeyManagementProvider for SlowKms {
            fn provider_kind(&self) -> KmsProviderKind {
                KmsProviderKind::CratonHsmPkcs11
            }

            fn generate_data_key(
                &self,
                _key_id: &str,
                _aad: &[u8],
            ) -> BoltResult<(PlaintextDek, WrappedDataKey)> {
                Err(BoltError::Unsupported("unused".to_string()))
            }

            fn decrypt_data_key(
                &self,
                _wrapped: &WrappedDataKey,
                _aad: &[u8],
            ) -> BoltResult<PlaintextDek> {
                Err(BoltError::Unsupported("unused".to_string()))
            }

            fn sign_audit_root(&self, _kek_id: &str, root: &str) -> BoltResult<Vec<u8>> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(self.delay);
                Ok(root.as_bytes().to_vec())
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("audit.ndjson");
        let capacity = 8usize;
        let log = Arc::new(
            MerkleAuditLog::new(
                [9u8; 32],
                AuditConfig {
                    max_buffered_entries: capacity,
                    fail_closed: true,
                    worm_path: Some(worm_path),
                    sql_dialect: None,
                },
            )
            .expect("audit log"),
        );
        let policy = Arc::new(UnifiedPolicyEngine::new(Arc::clone(&log)));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let kms = Arc::new(SlowKms {
            delay: Duration::from_millis(80),
            calls: AtomicUsize::new(0),
        });
        let engine = Arc::new(
            EnterpriseEngine::builder()
                .with_policy_engine(policy)
                .with_audit_checkpoints(Arc::clone(&kms) as Arc<dyn KeyManagementProvider>, "kek")
                .build()
                .expect("engine build"),
        );
        let cluster = Arc::new(ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        });
        let scan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let make_session = |qid: u64| SessionContext {
            query_id: QueryId(qid),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };

        // Pre-fill half the buffer so the next burst triggers slow KMS sealing.
        for i in 0..(capacity / 2) {
            engine
                .plan_and_authorize(&make_session(50_000 + i as u64), scan.clone(), &cluster)
                .expect("prefill plan");
        }
        // Start a slow seal on a background thread while the burst fills the remaining half and overflows it.
        let sealer_log = Arc::clone(&log);
        let sealer_eng = Arc::clone(&engine);
        let sealing_handle = std::thread::spawn(move || {
            if let Some(sealer) = &sealer_eng.audit_sealer {
                let _ = sealer.seal_if_due(&sealer_log);
            }
        });
        while kms.calls.load(Ordering::SeqCst) == 0 {
            std::thread::yield_now();
        }

        let burst_threads = capacity + 2;
        let barrier = Arc::new(Barrier::new(burst_threads));
        let handles: Vec<_> = (0..burst_threads)
            .map(|idx| {
                let eng = Arc::clone(&engine);
                let cluster = Arc::clone(&cluster);
                let plan = scan.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    eng.plan_and_authorize(&make_session(51_000 + idx as u64), plan, &cluster)
                })
            })
            .collect();
        sealing_handle.join().expect("sealing thread panicked");
        let mut failures = Vec::new();
        for (idx, h) in handles.into_iter().enumerate() {
            if let Err(err) = h.join().expect("burst thread panicked") {
                failures.push((idx, err));
            }
        }
        assert!(
            failures.is_empty(),
            "burst threads must wait for slow KMS seal instead of failing with buffer full: {failures:?}"
        );
    }

    #[test]
    fn execute_planned_reuse_under_new_query_id_emits_audit_record() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(Arc::clone(&policy))
            .build()
            .expect("engine build");
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let s1 = SessionContext {
            query_id: QueryId(60_001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&s1, plan, &cluster)
            .expect("plan");
        assert_eq!(policy.audit_log().len(), 1);

        let mut s2 = s1.clone();
        s2.query_id = QueryId(60_002);
        engine
            .execute_planned(&s2, &planned)
            .expect("execute reused plan");
        assert_eq!(
            policy.audit_log().len(),
            2,
            "reusing PlannedQuery under a new QueryId must emit an audit record"
        );
        let entries = policy.audit_log().entries();
        assert!(
            entries[1].payload_json.contains("60002"),
            "audit record must reference reused QueryId 60002, got {}",
            entries[1].payload_json
        );
        policy
            .audit_log()
            .verify_chain()
            .expect("audit chain must remain valid");
    }

    #[test]
    fn stale_crl_older_than_default_max_age_rejected_at_boot_and_reload() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0xA1u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let thirty_days_ms = 30u64 * 24 * 60 * 60 * 1000;
        let cert = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-stale-crl".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "a".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign cert");
        let stale_crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now - thirty_days_ms - 1,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign stale crl");

        let boot_err = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                cert.clone(),
                key.clone(),
                1,
            ))
            .with_license_crl(stale_crl.clone())
            .with_clock_ms(now)
            .build()
            .expect_err("stale CRL older than 30 days must be rejected at boot");
        assert!(matches!(boot_err, BoltError::LicenseError(_)));

        let dir = tempfile::tempdir().expect("tempdir");
        let engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                cert.clone(),
                key.clone(),
                1,
            ))
            .with_crl_state_path(dir.path().join("crl.json"))
            .with_clock_ms(now)
            .build()
            .expect("boot without CRL");
        let reload_err = engine
            .reload_license_crl(stale_crl.clone())
            .expect_err("stale CRL older than 30 days must be rejected on reload_license_crl");
        assert!(matches!(reload_err, BoltError::LicenseError(_)));
        let reload_with_err = engine
            .reload_license_with_crl(RuntimeLicenseConfig::commercial(cert, key, 1), stale_crl)
            .expect_err("stale CRL older than 30 days must be rejected on reload_license_with_crl");
        assert!(matches!(reload_with_err, BoltError::LicenseError(_)));
    }

    #[test]
    fn effective_now_used_consistently_on_crl_reload_under_wall_clock_rollback() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0xA2u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let wall_now = now_unix_ms().expect("wall now");
        // Simulate NTP stepping wall clock back 60s behind monotonic boot floor.
        let mono_floor = wall_now + 60_000;
        let cert = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-mono-crl".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "b".repeat(64),
                max_gpus: 4,
                issued_at_ms: wall_now - 10_000,
                expires_at_ms: mono_floor + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign cert");
        let mut engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                cert.clone(),
                key.clone(),
                1,
            ))
            .build()
            .expect("engine build");
        engine.boot_unix_ms = mono_floor;

        // CRL issued between wall_now and effective_now (monotonic floor) must be accepted.
        let crl = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: wall_now + 30_000,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl");
        engine
            .reload_license_crl(crl.clone())
            .expect("reload_license_crl must use effective_now (monotonic floor)");
        engine
            .reload_license_with_crl(RuntimeLicenseConfig::commercial(cert, key, 1), crl)
            .expect("reload_license_with_crl must use effective_now (monotonic floor)");
    }

    #[test]
    fn with_max_crl_age_ms_enforces_custom_freshness_bound() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0xA3u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let cert = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-custom-age".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "c".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign cert");
        let make_crl = |ts: u64| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        let err = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                cert.clone(),
                key.clone(),
                1,
            ))
            .with_license_crl(make_crl(now - 5_001))
            .with_max_crl_age_ms(5_000)
            .with_clock_ms(now)
            .build()
            .expect_err("CRL older than custom max_crl_age_ms must fail");
        assert!(matches!(err, BoltError::LicenseError(_)));

        let engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(cert, key, 1))
            .with_license_crl(make_crl(now))
            .with_max_crl_age_ms(0)
            .with_clock_ms(now)
            .build()
            .expect("max_crl_age_ms=0 must accept exact timestamp match");
        let err_reload = engine
            .reload_license_crl(make_crl(now - 1))
            .expect_err("max_crl_age_ms=0 must reject 1ms-old CRL");
        assert!(matches!(err_reload, BoltError::LicenseError(_)));
    }

    #[test]
    fn audit_checkpoint_path_persists_signed_jsonl_and_fails_closed_on_error() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::{AbacPolicy, AuditConfig, LocalHsmKmsProvider};
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("audit.ndjson");
        let cp_path = dir.path().join("checkpoints.jsonl");
        let kms = Arc::new(LocalHsmKmsProvider::new_craton_hsm(1));
        kms.generate_kek("audit-kek").expect("kek");

        // Setting checkpoint path without KMS fails fast.
        let cfg_err = EnterpriseEngine::builder()
            .with_audit_checkpoint_path(&cp_path)
            .build()
            .expect_err("checkpoint path without KMS must fail");
        assert!(matches!(cfg_err, BoltError::InvalidArgument(_)));

        let capacity = 4usize;
        let log = Arc::new(
            MerkleAuditLog::new(
                [11u8; 32],
                AuditConfig {
                    max_buffered_entries: capacity,
                    fail_closed: true,
                    worm_path: Some(worm_path),
                    sql_dialect: None,
                },
            )
            .expect("audit log"),
        );
        let policy = Arc::new(UnifiedPolicyEngine::new(Arc::clone(&log)));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(policy)
            .with_audit_checkpoints(
                Arc::clone(&kms) as Arc<dyn KeyManagementProvider>,
                "audit-kek",
            )
            .with_audit_checkpoint_path(&cp_path)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let scan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = |qid: u64| SessionContext {
            query_id: QueryId(qid),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };

        for qid in 70_000..70_010u64 {
            engine
                .plan_and_authorize(&session(qid), scan.clone(), &cluster)
                .expect("plan succeeds and persists signed checkpoint");
        }

        let contents = fs::read_to_string(&cp_path).expect("read checkpoint jsonl");
        let lines: Vec<&str> = contents.lines().collect();
        assert!(
            !lines.is_empty(),
            "expected at least one persisted signed checkpoint line"
        );
        for line in lines {
            let val: serde_json::Value =
                serde_json::from_str(line).expect("checkpoint line must be valid JSON");
            assert!(val["tree_size"].as_u64().unwrap() > 0);
            assert!(val["proof_count"].as_u64().unwrap() == val["tree_size"].as_u64().unwrap());
            assert!(!val["kms_signature_hex"].as_str().unwrap().is_empty());
            assert_eq!(val["kms_key_id"].as_str().unwrap(), "audit-kek");
        }

        // Unwritable checkpoint path (points at an existing directory) must fail closed.
        let bad_cp_dir = dir.path().join("cp_is_dir");
        fs::create_dir(&bad_cp_dir).expect("mkdir");
        let bad_log = Arc::new(
            MerkleAuditLog::new(
                [12u8; 32],
                AuditConfig {
                    max_buffered_entries: capacity,
                    fail_closed: true,
                    worm_path: Some(dir.path().join("bad_audit.ndjson")),
                    sql_dialect: None,
                },
            )
            .expect("bad audit log"),
        );
        let bad_policy = Arc::new(UnifiedPolicyEngine::new(Arc::clone(&bad_log)));
        bad_policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let bad_engine = EnterpriseEngine::builder()
            .with_policy_engine(bad_policy)
            .with_audit_checkpoints(kms as Arc<dyn KeyManagementProvider>, "audit-kek")
            .with_audit_checkpoint_path(&bad_cp_dir)
            .build()
            .expect("bad engine build");
        let mut saw_fail_closed = false;
        for qid in 71_000..71_006u64 {
            if let Err(err) = bad_engine.plan_and_authorize(&session(qid), scan.clone(), &cluster) {
                assert!(
                    matches!(err, BoltError::SecurityViolation(ref m) if m.contains("persist signed audit checkpoint")),
                    "expected checkpoint persistence SecurityViolation, got {err:?}"
                );
                saw_fail_closed = true;
                break;
            }
        }
        assert!(
            saw_fail_closed,
            "unwritable checkpoint path must fail closed before eviction"
        );
        // Subsequent call must continue failing closed while pending checkpoint is unpersisted.
        let still_err = bad_engine
            .plan_and_authorize(&session(71_999), scan, &cluster)
            .expect_err("must remain fail-closed until checkpoint is persisted");
        assert!(matches!(still_err, BoltError::SecurityViolation(_)));
    }

    #[test]
    fn audit_sealer_guards_zero_capacity_without_spurious_seal() {
        use bolt_security::AuditConfig;

        struct PanicKms;
        impl KeyManagementProvider for PanicKms {
            fn provider_kind(&self) -> bolt_security::KmsProviderKind {
                bolt_security::KmsProviderKind::CratonHsmPkcs11
            }
            fn generate_data_key(
                &self,
                _key_id: &str,
                _aad: &[u8],
            ) -> BoltResult<(bolt_security::PlaintextDek, bolt_security::WrappedDataKey)>
            {
                unreachable!()
            }
            fn decrypt_data_key(
                &self,
                _wrapped: &bolt_security::WrappedDataKey,
                _aad: &[u8],
            ) -> BoltResult<bolt_security::PlaintextDek> {
                unreachable!()
            }
            fn sign_audit_root(&self, _key_id: &str, _root: &str) -> BoltResult<Vec<u8>> {
                panic!("zero-capacity audit log must never trigger KMS sealing");
            }
        }

        let log = MerkleAuditLog::new(
            [13u8; 32],
            AuditConfig {
                max_buffered_entries: 0,
                fail_closed: false,
                worm_path: None,
                sql_dialect: None,
            },
        )
        .expect("zero-cap non-fail-closed log");
        let sealer = AuditSealer::new(Arc::new(PanicKms), "kek".to_string(), None);
        assert!(sealer.seal_if_due(&log).expect("guard ok").is_none());
    }

    #[test]
    fn reload_license_honors_custom_max_crl_age_ms() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0xA4u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let make_cert = |id: &str| {
            sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "d".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign cert")
        };
        let make_crl = |ts: u64| {
            sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl")
        };

        // Stricter than 30 days: reload_license must reject stale prev_crl after 5s.
        let strict = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-strict-1"),
                key.clone(),
                1,
            ))
            .with_license_crl(make_crl(now - 4_000))
            .with_max_crl_age_ms(5_000)
            .with_clock_ms(now)
            .build()
            .expect("boot with fresh CRL under strict max_crl_age_ms");
        strict.set_clock_ms_for_test(now + 2_000);
        let err = strict
            .reload_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-strict-2"),
                key.clone(),
                1,
            ))
            .expect_err("reload_license must reject prev_crl older than custom max_crl_age_ms");
        assert!(matches!(err, BoltError::LicenseError(ref m) if m.contains("stale")));

        // Air-gapped u64::MAX: reload_license must accept an epoch-0 prev_crl.
        let airgap = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-airgap-1"),
                key.clone(),
                1,
            ))
            .with_license_crl(make_crl(0))
            .with_max_crl_age_ms(u64::MAX)
            .with_clock_ms(now)
            .build()
            .expect("boot with epoch-0 CRL under max_crl_age_ms=u64::MAX");
        let renewed = airgap
            .reload_license(RuntimeLicenseConfig::commercial(
                make_cert("lic-airgap-2"),
                key,
                1,
            ))
            .expect("reload_license must honor max_crl_age_ms=u64::MAX");
        assert_eq!(renewed.license_id.as_deref(), Some("lic-airgap-2"));
    }

    #[test]
    fn audit_sealer_never_oversubscribes_pending_slots_under_burst() {
        use bolt_security::{AuditConfig, KmsProviderKind, PlaintextDek, WrappedDataKey};
        use std::sync::{mpsc, Barrier};

        struct GatedKms {
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release: (Mutex<bool>, Condvar),
        }
        impl KeyManagementProvider for GatedKms {
            fn provider_kind(&self) -> KmsProviderKind {
                KmsProviderKind::CratonHsmPkcs11
            }
            fn generate_data_key(
                &self,
                _key_id: &str,
                _aad: &[u8],
            ) -> BoltResult<(PlaintextDek, WrappedDataKey)> {
                unreachable!()
            }
            fn decrypt_data_key(
                &self,
                _wrapped: &WrappedDataKey,
                _aad: &[u8],
            ) -> BoltResult<PlaintextDek> {
                unreachable!()
            }
            fn sign_audit_root(&self, _kek_id: &str, root: &str) -> BoltResult<Vec<u8>> {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                let mut open = self.release.0.lock();
                while !*open {
                    self.release.1.wait(&mut open);
                }
                Ok(root.as_bytes().to_vec())
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("burst.ndjson");
        let capacity = 4usize;
        let log = Arc::new(
            MerkleAuditLog::new(
                [14u8; 32],
                AuditConfig {
                    max_buffered_entries: capacity,
                    fail_closed: true,
                    worm_path: Some(worm_path),
                    sql_dialect: None,
                },
            )
            .expect("audit log"),
        );
        // Half full: only 2 unsealed slots remain while the seal is blocked.
        log.append_payload(1, "{}".into()).unwrap();
        log.append_payload(2, "{}".into()).unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let kms = Arc::new(GatedKms {
            entered_tx: Mutex::new(Some(entered_tx)),
            release: (Mutex::new(false), Condvar::new()),
        });
        let sealer = Arc::new(AuditSealer::new(
            Arc::clone(&kms) as Arc<dyn KeyManagementProvider>,
            "kek".to_string(),
            None,
        ));

        let s_bg = Arc::clone(&sealer);
        let l_bg = Arc::clone(&log);
        let seal_thread = std::thread::spawn(move || {
            let guard = s_bg.seal_if_due(&l_bg).expect("bg seal");
            drop(guard);
        });
        entered_rx.recv().expect("bg seal holding sealing lock");

        // Launch 8 threads simultaneously while only 2 slots remain and sealing is blocked.
        let burst = 8usize;
        let barrier = Arc::new(Barrier::new(burst));
        let max_observed = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..burst)
            .map(|i| {
                let sealer = Arc::clone(&sealer);
                let log = Arc::clone(&log);
                let barrier = Arc::clone(&barrier);
                let max_observed = Arc::clone(&max_observed);
                std::thread::spawn(move || {
                    barrier.wait();
                    let guard = sealer.seal_if_due(&log).expect("seal_if_due succeeds");
                    let cur = *sealer.pending_appends.0.lock();
                    max_observed.fetch_max(cur, Ordering::AcqRel);
                    let _ = log
                        .append_payload(10 + i as u64, "{}".into())
                        .expect("reserved slot must never hit buffer full");
                    drop(guard);
                })
            })
            .collect();

        // Give the burst a moment to hit the capacity gate before unblocking KMS.
        std::thread::sleep(Duration::from_millis(40));
        let pending_while_blocked = *sealer.pending_appends.0.lock();
        assert!(
            pending_while_blocked <= capacity - 2,
            "burst bypassed sealing gate while seal was blocked: pending={pending_while_blocked}, allowed={}",
            capacity - 2
        );

        {
            let mut open = kms.release.0.lock();
            *open = true;
            kms.release.1.notify_all();
        }
        seal_thread.join().expect("seal thread panicked");
        for h in handles {
            h.join().expect("burst thread panicked");
        }
        assert!(max_observed.load(Ordering::Acquire) <= capacity);
        assert_eq!(*sealer.pending_appends.0.lock(), 0);
    }

    #[test]
    fn execute_planned_rejects_downgraded_license_max_gpus() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use craton_operator::{
            derive_license_verifying_key, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };
        use std::collections::BTreeMap;

        let seed = [0x91u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let cert_4 = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-4gpu".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "c".repeat(64),
                max_gpus: 4,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign 4-GPU cert");
        let cert_2 = sign_offline_license(
            OfflineLicenseCert {
                license_id: "lic-2gpu".to_string(),
                entitlement: LicenseEntitlement::CommercialSigned,
                customer_id_hash: "c".repeat(64),
                max_gpus: 2,
                issued_at_ms: now - 10_000,
                expires_at_ms: now + 60_000,
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign 2-GPU cert");

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![
                DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90"),
                DeviceContext::new(DeviceId(1), 64 * 1024, "sm_90"),
            ])
            .with_license(RuntimeLicenseConfig::commercial(cert_4, key.clone(), 2))
            .with_clock_ms(now)
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let session = SessionContext {
            query_id: QueryId(9100),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let cluster = ClusterTopology {
            nodes: vec![
                NodeInfo {
                    node_id: "node-0".to_string(),
                    endpoint: "127.0.0.1:50051".to_string(),
                    gpus: vec![DeviceId(0), DeviceId(1)],
                    vram_bytes_per_gpu: 64 * 1024,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                },
                NodeInfo {
                    node_id: "node-1".to_string(),
                    endpoint: "127.0.0.1:50052".to_string(),
                    gpus: vec![DeviceId(0), DeviceId(1)],
                    vram_bytes_per_gpu: 64 * 1024,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                },
            ],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan for 4 GPUs succeeds under 4-GPU license");

        engine
            .reload_license(RuntimeLicenseConfig::commercial(cert_2, key, 2))
            .expect("reload to 2-GPU license succeeds on 2-GPU local engine");

        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("execute_planned must reject 4-GPU plan under 2-GPU license");
        assert!(
            matches!(err, BoltError::LicenseError(_)),
            "expected LicenseError, got {err:?}"
        );
    }

    #[test]
    fn open_checkpoint_append_no_follow_accepts_regular_file_and_rejects_dir_and_reparse_point() {
        let dir = tempfile::tempdir().expect("tempdir");

        // Regular file: create and append succeed.
        let regular = dir.path().join("checkpoints.jsonl");
        let mut f = open_checkpoint_append_no_follow(&regular).expect("open new regular file");
        f.write_all(b"line1\n").expect("write regular file");
        drop(f);
        let mut f = open_checkpoint_append_no_follow(&regular).expect("reopen regular file");
        f.write_all(b"line2\n").expect("append regular file");
        drop(f);
        assert_eq!(
            fs::read_to_string(&regular).expect("read regular file"),
            "line1\nline2\n"
        );

        // Directory is rejected.
        let subdir = dir.path().join("subdir");
        fs::create_dir(&subdir).expect("create subdir");
        assert!(
            open_checkpoint_append_no_follow(&subdir).is_err(),
            "directory must be rejected"
        );

        // Windows reparse point: test junction via `mklink /J` (unprivileged) and file symlink
        // if unprivileged symlink creation is enabled.
        #[cfg(windows)]
        {
            let target_dir = dir.path().join("junction-target");
            fs::create_dir(&target_dir).expect("create junction target");
            let junction = dir.path().join("junction-link");
            if let Ok(status) = std::process::Command::new("cmd")
                .args([
                    "/C",
                    "mklink",
                    "/J",
                    &junction.to_string_lossy(),
                    &target_dir.to_string_lossy(),
                ])
                .output()
            {
                if status.status.success() {
                    assert!(
                        open_checkpoint_append_no_follow(&junction).is_err(),
                        "directory junction (reparse point) must be rejected"
                    );
                }
            }

            let target_file = dir.path().join("symlink-target.jsonl");
            fs::write(&target_file, b"original\n").expect("write target file");
            let file_link = dir.path().join("file-link.jsonl");
            if std::os::windows::fs::symlink_file(&target_file, &file_link).is_ok() {
                assert!(
                    open_checkpoint_append_no_follow(&file_link).is_err(),
                    "file symlink (reparse point) must be rejected"
                );
                assert_eq!(
                    fs::read_to_string(&target_file).expect("read target file"),
                    "original\n"
                );
            }
        }

        #[cfg(unix)]
        {
            let target_file = dir.path().join("symlink-target.jsonl");
            fs::write(&target_file, b"original\n").expect("write target file");
            let file_link = dir.path().join("file-link.jsonl");
            std::os::unix::fs::symlink(&target_file, &file_link).expect("create symlink");
            assert!(
                open_checkpoint_append_no_follow(&file_link).is_err(),
                "file symlink must be rejected"
            );
        }
    }

    #[test]
    fn checkpoint_append_starts_on_a_new_line_after_a_torn_write() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("checkpoints.jsonl");
        fs::write(&path, "{\"a\":1}\n{\"torn\":").expect("seed torn file");
        let lines = |v: &str| VecDeque::from([v.to_string()]);
        append_checkpoint_lines_synced(&path, &lines("{\"b\":2}")).expect("append");
        append_checkpoint_lines_synced(&path, &lines("{\"c\":3}")).expect("append");
        assert_eq!(
            fs::read_to_string(&path).expect("read"),
            "{\"a\":1}\n{\"torn\":\n{\"b\":2}\n{\"c\":3}\n"
        );
    }

    #[test]
    fn denied_execute_and_over_deep_plan_are_audited() {
        use bolt_core_spi::TableIdent;
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(Arc::clone(&policy))
            .build()
            .expect("engine build");
        let cluster = ClusterTopology { nodes: Vec::new() };
        let scan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let alice = SessionContext {
            query_id: QueryId(61_001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&alice, scan.clone(), &cluster)
            .expect("plan");

        let mut mallory = alice.clone();
        mallory.user = "mallory".to_string();
        assert!(matches!(
            engine.execute_planned(&mallory, &planned),
            Err(BoltError::PermissionDenied(_))
        ));
        let entries = policy.audit_log().entries();
        assert_eq!(entries.len(), 2, "a denied execute must be audited");
        assert!(entries[1].payload_json.contains("mallory"));
        assert!(entries[1].payload_json.contains("\"succeeded\":false"));

        let deep =
            (0..=bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH).fold(scan, |input, _| LogicalPlan::Limit {
                count: 1,
                input: Box::new(input),
            });
        assert!(matches!(
            engine.plan_and_authorize(&alice, deep, &cluster),
            Err(BoltError::InvalidArgument(_))
        ));
        let entries = policy.audit_log().entries();
        assert_eq!(entries.len(), 3, "an over-deep plan must be audited");
        assert!(entries[2].payload_json.contains("DENY:plan-depth-exceeded"));
    }

    #[test]
    fn audit_sealer_blocks_concurrent_append_during_checkpoint_persist_failure() {
        use bolt_security::{AuditConfig, KmsProviderKind, PlaintextDek, WrappedDataKey};
        use std::sync::mpsc;

        struct GatedFailOrOkKms {
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release: (Mutex<bool>, Condvar),
            mode: AtomicUsize, // 0 = ok, 1 = err, 2 = panic
        }
        impl KeyManagementProvider for GatedFailOrOkKms {
            fn provider_kind(&self) -> KmsProviderKind {
                KmsProviderKind::CratonHsmPkcs11
            }
            fn generate_data_key(
                &self,
                _key_id: &str,
                _aad: &[u8],
            ) -> BoltResult<(PlaintextDek, WrappedDataKey)> {
                unreachable!()
            }
            fn decrypt_data_key(
                &self,
                _wrapped: &WrappedDataKey,
                _aad: &[u8],
            ) -> BoltResult<PlaintextDek> {
                unreachable!()
            }
            fn sign_audit_root(&self, _kek_id: &str, root: &str) -> BoltResult<Vec<u8>> {
                if let Some(tx) = self.entered_tx.lock().take() {
                    let _ = tx.send(());
                }
                let mut open = self.release.0.lock();
                while !*open {
                    self.release.1.wait(&mut open);
                }
                match self.mode.load(Ordering::Acquire) {
                    1 => Err(BoltError::Internal("kms unavailable".to_string())),
                    2 => panic!("kms panic"),
                    _ => Ok(root.as_bytes().to_vec()),
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let worm_path = dir.path().join("audit.ndjson");
        let bad_cp_dir = dir.path().join("cp_is_dir");
        fs::create_dir(&bad_cp_dir).expect("mkdir");
        let log = Arc::new(
            MerkleAuditLog::new(
                [15u8; 32],
                AuditConfig {
                    max_buffered_entries: 4,
                    fail_closed: true,
                    worm_path: Some(worm_path),
                    sql_dialect: None,
                },
            )
            .expect("audit log"),
        );
        // Half full: triggers the `try_lock()` sealing path without hitting `pressure`.
        log.append_payload(1, "{}".into()).unwrap();
        log.append_payload(2, "{}".into()).unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let kms = Arc::new(GatedFailOrOkKms {
            entered_tx: Mutex::new(Some(entered_tx)),
            release: (Mutex::new(false), Condvar::new()),
            mode: AtomicUsize::new(0),
        });
        let sealer = Arc::new(AuditSealer::new(
            Arc::clone(&kms) as Arc<dyn KeyManagementProvider>,
            "kek".to_string(),
            Some(bad_cp_dir.clone()),
        ));

        let s1 = Arc::clone(&sealer);
        let l1 = Arc::clone(&log);
        let t1 = std::thread::spawn(move || s1.seal_if_due(&l1).map(|g| g.is_some()));
        entered_rx.recv().expect("t1 entered sign_audit_root");

        // Concurrent caller must NOT slip past the in-flight checkpoint seal via try_lock()=None.
        let s2 = Arc::clone(&sealer);
        let l2 = Arc::clone(&log);
        let t2 = std::thread::spawn(move || s2.seal_if_due(&l2).map(|g| g.is_some()));
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            !t2.is_finished(),
            "concurrent caller bypassed in-flight durable checkpoint seal"
        );

        {
            let mut open = kms.release.0.lock();
            *open = true;
            kms.release.1.notify_all();
        }
        assert!(matches!(
            t1.join().expect("t1 join"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(matches!(
            t2.join().expect("t2 join"),
            Err(BoltError::SecurityViolation(_))
        ));
        assert!(sealer.has_pending_checkpoint.load(Ordering::Acquire));

        // When no checkpoint is queued, KMS error or panic must clear has_pending_checkpoint.
        log.append_payload(3, "{}".into()).unwrap();
        log.append_payload(4, "{}".into()).unwrap();
        let kms2 = Arc::new(GatedFailOrOkKms {
            entered_tx: Mutex::new(None),
            release: (Mutex::new(true), Condvar::new()),
            mode: AtomicUsize::new(1),
        });
        let sealer2 = AuditSealer::new(
            Arc::clone(&kms2) as Arc<dyn KeyManagementProvider>,
            "kek".to_string(),
            Some(bad_cp_dir),
        );
        let _ = sealer2
            .seal_if_due(&log)
            .expect("kms err falls back cleanly");
        assert!(!sealer2.has_pending_checkpoint.load(Ordering::Acquire));

        kms2.mode.store(2, Ordering::Release);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = sealer2.seal_if_due(&log);
        }));
        assert!(panic_res.is_err());
        assert!(!sealer2.has_pending_checkpoint.load(Ordering::Acquire));
    }

    #[test]
    fn execute_planned_records_failed_audit_when_execution_fails() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(Arc::clone(&policy))
            .build()
            .expect("engine build");
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = SessionContext {
            query_id: QueryId(70_001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");

        // Cordon the only GPU so execute_planned fails after authorization.
        engine.watchdog().cordon(DeviceId(0), "test fault");
        assert!(engine.execute_planned(&session, &planned).is_err());

        let entries = policy.audit_log().entries();
        let exec_entry = entries
            .iter()
            .rev()
            .find(|e| e.payload_json.contains("EXECUTE_PLANNED"))
            .expect("EXECUTE_PLANNED audit entry");
        let payload: serde_json::Value =
            serde_json::from_str(&exec_entry.payload_json).expect("valid audit json");
        assert_eq!(
            payload["succeeded"].as_bool(),
            Some(false),
            "expected succeeded=false on failed execution, got {payload}"
        );
        assert_eq!(
            payload["policy_decisions"],
            serde_json::json!(["EXECUTE_FAILED"])
        );
    }

    #[test]
    fn host_plan_with_zero_scratch_quota_skips_gpu_execution() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant = encode_tenant_id(901, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 901,
            database_oid: 1,
            max_cache_vram_bytes: 0,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        let wd = Arc::new(GpuHealthWatchdog::new());
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_watchdog(Arc::clone(&wd))
            .with_role_quotas(quotas)
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 0,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = SessionContext {
            query_id: QueryId(90_101),
            tenant_id: tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("Host plan should succeed for zero-scratch-quota tenant");
        assert_eq!(planned.execution_tier(), ExecutionTier::Host);
        assert_eq!(planned.estimated_vram_bytes(), 0);

        wd.cordon(DeviceId(0), "simulated fault");
        let hook_calls = Arc::new(AtomicUsize::new(0));
        let hc = Arc::clone(&hook_calls);
        engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
            hc.fetch_add(1, Ordering::AcqRel);
            Ok(())
        })));
        let exec = engine
            .execute_planned(&session, &planned)
            .expect("Host plan must succeed even with DeviceId(0) cordoned");
        assert_eq!(exec.execution_tier, ExecutionTier::Host);
        assert_eq!(exec.stages_executed, 0);
        assert_eq!(exec.partitions_executed, 0);
        assert_eq!(hook_calls.load(Ordering::Acquire), 0);
    }

    #[test]
    fn execute_planned_rejects_dynamic_zero_scratch_quota_revocation() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant = encode_tenant_id(902, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 902,
            database_oid: 1,
            max_cache_vram_bytes: 0,
            max_query_scratch_vram_bytes: DEFAULT_STAGE_SCRATCH_BYTES,
            priority: StreamPriority::Normal,
        });
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_role_quotas(Arc::clone(&quotas))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = SessionContext {
            query_id: QueryId(90_201),
            tenant_id: tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan with 4096 scratch quota");

        quotas.upsert_quota(RoleQuota {
            role_oid: 902,
            database_oid: 1,
            max_cache_vram_bytes: 0,
            max_query_scratch_vram_bytes: 0,
            priority: StreamPriority::Normal,
        });
        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("dynamic zero quota must reject GPU execution");
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    requested: 1,
                    available: 0,
                    ..
                }
            ),
            "expected OutOfMemory {{ requested: 1, available: 0 }}, got {err:?}"
        );
    }

    #[test]
    fn execute_planned_enforces_spill_budget_on_role_quota_spill() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let spill_dir = tempfile::tempdir().expect("tempdir");
        let spill_mgr = Arc::new(
            SpillManager::new_and_reap(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 0,
                    nvme_dir: spill_dir.path().to_path_buf(),
                    ..SpillConfig::default()
                },
                None,
            )
            .expect("spill manager"),
        );
        let allocator = Arc::new(WatermarkedAllocator::new(64 * 1024, spill_mgr));
        let quotas = Arc::new(RoleQuotaCatalog::new());
        let tenant = encode_tenant_id(903, 1);
        quotas.upsert_quota(RoleQuota {
            role_oid: 903,
            database_oid: 1,
            max_cache_vram_bytes: 0,
            max_query_scratch_vram_bytes: DEFAULT_STAGE_SCRATCH_BYTES,
            priority: StreamPriority::Normal,
        });
        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_allocator(allocator)
            .with_role_quotas(Arc::clone(&quotas))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let session = SessionContext {
            query_id: QueryId(90_301),
            tenant_id: tenant,
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");

        let held = quotas
            .reserve_or_spill(
                DeviceId(0),
                DEFAULT_STAGE_SCRATCH_BYTES,
                &QueryMemoryContext {
                    query_id: QueryId(90_300),
                    tenant_id: tenant,
                    operator_name: "holder".to_string(),
                    spillable: true,
                },
            )
            .expect("hold scratch quota");
        let err = engine
            .execute_planned(&session, &planned)
            .expect_err("role-quota spill must respect SpillManager budget");
        assert!(
            matches!(err, BoltError::OutOfMemory { .. }),
            "expected OutOfMemory, got {err:?}"
        );
        quotas.release_reservation(held);
    }

    #[test]
    fn execute_planned_enforces_fail_closed_audit_backpressure_before_gpu_stages() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::{AbacPolicy, AuditConfig};
        use std::collections::BTreeMap;

        let log = Arc::new(
            MerkleAuditLog::new(
                [0x42u8; 32],
                AuditConfig {
                    max_buffered_entries: 2,
                    fail_closed: true,
                    worm_path: None,
                    sql_dialect: None,
                },
            )
            .expect("audit log"),
        );
        let policy = Arc::new(UnifiedPolicyEngine::new(log));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let s1 = SessionContext {
            query_id: QueryId(90_401),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let s2 = SessionContext {
            query_id: QueryId(90_402),
            ..s1.clone()
        };
        let p1 = engine
            .plan_and_authorize(&s1, plan.clone(), &cluster)
            .expect("plan 1 fills entry 1");
        let _p2 = engine
            .plan_and_authorize(&s2, plan, &cluster)
            .expect("plan 2 fills entry 2");

        let hook_calls = Arc::new(AtomicUsize::new(0));
        let hc = Arc::clone(&hook_calls);
        engine.set_stage_hook_for_test(Some(Arc::new(move |_stage, _dev| {
            hc.fetch_add(1, Ordering::AcqRel);
            Ok(())
        })));

        let err = engine
            .execute_planned(&s1, &p1)
            .expect_err("full fail-closed audit log must reject before GPU stages");
        assert!(
            matches!(err, BoltError::SecurityViolation(_)),
            "expected SecurityViolation, got {err:?}"
        );
        assert_eq!(hook_calls.load(Ordering::Acquire), 0);
        assert!(!engine.is_query_lineage_completed(s1.query_id));
    }

    #[test]
    fn reload_license_checks_persisted_crl_hwm_when_prev_crl_present() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let seed = [0x95u8; 32];
        let key = derive_license_verifying_key(&seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let state_dir = tempfile::tempdir().expect("tempdir");
        let state_path = state_dir.path().join("crl-state.json");

        let make_cert = |id: &str| {
            sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "c".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign cert")
        };

        let cert_1 = make_cert("lic-95-1");
        let cert_2 = make_cert("lic-95-2");
        let crl_t1 = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now - 2_000,
                revoked_license_ids: vec![],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl_t1");
        let crl_t2 = sign_crl(
            LicenseRevocationList {
                issuer: "craton-ca".to_string(),
                issued_at_unix_ms: now - 1_000,
                revoked_license_ids: vec![cert_2.license_id.clone()],
                signature_hex: String::new(),
            },
            &seed,
        )
        .expect("sign crl_t2");

        let engine = EnterpriseEngine::builder()
            .with_license(RuntimeLicenseConfig::commercial(cert_1, key.clone(), 1))
            .with_license_crl(crl_t1)
            .with_crl_state_path(&state_path)
            .with_clock_ms(now)
            .build()
            .expect("engine build with crl_t1");

        // Externally persist crl_t2 (T2 > T1, revoking cert_2) to the shared state file.
        let mut ext_tracker = StatefulCrlTracker::with_persistence(
            OfflineLicenseVerifier::new(&key).expect("verifier"),
            &state_path,
        )
        .expect("external tracker");
        ext_tracker
            .record_crl(&crl_t2, now, DEFAULT_MAX_CRL_AGE_MS)
            .expect("persist crl_t2");

        let err = engine
            .reload_license(RuntimeLicenseConfig::commercial(cert_2, key, 1))
            .expect_err(
                "reload_license must reject stale in-memory prev_crl against persisted HWM",
            );
        assert!(
            matches!(err, BoltError::LicenseError(_)),
            "expected LicenseError, got {err:?}"
        );
    }

    #[test]
    fn reload_license_with_crl_rejects_retired_key_rollback_at_equal_timestamp() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let old_seed = [0xA1u8; 32];
        let new_seed = [0xA2u8; 32];
        let old_key = derive_license_verifying_key(&old_seed).unwrap().to_vec();
        let new_key = derive_license_verifying_key(&new_seed).unwrap().to_vec();
        let now = 1_700_000_000_000u64;
        let ts = now - 1_000;

        let make_pair = |seed: &[u8; 32], key: &[u8], id: &str| {
            let cert = sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "d".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                seed,
            )
            .expect("sign cert");
            let crl = sign_crl(
                LicenseRevocationList {
                    issuer: "craton-ca".to_string(),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![],
                    signature_hex: String::new(),
                },
                seed,
            )
            .expect("sign crl");
            (RuntimeLicenseConfig::commercial(cert, key.to_vec(), 1), crl)
        };

        // Case 1: no crl_state_path.
        let (old_cfg, old_crl) = make_pair(&old_seed, &old_key, "lic-old-1");
        let (new_cfg, new_crl) = make_pair(&new_seed, &new_key, "lic-new-1");
        let engine_mem = EnterpriseEngine::builder()
            .with_license(old_cfg.clone())
            .with_license_crl(old_crl.clone())
            .with_clock_ms(now)
            .build()
            .expect("engine without state path");
        engine_mem
            .reload_license_with_crl(new_cfg, new_crl)
            .expect("rotate to new key at equal timestamp");
        let err = engine_mem
            .reload_license_with_crl(old_cfg, old_crl)
            .expect_err("retired-key rollback must fail without crl_state_path");
        assert!(
            matches!(err, BoltError::LicenseError(_)),
            "expected LicenseError, got {err:?}"
        );

        // Case 2: crl_state_path present.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let path2 = dir2.path().join("crl-state.json");
        let (old_cfg2, old_crl2) = make_pair(&old_seed, &old_key, "lic-old-2");
        let (new_cfg2, new_crl2) = make_pair(&new_seed, &new_key, "lic-new-2");
        let engine_disk = EnterpriseEngine::builder()
            .with_license(old_cfg2.clone())
            .with_license_crl(old_crl2.clone())
            .with_crl_state_path(&path2)
            .with_clock_ms(now)
            .build()
            .expect("engine with state path");
        engine_disk
            .reload_license_with_crl(new_cfg2, new_crl2)
            .expect("rotate to new key at equal timestamp");
        let err2 = engine_disk
            .reload_license_with_crl(old_cfg2, old_crl2)
            .expect_err("retired-key rollback must fail with crl_state_path");
        assert!(
            matches!(err2, BoltError::LicenseError(_)),
            "expected LicenseError, got {err2:?}"
        );

        // Case 3: crl_state_path unlinked after rotation.
        let dir3 = tempfile::tempdir().expect("tempdir3");
        let path3 = dir3.path().join("crl-state.json");
        let (old_cfg3, old_crl3) = make_pair(&old_seed, &old_key, "lic-old-3");
        let (new_cfg3, new_crl3) = make_pair(&new_seed, &new_key, "lic-new-3");
        let engine_unlinked = EnterpriseEngine::builder()
            .with_license(old_cfg3.clone())
            .with_license_crl(old_crl3.clone())
            .with_crl_state_path(&path3)
            .with_clock_ms(now)
            .build()
            .expect("engine with state path to unlink");
        engine_unlinked
            .reload_license_with_crl(new_cfg3, new_crl3)
            .expect("rotate to new key at equal timestamp");
        fs::remove_file(&path3).expect("unlink state file");
        let err3 = engine_unlinked
            .reload_license_with_crl(old_cfg3, old_crl3)
            .expect_err("retired-key rollback must fail even after unlinking crl_state_path");
        assert!(
            matches!(err3, BoltError::LicenseError(_)),
            "expected LicenseError, got {err3:?}"
        );
    }

    #[test]
    fn execute_planned_catches_stage_hook_panic_on_single_gpu_and_failover() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        for (label, device_count, cordon_dev1) in
            [("1-gpu", 1usize, false), ("2-gpu-cordoned", 2, true)]
        {
            let wd = Arc::new(GpuHealthWatchdog::new());
            let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
            policy
                .try_add_abac_policy(
                    AbacPolicy::allow("allow-orders", "orders").with_role("analyst"),
                )
                .expect("valid policy");
            let devices: Vec<Arc<DeviceContext>> = (0..device_count)
                .map(|i| DeviceContext::new(DeviceId(i as u32), 64 * 1024, "sm_90"))
                .collect();
            let gpus: Vec<DeviceId> = (0..device_count).map(|i| DeviceId(i as u32)).collect();
            let engine = EnterpriseEngine::builder()
                .with_devices(devices)
                .with_watchdog(Arc::clone(&wd))
                .with_policy_engine(Arc::clone(&policy))
                .build()
                .expect("engine build");
            let cluster = ClusterTopology {
                nodes: vec![NodeInfo {
                    node_id: "node-0".to_string(),
                    endpoint: "127.0.0.1:50051".to_string(),
                    gpus,
                    vram_bytes_per_gpu: 64 * 1024,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                }],
            };
            let plan = LogicalPlan::TableScan {
                table: TableIdent::new("orders"),
                projection: Some(vec!["id".to_string()]),
                snapshot: None,
                branch: None,
            };
            let session = SessionContext {
                query_id: QueryId(90_500 + device_count as u64),
                tenant_id: TenantId(1),
                user: "alice".to_string(),
                roles: vec!["analyst".to_string()],
                attributes: BTreeMap::new(),
                source_ip: None,
            };
            let planned = engine
                .plan_and_authorize(&session, plan, &cluster)
                .expect("plan");
            if cordon_dev1 {
                wd.cordon(DeviceId(1), "test fault");
            }
            engine.set_stage_hook_for_test(Some(Arc::new(|_stage, _dev| {
                panic!("simulated stage hook panic");
            })));
            let err = engine
                .execute_planned(&session, &planned)
                .expect_err("panicking stage hook must return Err(Internal)");
            assert!(
                matches!(err, BoltError::Internal(_)),
                "{label}: expected Internal error, got {err:?}"
            );
            let entries = policy.audit_log().entries();
            let exec_entry = entries
                .iter()
                .rev()
                .find(|e| e.payload_json.contains("EXECUTE_PLANNED"))
                .expect("EXECUTE_PLANNED audit entry");
            let payload: serde_json::Value =
                serde_json::from_str(&exec_entry.payload_json).expect("valid audit json");
            assert_eq!(
                payload["succeeded"].as_bool(),
                Some(false),
                "{label}: {payload}"
            );
            assert_eq!(
                payload["policy_decisions"],
                serde_json::json!(["EXECUTE_FAILED"]),
                "{label}: {payload}"
            );
        }
    }

    #[test]
    fn execute_planned_syncs_spill_bytes_to_prometheus() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 1024 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .expect("spill manager"),
        );
        let allocator = Arc::new(WatermarkedAllocator::new(8 * 1024, spill));
        allocator.register_device(DeviceId(0), 8 * 1024);

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_allocator(Arc::clone(&allocator))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        // Pre-fill unpinned cache past Green watermark so execute_planned's 4 KiB scratch
        // reservation triggers an out-of-core eviction spill to NVMe.
        let _cache_id = allocator
            .register_cache(DeviceId(0), vec![0xABu8; 5 * 1024])
            .expect("register unpinned cache");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let session = SessionContext {
            query_id: QueryId(91_001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");
        let executed = engine
            .execute_planned(&session, &planned)
            .expect("execute_planned");
        assert_eq!(executed.execution_tier, ExecutionTier::GpuOutOfCore);
        assert!(allocator.device_stats(DeviceId(0)).bytes_spilled >= 5 * 1024);

        let prom = engine.metrics().render_prometheus();
        assert!(
            prom.contains("{\"bolt.spill.bytes_written_total\",device=\"0\",tier=\"nvme\"} 5120"),
            "expected non-zero spill counter in Prometheus output, got:\n{prom}"
        );
    }

    #[test]
    fn builder_caps_role_quotas_to_smaller_custom_allocator_capacity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 1024 * 1024,
                    nvme_dir: dir.path().to_path_buf(),
                    nvme_alignment: 4096,
                },
                None,
            )
            .expect("spill manager"),
        );
        let allocator = Arc::new(WatermarkedAllocator::new(16 * 1024, spill));
        allocator.register_device(DeviceId(0), 16 * 1024);

        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_allocator(allocator)
            .build()
            .expect("engine build");

        assert_eq!(
            engine.role_quotas().device_capacity(DeviceId(0)),
            Some(16 * 1024)
        );
    }

    #[test]
    fn execute_planned_records_true_dag_upstream_edges_and_sorted_audit_tables_for_join() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_security::AbacPolicy;
        use std::collections::BTreeMap;

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-all", "*").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_policy_engine(Arc::clone(&policy))
            .build()
            .expect("engine build");
        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let session = SessionContext {
            query_id: QueryId(91_002),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        // Put "zebra" on the left and "alpha" on the right to verify sorted audit table order.
        let plan = LogicalPlan::Join {
            left: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("zebra"),
                projection: Some(vec!["id".to_string()]),
                snapshot: None,
                branch: None,
            }),
            right: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("alpha"),
                projection: Some(vec!["id".to_string()]),
                snapshot: None,
                branch: None,
            }),
            on_left: "id".to_string(),
            on_right: "id".to_string(),
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan join");
        assert_eq!(planned.stage_count(), 3);

        let executed = engine
            .execute_planned(&session, &planned)
            .expect("execute join");
        assert_eq!(executed.stages_executed, 3);

        let s0 = engine.lineage_attempts_for(session.query_id, StageId(0), 0);
        let s1 = engine.lineage_attempts_for(session.query_id, StageId(1), 0);
        let s2 = engine.lineage_attempts_for(session.query_id, StageId(2), 0);
        assert_eq!(s0.len(), 1);
        assert_eq!(s1.len(), 1);
        assert_eq!(s2.len(), 1);
        assert!(
            s0[0].upstream_shuffle_outputs.is_empty(),
            "stage 0 must have no upstream stages"
        );
        assert!(
            s1[0].upstream_shuffle_outputs.is_empty(),
            "stage 1 must NOT depend on stage 0, got {:?}",
            s1[0].upstream_shuffle_outputs
        );
        assert!(
            s2[0]
                .upstream_shuffle_outputs
                .iter()
                .any(|o| o.contains("s0-")),
            "stage 2 must depend on stage 0, got {:?}",
            s2[0].upstream_shuffle_outputs
        );
        assert!(
            s2[0]
                .upstream_shuffle_outputs
                .iter()
                .any(|o| o.contains("s1-")),
            "stage 2 must depend on stage 1, got {:?}",
            s2[0].upstream_shuffle_outputs
        );

        let entries = policy.audit_log().entries();
        let auth_entry = entries
            .iter()
            .find(|e| e.payload_json.contains("AUTHORIZE_AND_REWRITE"))
            .expect("AUTHORIZE_AND_REWRITE audit entry");
        let exec_entry = entries
            .iter()
            .find(|e| e.payload_json.contains("EXECUTE_PLANNED"))
            .expect("EXECUTE_PLANNED audit entry");
        let auth_json: serde_json::Value =
            serde_json::from_str(&auth_entry.payload_json).expect("auth json");
        let exec_json: serde_json::Value =
            serde_json::from_str(&exec_entry.payload_json).expect("exec json");
        assert_eq!(exec_json["tables"], serde_json::json!(["alpha", "zebra"]));
        assert_eq!(exec_json["tables"], auth_json["tables"]);
    }

    #[test]
    fn execute_planned_evicts_l1_block_cache_under_vram_pressure() {
        use bolt_core_spi::{NodeInfo, TableIdent};
        use bolt_dist_cache::{CacheBlockKey, L1VramCache, L2NvmeCache, RendezvousRouter};
        use bolt_security::AbacPolicy;
        use bytes::Bytes;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir().expect("tempdir");
        let spill = Arc::new(
            SpillManager::new(
                SpillConfig {
                    pinned_host_budget_bytes: 0,
                    nvme_budget_bytes: 1024 * 1024,
                    nvme_dir: dir.path().join("spill"),
                    nvme_alignment: 4096,
                },
                None,
            )
            .expect("spill manager"),
        );
        // 5 KiB capacity so a 4 KiB scratch reservation enters Yellow/Red pressure (>= 75%).
        let allocator = Arc::new(WatermarkedAllocator::new(5 * 1024, spill));
        allocator.register_device(DeviceId(0), 5 * 1024);

        let l1 = Arc::new(L1VramCache::new(64 * 1024));
        let l2 = Arc::new(L2NvmeCache::open(dir.path().join("l2"), 1024 * 1024).expect("l2 cache"));
        let router = Arc::new(RendezvousRouter::new(vec!["node-0".to_string()]));
        let block_cache = Arc::new(DistributedBlockCache::new(
            "node-0",
            Arc::clone(&l1),
            l2,
            router,
            Arc::new(|_| Ok(Bytes::from_static(b"backing"))),
        ));
        for i in 0..4u64 {
            let key = CacheBlockKey::new("s3://bucket/data.parquet", "etag-1", i * 4096, 4096);
            let _ = l1.insert(key, Bytes::from(vec![i as u8; 2048]));
        }
        let used_before = l1.used_bytes();
        assert!(
            used_before >= 4096,
            "expected L1 populated, got {used_before}"
        );

        let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit().expect("policy"));
        policy
            .try_add_abac_policy(AbacPolicy::allow("allow-orders", "orders").with_role("analyst"))
            .expect("valid policy");
        let engine = EnterpriseEngine::builder()
            .with_devices(vec![DeviceContext::new(DeviceId(0), 64 * 1024, "sm_90")])
            .with_allocator(allocator)
            .with_block_cache(Arc::clone(&block_cache))
            .with_policy_engine(policy)
            .build()
            .expect("engine build");

        let cluster = ClusterTopology {
            nodes: vec![NodeInfo {
                node_id: "node-0".to_string(),
                endpoint: "127.0.0.1:50051".to_string(),
                gpus: vec![DeviceId(0)],
                vram_bytes_per_gpu: 64 * 1024,
                rdma_capable: false,
                nvlink_bandwidth_gbps: 0.0,
            }],
        };
        let session = SessionContext {
            query_id: QueryId(91_003),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec!["analyst".to_string()],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: Some(vec!["id".to_string()]),
            snapshot: None,
            branch: None,
        };
        let planned = engine
            .plan_and_authorize(&session, plan, &cluster)
            .expect("plan");
        engine
            .execute_planned(&session, &planned)
            .expect("execute_planned under VRAM pressure");

        assert!(
            l1.used_bytes() < used_before,
            "expected L1 block cache eviction under VRAM pressure: before={used_before}, after={}",
            l1.used_bytes()
        );
    }

    #[test]
    fn downgrade_to_bsl_preserves_last_crl_key_for_same_ts_rotation_rollback_check() {
        use craton_operator::{
            derive_license_verifying_key, sign_crl, sign_offline_license, LicenseEntitlement,
            OfflineLicenseCert,
        };

        let now = 1_700_000_000_000u64;
        let ts = now - 1_000;
        let make = |seed_byte: u8, id: &str| {
            let seed = [seed_byte; 32];
            let key = derive_license_verifying_key(&seed).unwrap().to_vec();
            let cert = sign_offline_license(
                OfflineLicenseCert {
                    license_id: id.to_string(),
                    entitlement: LicenseEntitlement::CommercialSigned,
                    customer_id_hash: "a".repeat(64),
                    max_gpus: 4,
                    issued_at_ms: now - 10_000,
                    expires_at_ms: now + 60_000,
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign cert");
            let crl = sign_crl(
                LicenseRevocationList {
                    issuer: format!("ca-{id}"),
                    issued_at_unix_ms: ts,
                    revoked_license_ids: vec![],
                    signature_hex: String::new(),
                },
                &seed,
            )
            .expect("sign crl");
            (RuntimeLicenseConfig::commercial(cert, key, 1), crl)
        };

        let (cfg_k1, crl_k1) = make(0x31, "lic-k1");
        let (cfg_k2, crl_k2) = make(0x32, "lic-k2");
        let (cfg_k3, crl_k3) = make(0x33, "lic-k3");

        let engine = EnterpriseEngine::builder()
            .with_license(cfg_k1)
            .with_license_crl(crl_k1)
            .with_clock_ms(now)
            .build()
            .expect("engine build");

        // Rotate K1 -> K2 at ts (retires K1), downgrade to BSL, then rotate to K3 at ts.
        engine
            .reload_license_with_crl(cfg_k2.clone(), crl_k2.clone())
            .expect("rotate K1 -> K2");
        engine
            .reload_license_allow_downgrade(RuntimeLicenseConfig::non_production())
            .expect("downgrade to BSL");
        engine
            .reload_license_with_crl(cfg_k3, crl_k3)
            .expect("rotate K2 -> K3 after downgrade");

        // K2 must be retired and rejected if replayed at the same timestamp.
        let err = engine
            .reload_license_with_crl(cfg_k2, crl_k2)
            .expect_err("replaying retired K2 after BSL downgrade and K3 rotation must fail");
        assert!(
            matches!(err, BoltError::LicenseError(ref msg) if msg.contains("retired signing key")),
            "expected retired signing key error, got {err:?}"
        );
        assert_eq!(
            engine.license_status().license_id.as_deref(),
            Some("lic-k3")
        );
    }

    #[test]
    fn resolve_audit_timestamp_enforces_fail_closed_and_record_uses_engine_clock() {
        use bolt_core_spi::TableIdent;
        use bolt_security::AuditConfig;
        use std::collections::BTreeMap;

        let pre_epoch = || {
            Err(BoltError::LicenseError(
                "system clock is prior to UNIX_EPOCH".to_string(),
            ))
        };
        assert_eq!(
            resolve_audit_timestamp_ms(Ok(123_456), true).expect("ok"),
            123_456
        );
        assert_eq!(
            resolve_audit_timestamp_ms(Ok(123_456), false).expect("ok"),
            123_456
        );
        let err = resolve_audit_timestamp_ms(pre_epoch(), true)
            .expect_err("fail-closed audit must propagate pre-epoch clock error");
        assert!(matches!(err, BoltError::LicenseError(ref msg) if msg.contains("UNIX_EPOCH")));
        assert_eq!(
            resolve_audit_timestamp_ms(pre_epoch(), false)
                .expect("fail-open audit must warn and fall back to 0"),
            0
        );

        let fixed_ts = 1_700_000_042_000u64;
        let policy = Arc::new(UnifiedPolicyEngine::new(Arc::new(
            MerkleAuditLog::new([0x55u8; 32], AuditConfig::default()).expect("audit log"),
        )));
        let engine = EnterpriseEngine::builder()
            .with_policy_engine(Arc::clone(&policy))
            .with_clock_ms(fixed_ts)
            .build()
            .expect("engine build");
        let session = SessionContext {
            query_id: QueryId(91_001),
            tenant_id: TenantId(1),
            user: "alice".to_string(),
            roles: vec![],
            attributes: BTreeMap::new(),
            source_ip: None,
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("orders"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        engine
            .record_execute_audit(&session, &plan, true, "EXECUTE")
            .expect("record execute audit");
        let entries = policy.audit_log().entries();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].timestamp_ms, fixed_ts);
    }

    #[test]
    fn append_buf_with_rollback_truncates_partial_write_before_retry() {
        use std::io::ErrorKind;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("checkpoints.jsonl");
        let mut file = open_checkpoint_append_no_follow(&path).expect("open");
        let initial = br#"{"seq":1}"#.as_slice();
        file.write_all(initial).expect("write initial");
        file.write_all(b"\n").expect("write newline");
        file.sync_all().expect("sync initial");
        let orig_len = file.metadata().expect("meta").len();

        let err = append_buf_with_rollback(&path, &mut file, orig_len, |f| {
            f.write_all(br#"{"seq":2,"trun"#)?;
            Err(std::io::Error::new(
                ErrorKind::StorageFull,
                "simulated ENOSPC",
            ))
        })
        .expect_err("mid-write error must propagate");
        assert_eq!(err.kind(), ErrorKind::StorageFull);
        assert_eq!(
            fs::read(&path).expect("read after rollback"),
            b"{\"seq\":1}\n"
        );

        let mut retry_lines = VecDeque::new();
        retry_lines.push_back(r#"{"seq":2}"#.to_string());
        append_checkpoint_lines_synced(&path, &retry_lines).expect("retry succeeds cleanly");
        assert_eq!(
            fs::read_to_string(&path).expect("read after retry"),
            "{\"seq\":1}\n{\"seq\":2}\n"
        );
    }
}
