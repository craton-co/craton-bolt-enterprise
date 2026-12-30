// SPDX-License-Identifier: BUSL-1.1

//! Distributed plan fragmentation into compact serializable [`QueryStage`] DAGs.

use std::collections::BTreeMap;
use std::sync::Arc;

use bolt_core_spi::{
    BinaryOp, BoltError, BoltResult, ClusterTopology, DistributedExecutionPlan, ExecutionTier,
    Expr, LogicalPlan, NodeInfo, PhysicalPlannerSpi, StageId, TableIdent,
};
use serde::{Deserialize, Serialize};

use crate::cbo::{scale_fraction_u64, ColumnStats, DistributedCbo};
use crate::protocol::{validate_node_id, WorkerState};

/// Default upper bound on a single serialized stage fragment payload without its node list (10 KiB).
pub const DEFAULT_MAX_STAGE_PAYLOAD_BYTES: usize = 10 * 1024;
/// Upper bound on JSON wire bytes accepted by `QueryStage::from_json_bytes` / `StageDag::from_json_bytes`.
const MAX_STAGE_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Upper bound on raw JSON `{`/`[` nesting depth before invoking `disable_recursion_limit()`.
/// Easily accommodates `bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH` (128) with externally tagged
/// `LogicalPlan` variants (~2 JSON levels per node) while blocking stack exhaustion on hostile input.
const MAX_JSON_NESTING: usize = 320;

fn validate_json_nesting(bytes: &[u8]) -> BoltResult<()> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &b in bytes {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > MAX_JSON_NESTING {
                    return Err(BoltError::Serialization(format!(
                        "JSON nesting depth exceeds maximum of {MAX_JSON_NESTING}"
                    )));
                }
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    Ok(())
}

fn deserialize_json_checked<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> BoltResult<T> {
    if bytes.len() > MAX_STAGE_JSON_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "serialized JSON payload ({} bytes) exceeds maximum ({MAX_STAGE_JSON_BYTES} bytes)",
            bytes.len()
        )));
    }
    validate_json_nesting(bytes)?;
    let mut de = serde_json::Deserializer::from_slice(bytes);
    de.disable_recursion_limit();
    let value = T::deserialize(&mut de).map_err(|e| BoltError::Serialization(e.to_string()))?;
    de.end()
        .map_err(|e| BoltError::Serialization(e.to_string()))?;
    Ok(value)
}

/// Input side of a [`LogicalPlan::Join`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JoinSide {
    Left,
    Right,
}

/// Exchange boundary inserted between distributed [`QueryStage`] fragments.
///
/// On a stage that reads other stages it says how those inputs arrive. On a leaf scan stage it
/// says where the scan output goes, and always agrees with the consumer stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExchangeKind {
    /// Join stage: every partition gets all rows of the `build` input, and partition `i` of the
    /// other input goes only to partition `i`. Broadcasting both inputs would duplicate matches.
    BroadcastExchange {
        build: JoinSide,
    },
    HashPartitionExchange,
    SingleGatherExchange,
    /// Leaf stage: the build side of a broadcast join, copied to every consumer partition.
    ReplicateExchange,
    /// Leaf stage: the probe side of a broadcast join, partition `i` feeds consumer partition `i`.
    LocalExchange,
}

/// Single executable plan fragment dispatched to one or more worker nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryStage {
    pub stage_id: StageId,
    pub plan: LogicalPlan,
    pub exchange: ExchangeKind,
    /// `target_nodes[i]` runs partition `i`. The planner names every node once; a redispatch after
    /// a worker failure may give one node several partitions.
    pub target_nodes: Vec<String>,
    pub estimated_cost: f64,
}

pub(crate) fn validate_stage(stage: &QueryStage) -> BoltResult<()> {
    if !stage.estimated_cost.is_finite() || stage.estimated_cost.is_sign_negative() {
        return Err(BoltError::InvalidArgument(format!(
            "stage {:?} has invalid estimated_cost ({})",
            stage.stage_id, stage.estimated_cost
        )));
    }
    if stage.target_nodes.is_empty() {
        return Err(BoltError::InvalidArgument(format!(
            "stage {:?} has no target_nodes",
            stage.stage_id
        )));
    }
    for node_id in &stage.target_nodes {
        validate_node_id(node_id)?;
    }
    validate_exchange(stage)?;
    stage.plan.validate_combined_depth()?;
    Ok(())
}

fn validate_unique_targets(stage: &QueryStage) -> BoltResult<()> {
    if stage.target_nodes.len() <= 1 {
        return Ok(());
    }
    let mut seen_nodes = std::collections::HashSet::with_capacity(stage.target_nodes.len());
    for node_id in &stage.target_nodes {
        if !seen_nodes.insert(node_id.as_str()) {
            return Err(BoltError::InvalidArgument(format!(
                "stage {:?} contains duplicate target node_id '{node_id}'",
                stage.stage_id
            )));
        }
    }
    Ok(())
}

fn unwrap_fused_plan(mut plan: &LogicalPlan) -> &LogicalPlan {
    while let LogicalPlan::Filter { input, .. }
    | LogicalPlan::Projection { input, .. }
    | LogicalPlan::Limit { input, .. } = plan
    {
        plan = input;
    }
    plan
}

/// Reject an exchange that has no meaning for the operator the stage runs.
pub(crate) fn validate_exchange(stage: &QueryStage) -> BoltResult<()> {
    let base = unwrap_fused_plan(&stage.plan);
    let valid = match stage.exchange {
        ExchangeKind::BroadcastExchange { .. } => matches!(base, LogicalPlan::Join { .. }),
        ExchangeKind::ReplicateExchange | ExchangeKind::LocalExchange => matches!(
            base,
            LogicalPlan::TableScan { .. } | LogicalPlan::ExchangeScan { .. }
        ),
        ExchangeKind::HashPartitionExchange | ExchangeKind::SingleGatherExchange => true,
    };
    if !valid {
        return Err(BoltError::InvalidArgument(format!(
            "stage {:?} cannot use {:?} for its plan",
            stage.stage_id, stage.exchange
        )));
    }
    Ok(())
}

impl QueryStage {
    /// Serialize this stage fragment to compact JSON for control-plane dispatch.
    pub fn to_json_bytes(&self) -> BoltResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| BoltError::Serialization(e.to_string()))
    }

    /// Deserialize a stage fragment from JSON bytes and validate its fields and plan depth.
    ///
    /// Guards wire size and raw JSON nesting depth iteratively, then disables `serde_json`'s
    /// default 128-level recursion limit so legal plans up to
    /// `bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH` round-trip cleanly before enforcing
    /// [`LogicalPlan::validate_combined_depth`].
    pub fn from_json_bytes(bytes: &[u8]) -> BoltResult<Self> {
        let stage: Self = deserialize_json_checked(bytes)?;
        validate_stage(&stage)?;
        Ok(stage)
    }
}

/// Directed acyclic graph of [`QueryStage`] fragments implementing [`DistributedExecutionPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageDag {
    pub stages: Vec<QueryStage>,
    /// Directed edges `(producer_stage_id, consumer_stage_id)`.
    pub edges: Vec<(StageId, StageId)>,
    pub tier: ExecutionTier,
    pub total_cost: f64,
}

impl StageDag {
    /// Return the final sink stage of the DAG, if any.
    pub fn root_stage(&self) -> Option<&QueryStage> {
        self.stages.last()
    }

    /// Return `true` if any stage references an [`LogicalPlan::ExchangeScan`] stage ID
    /// not present in `self.stages`.
    ///
    /// Wire round-tripping via [`Self::from_json_bytes`] requires a self-contained DAG
    /// (`!self.has_external_exchange_refs()`).
    pub fn has_external_exchange_refs(&self) -> bool {
        let stage_ids: std::collections::HashSet<StageId> =
            self.stages.iter().map(|s| s.stage_id).collect();
        for stage in &self.stages {
            let mut external = false;
            visit_exchange_scan_ids(&stage.plan, |dep_id| {
                if !stage_ids.contains(&dep_id) {
                    external = true;
                }
            });
            if external {
                return true;
            }
        }
        false
    }

    /// Serialize the full stage DAG to compact JSON bytes.
    pub fn to_json_bytes(&self) -> BoltResult<Vec<u8>> {
        serde_json::to_vec(self).map_err(|e| BoltError::Serialization(e.to_string()))
    }

    /// Deserialize a stage DAG from JSON bytes and validate every stage's logical plan depth.
    ///
    /// Wire round-tripping requires a self-contained DAG (`!dag.has_external_exchange_refs()`).
    /// Uses the same wire-size guard, nesting pre-check, and
    /// [`LogicalPlan::validate_combined_depth`] check as [`QueryStage::from_json_bytes`].
    pub fn from_json_bytes(bytes: &[u8]) -> BoltResult<Self> {
        let dag: Self = deserialize_json_checked(bytes)?;
        if dag.stages.is_empty() {
            return Err(BoltError::InvalidArgument(
                "stage DAG must contain at least one stage".into(),
            ));
        }
        if !dag.total_cost.is_finite() || dag.total_cost.is_sign_negative() {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG total_cost is invalid ({})",
                dag.total_cost
            )));
        }
        let mut stage_indices = std::collections::HashMap::with_capacity(dag.stages.len());
        let mut cost_sum = 0.0f64;
        for (idx, stage) in dag.stages.iter().enumerate() {
            validate_stage(stage)?;
            validate_unique_targets(stage)?;
            cost_sum += stage.estimated_cost;
            if stage_indices.insert(stage.stage_id, idx).is_some() {
                return Err(BoltError::InvalidArgument(format!(
                    "stage DAG contains duplicate stage_id {:?}",
                    stage.stage_id
                )));
            }
        }
        if !cost_sum.is_finite() || (dag.total_cost - cost_sum).abs() > 1e-6 * cost_sum.max(1.0) {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG total_cost ({}) does not match sum of stage costs ({cost_sum})",
                dag.total_cost
            )));
        }
        validate_dag_acyclic(&dag.edges, &stage_indices)?;
        validate_exchange_scan_refs(&dag.stages, &dag.edges, &stage_indices)?;
        validate_broadcast_producer_exchanges(&dag.stages, &dag.edges, &stage_indices)?;
        Ok(dag)
    }
}

impl DistributedExecutionPlan for StageDag {
    fn execution_tier(&self) -> ExecutionTier {
        self.tier
    }

    fn stage_count(&self) -> usize {
        self.stages.len()
    }

    fn estimated_cost(&self) -> f64 {
        self.total_cost
    }

    fn describe(&self) -> String {
        format!(
            "StageDag(tier={:?}, stages={}, edges={}, cost={:.6})",
            self.tier,
            self.stages.len(),
            self.edges.len(),
            self.total_cost
        )
    }
}

/// Table-level statistics registered with [`DistributedPhysicalPlanner`] for CBO costing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TableStats {
    pub column_stats: ColumnStats,
    pub avg_row_bytes: u64,
}

impl TableStats {
    pub fn new(column_stats: ColumnStats, avg_row_bytes: u64) -> Self {
        Self {
            column_stats,
            avg_row_bytes,
        }
    }

    /// Estimated size of all rows; a null key column does not make a row disappear.
    pub fn estimated_bytes(&self) -> u64 {
        self.column_stats
            .row_count
            .saturating_mul(self.avg_row_bytes)
    }

    /// Estimated size of the rows an inner join can match (null keys never do).
    fn join_bytes(&self) -> u64 {
        self.column_stats.estimated_bytes(self.avg_row_bytes)
    }
}

/// Physical planner lowering a [`LogicalPlan`] into a compact [`StageDag`].
///
/// Unregistered tables and [`LogicalPlan::ExchangeScan`] placeholders fall back to
/// `default_scan_rows` and `default_row_bytes` (`1_000_000` rows at `64` bytes/row)
/// unless overridden via [`Self::with_scan_estimate`] or [`Self::with_table_stats`].
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{ClusterTopology, DeviceId, LogicalPlan, NodeInfo, TableIdent};
/// use bolt_distributed::DistributedPhysicalPlanner;
///
/// let cluster = ClusterTopology {
///     nodes: vec![NodeInfo {
///         node_id: "w1".into(),
///         endpoint: "grpc://w1:50051".into(),
///         gpus: vec![DeviceId(0), DeviceId(1)],
///         vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
///         rdma_capable: true,
///         nvlink_bandwidth_gbps: 450.0,
///     }],
/// };
/// let plan = LogicalPlan::TableScan {
///     table: TableIdent::new("events"),
///     projection: None,
///     snapshot: None,
///     branch: None,
/// };
/// let dag = DistributedPhysicalPlanner::default()
///     .build_stage_dag(&plan, &cluster)
///     .unwrap();
/// assert_eq!(dag.stages.len(), 1);
/// assert_eq!(dag.stages[0].target_nodes, vec!["w1".to_string()]);
/// ```
#[derive(Debug, Clone)]
pub struct DistributedPhysicalPlanner {
    pub cbo: DistributedCbo,
    pub default_scan_rows: u64,
    pub default_row_bytes: u64,
    pub max_stage_payload_bytes: usize,
    pub table_stats: BTreeMap<String, TableStats>,
}

impl Default for DistributedPhysicalPlanner {
    fn default() -> Self {
        Self {
            cbo: DistributedCbo::default(),
            default_scan_rows: 1_000_000,
            default_row_bytes: 64,
            max_stage_payload_bytes: DEFAULT_MAX_STAGE_PAYLOAD_BYTES,
            table_stats: BTreeMap::new(),
        }
    }
}

impl DistributedPhysicalPlanner {
    pub fn new(cbo: DistributedCbo) -> Self {
        Self {
            cbo,
            ..Default::default()
        }
    }

    pub fn with_scan_estimate(mut self, rows: u64, avg_row_bytes: u64) -> Self {
        self.default_scan_rows = rows;
        self.default_row_bytes = avg_row_bytes;
        self
    }

    pub fn with_max_stage_payload_bytes(mut self, max_bytes: usize) -> Self {
        self.max_stage_payload_bytes = max_bytes;
        self
    }

    /// Register table statistics for a table name (quoted `"catalog"."ns"."table"`, qualified `catalog.ns.table`, or short `table`).
    pub fn register_table_stats(&mut self, table: impl Into<String>, stats: TableStats) {
        let name = table.into();
        if let Err(e) = stats.column_stats.validate() {
            tracing::warn!(table = %name, error = %e, "invalid ColumnStats registered in DistributedPhysicalPlanner");
        }
        self.table_stats.insert(name, stats);
    }

    /// Builder helper registering table statistics for CBO costing.
    pub fn with_table_stats(mut self, table: impl Into<String>, stats: TableStats) -> Self {
        self.register_table_stats(table, stats);
        self
    }

    fn lookup_table_stats(&self, table: &TableIdent) -> TableStats {
        if let Some(stats) = self
            .table_stats
            .get(&table.quoted_name())
            .or_else(|| self.table_stats.get(&table.full_name()))
        {
            return stats.clone();
        }
        let is_qualified = table.catalog.is_some() || !table.namespace.is_empty();
        // Avoid cross-schema unqualified fallback once any qualified key (with an unquoted dot) is registered.
        if is_qualified
            && !self.table_stats.is_empty()
            && !self.table_stats.keys().any(|k| has_unquoted_dot(k))
        {
            if let Some(stats) = self.table_stats.get(&table.name) {
                return stats.clone();
            }
        }
        self.default_table_stats()
    }

    fn default_table_stats(&self) -> TableStats {
        TableStats::new(
            ColumnStats::new(
                self.default_scan_rows.max(1),
                0.0,
                Vec::new(),
                Vec::new(),
                self.default_scan_rows,
            ),
            self.default_row_bytes,
        )
    }

    /// Lower a logical plan into a validated [`StageDag`] steered by live worker telemetry.
    ///
    /// Workers explicitly marked unhealthy in `workers` are excluded. Remaining GPU nodes
    /// are ordered so healthier, cooler (lower SM utilization, below 85% saturation),
    /// lower-stage-count, and higher-free-VRAM nodes are preferred for `gather_node` and
    /// primary placement. Each matched node's effective `vram_bytes_per_gpu` is capped to
    /// its reported `free_vram_bytes / gpu_count` so CBO costing reflects live headroom.
    ///
    /// If all healthy GPU nodes have `0` bytes of effective VRAM (`total_vram == 0`),
    /// the returned DAG uses [`ExecutionTier::Host`].
    pub fn build_stage_dag_with_workers(
        &self,
        logical: &LogicalPlan,
        cluster: &ClusterTopology,
        workers: &[WorkerState],
    ) -> BoltResult<StageDag> {
        let gpu_nodes = validate_plan_and_gpu_nodes(logical, cluster)?;
        let mut telemetry: BTreeMap<&str, &WorkerState> = BTreeMap::new();
        for w in workers {
            let key = w.node.node_id.as_str();
            let replace = telemetry.get(key).is_none_or(|cur| {
                (w.worker_epoch, w.last_heartbeat_ms, !w.healthy)
                    > (cur.worker_epoch, cur.last_heartbeat_ms, !cur.healthy)
            });
            if replace {
                telemetry.insert(key, w);
            }
        }

        let mut scored = Vec::new();
        for node in gpu_nodes {
            if let Some(w) = telemetry.get(node.node_id.as_str()) {
                if !w.healthy {
                    continue;
                }
                let mut tuned = node.clone();
                let gpu_count = tuned.gpus.len() as u64;
                let total_node_vram = tuned.vram_bytes_per_gpu.saturating_mul(gpu_count);
                if gpu_count > 0 && w.free_vram_bytes < total_node_vram {
                    tuned.vram_bytes_per_gpu = w.free_vram_bytes / gpu_count;
                }
                let low_vram = w.free_vram_bytes == 0 || w.free_vram_bytes < total_node_vram / 4;
                let sm = if w.sm_utilization_pct.is_finite() {
                    w.sm_utilization_pct.clamp(0.0, 100.0)
                } else {
                    100.0
                };
                let hot = sm >= 85.0;
                scored.push((
                    tuned,
                    (
                        low_vram,
                        hot,
                        sm as u32,
                        w.active_stages,
                        std::cmp::Reverse(w.free_vram_bytes.min(total_node_vram)),
                        node.node_id.clone(),
                    ),
                ));
            } else {
                let total_node_vram = node
                    .vram_bytes_per_gpu
                    .saturating_mul(node.gpus.len() as u64);
                let low_vram = total_node_vram == 0;
                scored.push((
                    node.clone(),
                    (
                        low_vram,
                        false,
                        0,
                        0,
                        std::cmp::Reverse(total_node_vram),
                        node.node_id.clone(),
                    ),
                ));
            }
        }

        if scored.is_empty() {
            return Err(BoltError::Conflict(
                "no healthy GPU nodes available for placement".into(),
            ));
        }

        if scored.iter().any(|(n, _)| n.vram_bytes_per_gpu > 0) {
            scored.retain(|(n, _)| n.vram_bytes_per_gpu > 0);
        }

        scored.sort_by(|a, b| a.1.cmp(&b.1));
        let tuned_cluster = ClusterTopology {
            nodes: scored.into_iter().map(|(n, _)| n).collect(),
        };
        self.build_stage_dag(logical, &tuned_cluster)
    }

    /// Lower a logical plan into a validated [`StageDag`] for the given topology.
    ///
    /// Partial sub-plan fragments containing external [`LogicalPlan::ExchangeScan`] nodes
    /// are allowed here; wire round-tripping via [`StageDag::from_json_bytes`] requires a
    /// self-contained DAG (`!dag.has_external_exchange_refs()`).
    ///
    /// GPU nodes reporting `0` bytes of VRAM are retained and planned on
    /// [`ExecutionTier::Host`] when aggregate cluster VRAM is `0` (`total_vram == 0`).
    /// Clusters with no GPU-bearing nodes at all are rejected with
    /// [`BoltError::InvalidArgument`].
    pub fn build_stage_dag(
        &self,
        logical: &LogicalPlan,
        cluster: &ClusterTopology,
    ) -> BoltResult<StageDag> {
        let gpu_nodes: Vec<_> = validate_plan_and_gpu_nodes(logical, cluster)?
            .into_iter()
            .cloned()
            .collect();

        let filtered_cluster = ClusterTopology { nodes: gpu_nodes };
        let total_vram: u64 = filtered_cluster
            .nodes
            .iter()
            .map(|n| n.vram_bytes_per_gpu.saturating_mul(n.gpus.len() as u64))
            .fold(0u64, u64::saturating_add);
        let gather_idx = filtered_cluster
            .nodes
            .iter()
            .position(|n| n.vram_bytes_per_gpu > 0)
            .unwrap_or(0);
        let gather_node = &filtered_cluster.nodes[gather_idx];
        let gather_vram = gather_node
            .vram_bytes_per_gpu
            .saturating_mul(gather_node.gpus.len() as u64);
        let zero_vram_nodes = filtered_cluster
            .nodes
            .iter()
            .filter(|n| n.vram_bytes_per_gpu == 0)
            .count() as u64;
        let base_stage_id = match max_exchange_scan_stage_id(logical) {
            Some(max_id) => max_id.checked_add(1).ok_or_else(|| {
                BoltError::InvalidArgument(
                    "ExchangeScan stage_id is u64::MAX; cannot allocate non-colliding stage id"
                        .into(),
                )
            })?,
            None => 0,
        };
        let mut builder = DagBuilder {
            planner: self,
            cluster: &filtered_cluster,
            total_vram,
            gather_vram,
            zero_vram_nodes,
            all_nodes: filtered_cluster
                .nodes
                .iter()
                .map(|n| n.node_id.clone())
                .collect(),
            gather_node: vec![gather_node.node_id.clone()],
            base_stage_id,
            next_stage_id: Some(base_stage_id),
            stages: Vec::new(),
            edges: Vec::new(),
            tier: base_tier(&filtered_cluster, total_vram),
        };

        builder.lower(logical)?;

        for stage in &mut builder.stages {
            if !stage.estimated_cost.is_finite() || stage.estimated_cost < 0.0 {
                return Err(BoltError::InvalidArgument(format!(
                    "stage {:?} has invalid estimated_cost ({}); check BandwidthProfile and CostWeights",
                    stage.stage_id, stage.estimated_cost
                )));
            }
            let mut counter = CountingWriter {
                count: 0,
                limit: self.max_stage_payload_bytes,
            };
            // The cap is about the plan fragment; the node list is bounded by the cluster size.
            let target_nodes = std::mem::take(&mut stage.target_nodes);
            let written = serde_json::to_writer(&mut counter, stage);
            stage.target_nodes = target_nodes;
            if let Err(err) = written {
                if counter.count > counter.limit {
                    return Err(BoltError::InvalidArgument(format!(
                        "stage {:?} serialized payload (>{} bytes) exceeds limit ({} bytes)",
                        stage.stage_id, self.max_stage_payload_bytes, self.max_stage_payload_bytes
                    )));
                }
                return Err(BoltError::Serialization(err.to_string()));
            }
        }

        let total_cost: f64 = builder.stages.iter().map(|s| s.estimated_cost).sum();
        if !total_cost.is_finite() || total_cost < 0.0 {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG total_cost is invalid ({total_cost})"
            )));
        }
        tracing::debug!(
            stage_count = builder.stages.len(),
            edge_count = builder.edges.len(),
            tier = ?builder.tier,
            total_cost,
            "lowered logical plan into distributed stage DAG"
        );

        Ok(StageDag {
            stages: builder.stages,
            edges: builder.edges,
            tier: builder.tier,
            total_cost,
        })
    }
}

fn validate_plan_and_gpu_nodes<'a>(
    logical: &LogicalPlan,
    cluster: &'a ClusterTopology,
) -> BoltResult<Vec<&'a NodeInfo>> {
    logical.validate_combined_depth()?;
    let gpu_nodes: Vec<_> = cluster
        .nodes
        .iter()
        .filter(|n| !n.gpus.is_empty())
        .collect();
    if gpu_nodes.is_empty() {
        return Err(BoltError::InvalidArgument(
            "cluster topology has no GPU nodes".into(),
        ));
    }
    if gpu_nodes.len() == 1 {
        validate_node_id(&gpu_nodes[0].node_id)?;
    } else {
        let mut seen_nodes = std::collections::HashSet::with_capacity(gpu_nodes.len());
        for node in &gpu_nodes {
            validate_node_id(&node.node_id)?;
            if !seen_nodes.insert(node.node_id.as_str()) {
                return Err(BoltError::InvalidArgument(format!(
                    "cluster topology contains duplicate GPU node_id '{}'",
                    node.node_id
                )));
            }
        }
    }
    Ok(gpu_nodes)
}

impl PhysicalPlannerSpi for DistributedPhysicalPlanner {
    fn plan_distributed(
        &self,
        logical: &LogicalPlan,
        cluster: &ClusterTopology,
    ) -> BoltResult<Option<Arc<dyn DistributedExecutionPlan>>> {
        if !cluster.nodes.iter().any(|n| !n.gpus.is_empty()) {
            return Ok(None);
        }
        let dag = self.build_stage_dag(logical, cluster)?;
        Ok(Some(Arc::new(dag)))
    }
}

struct DagBuilder<'a> {
    planner: &'a DistributedPhysicalPlanner,
    cluster: &'a ClusterTopology,
    total_vram: u64,
    gather_vram: u64,
    zero_vram_nodes: u64,
    all_nodes: Vec<String>,
    gather_node: Vec<String>,
    base_stage_id: u64,
    next_stage_id: Option<u64>,
    stages: Vec<QueryStage>,
    edges: Vec<(StageId, StageId)>,
    tier: ExecutionTier,
}

impl DagBuilder<'_> {
    fn alloc_stage_id(&mut self) -> BoltResult<StageId> {
        let id = self
            .next_stage_id
            .ok_or_else(|| BoltError::Conflict("stage id space exhausted".into()))?;
        self.next_stage_id = id.checked_add(1);
        Ok(StageId(id))
    }

    fn stage_mut(&mut self, stage_id: StageId) -> Option<&mut QueryStage> {
        let idx = usize::try_from(stage_id.0.checked_sub(self.base_stage_id)?).ok()?;
        self.stages.get_mut(idx).filter(|s| s.stage_id == stage_id)
    }

    fn wrap_stage_plan(
        &mut self,
        stage_id: StageId,
        wrap: impl FnOnce(Box<LogicalPlan>) -> LogicalPlan,
    ) {
        if let Some(stage) = self.stage_mut(stage_id) {
            let placeholder = LogicalPlan::ExchangeScan { stage_id };
            let prev = std::mem::replace(&mut stage.plan, placeholder);
            stage.plan = wrap(Box::new(prev));
        }
    }

    /// Add the edge `producer -> consumer`. A leaf producer takes `output` as its exchange; any
    /// other producer keeps its own, which describes its inputs.
    fn connect(&mut self, producer: StageId, consumer: StageId, output: ExchangeKind) {
        let is_leaf = !self.edges.iter().any(|&(_, to)| to == producer);
        self.edges.push((producer, consumer));
        if is_leaf {
            if let Some(stage) = self.stage_mut(producer) {
                stage.exchange = output;
            }
        }
    }

    fn is_multi_node_rdma(&self) -> bool {
        self.all_nodes.len() > 1 && self.cluster.nodes.iter().all(|node| node.rdma_capable)
    }

    fn exchange_cost(&mut self, bytes: u64) -> f64 {
        if self.is_multi_node_rdma() {
            self.planner.cbo.total_cost(0, 0, bytes, 0)
        } else {
            if self.all_nodes.len() > 1 && bytes > 0 {
                self.merge_tier(ExecutionTier::Hybrid);
            }
            self.planner.cbo.total_cost(0, 0, 0, bytes)
        }
    }

    fn merge_tier(&mut self, candidate: ExecutionTier) {
        self.tier = match (self.tier, candidate) {
            (ExecutionTier::Host, _) | (_, ExecutionTier::Host) => ExecutionTier::Host,
            (ExecutionTier::Hybrid, _) | (_, ExecutionTier::Hybrid) => ExecutionTier::Hybrid,
            (ExecutionTier::GpuOutOfCore, _) | (_, ExecutionTier::GpuOutOfCore) => {
                ExecutionTier::GpuOutOfCore
            }
            (ExecutionTier::GpuDistributed, _) | (_, ExecutionTier::GpuDistributed) => {
                ExecutionTier::GpuDistributed
            }
            _ => ExecutionTier::Gpu,
        };
    }

    fn lower(&mut self, plan: &LogicalPlan) -> BoltResult<(StageId, TableStats, u64)> {
        match plan {
            LogicalPlan::TableScan { table, .. } => {
                let stats = self.planner.lookup_table_stats(table);
                let (stage_id, spill) = self.emit_scan_stage(plan, &stats)?;
                Ok((stage_id, stats, spill))
            }
            // ExchangeScan placeholders carry no table catalog stats, so they use the
            // planner's default scan estimate (`default_scan_rows` x `default_row_bytes`).
            LogicalPlan::ExchangeScan { .. } => {
                let stats = self.planner.default_table_stats();
                let (stage_id, spill) = self.emit_scan_stage(plan, &stats)?;
                Ok((stage_id, stats, spill))
            }
            // Fuse filter and projection into the producer stage to preserve
            // Bolt's single-PTX-kernel execution without duplicating child subtrees.
            LogicalPlan::Filter { predicate, input } => {
                let (stage_id, mut stats, spill) = self.lower(input)?;
                self.wrap_stage_plan(stage_id, |input| LogicalPlan::Filter {
                    predicate: predicate.clone(),
                    input,
                });
                if stats.column_stats.row_count > 0 {
                    let sel = estimate_selectivity(predicate, stats.column_stats.ndv_hll_estimate);
                    let new_rows = (((stats.column_stats.row_count as f64) * sel)
                        .round()
                        .max(1.0) as u64)
                        .min(stats.column_stats.row_count);
                    stats.column_stats.row_count = new_rows;
                    stats.column_stats.ndv_hll_estimate =
                        stats.column_stats.ndv_hll_estimate.min(new_rows);
                }
                Ok((stage_id, stats, spill))
            }
            LogicalPlan::Projection { exprs, input } => {
                let (stage_id, stats, spill) = self.lower(input)?;
                self.wrap_stage_plan(stage_id, |input| LogicalPlan::Projection {
                    exprs: exprs.clone(),
                    input,
                });
                Ok((stage_id, stats, spill))
            }
            LogicalPlan::Aggregate {
                group_by,
                aggr_exprs,
                input,
            } => {
                let (input_id, input_stats, _) = self.lower(input)?;
                let stage_id = self.alloc_stage_id()?;
                let (exchange, target_nodes) = if group_by.is_empty() {
                    (ExchangeKind::SingleGatherExchange, self.gather_node.clone())
                } else {
                    (ExchangeKind::HashPartitionExchange, self.all_nodes.clone())
                };
                let n = self.all_nodes.len() as u64;
                let input_bytes = input_stats.estimated_bytes();
                let shuffle_bytes = if n > 1 {
                    scale_fraction_u64(input_bytes, n - 1, n)
                } else {
                    0
                };
                if self.total_vram > 0
                    && if group_by.is_empty() {
                        input_bytes > self.gather_vram
                    } else {
                        input_bytes > self.total_vram
                            || (self.zero_vram_nodes > 0 && input_bytes > 0)
                    }
                {
                    self.merge_tier(ExecutionTier::GpuOutOfCore);
                }
                let cost = self.exchange_cost(shuffle_bytes);
                self.connect(input_id, stage_id, exchange);
                self.stages.push(QueryStage {
                    stage_id,
                    plan: LogicalPlan::Aggregate {
                        group_by: group_by.clone(),
                        aggr_exprs: aggr_exprs.clone(),
                        input: Box::new(LogicalPlan::ExchangeScan { stage_id: input_id }),
                    },
                    exchange,
                    target_nodes,
                    estimated_cost: cost,
                });
                let mut out_stats = input_stats;
                out_stats.column_stats.null_fraction = 0.0;
                if group_by.is_empty() {
                    out_stats.column_stats.row_count = 1;
                    out_stats.column_stats.ndv_hll_estimate = 1;
                } else if out_stats.column_stats.ndv_hll_estimate > 0 {
                    // NDV 0 means unknown: every input row may then be its own group.
                    let rows = out_stats
                        .column_stats
                        .ndv_hll_estimate
                        .min(out_stats.column_stats.row_count);
                    out_stats.column_stats.row_count = rows;
                    out_stats.column_stats.ndv_hll_estimate = rows;
                }
                Ok((stage_id, out_stats, 0))
            }
            LogicalPlan::Join {
                left,
                right,
                on_left,
                on_right,
            } => {
                let (left_id, left_stats, left_spill) = self.lower(left)?;
                let (right_id, right_stats, right_spill) = self.lower(right)?;
                let left_bytes = left_stats.join_bytes();
                let right_bytes = right_stats.join_bytes();
                let (build_side, build, build_bytes, probe, probe_bytes) =
                    if left_bytes <= right_bytes {
                        (
                            JoinSide::Left,
                            &left_stats,
                            left_bytes,
                            &right_stats,
                            right_bytes,
                        )
                    } else {
                        (
                            JoinSide::Right,
                            &right_stats,
                            right_bytes,
                            &left_stats,
                            left_bytes,
                        )
                    };
                let decision = self.planner.cbo.estimate_join_with_row_widths(
                    &build.column_stats,
                    build.avg_row_bytes,
                    &probe.column_stats,
                    probe.avg_row_bytes,
                    self.cluster,
                );
                self.merge_tier(decision.tier);
                let (exchange, target_nodes) = match decision.strategy {
                    crate::cbo::JoinStrategy::Broadcast => {
                        let probe_id = match build_side {
                            JoinSide::Left => right_id,
                            JoinSide::Right => left_id,
                        };
                        let probe_nodes = self
                            .stages
                            .iter()
                            .find(|s| s.stage_id == probe_id)
                            .map_or_else(|| self.all_nodes.clone(), |s| s.target_nodes.clone());
                        (
                            ExchangeKind::BroadcastExchange { build: build_side },
                            probe_nodes,
                        )
                    }
                    crate::cbo::JoinStrategy::NvLinkShuffle
                    | crate::cbo::JoinStrategy::RdmaPartitioned
                    | crate::cbo::JoinStrategy::HashPartitioned => {
                        (ExchangeKind::HashPartitionExchange, self.all_nodes.clone())
                    }
                    crate::cbo::JoinStrategy::HostHybrid => {
                        (ExchangeKind::SingleGatherExchange, self.gather_node.clone())
                    }
                };
                let stage_id = self.alloc_stage_id()?;
                let (left_output, right_output) = match exchange {
                    ExchangeKind::BroadcastExchange {
                        build: JoinSide::Left,
                    } => (ExchangeKind::ReplicateExchange, ExchangeKind::LocalExchange),
                    ExchangeKind::BroadcastExchange {
                        build: JoinSide::Right,
                    } => (ExchangeKind::LocalExchange, ExchangeKind::ReplicateExchange),
                    other => (other, other),
                };
                self.connect(left_id, stage_id, left_output);
                self.connect(right_id, stage_id, right_output);
                // Exclude child scan HBM and only the portion of pre-filter PCIe spill
                // that overlaps this join's own VRAM spill (never crediting PCIe shuffle bytes).
                let mut join_only_cost = decision.cost;
                join_only_cost.hbm_sec = 0.0;
                let zero_vram_spill = self.zero_vram_spill(build_bytes.saturating_add(probe_bytes));
                let join_vram_spill = match decision.strategy {
                    crate::cbo::JoinStrategy::Broadcast => build_bytes
                        .saturating_mul(self.cluster.total_gpus() as u64)
                        .saturating_add(probe_bytes)
                        .saturating_sub(self.total_vram)
                        .max(zero_vram_spill),
                    crate::cbo::JoinStrategy::HashPartitioned
                    | crate::cbo::JoinStrategy::NvLinkShuffle
                    | crate::cbo::JoinStrategy::RdmaPartitioned => build_bytes
                        .saturating_add(probe_bytes)
                        .saturating_sub(self.total_vram)
                        .max(zero_vram_spill),
                    // HostHybrid intentionally credits 0 spill to preserve the 2x host CPU penalty in cbo.rs.
                    crate::cbo::JoinStrategy::HostHybrid => 0,
                };
                let credited_spill = left_spill.saturating_add(right_spill).min(join_vram_spill);
                if credited_spill > 0 {
                    let child_spill_sec = self
                        .planner
                        .cbo
                        .cost_vector(0, 0, 0, credited_spill)
                        .pcie_sec;
                    if join_only_cost.pcie_sec.is_finite() {
                        join_only_cost.pcie_sec =
                            (join_only_cost.pcie_sec - child_spill_sec).max(0.0);
                    }
                }
                let stage_cost = join_only_cost.total(&self.planner.cbo.weights);
                self.stages.push(QueryStage {
                    stage_id,
                    plan: LogicalPlan::Join {
                        left: Box::new(LogicalPlan::ExchangeScan { stage_id: left_id }),
                        right: Box::new(LogicalPlan::ExchangeScan { stage_id: right_id }),
                        on_left: on_left.clone(),
                        on_right: on_right.clone(),
                    },
                    exchange,
                    target_nodes,
                    estimated_cost: stage_cost,
                });
                let left_rows = left_stats.column_stats.row_count;
                let right_rows = right_stats.column_stats.row_count;
                let left_ndv = left_stats.column_stats.ndv_hll_estimate;
                let right_ndv = right_stats.column_stats.ndv_hll_estimate;
                let out_rows = if left_rows == 0 || right_rows == 0 {
                    0
                } else {
                    let denom = left_ndv.max(right_ndv).max(1) as u128;
                    let est = ((left_rows as u128) * (right_rows as u128)) / denom;
                    let cap = left_rows.saturating_add(right_rows).max(1) as u128;
                    est.clamp(1, cap) as u64
                };
                // NDV 0 means unknown, so the other side is the only bound.
                let out_ndv = match (left_ndv, right_ndv) {
                    (0, ndv) | (ndv, 0) => ndv,
                    (left, right) => left.min(right),
                }
                .min(out_rows);
                let out_stats = TableStats::new(
                    ColumnStats::new(out_ndv, 0.0, Vec::new(), Vec::new(), out_rows),
                    left_stats
                        .avg_row_bytes
                        .saturating_add(right_stats.avg_row_bytes),
                );
                Ok((stage_id, out_stats, 0))
            }
            LogicalPlan::Sort { by, input } => {
                let (input_id, input_stats, _) = self.lower(input)?;
                let stage_id = self.alloc_stage_id()?;
                let input_bytes = input_stats.estimated_bytes();
                let gather_bytes = if self.all_nodes.len() > 1 {
                    input_bytes
                } else {
                    0
                };
                if input_bytes > self.gather_vram && self.total_vram > 0 {
                    self.merge_tier(ExecutionTier::GpuOutOfCore);
                }
                let cost = self.exchange_cost(gather_bytes);
                self.connect(input_id, stage_id, ExchangeKind::SingleGatherExchange);
                self.stages.push(QueryStage {
                    stage_id,
                    plan: LogicalPlan::Sort {
                        by: by.clone(),
                        input: Box::new(LogicalPlan::ExchangeScan { stage_id: input_id }),
                    },
                    exchange: ExchangeKind::SingleGatherExchange,
                    target_nodes: self.gather_node.clone(),
                    estimated_cost: cost,
                });
                Ok((stage_id, input_stats, 0))
            }
            LogicalPlan::Limit { count, input } => {
                let (input_id, mut input_stats, _) = self.lower(input)?;
                let stage_id = self.alloc_stage_id()?;
                let input_bytes = input_stats.estimated_bytes();
                let producer_nodes = self
                    .stages
                    .iter()
                    .find(|s| s.stage_id == input_id)
                    .map_or(self.all_nodes.len(), |s| s.target_nodes.len())
                    as u64;
                let limit_bytes = (*count as u64)
                    .saturating_mul(input_stats.avg_row_bytes)
                    .saturating_mul(producer_nodes);
                let needed_bytes = input_bytes.min(limit_bytes);
                let gather_bytes = if self.all_nodes.len() > 1 {
                    needed_bytes
                } else {
                    0
                };
                if needed_bytes > self.gather_vram && self.total_vram > 0 {
                    self.merge_tier(ExecutionTier::GpuOutOfCore);
                }
                let cost = self.exchange_cost(gather_bytes);
                self.connect(input_id, stage_id, ExchangeKind::SingleGatherExchange);
                // Any `count` rows per node are enough for the final limit after the gather.
                self.wrap_stage_plan(input_id, |input| LogicalPlan::Limit {
                    count: *count,
                    input,
                });
                self.stages.push(QueryStage {
                    stage_id,
                    plan: LogicalPlan::Limit {
                        count: *count,
                        input: Box::new(LogicalPlan::ExchangeScan { stage_id: input_id }),
                    },
                    exchange: ExchangeKind::SingleGatherExchange,
                    target_nodes: self.gather_node.clone(),
                    estimated_cost: cost,
                });
                let new_rows = input_stats.column_stats.row_count.min(*count as u64);
                input_stats.column_stats.row_count = new_rows;
                input_stats.column_stats.ndv_hll_estimate =
                    input_stats.column_stats.ndv_hll_estimate.min(new_rows);
                Ok((stage_id, input_stats, 0))
            }
        }
    }

    fn zero_vram_spill(&self, bytes: u64) -> u64 {
        if self.total_vram > 0 && self.zero_vram_nodes > 0 && bytes > 0 {
            scale_fraction_u64(bytes, self.zero_vram_nodes, self.all_nodes.len() as u64).max(1)
        } else {
            0
        }
    }

    fn emit_scan_stage(
        &mut self,
        plan: &LogicalPlan,
        stats: &TableStats,
    ) -> BoltResult<(StageId, u64)> {
        let stage_id = self.alloc_stage_id()?;
        let scan_bytes = stats.estimated_bytes();
        let zero_vram_spill = self.zero_vram_spill(scan_bytes);
        let (hbm_bytes, spill) = if self.total_vram > 0 {
            (
                scan_bytes,
                scan_bytes
                    .saturating_sub(self.total_vram)
                    .max(zero_vram_spill),
            )
        } else {
            (0, scan_bytes)
        };
        if spill > 0 && self.total_vram > 0 {
            self.merge_tier(ExecutionTier::GpuOutOfCore);
        }
        let cost = self.planner.cbo.total_cost(hbm_bytes, 0, 0, spill);
        let exchange = if self.all_nodes.len() > 1 {
            ExchangeKind::HashPartitionExchange
        } else {
            ExchangeKind::SingleGatherExchange
        };
        self.stages.push(QueryStage {
            stage_id,
            plan: plan.clone(),
            exchange,
            target_nodes: self.all_nodes.clone(),
            estimated_cost: cost,
        });
        Ok((stage_id, spill))
    }
}

fn visit_exchange_scan_ids(logical: &LogicalPlan, mut visit: impl FnMut(StageId)) {
    let mut stack = vec![logical];
    while let Some(node) = stack.pop() {
        match node {
            LogicalPlan::ExchangeScan { stage_id } => visit(*stage_id),
            LogicalPlan::TableScan { .. } => {}
            LogicalPlan::Filter { input, .. }
            | LogicalPlan::Projection { input, .. }
            | LogicalPlan::Aggregate { input, .. }
            | LogicalPlan::Sort { input, .. }
            | LogicalPlan::Limit { input, .. } => stack.push(input),
            LogicalPlan::Join { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
        }
    }
}

fn max_exchange_scan_stage_id(logical: &LogicalPlan) -> Option<u64> {
    let mut max_id: Option<u64> = None;
    visit_exchange_scan_ids(logical, |stage_id| {
        max_id = Some(max_id.map_or(stage_id.0, |m| m.max(stage_id.0)));
    });
    max_id
}

fn validate_exchange_scan_refs(
    stages: &[QueryStage],
    edges: &[(StageId, StageId)],
    stage_indices: &std::collections::HashMap<StageId, usize>,
) -> BoltResult<()> {
    let edge_set: std::collections::HashSet<(StageId, StageId)> = edges.iter().copied().collect();
    let mut referenced = std::collections::HashSet::with_capacity(edges.len());
    for stage in stages {
        let mut invalid = None;
        visit_exchange_scan_ids(&stage.plan, |dep_id| {
            if invalid.is_some() {
                return;
            }
            if dep_id == stage.stage_id {
                invalid = Some(format!(
                    "stage {:?} ExchangeScan cannot reference itself",
                    stage.stage_id
                ));
            } else if !stage_indices.contains_key(&dep_id) {
                invalid = Some(format!(
                    "stage {:?} ExchangeScan references unknown stage {dep_id:?}",
                    stage.stage_id
                ));
            } else if !edge_set.contains(&(dep_id, stage.stage_id)) {
                invalid = Some(format!(
                    "stage {:?} ExchangeScan references {dep_id:?} without an upstream DAG edge",
                    stage.stage_id
                ));
            } else {
                referenced.insert((dep_id, stage.stage_id));
            }
        });
        if let Some(msg) = invalid {
            return Err(BoltError::InvalidArgument(msg));
        }
    }
    for &(src, dst) in edges {
        if !referenced.contains(&(src, dst)) {
            return Err(BoltError::InvalidArgument(format!(
                "DAG edge ({src:?}, {dst:?}) is not referenced by an ExchangeScan in stage {dst:?}"
            )));
        }
    }
    Ok(())
}

/// Verify leaf producers feeding a `BroadcastExchange` match its `build`/`probe` routing.
fn validate_broadcast_producer_exchanges(
    stages: &[QueryStage],
    edges: &[(StageId, StageId)],
    stage_indices: &std::collections::HashMap<StageId, usize>,
) -> BoltResult<()> {
    let has_incoming: std::collections::HashSet<StageId> =
        edges.iter().map(|&(_, dst)| dst).collect();
    for stage in stages {
        let ExchangeKind::BroadcastExchange { build } = stage.exchange else {
            continue;
        };
        let LogicalPlan::Join { left, right, .. } = unwrap_fused_plan(&stage.plan) else {
            continue;
        };
        let (left_expected, right_expected) = match build {
            JoinSide::Left => (ExchangeKind::ReplicateExchange, ExchangeKind::LocalExchange),
            JoinSide::Right => (ExchangeKind::LocalExchange, ExchangeKind::ReplicateExchange),
        };
        for (side, child, expected, is_probe) in [
            (
                "left",
                left.as_ref(),
                left_expected,
                build == JoinSide::Right,
            ),
            (
                "right",
                right.as_ref(),
                right_expected,
                build == JoinSide::Left,
            ),
        ] {
            if let LogicalPlan::ExchangeScan { stage_id } = unwrap_fused_plan(child) {
                let Some(&idx) = stage_indices.get(stage_id) else {
                    continue;
                };
                let producer = &stages[idx];
                if !has_incoming.contains(stage_id) && producer.exchange != expected {
                    return Err(BoltError::InvalidArgument(format!(
                        "broadcast join stage {:?} expects {side} leaf producer {:?} to use {expected:?}, got {:?}",
                        stage.stage_id, producer.stage_id, producer.exchange
                    )));
                }
                if is_probe && producer.target_nodes != stage.target_nodes {
                    return Err(BoltError::InvalidArgument(format!(
                        "broadcast join stage {:?} target_nodes ({:?}) must match {side} probe producer {:?} target_nodes ({:?})",
                        stage.stage_id, stage.target_nodes, producer.stage_id, producer.target_nodes
                    )));
                }
            }
        }
    }
    Ok(())
}

struct CountingWriter {
    count: usize,
    limit: usize,
}

impl std::io::Write for CountingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.count = self.count.saturating_add(buf.len());
        if self.count > self.limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stage payload exceeds limit",
            ));
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn estimate_selectivity(predicate: &Expr, ndv: u64) -> f64 {
    match predicate {
        Expr::Binary {
            op: BinaryOp::Eq, ..
        } => {
            let eff_ndv = if ndv == 0 { 10 } else { ndv };
            (1.0 / (eff_ndv as f64)).clamp(0.01, 1.0)
        }
        Expr::Binary {
            op: BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge,
            ..
        } => 0.33,
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => estimate_selectivity(left, ndv) * estimate_selectivity(right, ndv),
        Expr::Binary {
            left,
            op: BinaryOp::Or,
            right,
        } => {
            let s1 = estimate_selectivity(left, ndv);
            let s2 = estimate_selectivity(right, ndv);
            s1 + s2 - s1 * s2
        }
        _ => 0.5,
    }
}

fn validate_dag_acyclic(
    edges: &[(StageId, StageId)],
    stage_indices: &std::collections::HashMap<StageId, usize>,
) -> BoltResult<()> {
    let mut seen_edges = std::collections::HashSet::with_capacity(edges.len());
    for &(src, dst) in edges {
        let Some(&u) = stage_indices.get(&src) else {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG edge ({src:?}, {dst:?}) references unknown producer stage"
            )));
        };
        let Some(&v) = stage_indices.get(&dst) else {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG edge ({src:?}, {dst:?}) references unknown consumer stage"
            )));
        };
        if u >= v {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG edge ({src:?}, {dst:?}) violates topological stage order ({u} >= {v})"
            )));
        }
        if !seen_edges.insert((u, v)) {
            return Err(BoltError::InvalidArgument(format!(
                "stage DAG contains duplicate edge ({src:?}, {dst:?})"
            )));
        }
    }
    Ok(())
}

fn has_unquoted_dot(key: &str) -> bool {
    let mut in_quotes = false;
    let mut chars = key.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    chars.next();
                } else {
                    in_quotes = !in_quotes;
                }
            }
            '.' if !in_quotes => return true,
            _ => {}
        }
    }
    false
}

fn base_tier(cluster: &ClusterTopology, total_vram: u64) -> ExecutionTier {
    if cluster.total_gpus() == 0 || total_vram == 0 {
        ExecutionTier::Host
    } else if cluster.nodes.len() > 1 {
        ExecutionTier::GpuDistributed
    } else {
        ExecutionTier::Gpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bolt_core_spi::plan::LiteralValue;

    #[test]
    fn estimate_selectivity_uses_known_small_ndv_and_defaults_only_zero() {
        let eq_pred = Expr::Binary {
            left: Box::new(Expr::Column("k".into())),
            op: BinaryOp::Eq,
            right: Box::new(Expr::Literal(LiteralValue::Int64(1))),
        };
        assert!((estimate_selectivity(&eq_pred, 0) - 0.1).abs() < 1e-12);
        assert!((estimate_selectivity(&eq_pred, 1) - 1.0).abs() < 1e-12);
        assert!((estimate_selectivity(&eq_pred, 2) - 0.5).abs() < 1e-12);
        assert!((estimate_selectivity(&eq_pred, 4) - 0.25).abs() < 1e-12);
        assert!((estimate_selectivity(&eq_pred, 1_000) - 0.01).abs() < 1e-12);
    }

    #[test]
    fn counting_writer_stops_early_when_over_limit() {
        use std::io::Write;

        let mut writer = CountingWriter {
            count: 0,
            limit: 10,
        };
        assert_eq!(writer.write(b"12345").unwrap(), 5);
        assert_eq!(writer.write(b"67890").unwrap(), 5);
        assert!(writer.write(b"x").is_err());
        assert_eq!(writer.count, 11);

        let large = vec!["abcdefghij"; 1_000];
        let mut bounded = CountingWriter {
            count: 0,
            limit: 16,
        };
        assert!(serde_json::to_writer(&mut bounded, &large).is_err());
        assert!(bounded.count > 16);
        assert!(
            bounded.count < 100,
            "CountingWriter should short-circuit early before serializing full payload, counted {}",
            bounded.count
        );

        let planner = DistributedPhysicalPlanner::default().with_max_stage_payload_bytes(16);
        let cluster = ClusterTopology {
            nodes: vec![bolt_core_spi::NodeInfo {
                node_id: "w1".into(),
                endpoint: "grpc://w1:50051".into(),
                gpus: vec![bolt_core_spi::DeviceId(0)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 450.0,
            }],
        };
        let plan = LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        assert!(matches!(
            planner.build_stage_dag(&plan, &cluster),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn limit_over_single_node_sort_gathers_from_one_node() {
        let mut planner = DistributedPhysicalPlanner::default();
        planner.register_table_stats(
            "events",
            TableStats::new(ColumnStats::new(100, 0.0, vec![], vec![], 1_000_000), 10),
        );
        let nodes = (0..10)
            .map(|i| bolt_core_spi::NodeInfo {
                node_id: format!("w{i}"),
                endpoint: format!("grpc://w{i}:50051"),
                gpus: vec![bolt_core_spi::DeviceId(0)],
                vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                rdma_capable: true,
                nvlink_bandwidth_gbps: 450.0,
            })
            .collect();
        let cluster = ClusterTopology { nodes };
        let sort = LogicalPlan::Sort {
            by: vec!["id".into()],
            input: Box::new(LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            }),
        };
        let limit = LogicalPlan::Limit {
            count: 100,
            input: Box::new(sort),
        };
        let dag = planner.build_stage_dag(&limit, &cluster).unwrap();
        let limit_stage = dag
            .stages
            .iter()
            .rfind(|s| matches!(s.plan, LogicalPlan::Limit { .. }))
            .expect("limit stage");
        // Producer Sort runs on 1 node, so Limit gathers at most 100 * 10 bytes (not 10 * 100 * 10).
        let expected_1node = planner
            .cbo
            .cost_vector(0, 0, 1_000, 0)
            .total(&planner.cbo.weights);
        assert!(
            (limit_stage.estimated_cost - expected_1node).abs() < 1e-12,
            "got {}, expected {expected_1node}",
            limit_stage.estimated_cost
        );
    }

    fn test_node(id: &str, vram_bytes_per_gpu: u64) -> bolt_core_spi::NodeInfo {
        bolt_core_spi::NodeInfo {
            node_id: id.into(),
            endpoint: format!("grpc://{id}:50051"),
            gpus: vec![bolt_core_spi::DeviceId(0)],
            vram_bytes_per_gpu,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        }
    }

    fn scan(table: &str) -> LogicalPlan {
        LogicalPlan::TableScan {
            table: TableIdent::new(table),
            projection: None,
            snapshot: None,
            branch: None,
        }
    }

    #[test]
    fn broadcast_join_matches_probe_target_nodes_and_validates_roundtrip() {
        let mut planner = DistributedPhysicalPlanner::default();
        planner.register_table_stats(
            "tiny_dim",
            TableStats::new(ColumnStats::new(10, 0.0, vec![], vec![], 10), 8),
        );
        planner.register_table_stats(
            "fact",
            TableStats::new(ColumnStats::new(1_000, 0.0, vec![], vec![], 100_000), 16),
        );
        planner.register_table_stats(
            "a",
            TableStats::new(ColumnStats::new(10, 0.0, vec![], vec![], 100), 8),
        );
        planner.register_table_stats(
            "b",
            TableStats::new(ColumnStats::new(10, 0.0, vec![], vec![], 200), 8),
        );
        let cluster = ClusterTopology {
            nodes: vec![
                test_node("w1", 80 * 1024 * 1024 * 1024),
                test_node("w2", 80 * 1024 * 1024 * 1024),
            ],
        };

        let join_limit = LogicalPlan::Join {
            left: Box::new(scan("tiny_dim")),
            right: Box::new(LogicalPlan::Limit {
                count: 1_000,
                input: Box::new(scan("fact")),
            }),
            on_left: "k".into(),
            on_right: "k".into(),
        };
        let global_agg = |t: &str| LogicalPlan::Aggregate {
            group_by: vec![],
            aggr_exprs: vec![Expr::Column("v".into())],
            input: Box::new(scan(t)),
        };
        let join_aggs = LogicalPlan::Join {
            left: Box::new(global_agg("a")),
            right: Box::new(global_agg("b")),
            on_left: "k".into(),
            on_right: "k".into(),
        };

        for plan in [join_limit, join_aggs] {
            let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
            let join_stage = dag
                .stages
                .iter()
                .find(|s| matches!(s.exchange, ExchangeKind::BroadcastExchange { .. }))
                .expect("broadcast join stage");
            assert_eq!(join_stage.target_nodes, vec!["w1".to_string()]);

            let json = dag.to_json_bytes().unwrap();
            let roundtrip = StageDag::from_json_bytes(&json).unwrap();
            assert_eq!(roundtrip, dag);

            let mut mismatched = dag;
            let j = mismatched
                .stages
                .iter_mut()
                .find(|s| matches!(s.exchange, ExchangeKind::BroadcastExchange { .. }))
                .unwrap();
            j.target_nodes = vec!["w1".into(), "w2".into()];
            let bad_json = mismatched.to_json_bytes().unwrap();
            assert!(matches!(
                StageDag::from_json_bytes(&bad_json),
                Err(BoltError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn single_node_sort_over_expanding_join_is_out_of_core() {
        let mut planner = DistributedPhysicalPlanner::default();
        planner.register_table_stats(
            "left_t",
            TableStats::new(ColumnStats::new(1, 0.0, vec![], vec![], 600), 10),
        );
        planner.register_table_stats(
            "right_t",
            TableStats::new(ColumnStats::new(1, 0.0, vec![], vec![], 600), 10),
        );
        // Each scan is 6 KB (< 15 KB VRAM); join output is 1200 * 20 = 24 KB (> 15 KB VRAM).
        let cluster = ClusterTopology {
            nodes: vec![test_node("w1", 15_000)],
        };
        let plan = LogicalPlan::Sort {
            by: vec!["k".into()],
            input: Box::new(LogicalPlan::Join {
                left: Box::new(scan("left_t")),
                right: Box::new(scan("right_t")),
                on_left: "k".into(),
                on_right: "k".into(),
            }),
        };
        let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
        assert_eq!(dag.tier, ExecutionTier::GpuOutOfCore);
    }

    #[test]
    fn multi_node_sort_gathering_over_gather_vram_is_out_of_core() {
        let mut planner = DistributedPhysicalPlanner::default();
        planner.register_table_stats(
            "events",
            TableStats::new(ColumnStats::new(100, 0.0, vec![], vec![], 1_200), 10),
        );
        // 4 nodes x 5 KB = 20 KB total VRAM > 12 KB scan, but gather node only has 5 KB.
        let cluster = ClusterTopology {
            nodes: vec![
                test_node("w1", 5_000),
                test_node("w2", 5_000),
                test_node("w3", 5_000),
                test_node("w4", 5_000),
            ],
        };
        let plan = LogicalPlan::Sort {
            by: vec!["id".into()],
            input: Box::new(scan("events")),
        };
        let dag = planner.build_stage_dag(&plan, &cluster).unwrap();
        assert_eq!(dag.tier, ExecutionTier::GpuOutOfCore);
    }

    #[test]
    fn heterogeneous_zero_vram_scan_spills_and_sort_picks_gpu_node() {
        let mut planner = DistributedPhysicalPlanner::default();
        planner.register_table_stats(
            "events",
            TableStats::new(ColumnStats::new(100, 0.0, vec![], vec![], 1_000), 10),
        );
        let scan_cluster = ClusterTopology {
            nodes: vec![test_node("w1", 80 * 1024 * 1024 * 1024), test_node("w2", 0)],
        };
        let scan_dag = planner
            .build_stage_dag(&scan("events"), &scan_cluster)
            .unwrap();
        assert_eq!(scan_dag.tier, ExecutionTier::GpuOutOfCore);
        let expected_hbm = planner
            .cbo
            .cost_vector(10_000, 0, 0, 0)
            .total(&planner.cbo.weights);
        assert!(scan_dag.total_cost > expected_hbm);

        let sort_cluster = ClusterTopology {
            nodes: vec![test_node("w1", 0), test_node("w2", 80 * 1024 * 1024 * 1024)],
        };
        let sort_plan = LogicalPlan::Sort {
            by: vec!["id".into()],
            input: Box::new(scan("events")),
        };
        let sort_dag = planner.build_stage_dag(&sort_plan, &sort_cluster).unwrap();
        assert_eq!(
            sort_dag.root_stage().unwrap().target_nodes,
            vec!["w2".to_string()]
        );
    }

    #[test]
    fn stage_dag_from_json_rejects_non_topological_order() {
        let producer = QueryStage {
            stage_id: StageId(0),
            plan: scan("events"),
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        };
        let consumer = QueryStage {
            stage_id: StageId(1),
            plan: LogicalPlan::Sort {
                by: vec!["id".into()],
                input: Box::new(LogicalPlan::ExchangeScan {
                    stage_id: StageId(0),
                }),
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        };
        let dag = StageDag {
            stages: vec![consumer, producer],
            edges: vec![(StageId(0), StageId(1))],
            tier: ExecutionTier::Gpu,
            total_cost: 2.0,
        };
        let json = dag.to_json_bytes().unwrap();
        assert!(matches!(
            StageDag::from_json_bytes(&json),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn build_stage_dag_with_workers_validates_gpu_nodes_upfront() {
        let planner = DistributedPhysicalPlanner::default();
        let plan = scan("events");

        // Duplicate GPU node_id must be rejected even when one duplicate has 0 VRAM.
        let dup_cluster = ClusterTopology {
            nodes: vec![test_node("w1", 80 * 1024 * 1024 * 1024), test_node("w1", 0)],
        };
        assert!(matches!(
            planner.build_stage_dag_with_workers(&plan, &dup_cluster, &[]),
            Err(BoltError::InvalidArgument(_))
        ));

        // Malformed GPU node_id must be rejected even when marked unhealthy in worker telemetry.
        let bad_node = test_node("bad\nnode", 80 * 1024 * 1024 * 1024);
        let unhealthy_bad_cluster = ClusterTopology {
            nodes: vec![test_node("w1", 80 * 1024 * 1024 * 1024), bad_node.clone()],
        };
        let workers = vec![WorkerState {
            node: bad_node,
            free_vram_bytes: 0,
            sm_utilization_pct: 0.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: false,
            worker_epoch: 1,
        }];
        assert!(matches!(
            planner.build_stage_dag_with_workers(&plan, &unhealthy_bad_cluster, &workers),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn build_stage_dag_with_workers_marks_untelemetered_zero_vram_as_low_vram() {
        let planner = DistributedPhysicalPlanner::default();
        let sort_plan = LogicalPlan::Sort {
            by: vec!["id".into()],
            input: Box::new(scan("events")),
        };
        let node_a = test_node("w1", 0);
        let node_b = test_node("w2", 0);
        let cluster = ClusterTopology {
            nodes: vec![node_b.clone(), node_a.clone()],
        };
        // w1 has telemetry (0 VRAM -> low_vram=true), w2 has no telemetry (0 VRAM -> must also be low_vram=true).
        // With consistent low_vram, w1 sorts before w2 by node_id and is chosen as gather node.
        let workers = vec![WorkerState {
            node: node_a,
            free_vram_bytes: 0,
            sm_utilization_pct: 0.0,
            active_stages: 0,
            last_heartbeat_ms: 100,
            healthy: true,
            worker_epoch: 1,
        }];
        let dag = planner
            .build_stage_dag_with_workers(&sort_plan, &cluster, &workers)
            .unwrap();
        assert_eq!(dag.tier, ExecutionTier::Host);
        assert_eq!(
            dag.root_stage().unwrap().target_nodes,
            vec!["w1".to_string()]
        );
    }

    #[test]
    fn has_external_exchange_refs_distinguishes_self_contained_and_partial_dags() {
        let planner = DistributedPhysicalPlanner::default();
        let cluster = ClusterTopology {
            nodes: vec![test_node("w1", 80 * 1024 * 1024 * 1024)],
        };

        let self_contained = planner.build_stage_dag(&scan("events"), &cluster).unwrap();
        assert!(!self_contained.has_external_exchange_refs());
        assert!(StageDag::from_json_bytes(&self_contained.to_json_bytes().unwrap()).is_ok());

        let partial = planner
            .build_stage_dag(
                &LogicalPlan::ExchangeScan {
                    stage_id: StageId(7),
                },
                &cluster,
            )
            .unwrap();
        assert!(partial.has_external_exchange_refs());
        assert!(matches!(
            StageDag::from_json_bytes(&partial.to_json_bytes().unwrap()),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn query_stage_and_dag_deny_unknown_fields_and_enforce_320_nesting() {
        // 128-deep valid LogicalPlan still round-trips under MAX_JSON_NESTING = 320.
        let mut plan = scan("events");
        for _ in 1..bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH {
            plan = LogicalPlan::Projection {
                exprs: vec![],
                input: Box::new(plan),
            };
        }
        let stage = QueryStage {
            stage_id: StageId(0),
            plan,
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        };
        let stage_json = stage.to_json_bytes().unwrap();
        assert_eq!(QueryStage::from_json_bytes(&stage_json).unwrap(), stage);

        let dag = StageDag {
            stages: vec![stage.clone()],
            edges: vec![],
            tier: ExecutionTier::Gpu,
            total_cost: 1.0,
        };
        let dag_json = dag.to_json_bytes().unwrap();
        assert_eq!(StageDag::from_json_bytes(&dag_json).unwrap(), dag);

        // Unknown fields are rejected on both QueryStage and StageDag.
        let stage_with_extra = format!(
            "{},\"unknown_extra\":[[[1]]]}}",
            std::str::from_utf8(&stage_json[..stage_json.len() - 1]).unwrap()
        );
        assert!(matches!(
            QueryStage::from_json_bytes(stage_with_extra.as_bytes()),
            Err(BoltError::Serialization(_))
        ));

        let dag_with_extra = format!(
            "{},\"unknown_extra\":{{}}}}",
            std::str::from_utf8(&dag_json[..dag_json.len() - 1]).unwrap()
        );
        assert!(matches!(
            StageDag::from_json_bytes(dag_with_extra.as_bytes()),
            Err(BoltError::Serialization(_))
        ));

        // Nesting depth > 320 is rejected before serde_json runs.
        let deep = format!("{}{}", "[".repeat(321), "]".repeat(321));
        assert!(matches!(
            QueryStage::from_json_bytes(deep.as_bytes()),
            Err(BoltError::Serialization(_))
        ));
    }

    #[test]
    fn stage_dag_from_json_rejects_empty_stages() {
        let empty = StageDag {
            stages: vec![],
            edges: vec![],
            tier: ExecutionTier::Gpu,
            total_cost: 0.0,
        };
        let json = empty.to_json_bytes().unwrap();
        assert!(matches!(
            StageDag::from_json_bytes(&json),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn heterogeneous_zero_vram_join_credits_scan_spill() {
        let mut planner = DistributedPhysicalPlanner::default();
        let left_stats = TableStats::new(ColumnStats::new(100, 0.0, vec![], vec![], 1_000), 10);
        let right_stats = TableStats::new(ColumnStats::new(100, 0.0, vec![], vec![], 10_000), 10);
        planner.register_table_stats("l", left_stats.clone());
        planner.register_table_stats("r", right_stats.clone());
        let cluster = ClusterTopology {
            nodes: vec![test_node("w1", 80 * 1024 * 1024 * 1024), test_node("w2", 0)],
        };
        let join_plan = LogicalPlan::Join {
            left: Box::new(scan("l")),
            right: Box::new(scan("r")),
            on_left: "k".into(),
            on_right: "k".into(),
        };
        let dag = planner.build_stage_dag(&join_plan, &cluster).unwrap();
        let join_stage = dag.root_stage().unwrap();
        let decision = planner.cbo.estimate_join_with_row_widths(
            &left_stats.column_stats,
            left_stats.avg_row_bytes,
            &right_stats.column_stats,
            right_stats.avg_row_bytes,
            &cluster,
        );
        // The join stage should exclude HBM and credit the overlapping scan zero_vram_spill
        // rather than double-counting it on top of the scan stages' spill cost.
        let mut expected = decision.cost;
        expected.hbm_sec = 0.0;
        let scan_spill = (left_stats.estimated_bytes() + right_stats.estimated_bytes()) / 2;
        expected.pcie_sec =
            (expected.pcie_sec - planner.cbo.cost_vector(0, 0, 0, scan_spill).pcie_sec).max(0.0);
        let expected_cost = expected.total(&planner.cbo.weights);
        assert!(
            (join_stage.estimated_cost - expected_cost).abs() <= 1e-12,
            "got {} expected {}",
            join_stage.estimated_cost,
            expected_cost
        );
    }
}
