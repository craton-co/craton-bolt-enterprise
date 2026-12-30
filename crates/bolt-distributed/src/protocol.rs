// SPDX-License-Identifier: BUSL-1.1

//! Coordinator ↔ Worker control protocol, telemetry tracking, barrier
//! coordination, and cancellation propagation.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::sync::Arc;

use bolt_core_spi::{BoltError, BoltResult, ClusterTopology, NodeInfo, QueryId, StageId};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::planner::QueryStage;

/// Maximum UTF-8 byte length permitted for worker `node_id`.
const MAX_NODE_ID_BYTES: usize = 1024;
/// Maximum UTF-8 byte length permitted for `NodeInfo::endpoint`.
const MAX_ENDPOINT_BYTES: usize = 2048;
/// Maximum number of GPUs permitted per registered worker node.
const MAX_GPUS_PER_NODE: usize = 1024;
/// Maximum UTF-8 byte length retained for `CancelQuery::reason`.
const MAX_CANCEL_REASON_BYTES: usize = 4096;

pub(crate) fn validate_node_id(node_id: &str) -> BoltResult<&str> {
    if node_id.len() > MAX_NODE_ID_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "worker node_id ({} bytes) exceeds maximum ({MAX_NODE_ID_BYTES} bytes)",
            node_id.len()
        )));
    }
    let trimmed = node_id.trim();
    if trimmed.is_empty() {
        return Err(BoltError::InvalidArgument(
            "worker node_id cannot be empty".into(),
        ));
    }
    if trimmed != node_id {
        return Err(BoltError::InvalidArgument(format!(
            "worker node_id '{node_id}' cannot have leading or trailing whitespace"
        )));
    }
    if node_id.chars().any(char::is_control) {
        return Err(BoltError::InvalidArgument(format!(
            "worker node_id {node_id:?} cannot contain control characters"
        )));
    }
    Ok(node_id)
}

fn validate_node_info(node: &NodeInfo) -> BoltResult<()> {
    validate_node_id(&node.node_id)?;
    if node.endpoint.trim().is_empty() {
        return Err(BoltError::InvalidArgument(format!(
            "worker '{}' endpoint cannot be empty",
            node.node_id
        )));
    }
    if node.endpoint.chars().any(char::is_control) {
        return Err(BoltError::InvalidArgument(format!(
            "worker '{}' endpoint {:?} cannot contain control characters",
            node.node_id, node.endpoint
        )));
    }
    if node.endpoint.len() > MAX_ENDPOINT_BYTES {
        return Err(BoltError::InvalidArgument(format!(
            "worker '{}' endpoint ({} bytes) exceeds maximum ({MAX_ENDPOINT_BYTES} bytes)",
            node.node_id,
            node.endpoint.len()
        )));
    }
    if node.gpus.len() > MAX_GPUS_PER_NODE {
        return Err(BoltError::InvalidArgument(format!(
            "worker '{}' gpu count ({}) exceeds maximum ({MAX_GPUS_PER_NODE})",
            node.node_id,
            node.gpus.len()
        )));
    }
    let mut seen = HashSet::with_capacity(node.gpus.len());
    for &gpu in &node.gpus {
        if !seen.insert(gpu) {
            return Err(BoltError::InvalidArgument(format!(
                "worker '{}' contains duplicate gpu {gpu:?}",
                node.node_id
            )));
        }
    }
    Ok(())
}

fn truncate_utf8(mut s: String, max_bytes: usize) -> String {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
    s
}

fn check_sender(expected_sender: Option<&str>, node_id: &str) -> BoltResult<()> {
    if let Some(expected) = expected_sender {
        if node_id != expected {
            return Err(BoltError::SecurityViolation(format!(
                "sender '{expected}' cannot act as '{node_id}'"
            )));
        }
    }
    Ok(())
}

fn hash_token(token: &str) -> [u8; 32] {
    Sha256::digest(token.as_bytes()).into()
}

/// Maximum number of historical cancelled query IDs retained for heartbeat ACKs.
const MAX_CANCELLED_HISTORY: usize = 10_000;
/// Maximum number of queued outbound control messages per worker.
const MAX_OUTBOX_PER_WORKER: usize = 4096;
/// Maximum number of concurrently registered worker nodes.
const MAX_WORKERS: usize = 4096;
/// Maximum number of queries retained in `query_nodes` for post-barrier cancel propagation.
const MAX_QUERY_NODES_HISTORY: usize = 16_384;
/// Maximum number of released stages remembered until their query completes or is cancelled.
const MAX_RELEASED_STAGES: usize = 16_384;
/// Maximum number of concurrently active dispatched stages retained by [`Coordinator`].
pub const MAX_ACTIVE_STAGES: usize = 65_536;

/// Control-plane message sent between [`Coordinator`] and workers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ControlMessage {
    /// Run every partition `i` with `stage.target_nodes[i]` equal to the receiving worker.
    ///
    /// The same stage can arrive again, after a lost reply or with a new `target_nodes` list after
    /// a peer failed: the worker takes the newest list and starts only partitions it has not run.
    DispatchStage {
        query_id: QueryId,
        stage: Arc<QueryStage>,
    },
    Heartbeat {
        node_id: String,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
    },
    StageBarrier {
        query_id: QueryId,
        stage_id: StageId,
        node_id: String,
        /// Index into `target_nodes` of the finished partition. May be left out while the worker
        /// runs exactly one partition of the stage and never lost one to a redispatch.
        #[serde(default)]
        partition: Option<usize>,
    },
    CancelQuery {
        query_id: QueryId,
        reason: String,
    },
}

/// Pending messages for one worker, returned by [`Coordinator::poll_outbox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutboxBatch {
    pub messages: Vec<ControlMessage>,
    /// Pass this to the next poll to confirm that `messages` arrived.
    pub last_seq: u64,
}

/// Coordinator response to a [`ControlMessage`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ControlResponse {
    StageAccepted {
        query_id: QueryId,
        stage_id: StageId,
        node_id: String,
    },
    HeartbeatAck {
        node_id: String,
        cancelled_queries: Vec<QueryId>,
    },
    BarrierStatus {
        query_id: QueryId,
        stage_id: StageId,
        arrived: usize,
        expected: usize,
        released: bool,
    },
    CancelAck {
        query_id: QueryId,
        notified_nodes: Vec<String>,
    },
}

/// Live worker registration and hardware telemetry tracked by [`Coordinator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerState {
    pub node: NodeInfo,
    pub free_vram_bytes: u64,
    pub sm_utilization_pct: f32,
    pub active_stages: usize,
    pub last_heartbeat_ms: u64,
    pub healthy: bool,
    /// Monotonic worker lease epoch preventing stale heartbeats/re-registrations
    /// from resurrecting dead or superseded workers.
    #[serde(default)]
    pub worker_epoch: u64,
}

#[derive(Debug, Default)]
struct CancelledQueue {
    order: VecDeque<QueryId>,
    set: HashSet<QueryId>,
}

impl CancelledQueue {
    fn push(&mut self, query_id: QueryId, max_len: usize) {
        if self.set.insert(query_id) {
            self.order.push_back(query_id);
            while self.order.len() > max_len {
                if let Some(evicted) = self.order.pop_front() {
                    self.set.remove(&evicted);
                }
            }
        }
    }

    fn into_vec(self) -> Vec<QueryId> {
        self.order.into_iter().collect()
    }
}

type StageKey = (QueryId, StageId);

#[derive(Debug, Clone)]
struct ActiveStage {
    targets: BTreeSet<Arc<str>>,
    stage: Arc<QueryStage>,
    /// Partitions (indices into `stage.target_nodes`) that reached the barrier.
    arrived: BTreeSet<usize>,
    /// Workers that lost a partition to a redispatch; a late barrier may still be about that one.
    moved_from: BTreeSet<String>,
}

#[derive(Debug)]
struct ReleasedStage {
    age: u64,
    targets: BTreeSet<Arc<str>>,
    target_nodes: Vec<String>,
}

/// Released stages of unfinished queries, oldest dropped first beyond [`MAX_RELEASED_STAGES`].
#[derive(Debug, Default)]
struct ReleasedStages {
    by_key: BTreeMap<StageKey, ReleasedStage>,
    by_age: BTreeMap<u64, StageKey>,
    next_age: u64,
    /// Backoff length preventing O(N^2) rescans when `> MAX_RELEASED_STAGES` stages belong to active queries.
    next_evict_len: usize,
}

impl ReleasedStages {
    fn insert(
        &mut self,
        key: StageKey,
        active: ActiveStage,
        dispatched: &BTreeMap<StageKey, ActiveStage>,
    ) {
        self.remove(&key);
        let age = self.next_age;
        self.next_age += 1;
        self.by_age.insert(age, key);
        self.by_key.insert(
            key,
            ReleasedStage {
                age,
                target_nodes: active.stage.target_nodes.clone(),
                targets: active.targets,
            },
        );
        if self.by_key.len() > MAX_RELEASED_STAGES && self.by_key.len() >= self.next_evict_len {
            let mut scanned = self.by_age.len();
            while self.by_key.len() > MAX_RELEASED_STAGES && scanned > 0 {
                scanned -= 1;
                let Some((_, oldest)) = self.by_age.pop_first() else {
                    break;
                };
                if Coordinator::has_active_stages(dispatched, oldest.0) {
                    let new_age = self.next_age;
                    self.next_age += 1;
                    self.by_age.insert(new_age, oldest);
                    if let Some(entry) = self.by_key.get_mut(&oldest) {
                        entry.age = new_age;
                    }
                } else {
                    self.by_key.remove(&oldest);
                }
            }
            self.next_evict_len = if self.by_key.len() > MAX_RELEASED_STAGES {
                self.by_key.len().saturating_add(1024)
            } else {
                0
            };
        }
    }

    fn remove(&mut self, key: &StageKey) {
        if let Some(stage) = self.by_key.remove(key) {
            self.by_age.remove(&stage.age);
            if self.by_key.len() <= MAX_RELEASED_STAGES {
                self.next_evict_len = 0;
            }
        }
    }

    fn remove_query(&mut self, query_id: QueryId) {
        for key in query_stage_keys(&self.by_key, query_id) {
            self.remove(&key);
        }
    }
}

fn query_stage_keys<V>(stages: &BTreeMap<StageKey, V>, query_id: QueryId) -> Vec<StageKey> {
    stages
        .range((query_id, StageId(0))..=(query_id, StageId(u64::MAX)))
        .map(|(key, _)| *key)
        .collect()
}

/// Partition of `stage_id` that `node_id` reports as finished.
fn barrier_partition(
    stage_id: StageId,
    target_nodes: &[String],
    node_id: &str,
    partition: Option<usize>,
) -> BoltResult<usize> {
    let mut owned = target_nodes
        .iter()
        .enumerate()
        .filter(|(_, target)| *target == node_id)
        .map(|(idx, _)| idx);
    let Some(partition) = partition else {
        let only = owned.next().ok_or_else(|| {
            BoltError::InvalidArgument(format!(
                "node '{node_id}' is not a target of stage {stage_id:?}"
            ))
        })?;
        if owned.next().is_some() {
            return Err(BoltError::Conflict(format!(
                "node '{node_id}' runs several partitions of stage {stage_id:?}; the barrier must name one"
            )));
        }
        return Ok(only);
    };
    if !owned.any(|idx| idx == partition) {
        return Err(BoltError::InvalidArgument(format!(
            "node '{node_id}' does not run partition {partition} of stage {stage_id:?}"
        )));
    }
    Ok(partition)
}

#[derive(Debug, Default)]
struct StageState {
    dispatched: BTreeMap<StageKey, ActiveStage>,
    released: ReleasedStages,
    /// Active nodes participating in each query (for cancel propagation even after a stage barrier releases).
    query_nodes: BTreeMap<QueryId, BTreeSet<Arc<str>>>,
    /// Insertion order for `query_nodes` to bound history when `complete_query` is omitted.
    query_nodes_order: VecDeque<QueryId>,
    /// Backoff length preventing O(N^2) rescans when `> MAX_QUERY_NODES_HISTORY` queries are active.
    query_nodes_next_evict_len: usize,
    cancelled: BTreeSet<QueryId>,
    cancelled_order: VecDeque<QueryId>,
}

impl StageState {
    fn take_active(&mut self, query_id: QueryId) -> Vec<ActiveStage> {
        query_stage_keys(&self.dispatched, query_id)
            .iter()
            .filter_map(|key| self.dispatched.remove(key))
            .collect()
    }

    fn add_query_nodes(&mut self, query_id: QueryId, nodes: &BTreeSet<Arc<str>>) {
        if !self.query_nodes.contains_key(&query_id) {
            self.query_nodes_order.push_back(query_id);
        }
        self.query_nodes
            .entry(query_id)
            .or_default()
            .extend(nodes.iter().cloned());
    }

    /// Unfinished queries that lose data with this worker: a running partition or finished output.
    fn queries_on(&self, node_id: &str) -> BTreeSet<QueryId> {
        let active = self.dispatched.iter().map(|(key, s)| (key, &s.targets));
        let released = self
            .released
            .by_key
            .iter()
            .map(|(key, s)| (key, &s.targets));
        active
            .chain(released)
            .filter(|(_, targets)| targets.contains(node_id))
            .map(|((query_id, _), _)| *query_id)
            .collect()
    }
}

#[derive(Debug, Default)]
struct WorkerDirectory {
    workers: BTreeMap<Arc<str>, WorkerState>,
    worker_epochs: BTreeMap<Arc<str>, u64>,
    worker_epoch_order: VecDeque<Arc<str>>,
    worker_tokens: BTreeMap<Arc<str>, [u8; 32]>,
    worker_next_tokens: BTreeMap<Arc<str>, [u8; 32]>,
    /// Latched to `true` once auth is enabled so unregistering all workers never downgrades auth.
    require_auth: bool,
    /// Monotonic cutoff timestamp from the most recent `mark_stale_workers` call.
    last_stale_cutoff_ms: u64,
    /// Per-worker cancelled query IDs drained on the next `HeartbeatAck`.
    worker_cancelled: BTreeMap<Arc<str>, CancelledQueue>,
    /// Workers marked unhealthy by `redispatch_failed_worker_stages` that require a strictly
    /// newer timestamp or higher lease epoch before a heartbeat can restore `healthy = true`.
    redispatched_unhealthy: BTreeSet<Arc<str>>,
}

/// Messages stay queued until the worker acknowledges them.
#[derive(Debug, Default)]
struct WorkerOutbox {
    cancel_outbox: VecDeque<(u64, ControlMessage)>,
    dispatch_outbox: VecDeque<(u64, ControlMessage)>,
    last_seq: u64,
    delivered_seq: u64,
}

impl WorkerOutbox {
    fn next_seq(&mut self) -> u64 {
        self.last_seq += 1;
        self.last_seq
    }

    fn push_dispatch(&mut self, query_id: QueryId, stage: &Arc<QueryStage>) {
        let seq = self.next_seq();
        let stage = Arc::clone(stage);
        self.dispatch_outbox
            .push_back((seq, ControlMessage::DispatchStage { query_id, stage }));
    }

    fn push_cancel(&mut self, node_id: &str, msg: ControlMessage) {
        if let ControlMessage::CancelQuery { query_id, reason } = &msg {
            if let Some((
                _,
                ControlMessage::CancelQuery {
                    reason: existing_reason,
                    ..
                },
            )) = self.cancel_outbox.iter_mut().find(|(seq, m)| {
                *seq > self.delivered_seq
                    && matches!(m, ControlMessage::CancelQuery { query_id: q, .. } if q == query_id)
            }) {
                *existing_reason = reason.clone();
                return;
            }
        }
        while self.cancel_outbox.len() >= MAX_OUTBOX_PER_WORKER {
            tracing::error!(
                node_id = %node_id,
                queue_len = self.cancel_outbox.len(),
                "worker cancel outbox full; dropping oldest CancelQuery"
            );
            self.cancel_outbox.pop_front();
        }
        let seq = self.next_seq();
        self.cancel_outbox.push_back((seq, msg));
    }

    fn purge_dispatches(&mut self, obsolete: impl Fn(&StageKey) -> bool) {
        self.dispatch_outbox.retain(|(_, msg)| {
            !matches!(
                msg,
                ControlMessage::DispatchStage { query_id, stage }
                    if obsolete(&(*query_id, stage.stage_id))
            )
        });
    }

    fn poll(&mut self, acked_seq: u64) -> BoltResult<OutboxBatch> {
        if acked_seq > self.delivered_seq {
            return Err(BoltError::InvalidArgument(format!(
                "outbox sequence {acked_seq} was never delivered (last delivered: {})",
                self.delivered_seq
            )));
        }
        self.cancel_outbox.retain(|(seq, _)| *seq > acked_seq);
        self.dispatch_outbox.retain(|(seq, _)| *seq > acked_seq);
        self.delivered_seq = self.last_seq;
        let pending = self.cancel_outbox.iter().chain(&self.dispatch_outbox);
        Ok(OutboxBatch {
            messages: pending.map(|(_, msg)| msg.clone()).collect(),
            last_seq: self.last_seq,
        })
    }
}

type Outboxes = BTreeMap<Arc<str>, WorkerOutbox>;

/// Stateful coordinator managing worker registration, telemetry, stage dispatch,
/// barriers, and cancellation propagation.
///
/// # Lock Ordering
///
/// Whenever multiple locks are held simultaneously, they MUST be acquired in the
/// strict total order `stages -> workers -> outbox`. Reversing this order is
/// forbidden.
#[derive(Debug, Default)]
pub struct Coordinator {
    stages: Mutex<StageState>,
    workers: Mutex<WorkerDirectory>,
    outbox: Mutex<Outboxes>,
}

impl Coordinator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a coordinator with worker authentication permanently required from startup.
    pub fn with_auth_required() -> Self {
        Self {
            stages: Mutex::new(StageState::default()),
            workers: Mutex::new(WorkerDirectory {
                require_auth: true,
                ..Default::default()
            }),
            outbox: Mutex::new(BTreeMap::new()),
        }
    }

    /// Register or refresh a worker node.
    /// Rejects `now_ms` earlier than the coordinator's monotonic stale cutoff
    /// or earlier than the worker's `last_heartbeat_ms`.
    pub fn register_worker(&self, node: NodeInfo, now_ms: u64) -> BoltResult<()> {
        self.register_worker_common(node, None, None, now_ms)
    }

    /// Register or refresh a worker node with a monotonic lease `epoch`.
    ///
    /// A higher epoch than before means the worker process restarted and lost its state, so queries
    /// with a running stage or finished output on it are cancelled, as in [`Self::unregister_worker`].
    /// Rejects stale epochs lower than the worker's highest seen epoch as well as
    /// out-of-order `now_ms` timestamps.
    pub fn register_worker_with_epoch(
        &self,
        node: NodeInfo,
        epoch: u64,
        now_ms: u64,
    ) -> BoltResult<()> {
        self.register_worker_common(node, None, Some(epoch), now_ms)
    }

    fn register_worker_common(
        &self,
        node: NodeInfo,
        token: Option<String>,
        epoch: Option<u64>,
        now_ms: u64,
    ) -> BoltResult<()> {
        validate_node_info(&node)?;
        let token_hash = match token {
            Some(tok) => {
                if tok.trim().is_empty() {
                    return Err(BoltError::InvalidArgument(
                        "worker auth token cannot be empty".into(),
                    ));
                }
                Some(hash_token(&tok))
            }
            None => None,
        };
        let total_vram = node
            .vram_bytes_per_gpu
            .saturating_mul(node.gpus.len() as u64);
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        let mut is_existing_token = false;
        if let Some(hash) = &token_hash {
            if workers.worker_tokens.contains_key(node.node_id.as_str()) {
                if !Self::token_matches_locked(&workers, &node.node_id, hash) {
                    return Err(BoltError::SecurityViolation(format!(
                        "worker '{}' is already registered with a different auth token",
                        node.node_id
                    )));
                }
                is_existing_token = true;
            } else if workers.workers.contains_key(node.node_id.as_str()) {
                return Err(BoltError::SecurityViolation(format!(
                    "worker '{}' is already registered without an auth token; unregister it first",
                    node.node_id
                )));
            }
        } else if workers.require_auth {
            return Err(BoltError::PermissionDenied(
                "worker authentication is required; use register_worker_with_token".into(),
            ));
        }
        let worker_epoch =
            Self::validate_registration_locked(&mut workers, &node.node_id, epoch, now_ms)?;
        let node_id: Arc<str> = workers
            .workers
            .get_key_value(node.node_id.as_str())
            .map(|(k, _)| Arc::clone(k))
            .unwrap_or_else(|| Arc::from(node.node_id.as_str()));
        let previous = workers.workers.insert(
            Arc::clone(&node_id),
            WorkerState {
                node,
                free_vram_bytes: total_vram,
                sm_utilization_pct: 0.0,
                active_stages: 0,
                last_heartbeat_ms: now_ms,
                healthy: true,
                worker_epoch,
            },
        );
        workers.redispatched_unhealthy.remove(node_id.as_ref());
        if let Some(hash) = token_hash {
            workers.require_auth = true;
            if !is_existing_token {
                workers.worker_tokens.insert(Arc::clone(&node_id), hash);
            }
        }
        let mut outbox = self.outbox.lock();
        outbox.entry(Arc::clone(&node_id)).or_default();
        if previous.is_some_and(|w| w.worker_epoch < worker_epoch) {
            Self::reset_restarted_worker(&mut stages, &mut workers, &mut outbox, &node_id);
        }
        Ok(())
    }

    fn validate_registration_locked(
        workers: &mut WorkerDirectory,
        node_id: &str,
        epoch: Option<u64>,
        now_ms: u64,
    ) -> BoltResult<u64> {
        if now_ms < workers.last_stale_cutoff_ms {
            return Err(BoltError::Conflict(format!(
                "worker '{node_id}' registration timestamp {now_ms} is older than stale cutoff {}",
                workers.last_stale_cutoff_ms
            )));
        }
        if let Some(existing) = workers.workers.get(node_id) {
            if now_ms < existing.last_heartbeat_ms {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' registration timestamp {now_ms} is older than last heartbeat {}",
                    existing.last_heartbeat_ms
                )));
            }
            // Mirror heartbeat fencing: redispatched workers require a strictly newer timestamp
            // or higher epoch before re-registration can mark them healthy again.
            if workers.redispatched_unhealthy.contains(node_id)
                && now_ms == existing.last_heartbeat_ms
                && epoch.is_none_or(|e| e == existing.worker_epoch)
            {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' was marked unhealthy by redispatch; registration requires a newer timestamp or higher epoch"
                )));
            }
            if epoch.is_none() && existing.worker_epoch > 0 && !existing.healthy {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' is unhealthy with lease epoch {}; re-registration requires an explicit epoch",
                    existing.worker_epoch
                )));
            }
        } else if epoch.is_none() {
            if let Some(&prev_epoch) = workers.worker_epochs.get(node_id) {
                if prev_epoch > 0 {
                    return Err(BoltError::Conflict(format!(
                        "worker '{node_id}' was previously fenced with lease epoch {prev_epoch}; re-registration requires an explicit epoch"
                    )));
                }
            }
        }
        let prev_epoch = workers
            .workers
            .get(node_id)
            .map(|w| w.worker_epoch)
            .or_else(|| workers.worker_epochs.get(node_id).copied());
        if let (Some(req_epoch), Some(min_epoch)) = (epoch, prev_epoch) {
            if req_epoch < min_epoch {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' lease epoch {req_epoch} is older than current epoch {min_epoch}"
                )));
            }
        }
        if !workers.workers.contains_key(node_id) && workers.workers.len() >= MAX_WORKERS {
            return Err(BoltError::Conflict(format!(
                "registered worker limit ({MAX_WORKERS}) reached"
            )));
        }
        let resolved_epoch = epoch.or(prev_epoch).unwrap_or(0);
        if workers.worker_epochs.remove(node_id).is_some() {
            workers
                .worker_epoch_order
                .retain(|id| id.as_ref() != node_id);
        }
        Ok(resolved_epoch)
    }

    /// Register a worker node bound to a shared authentication token atomically.
    /// Latches authentication mode on permanently, rejects overwriting an existing
    /// worker's token with a different value, and rejects `now_ms` earlier than the
    /// coordinator's monotonic stale cutoff or the worker's `last_heartbeat_ms`.
    pub fn register_worker_with_token(
        &self,
        node: NodeInfo,
        token: impl Into<String>,
        now_ms: u64,
    ) -> BoltResult<()> {
        self.register_worker_common(node, Some(token.into()), None, now_ms)
    }

    /// Register a worker node bound to a shared authentication token and an explicit
    /// monotonic lease `epoch` atomically.
    /// Latches authentication mode on permanently, rejects stale lease epochs lower
    /// than the worker's highest seen epoch, and enforces token immutability and
    /// monotonic `now_ms` ordering.
    pub fn register_worker_with_token_and_epoch(
        &self,
        node: NodeInfo,
        token: impl Into<String>,
        epoch: u64,
        now_ms: u64,
    ) -> BoltResult<()> {
        self.register_worker_common(node, Some(token.into()), Some(epoch), now_ms)
    }

    /// Record a worker heartbeat guarded by a monotonic lease `epoch`.
    /// Ignores heartbeats whose `epoch` is lower than the worker's current epoch. A higher one is
    /// handled as a worker restart, see [`Self::register_worker_with_epoch`].
    pub fn heartbeat_with_epoch(
        &self,
        node_id: impl Into<String>,
        epoch: u64,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
        now_ms: u64,
    ) -> BoltResult<ControlResponse> {
        let node_id = node_id.into();
        validate_node_id(&node_id)?;
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        if workers.require_auth {
            return Err(BoltError::PermissionDenied(
                "worker authentication is required; use heartbeat_with_token_and_epoch".into(),
            ));
        }
        self.record_epoched_heartbeat(
            &mut stages,
            &mut workers,
            node_id,
            free_vram_bytes,
            sm_utilization_pct,
            active_stages,
            now_ms,
            epoch,
        )
    }

    /// Record an authenticated worker heartbeat guarded by a monotonic lease `epoch`.
    /// Enforces active or staged-rotation token validation, epoch fencing, and
    /// monotonic `now_ms` ordering.
    #[allow(clippy::too_many_arguments)]
    pub fn heartbeat_with_token_and_epoch(
        &self,
        sender_node_id: &str,
        token: &str,
        epoch: u64,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
        now_ms: u64,
    ) -> BoltResult<ControlResponse> {
        validate_node_id(sender_node_id)?;
        let token_hash = hash_token(token);
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        Self::verify_worker_token_locked(&workers, sender_node_id, &token_hash)?;
        self.record_epoched_heartbeat(
            &mut stages,
            &mut workers,
            sender_node_id.to_string(),
            free_vram_bytes,
            sm_utilization_pct,
            active_stages,
            now_ms,
            epoch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_epoched_heartbeat(
        &self,
        stages: &mut StageState,
        workers: &mut WorkerDirectory,
        node_id: String,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
        now_ms: u64,
        epoch: u64,
    ) -> BoltResult<ControlResponse> {
        let current_epoch = |workers: &WorkerDirectory| {
            workers
                .workers
                .get(node_id.as_str())
                .map(|w| w.worker_epoch)
        };
        let before = current_epoch(workers);
        let ack = Self::record_heartbeat_locked(
            workers,
            node_id.clone(),
            free_vram_bytes,
            sm_utilization_pct,
            active_stages,
            now_ms,
            Some(epoch),
        )?;
        if before < current_epoch(workers) {
            Self::reset_restarted_worker(stages, workers, &mut self.outbox.lock(), &node_id);
        }
        Ok(ack)
    }

    fn reset_restarted_worker(
        stages: &mut StageState,
        workers: &mut WorkerDirectory,
        outbox: &mut Outboxes,
        node_id: &str,
    ) {
        Self::cancel_queries_on_worker(stages, workers, outbox, node_id, "restarted");
        for nodes in stages.query_nodes.values_mut() {
            nodes.remove(node_id);
        }
        stages.query_nodes.retain(|_, nodes| !nodes.is_empty());
        if stages.query_nodes.len() <= MAX_QUERY_NODES_HISTORY {
            stages.query_nodes_next_evict_len = 0;
        }
        if let Some(wb) = outbox.get_mut(node_id) {
            *wb = WorkerOutbox::default();
        }
        workers.worker_cancelled.remove(node_id);
    }

    fn cancel_queries_on_worker(
        stages: &mut StageState,
        workers: &mut WorkerDirectory,
        outbox: &mut Outboxes,
        node_id: &str,
        event: &str,
    ) {
        for query_id in stages.queries_on(node_id) {
            Self::cancel_query_locked(
                stages,
                workers,
                outbox,
                query_id,
                format!("worker '{node_id}' {event} while the query was running"),
            );
        }
    }

    /// Stage a replacement SHA-256 token digest for `node_id` so both the current and
    /// next tokens are accepted during a zero-downtime credential rotation window.
    pub fn rotate_worker_token(
        &self,
        node_id: &str,
        next_token: impl Into<String>,
    ) -> BoltResult<()> {
        validate_node_id(node_id)?;
        let next_token = next_token.into();
        if next_token.trim().is_empty() {
            return Err(BoltError::InvalidArgument(
                "next worker auth token cannot be empty".into(),
            ));
        }
        let next_hash = hash_token(&next_token);
        let mut workers = self.workers.lock();
        let interned_id = workers
            .worker_tokens
            .get_key_value(node_id)
            .map(|(k, _)| Arc::clone(k))
            .ok_or_else(|| {
                BoltError::NotFound(format!("no auth token registered for '{node_id}'"))
            })?;
        workers.worker_next_tokens.insert(interned_id, next_hash);
        Ok(())
    }

    /// Promote a staged replacement token to active and drop the previous token digest.
    pub fn commit_token_rotation(&self, node_id: &str) -> BoltResult<()> {
        validate_node_id(node_id)?;
        let mut workers = self.workers.lock();
        let interned_id = workers
            .worker_tokens
            .get_key_value(node_id)
            .map(|(k, _)| Arc::clone(k))
            .ok_or_else(|| {
                BoltError::NotFound(format!("no auth token registered for '{node_id}'"))
            })?;
        let next_hash = workers.worker_next_tokens.remove(node_id).ok_or_else(|| {
            BoltError::Conflict(format!("no pending token rotation for '{node_id}'"))
        })?;
        workers.worker_tokens.insert(interned_id, next_hash);
        Ok(())
    }

    /// Unregister a worker node, cancelling unfinished queries with a running stage or finished
    /// stage output on it, so remaining peers are notified via `CancelQuery` instead of proceeding
    /// with missing partitions.
    pub fn unregister_worker(&self, node_id: &str) -> bool {
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        let mut outbox = self.outbox.lock();
        let removed_entry = workers.workers.remove_entry(node_id);
        let Some((interned_id, state)) = removed_entry else {
            return false;
        };
        if state.worker_epoch > 0 {
            if !workers.worker_epochs.contains_key(interned_id.as_ref()) {
                while workers.worker_epochs.len() >= MAX_WORKERS {
                    let Some(oldest) = workers.worker_epoch_order.pop_front() else {
                        break;
                    };
                    workers.worker_epochs.remove(oldest.as_ref());
                }
                workers
                    .worker_epoch_order
                    .push_back(Arc::clone(&interned_id));
            }
            workers
                .worker_epochs
                .insert(interned_id, state.worker_epoch);
        }
        outbox.remove(node_id);
        workers.worker_tokens.remove(node_id);
        workers.worker_next_tokens.remove(node_id);
        workers.worker_cancelled.remove(node_id);
        workers.redispatched_unhealthy.remove(node_id);

        Self::cancel_queries_on_worker(
            &mut stages,
            &mut workers,
            &mut outbox,
            node_id,
            "unregistered",
        );

        for nodes in stages.query_nodes.values_mut() {
            nodes.remove(node_id);
        }
        stages.query_nodes.retain(|_, nodes| !nodes.is_empty());
        if stages.query_nodes.len() <= MAX_QUERY_NODES_HISTORY {
            stages.query_nodes_next_evict_len = 0;
        }
        true
    }

    /// Mark a query completed, releasing all retained stage/barrier/node tracking state.
    pub fn complete_query(&self, query_id: QueryId) {
        let mut stages = self.stages.lock();
        let active_stages = stages.take_active(query_id);
        if !active_stages.is_empty() {
            let mut targets = BTreeSet::new();
            for active in active_stages {
                targets.extend(active.targets);
            }
            // Undelivered dispatches would make workers run a stage nobody waits for.
            Self::purge_dispatches(&mut self.outbox.lock(), &targets, |key| key.0 == query_id);
        }
        stages.released.remove_query(query_id);
        stages.query_nodes.remove(&query_id);
        if stages.query_nodes.len() <= MAX_QUERY_NODES_HISTORY {
            stages.query_nodes_next_evict_len = 0;
        }
    }

    /// Dispatch a query stage to its target workers as the coordinator.
    /// Works in both authenticated and unauthenticated modes.
    pub fn dispatch_stage(
        &self,
        query_id: QueryId,
        stage: impl Into<Arc<QueryStage>>,
    ) -> BoltResult<ControlResponse> {
        let mut stages = self.stages.lock();
        let workers = self.workers.lock();
        Self::dispatch_stage_locked(&mut stages, &workers, &self.outbox, query_id, stage.into())
    }

    /// Cancel a query and propagate cancellation to participating workers as the coordinator.
    /// Works in both authenticated and unauthenticated modes.
    pub fn cancel_query(&self, query_id: QueryId, reason: impl Into<String>) -> ControlResponse {
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        let mut outbox = self.outbox.lock();
        Self::cancel_query_locked(
            &mut stages,
            &mut workers,
            &mut outbox,
            query_id,
            reason.into(),
        )
    }

    fn token_matches_locked(
        workers: &WorkerDirectory,
        node_id: &str,
        token_hash: &[u8; 32],
    ) -> bool {
        let current_ok = workers
            .worker_tokens
            .get(node_id)
            .map_or(subtle::Choice::from(0u8), |expected| {
                expected.ct_eq(token_hash)
            });
        let next_ok = workers
            .worker_next_tokens
            .get(node_id)
            .map_or(subtle::Choice::from(0u8), |next| next.ct_eq(token_hash));
        bool::from(current_ok | next_ok)
    }

    fn verify_worker_token_locked(
        workers: &WorkerDirectory,
        sender_node_id: &str,
        token_hash: &[u8; 32],
    ) -> BoltResult<()> {
        if !Self::token_matches_locked(workers, sender_node_id, token_hash) {
            return Err(BoltError::SecurityViolation(format!(
                "invalid auth token for '{sender_node_id}'"
            )));
        }
        Ok(())
    }

    /// Process a control-plane message authenticated by a worker token.
    pub fn handle_authenticated_message(
        &self,
        sender_node_id: &str,
        token: &str,
        msg: ControlMessage,
        now_ms: u64,
    ) -> BoltResult<ControlResponse> {
        validate_node_id(sender_node_id)?;
        // Hash outside locks so SHA-256 never extends critical sections.
        let token_hash = hash_token(token);
        if let ControlMessage::StageBarrier {
            query_id,
            stage_id,
            node_id,
            partition,
        } = msg
        {
            // Lock `stages -> workers` so token verification is atomic with barrier recording.
            let mut stages = self.stages.lock();
            let workers = self.workers.lock();
            Self::verify_worker_token_locked(&workers, sender_node_id, &token_hash)?;
            check_sender(Some(sender_node_id), &node_id)?;
            return Self::record_barrier_locked(
                &mut stages,
                &self.outbox,
                query_id,
                stage_id,
                &node_id,
                partition,
            );
        }
        let mut workers = self.workers.lock();
        Self::verify_worker_token_locked(&workers, sender_node_id, &token_hash)?;
        match msg {
            ControlMessage::Heartbeat {
                node_id,
                free_vram_bytes,
                sm_utilization_pct,
                active_stages,
            } => Self::dispatch_heartbeat(
                &mut workers,
                Some(sender_node_id),
                node_id,
                free_vram_bytes,
                sm_utilization_pct,
                active_stages,
                now_ms,
            ),
            ControlMessage::StageBarrier { .. } => unreachable!("handled above"),
            ControlMessage::DispatchStage { .. } | ControlMessage::CancelQuery { .. } => {
                Err(BoltError::SecurityViolation(format!(
                    "worker '{sender_node_id}' is not authorized to send coordinator control messages"
                )))
            }
        }
    }

    /// Mark workers unhealthy when no heartbeat has arrived within `timeout_ms`.
    pub fn mark_stale_workers(&self, now_ms: u64, timeout_ms: u64) -> Vec<String> {
        let mut workers = self.workers.lock();
        let cutoff = now_ms.saturating_sub(timeout_ms);
        workers.last_stale_cutoff_ms = workers.last_stale_cutoff_ms.max(cutoff);
        let mut newly_stale = Vec::new();
        for (id, w) in &mut workers.workers {
            if w.healthy && now_ms.saturating_sub(w.last_heartbeat_ms) > timeout_ms {
                w.healthy = false;
                newly_stale.push(id.to_string());
            }
        }
        newly_stale
    }

    /// Re-dispatch all in-flight partitions assigned to `failed_node_id` onto healthy, non-stale
    /// workers and send the new `target_nodes` list to every worker of each affected stage.
    ///
    /// Workers not yet running the stage are preferred; without one, a surviving worker takes a
    /// second partition. Returns one entry per moved partition. Fails atomically with
    /// [`BoltError::Conflict`] if no other healthy worker exists or an outbox is full.
    pub fn redispatch_failed_worker_stages(
        &self,
        failed_node_id: &str,
    ) -> BoltResult<Vec<(QueryId, StageId, String)>> {
        validate_node_id(failed_node_id)?;
        let mut stages = self.stages.lock();
        let mut workers = self.workers.lock();
        let mut outbox = self.outbox.lock();

        // Plan everything before mutating any state so failures remain atomic.
        let (moves, new_targets) = Self::plan_redispatch(&stages, &workers, failed_node_id)?;
        Self::check_redispatch_capacity(&outbox, &new_targets)?;

        Self::mark_worker_redispatched_unhealthy(&mut workers, failed_node_id);
        if let Some(failed_wb) = outbox.get_mut(failed_node_id) {
            failed_wb.purge_dispatches(|key| new_targets.contains_key(key));
        }
        for (key, target_nodes) in new_targets {
            let active = stages
                .dispatched
                .get_mut(&key)
                .expect("affected stage must exist while holding lock");
            active.arrived.retain(|&partition| {
                active.stage.target_nodes[partition] == target_nodes[partition]
            });
            active.targets = target_nodes
                .iter()
                .filter_map(|id| workers.workers.get_key_value(id.as_str()))
                .map(|(id, _)| Arc::clone(id))
                .collect();
            active.moved_from.insert(failed_node_id.to_string());
            Arc::make_mut(&mut active.stage).target_nodes = target_nodes;
            let (stage, targets) = (Arc::clone(&active.stage), active.targets.clone());
            for node_id in &targets {
                let wb = outbox.entry(Arc::clone(node_id)).or_default();
                wb.purge_dispatches(|queued| *queued == key);
                wb.push_dispatch(key.0, &stage);
            }
            // The failed worker stays in query_nodes: it remains registered and may still hold
            // earlier completed-stage buffers or in-flight work from before a transient stall.
            stages.add_query_nodes(key.0, &targets);
        }
        Ok(moves)
    }

    /// Choose a replacement for every partition of `failed_node_id`. Returns the moves and the
    /// complete new `target_nodes` of each affected stage.
    #[allow(clippy::type_complexity)]
    fn plan_redispatch(
        stages: &StageState,
        workers: &WorkerDirectory,
        failed_node_id: &str,
    ) -> BoltResult<(
        Vec<(QueryId, StageId, String)>,
        BTreeMap<StageKey, Vec<String>>,
    )> {
        let mut assigned: BTreeMap<&str, usize> = BTreeMap::new();
        let mut moves = Vec::new();
        let mut new_targets = BTreeMap::new();
        for (&(qid, sid), active) in &stages.dispatched {
            if !active.targets.contains(failed_node_id) {
                continue;
            }
            let mut held: BTreeMap<&str, usize> = BTreeMap::new();
            for id in &active.stage.target_nodes {
                *held.entry(id).or_insert(0) += 1;
            }
            let mut targets = active.stage.target_nodes.clone();
            for target in targets.iter_mut().filter(|id| *id == failed_node_id) {
                let replacement = Self::pick_replacement(workers, failed_node_id, &held, &assigned)
                    .ok_or_else(|| {
                        BoltError::Conflict(format!(
                            "no healthy replacement worker available to redispatch stage {sid:?} of query {qid:?} from failed worker '{failed_node_id}'"
                        ))
                    })?;
                *held.entry(replacement).or_insert(0) += 1;
                *assigned.entry(replacement).or_insert(0) += 1;
                *target = replacement.to_string();
                moves.push((qid, sid, replacement.to_string()));
            }
            new_targets.insert((qid, sid), targets);
        }
        Ok((moves, new_targets))
    }

    /// Healthy worker with the fewest partitions of this stage, then least load, then most VRAM.
    fn pick_replacement<'a>(
        workers: &'a WorkerDirectory,
        failed_node_id: &str,
        held: &BTreeMap<&str, usize>,
        assigned: &BTreeMap<&str, usize>,
    ) -> Option<&'a str> {
        let count = |map: &BTreeMap<&str, usize>, id: &str| map.get(id).copied().unwrap_or(0);
        workers
            .workers
            .iter()
            .filter(|(id, w)| {
                id.as_ref() != failed_node_id
                    && w.healthy
                    && w.last_heartbeat_ms >= workers.last_stale_cutoff_ms
            })
            .min_by_key(|(id, w)| {
                let capacity = w
                    .node
                    .vram_bytes_per_gpu
                    .saturating_mul(w.node.gpus.len() as u64);
                (
                    count(held, id),
                    w.active_stages.saturating_add(count(assigned, id)),
                    std::cmp::Reverse(w.free_vram_bytes.min(capacity)),
                )
            })
            .map(|(id, _)| id.as_ref())
    }

    fn check_redispatch_capacity(
        outbox: &Outboxes,
        new_targets: &BTreeMap<StageKey, Vec<String>>,
    ) -> BoltResult<()> {
        let mut needed: BTreeMap<&str, usize> = BTreeMap::new();
        for targets in new_targets.values() {
            for id in targets.iter().collect::<BTreeSet<_>>() {
                *needed.entry(id).or_insert(0) += 1;
            }
        }
        for (node_id, add_count) in needed {
            // Queued copies of the affected stages are replaced, so they do not count.
            let kept = outbox.get(node_id).map_or(0, |wb| {
                let queued = wb.dispatch_outbox.iter();
                queued
                    .filter(|(_, msg)| {
                        !matches!(
                            msg,
                            ControlMessage::DispatchStage { query_id, stage }
                                if new_targets.contains_key(&(*query_id, stage.stage_id))
                        )
                    })
                    .count()
            });
            if kept.saturating_add(add_count) > MAX_OUTBOX_PER_WORKER {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' dispatch outbox is full ({MAX_OUTBOX_PER_WORKER})"
                )));
            }
        }
        Ok(())
    }

    /// Snapshot of all registered worker states.
    pub fn workers(&self) -> Vec<WorkerState> {
        self.workers.lock().workers.values().cloned().collect()
    }

    /// Build a [`ClusterTopology`] containing only healthy workers.
    pub fn cluster_topology(&self) -> ClusterTopology {
        let workers = self.workers.lock();
        let nodes = workers
            .workers
            .values()
            .filter(|w| w.healthy)
            .map(|w| w.node.clone())
            .collect();
        ClusterTopology { nodes }
    }

    /// Process a single control-plane message.
    /// Fails closed when worker authentication is required.
    pub fn handle_message(&self, msg: ControlMessage, now_ms: u64) -> BoltResult<ControlResponse> {
        let auth_required_err = || {
            BoltError::PermissionDenied(
                "worker authentication is required; use handle_authenticated_message or coordinator control methods"
                    .into(),
            )
        };
        match msg {
            ControlMessage::Heartbeat {
                node_id,
                free_vram_bytes,
                sm_utilization_pct,
                active_stages,
            } => {
                let mut workers = self.workers.lock();
                if workers.require_auth {
                    return Err(auth_required_err());
                }
                validate_node_id(&node_id)?;
                Self::dispatch_heartbeat(
                    &mut workers,
                    None,
                    node_id,
                    free_vram_bytes,
                    sm_utilization_pct,
                    active_stages,
                    now_ms,
                )
            }
            ControlMessage::StageBarrier {
                query_id,
                stage_id,
                node_id,
                partition,
            } => {
                // Acquire `stages -> workers` so `require_auth` check is atomic with the barrier update.
                let mut stages = self.stages.lock();
                if self.workers.lock().require_auth {
                    return Err(auth_required_err());
                }
                validate_node_id(&node_id)?;
                Self::record_barrier_locked(
                    &mut stages,
                    &self.outbox,
                    query_id,
                    stage_id,
                    &node_id,
                    partition,
                )
            }
            ControlMessage::DispatchStage { query_id, stage } => {
                let mut stages = self.stages.lock();
                let workers = self.workers.lock();
                if workers.require_auth {
                    return Err(auth_required_err());
                }
                Self::dispatch_stage_locked(&mut stages, &workers, &self.outbox, query_id, stage)
            }
            ControlMessage::CancelQuery { query_id, reason } => {
                let mut stages = self.stages.lock();
                let mut workers = self.workers.lock();
                if workers.require_auth {
                    return Err(auth_required_err());
                }
                let mut outbox = self.outbox.lock();
                Ok(Self::cancel_query_locked(
                    &mut stages,
                    &mut workers,
                    &mut outbox,
                    query_id,
                    reason,
                ))
            }
        }
    }

    /// Return all messages for a worker newer than `acked_seq`, cancellations first.
    ///
    /// Fails closed when worker authentication is required; use [`Self::poll_outbox_with_token`]
    /// in authenticated deployments.
    ///
    /// The worker passes [`OutboxBatch::last_seq`] of the last batch it received, or 0 after it
    /// registered; that confirms those messages. Everything else is sent again on the next poll,
    /// so a lost reply loses nothing and the worker must accept repeated messages.
    pub fn poll_outbox(&self, node_id: &str, acked_seq: u64) -> BoltResult<OutboxBatch> {
        let workers = self.workers.lock();
        if workers.require_auth {
            return Err(BoltError::PermissionDenied(
                "worker authentication is required; use poll_outbox_with_token".into(),
            ));
        }
        validate_node_id(node_id)?;
        self.outbox
            .lock()
            .get_mut(node_id)
            .ok_or_else(|| BoltError::NotFound(format!("unknown worker '{node_id}'")))?
            .poll(acked_seq)
    }

    /// Return all messages for an authenticated worker newer than `acked_seq`, cancellations first.
    ///
    /// Hashes `token` outside locks and validates it in constant time while respecting the
    /// `stages -> workers -> outbox` lock order.
    pub fn poll_outbox_with_token(
        &self,
        node_id: &str,
        token: &str,
        acked_seq: u64,
    ) -> BoltResult<OutboxBatch> {
        validate_node_id(node_id)?;
        let token_hash = hash_token(token);
        let workers = self.workers.lock();
        if !Self::token_matches_locked(&workers, node_id, &token_hash) {
            return Err(BoltError::SecurityViolation(format!(
                "invalid auth token for '{node_id}'"
            )));
        }
        self.outbox
            .lock()
            .get_mut(node_id)
            .ok_or_else(|| BoltError::NotFound(format!("unknown worker '{node_id}'")))?
            .poll(acked_seq)
    }

    /// Take all pending messages of a worker and confirm them at once.
    ///
    /// Only for callers in the same process: over a network a lost reply would lose the messages,
    /// use [`Self::poll_outbox`] there.
    pub fn drain_outbox(&self, node_id: &str) -> Vec<ControlMessage> {
        let mut map = self.outbox.lock();
        let Some(wb) = map.get_mut(node_id) else {
            return Vec::new();
        };
        wb.delivered_seq = wb.last_seq;
        let cancels = wb.cancel_outbox.drain(..);
        cancels
            .chain(wb.dispatch_outbox.drain(..))
            .map(|(_, msg)| msg)
            .collect()
    }

    pub fn is_cancelled(&self, query_id: QueryId) -> bool {
        self.stages.lock().cancelled.contains(&query_id)
    }

    fn purge_dispatches(
        outbox: &mut Outboxes,
        node_ids: &BTreeSet<Arc<str>>,
        obsolete: impl Fn(&StageKey) -> bool,
    ) {
        for node_id in node_ids {
            if let Some(wb) = outbox.get_mut(node_id.as_ref()) {
                wb.purge_dispatches(&obsolete);
            }
        }
    }

    /// Caller must hold `stages` and `workers`; acquires `outbox` only after validation passes.
    fn dispatch_stage_locked(
        stages: &mut StageState,
        workers: &WorkerDirectory,
        outbox_lock: &Mutex<Outboxes>,
        query_id: QueryId,
        stage: Arc<QueryStage>,
    ) -> BoltResult<ControlResponse> {
        if stages.cancelled.contains(&query_id) {
            return Err(BoltError::Conflict(format!(
                "cannot dispatch stage {:?}: query {query_id:?} is cancelled",
                stage.stage_id
            )));
        }
        crate::planner::validate_stage(&stage)?;
        let key = (query_id, stage.stage_id);
        if stages.dispatched.contains_key(&key) {
            return Err(BoltError::Conflict(format!(
                "stage {:?} for query {query_id:?} is already active",
                stage.stage_id
            )));
        }
        if stages.dispatched.len() >= MAX_ACTIVE_STAGES {
            return Err(BoltError::Conflict(format!(
                "active dispatched stage limit ({MAX_ACTIVE_STAGES}) reached"
            )));
        }
        let mut target_set: BTreeSet<Arc<str>> = BTreeSet::new();
        for node_id in &stage.target_nodes {
            let (interned_id, worker) = workers
                .workers
                .get_key_value(node_id.as_str())
                .ok_or_else(|| BoltError::NotFound(format!("unknown worker '{node_id}'")))?;
            if !worker.healthy {
                return Err(BoltError::Conflict(format!(
                    "worker '{node_id}' is unhealthy"
                )));
            }
            if !target_set.insert(Arc::clone(interned_id)) {
                return Err(BoltError::InvalidArgument(format!(
                    "stage {:?} contains duplicate target node_id '{node_id}'",
                    stage.stage_id
                )));
            }
        }

        let stage_id = stage.stage_id;
        let target_count = stage.target_nodes.len();
        let primary_node = stage.target_nodes[0].clone();
        {
            let mut outbox = outbox_lock.lock();
            for node_id in &target_set {
                let cur_len = outbox
                    .get(node_id.as_ref())
                    .map_or(0, |wb| wb.dispatch_outbox.len());
                if cur_len >= MAX_OUTBOX_PER_WORKER {
                    return Err(BoltError::Conflict(format!(
                        "worker '{node_id}' dispatch outbox is full ({MAX_OUTBOX_PER_WORKER})"
                    )));
                }
            }
            for node_id in &target_set {
                outbox
                    .entry(Arc::clone(node_id))
                    .or_default()
                    .push_dispatch(query_id, &stage);
            }
        }
        stages.add_query_nodes(query_id, &target_set);
        stages.released.remove(&key);
        stages.dispatched.insert(
            key,
            ActiveStage {
                targets: target_set,
                stage,
                arrived: BTreeSet::new(),
                moved_from: BTreeSet::new(),
            },
        );
        let order_cap = Self::query_nodes_order_cap(stages.query_nodes.len());
        if (stages.query_nodes.len() > MAX_QUERY_NODES_HISTORY
            && stages.query_nodes.len() >= stages.query_nodes_next_evict_len)
            || stages.query_nodes_order.len() > order_cap
        {
            Self::evict_stale_query_nodes(stages);
        }

        tracing::debug!(
            query_id = ?query_id,
            stage_id = ?stage_id,
            targets = target_count,
            "coordinator dispatched stage"
        );

        Ok(ControlResponse::StageAccepted {
            query_id,
            stage_id,
            node_id: primary_node,
        })
    }

    fn dispatch_heartbeat(
        workers: &mut WorkerDirectory,
        expected_sender: Option<&str>,
        node_id: String,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
        now_ms: u64,
    ) -> BoltResult<ControlResponse> {
        check_sender(expected_sender, &node_id)?;
        Self::record_heartbeat_locked(
            workers,
            node_id,
            free_vram_bytes,
            sm_utilization_pct,
            active_stages,
            now_ms,
            None,
        )
    }

    fn mark_worker_redispatched_unhealthy(workers: &mut WorkerDirectory, node_id: &str) {
        if let Some(w) = workers.workers.get_mut(node_id) {
            w.healthy = false;
        } else {
            return;
        }
        if let Some((id, _)) = workers.workers.get_key_value(node_id) {
            workers.redispatched_unhealthy.insert(Arc::clone(id));
        }
    }

    fn record_heartbeat_locked(
        workers: &mut WorkerDirectory,
        node_id: String,
        free_vram_bytes: u64,
        sm_utilization_pct: f32,
        active_stages: usize,
        now_ms: u64,
        epoch: Option<u64>,
    ) -> BoltResult<ControlResponse> {
        if !sm_utilization_pct.is_finite() || !(0.0..=100.0).contains(&sm_utilization_pct) {
            return Err(BoltError::InvalidArgument(format!(
                "sm_utilization_pct must be in [0.0, 100.0], got {sm_utilization_pct}"
            )));
        }
        let stale_cutoff = workers.last_stale_cutoff_ms;
        let requires_advance = workers.redispatched_unhealthy.contains(node_id.as_str());
        let worker = workers
            .workers
            .get_mut(node_id.as_str())
            .ok_or_else(|| BoltError::NotFound(format!("unknown worker '{node_id}'")))?;

        // Ignore stale/out-of-order/old-epoch or un-epoched (once fenced) heartbeats so they cannot resurrect a stale worker.
        // Workers marked unhealthy by redispatch also require a strictly newer timestamp or higher epoch.
        if (worker.worker_epoch > 0 && epoch.is_none())
            || epoch.is_some_and(|e| e < worker.worker_epoch)
            || now_ms < worker.last_heartbeat_ms
            || now_ms < stale_cutoff
            || (requires_advance
                && now_ms == worker.last_heartbeat_ms
                && epoch.is_none_or(|e| e == worker.worker_epoch))
        {
            return Ok(ControlResponse::HeartbeatAck {
                node_id,
                cancelled_queries: Vec::new(),
            });
        }

        let epoch_advanced = epoch.is_some_and(|e| e > worker.worker_epoch);
        if let Some(e) = epoch {
            worker.worker_epoch = worker.worker_epoch.max(e);
        }
        let max_vram = worker
            .node
            .vram_bytes_per_gpu
            .saturating_mul(worker.node.gpus.len() as u64);
        worker.free_vram_bytes = free_vram_bytes.min(max_vram);
        worker.sm_utilization_pct = sm_utilization_pct;
        worker.active_stages = active_stages;
        worker.last_heartbeat_ms = now_ms;
        worker.healthy = true;
        if requires_advance {
            workers.redispatched_unhealthy.remove(node_id.as_str());
        }

        let cancelled_queries: Vec<QueryId> = if epoch_advanced {
            Vec::new()
        } else {
            workers
                .worker_cancelled
                .remove(node_id.as_str())
                .map(CancelledQueue::into_vec)
                .unwrap_or_default()
        };
        Ok(ControlResponse::HeartbeatAck {
            node_id,
            cancelled_queries,
        })
    }

    /// Caller must hold `stages`; acquires `outbox` only when the barrier opens.
    fn record_barrier_locked(
        stages: &mut StageState,
        outbox_lock: &Mutex<Outboxes>,
        query_id: QueryId,
        stage_id: StageId,
        node_id: &str,
        partition: Option<usize>,
    ) -> BoltResult<ControlResponse> {
        if stages.cancelled.contains(&query_id) {
            return Err(BoltError::Conflict(format!(
                "query {query_id:?} is cancelled"
            )));
        }
        let key = (query_id, stage_id);
        let status = |arrived, expected| {
            Ok(ControlResponse::BarrierStatus {
                query_id,
                stage_id,
                arrived,
                expected,
                released: arrived >= expected,
            })
        };
        let Some(active) = stages.dispatched.get_mut(&key) else {
            // The other workers learn of the release by asking again, or retry after a lost reply.
            let released =
                stages.released.by_key.get(&key).ok_or_else(|| {
                    BoltError::NotFound(format!("unknown dispatched stage {key:?}"))
                })?;
            barrier_partition(stage_id, &released.target_nodes, node_id, partition)?;
            return status(released.target_nodes.len(), released.target_nodes.len());
        };
        let named = partition.is_some();
        let partition =
            barrier_partition(stage_id, &active.stage.target_nodes, node_id, partition)?;
        if !named && active.moved_from.contains(node_id) {
            return Err(BoltError::Conflict(format!(
                "node '{node_id}' lost a partition of stage {stage_id:?}; the barrier must name one"
            )));
        }
        active.arrived.insert(partition);
        let (arrived, expected) = (active.arrived.len(), active.stage.target_nodes.len());
        if arrived >= expected {
            if let Some(active) = stages.dispatched.remove(&key) {
                // Every worker ran the stage, so an unconfirmed dispatch must not be sent again.
                Self::purge_dispatches(&mut outbox_lock.lock(), &active.targets, |k| *k == key);
                stages.released.insert(key, active, &stages.dispatched);
            }
        }
        status(arrived, expected)
    }

    fn cancel_query_locked(
        stages: &mut StageState,
        workers: &mut WorkerDirectory,
        outbox: &mut Outboxes,
        query_id: QueryId,
        reason: String,
    ) -> ControlResponse {
        let reason = truncate_utf8(reason, MAX_CANCEL_REASON_BYTES);
        if stages.cancelled.insert(query_id) {
            stages.cancelled_order.push_back(query_id);
            while stages.cancelled_order.len() > MAX_CANCELLED_HISTORY {
                if let Some(evicted) = stages.cancelled_order.pop_front() {
                    stages.cancelled.remove(&evicted);
                }
            }
        }

        let mut nodes_to_notify = stages.query_nodes.remove(&query_id).unwrap_or_default();
        if stages.query_nodes.len() <= MAX_QUERY_NODES_HISTORY {
            stages.query_nodes_next_evict_len = 0;
        }
        for active in stages.take_active(query_id) {
            nodes_to_notify.extend(active.targets);
        }
        // Include released-stage targets in case `query_nodes` evicted a paused query between stages.
        for key in query_stage_keys(&stages.released.by_key, query_id) {
            if let Some(released) = stages.released.by_key.get(&key) {
                nodes_to_notify.extend(released.targets.iter().cloned());
            }
            stages.released.remove(&key);
        }

        // Only push to currently registered workers so unregistered nodes never leak outbox entries.
        let notified_arcs: Vec<Arc<str>> = nodes_to_notify
            .into_iter()
            .filter(|id| workers.workers.contains_key(id.as_ref()))
            .collect();
        for node_id in &notified_arcs {
            let wb = outbox.entry(Arc::clone(node_id)).or_default();
            wb.purge_dispatches(|key| key.0 == query_id);
            wb.push_cancel(
                node_id,
                ControlMessage::CancelQuery {
                    query_id,
                    reason: reason.clone(),
                },
            );
            workers
                .worker_cancelled
                .entry(Arc::clone(node_id))
                .or_default()
                .push(query_id, MAX_CANCELLED_HISTORY);
        }
        let notified_nodes: Vec<String> =
            notified_arcs.into_iter().map(|id| id.to_string()).collect();

        tracing::info!(
            query_id = ?query_id,
            reason = %reason,
            notified = notified_nodes.len(),
            "coordinator cancelled query"
        );

        ControlResponse::CancelAck {
            query_id,
            notified_nodes,
        }
    }

    fn has_active_stages(
        dispatched: &BTreeMap<(QueryId, StageId), ActiveStage>,
        qid: QueryId,
    ) -> bool {
        dispatched
            .range((qid, StageId(0))..)
            .next()
            .is_some_and(|((q, _), _)| *q == qid)
    }

    fn query_nodes_order_cap(query_nodes_len: usize) -> usize {
        query_nodes_len
            .saturating_mul(2)
            .max(MAX_QUERY_NODES_HISTORY * 2)
    }

    fn evict_stale_query_nodes(stages: &mut StageState) {
        let order_cap = Self::query_nodes_order_cap(stages.query_nodes.len());
        if stages.query_nodes_order.len() > order_cap {
            let mut seen = HashSet::with_capacity(stages.query_nodes.len());
            stages
                .query_nodes_order
                .retain(|qid| stages.query_nodes.contains_key(qid) && seen.insert(*qid));
        }
        let mut scanned = stages.query_nodes_order.len();
        while stages.query_nodes.len() > MAX_QUERY_NODES_HISTORY && scanned > 0 {
            scanned -= 1;
            let Some(qid) = stages.query_nodes_order.pop_front() else {
                break;
            };
            if !stages.query_nodes.contains_key(&qid) {
                continue;
            }
            if Self::has_active_stages(&stages.dispatched, qid) {
                stages.query_nodes_order.push_back(qid);
            } else {
                stages.query_nodes.remove(&qid);
            }
        }
        if stages.query_nodes.len() > MAX_QUERY_NODES_HISTORY {
            stages.query_nodes_next_evict_len = stages.query_nodes.len().saturating_add(1024);
        } else {
            stages.query_nodes_next_evict_len = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::ExchangeKind;
    use bolt_core_spi::{DeviceId, LogicalPlan, TableIdent};

    #[test]
    fn complete_query_purges_undelivered_dispatch_stages() {
        let coord = Coordinator::new();
        coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                10,
            )
            .unwrap();
        let stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::ExchangeScan {
                stage_id: StageId(9),
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });
        coord.dispatch_stage(QueryId(1), stage.clone()).unwrap();
        coord.dispatch_stage(QueryId(2), stage).unwrap();
        coord.complete_query(QueryId(1));
        assert!(matches!(
            coord.drain_outbox("w1").as_slice(),
            [ControlMessage::DispatchStage {
                query_id: QueryId(2),
                ..
            }]
        ));
    }

    #[test]
    fn evict_stale_query_nodes_deduplicates_reused_query_ids() {
        let coord = Coordinator::new();
        coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                10,
            )
            .unwrap();
        let stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });

        let qid = QueryId(1);
        for i in 0..(MAX_QUERY_NODES_HISTORY * 2 + 128) {
            coord.dispatch_stage(qid, Arc::clone(&stage)).unwrap();
            if i % 2048 == 0 {
                let _ = coord.drain_outbox("w1");
            }
            if i < MAX_QUERY_NODES_HISTORY * 2 + 127 {
                coord.complete_query(qid);
            }
        }
        let stages = coord.stages.lock();
        assert_eq!(stages.query_nodes.len(), 1);
        assert!(
            stages.query_nodes_order.len() <= 256,
            "query_nodes_order must deduplicate reused QueryIds, got {}",
            stages.query_nodes_order.len()
        );
    }

    #[test]
    fn heartbeat_with_higher_epoch_advances_fencing_floor() {
        let coord = Coordinator::new();
        let node = NodeInfo {
            node_id: "w1".into(),
            endpoint: "grpc://w1:50051".into(),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };
        coord
            .register_worker_with_epoch(node.clone(), 1, 100)
            .unwrap();
        coord
            .heartbeat_with_epoch("w1", 5, 50_000, 10.0, 0, 200)
            .unwrap();
        assert_eq!(coord.workers()[0].worker_epoch, 5);

        assert_eq!(coord.mark_stale_workers(2_000, 500), vec!["w1".to_string()]);
        coord
            .heartbeat_with_epoch("w1", 2, 123, 1.0, 0, 2_100)
            .unwrap();
        let w1 = coord.workers().into_iter().next().unwrap();
        assert!(!w1.healthy, "stale epoch < 5 must not resurrect worker");
        assert_eq!(w1.free_vram_bytes, 50_000);
        assert!(matches!(
            coord.register_worker_with_epoch(node.clone(), 2, 2_100),
            Err(BoltError::Conflict(_))
        ));

        assert!(coord.unregister_worker("w1"));
        assert!(matches!(
            coord.register_worker_with_epoch(node, 4, 2_200),
            Err(BoltError::Conflict(_))
        ));
    }

    #[test]
    fn authenticated_stage_barrier_checks_token_atomically_with_stages_lock() {
        let coord = Arc::new(Coordinator::new());
        coord
            .register_worker_with_token(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                "tok-v1",
                10,
            )
            .unwrap();
        coord.rotate_worker_token("w1", "tok-v2").unwrap();
        let stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });
        coord.dispatch_stage(QueryId(1), stage).unwrap();

        let stages_guard = coord.stages.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let coord_bg = Arc::clone(&coord);
        let handle = std::thread::spawn(move || {
            tx.send(()).unwrap();
            coord_bg.handle_authenticated_message(
                "w1",
                "tok-v1",
                ControlMessage::StageBarrier {
                    query_id: QueryId(1),
                    stage_id: StageId(0),
                    node_id: "w1".into(),
                    partition: None,
                },
                20,
            )
        });
        rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        // Committing rotation while `stages` is locked must prevent the waiting
        // StageBarrier call from succeeding with the revoked token.
        coord.commit_token_rotation("w1").unwrap();
        drop(stages_guard);

        let res = handle.join().unwrap();
        assert!(
            matches!(res, Err(BoltError::SecurityViolation(_))),
            "revoked token must not record a StageBarrier, got {res:?}"
        );
    }

    #[test]
    fn barrier_release_preserves_query_nodes_eviction_backoff() {
        let coord = Coordinator::new();
        coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                10,
            )
            .unwrap();
        let make_stage = |sid: u64| {
            Arc::new(QueryStage {
                stage_id: StageId(sid),
                plan: LogicalPlan::TableScan {
                    table: TableIdent::new("events"),
                    projection: None,
                    snapshot: None,
                    branch: None,
                },
                exchange: ExchangeKind::SingleGatherExchange,
                target_nodes: vec!["w1".into()],
                estimated_cost: 1.0,
            })
        };
        let stage0 = make_stage(0);
        let stage1 = make_stage(1);

        // Keep MAX_QUERY_NODES_HISTORY + 3 queries concurrently active so eviction enters backoff
        // and stays above MAX_QUERY_NODES_HISTORY after one complete_query and one cancel_query.
        let total = (MAX_QUERY_NODES_HISTORY + 3) as u64;
        for q in 1..=total {
            coord
                .dispatch_stage(QueryId(q), Arc::clone(&stage0))
                .unwrap();
            if q % 2048 == 0 {
                let _ = coord.drain_outbox("w1");
            }
        }
        let _ = coord.drain_outbox("w1");
        let backoff_before = coord.stages.lock().query_nodes_next_evict_len;
        assert!(
            backoff_before > MAX_QUERY_NODES_HISTORY,
            "expected eviction backoff > {MAX_QUERY_NODES_HISTORY}, got {backoff_before}"
        );

        // Releasing a barrier or completing/cancelling one query while still above
        // MAX_QUERY_NODES_HISTORY must NOT clear the backoff threshold.
        coord
            .handle_message(
                ControlMessage::StageBarrier {
                    query_id: QueryId(1),
                    stage_id: StageId(0),
                    node_id: "w1".into(),
                    partition: None,
                },
                20,
            )
            .unwrap();
        assert_eq!(
            coord.stages.lock().query_nodes_next_evict_len,
            backoff_before
        );

        coord.dispatch_stage(QueryId(1), stage1).unwrap();
        assert_eq!(
            coord.stages.lock().query_nodes_next_evict_len,
            backoff_before
        );

        coord.complete_query(QueryId(2));
        assert_eq!(
            coord.stages.lock().query_nodes_next_evict_len,
            backoff_before
        );

        coord.cancel_query(QueryId(3), "test");
        assert_eq!(
            coord.stages.lock().query_nodes_next_evict_len,
            backoff_before
        );

        // Once active count drops back to MAX_QUERY_NODES_HISTORY, backoff resets to 0.
        coord.complete_query(QueryId(4));
        assert_eq!(coord.stages.lock().query_nodes_next_evict_len, 0);
    }

    #[test]
    fn unregister_worker_resets_query_nodes_eviction_backoff() {
        let coord = Coordinator::new();
        coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                10,
            )
            .unwrap();
        let stage0 = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });

        let total = (MAX_QUERY_NODES_HISTORY + 3) as u64;
        for q in 1..=total {
            coord
                .dispatch_stage(QueryId(q), Arc::clone(&stage0))
                .unwrap();
            if q % 2048 == 0 {
                let _ = coord.drain_outbox("w1");
            }
        }
        let _ = coord.drain_outbox("w1");
        // Release all barriers so queries live in `query_nodes` only (not `dispatched`),
        // exercising the `query_nodes.retain` path rather than `cancel_query_locked`.
        for q in 1..=total {
            coord
                .handle_message(
                    ControlMessage::StageBarrier {
                        query_id: QueryId(q),
                        stage_id: StageId(0),
                        node_id: "w1".into(),
                        partition: None,
                    },
                    20,
                )
                .unwrap();
        }
        assert!(coord.stages.lock().query_nodes_next_evict_len > MAX_QUERY_NODES_HISTORY);

        assert!(coord.unregister_worker("w1"));
        assert!(coord.stages.lock().query_nodes.len() <= MAX_QUERY_NODES_HISTORY);
        assert_eq!(coord.stages.lock().query_nodes_next_evict_len, 0);
    }

    #[test]
    fn redispatched_worker_cannot_resurrect_via_reregistration_at_same_timestamp_and_epoch() {
        let coord = Coordinator::new();
        let make_node = |id: &str| NodeInfo {
            node_id: id.into(),
            endpoint: format!("grpc://{id}:50051"),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };

        // Epoched worker: same (epoch, now_ms) replay must fail; newer ts or higher epoch succeeds.
        coord
            .register_worker_with_epoch(make_node("w1"), 3, 1_000)
            .unwrap();
        assert!(coord
            .redispatch_failed_worker_stages("w1")
            .unwrap()
            .is_empty());
        assert!(matches!(
            coord.register_worker_with_epoch(make_node("w1"), 3, 1_000),
            Err(BoltError::Conflict(_))
        ));
        assert!(matches!(
            coord.register_worker(make_node("w1"), 1_000),
            Err(BoltError::Conflict(_))
        ));
        assert!(
            !coord
                .workers()
                .into_iter()
                .find(|w| w.node.node_id == "w1")
                .unwrap()
                .healthy,
            "same ts & epoch re-registration must not resurrect redispatched worker"
        );
        // Strictly newer timestamp with same epoch clears the unhealthy fence.
        coord
            .register_worker_with_epoch(make_node("w1"), 3, 1_001)
            .unwrap();
        assert!(
            coord
                .workers()
                .into_iter()
                .find(|w| w.node.node_id == "w1")
                .unwrap()
                .healthy
        );

        // Higher epoch at the same timestamp also clears the unhealthy fence.
        coord
            .register_worker_with_epoch(make_node("w2"), 3, 1_000)
            .unwrap();
        assert!(coord
            .redispatch_failed_worker_stages("w2")
            .unwrap()
            .is_empty());
        assert!(matches!(
            coord.register_worker_with_epoch(make_node("w2"), 3, 1_000),
            Err(BoltError::Conflict(_))
        ));
        coord
            .register_worker_with_epoch(make_node("w2"), 4, 1_000)
            .unwrap();
        let w2 = coord
            .workers()
            .into_iter()
            .find(|w| w.node.node_id == "w2")
            .unwrap();
        assert!(w2.healthy);
        assert_eq!(w2.worker_epoch, 4);

        // Un-epoched worker: same timestamp replay must fail; newer timestamp succeeds.
        coord.register_worker(make_node("w3"), 1_000).unwrap();
        assert!(coord
            .redispatch_failed_worker_stages("w3")
            .unwrap()
            .is_empty());
        assert!(matches!(
            coord.register_worker(make_node("w3"), 1_000),
            Err(BoltError::Conflict(_))
        ));
        coord.register_worker(make_node("w3"), 1_001).unwrap();
        assert!(
            coord
                .workers()
                .into_iter()
                .find(|w| w.node.node_id == "w3")
                .unwrap()
                .healthy
        );
    }

    #[test]
    fn unepoched_reregistration_rejected_after_unregister_of_fenced_worker() {
        let coord = Coordinator::new();
        let w1 = NodeInfo {
            node_id: "w1".into(),
            endpoint: "grpc://w1:50051".into(),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };
        coord
            .register_worker_with_epoch(w1.clone(), 5, 1_000)
            .unwrap();
        assert!(coord.unregister_worker("w1"));

        assert!(matches!(
            coord.register_worker(w1.clone(), 2_000),
            Err(BoltError::Conflict(_))
        ));
        assert!(coord.workers().is_empty());

        // Re-registering with an explicit epoch >= 5 succeeds.
        coord.register_worker_with_epoch(w1, 5, 2_000).unwrap();
        let state = coord.workers().into_iter().next().unwrap();
        assert!(state.healthy);
        assert_eq!(state.worker_epoch, 5);
    }

    #[test]
    fn redispatch_clamps_inflated_free_vram_bytes_when_ranking_replacements() {
        let coord = Coordinator::new();
        let make_node = |id: &str, vram_gb: u64| NodeInfo {
            node_id: id.into(),
            endpoint: format!("grpc://{id}:50051"),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: vram_gb * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };
        coord.register_worker(make_node("w1", 80), 1_000).unwrap();
        coord.register_worker(make_node("w2", 80), 1_000).unwrap();
        coord.register_worker(make_node("w3", 160), 1_000).unwrap();

        // w2 reports inflated free VRAM above its 80 GiB capacity; w3 genuinely has 160 GiB free.
        coord
            .handle_message(
                ControlMessage::Heartbeat {
                    node_id: "w2".into(),
                    free_vram_bytes: 500 * 1024 * 1024 * 1024,
                    sm_utilization_pct: 0.0,
                    active_stages: 0,
                },
                1_010,
            )
            .unwrap();

        let stage = QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        };
        coord.dispatch_stage(QueryId(1), stage).unwrap();

        let moved = coord.redispatch_failed_worker_stages("w1").unwrap();
        assert_eq!(moved, vec![(QueryId(1), StageId(0), "w3".to_string())]);
    }

    #[test]
    fn heartbeat_clamps_stored_free_vram_bytes_to_node_capacity() {
        let coord = Coordinator::new();
        let node = NodeInfo {
            node_id: "w1".into(),
            endpoint: "grpc://w1:50051".into(),
            gpus: vec![DeviceId(0), DeviceId(1)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };
        let capacity = 160 * 1024 * 1024 * 1024;
        coord.register_worker(node, 1_000).unwrap();

        coord
            .handle_message(
                ControlMessage::Heartbeat {
                    node_id: "w1".into(),
                    free_vram_bytes: 500 * 1024 * 1024 * 1024,
                    sm_utilization_pct: 10.0,
                    active_stages: 0,
                },
                1_010,
            )
            .unwrap();
        assert_eq!(coord.workers()[0].free_vram_bytes, capacity);

        let under = 50 * 1024 * 1024 * 1024;
        coord
            .handle_message(
                ControlMessage::Heartbeat {
                    node_id: "w1".into(),
                    free_vram_bytes: under,
                    sm_utilization_pct: 10.0,
                    active_stages: 0,
                },
                1_020,
            )
            .unwrap();
        assert_eq!(coord.workers()[0].free_vram_bytes, under);
    }

    #[test]
    fn dispatch_stage_rejects_nan_cost_and_excessive_depth() {
        let coord = Coordinator::new();
        coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                    rdma_capable: true,
                    nvlink_bandwidth_gbps: 450.0,
                },
                1_000,
            )
            .unwrap();
        let nan_stage = QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("t"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::LocalExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: f64::NAN,
        };
        assert!(coord.dispatch_stage(QueryId(1), nan_stage).is_err());

        let mut deep = LogicalPlan::TableScan {
            table: TableIdent::new("t"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        for _ in 0..=bolt_core_spi::MAX_LOGICAL_PLAN_DEPTH {
            deep = LogicalPlan::Limit {
                count: 1,
                input: Box::new(deep),
            };
        }
        let deep_stage = QueryStage {
            stage_id: StageId(1),
            plan: deep,
            exchange: ExchangeKind::LocalExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        };
        assert!(coord.dispatch_stage(QueryId(2), deep_stage).is_err());
    }

    #[test]
    fn worker_restart_resets_outbox_watermark_and_stale_cancellations() {
        let coord = Coordinator::new();
        let node = NodeInfo {
            node_id: "w1".into(),
            endpoint: "grpc://w1:50051".into(),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 450.0,
        };
        let stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: LogicalPlan::TableScan {
                table: TableIdent::new("events"),
                projection: None,
                snapshot: None,
                branch: None,
            },
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });

        // Re-registration restart path.
        coord
            .register_worker_with_epoch(node.clone(), 1, 100)
            .unwrap();
        coord
            .dispatch_stage(QueryId(1), Arc::clone(&stage))
            .unwrap();
        let batch = coord.poll_outbox("w1", 0).unwrap();
        assert_eq!(batch.last_seq, 1);

        coord
            .register_worker_with_epoch(node.clone(), 2, 200)
            .unwrap();
        coord
            .dispatch_stage(QueryId(2), Arc::clone(&stage))
            .unwrap();
        assert!(matches!(
            coord.poll_outbox("w1", 1),
            Err(BoltError::InvalidArgument(_))
        ));
        let fresh = coord.poll_outbox("w1", 0).unwrap();
        assert!(matches!(
            fresh.messages.as_slice(),
            [ControlMessage::DispatchStage {
                query_id: QueryId(2),
                ..
            }]
        ));
        let ack = coord
            .heartbeat_with_epoch("w1", 2, 1024, 0.0, 0, 210)
            .unwrap();
        assert_eq!(
            ack,
            ControlResponse::HeartbeatAck {
                node_id: "w1".into(),
                cancelled_queries: Vec::new(),
            }
        );

        // Heartbeat epoch-advance restart path omits pre-restart cancellations and resets outbox.
        coord
            .dispatch_stage(QueryId(3), Arc::clone(&stage))
            .unwrap();
        let _ = coord.poll_outbox("w1", fresh.last_seq).unwrap();
        coord.cancel_query(QueryId(3), "pre-restart cancel");
        let hb_restart = coord
            .heartbeat_with_epoch("w1", 3, 1024, 0.0, 0, 300)
            .unwrap();
        assert_eq!(
            hb_restart,
            ControlResponse::HeartbeatAck {
                node_id: "w1".into(),
                cancelled_queries: Vec::new(),
            }
        );
        coord.dispatch_stage(QueryId(4), stage).unwrap();
        assert!(matches!(
            coord.poll_outbox("w1", 1),
            Err(BoltError::InvalidArgument(_))
        ));
        let fresh_after_hb = coord.poll_outbox("w1", 0).unwrap();
        assert!(matches!(
            fresh_after_hb.messages.as_slice(),
            [ControlMessage::DispatchStage {
                query_id: QueryId(4),
                ..
            }]
        ));
    }

    #[test]
    fn released_stages_preserves_upstream_stages_of_active_multistage_queries() {
        let coord = Coordinator::new();
        for id in ["w1", "w2"] {
            coord
                .register_worker(
                    NodeInfo {
                        node_id: id.into(),
                        endpoint: format!("grpc://{id}:50051"),
                        gpus: vec![DeviceId(0)],
                        vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                        rdma_capable: true,
                        nvlink_bandwidth_gbps: 450.0,
                    },
                    100,
                )
                .unwrap();
        }
        let scan = LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        let stage0 = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: scan.clone(),
            exchange: ExchangeKind::HashPartitionExchange,
            target_nodes: vec!["w1".into(), "w2".into()],
            estimated_cost: 1.0,
        });
        let stage1 = Arc::new(QueryStage {
            stage_id: StageId(1),
            plan: scan.clone(),
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });

        // Keep QueryId(1) active on Stage 1 (w1) after releasing Stage 0 (w1, w2).
        coord.dispatch_stage(QueryId(1), stage0).unwrap();
        coord
            .dispatch_stage(QueryId(1), Arc::clone(&stage1))
            .unwrap();
        coord
            .handle_message(
                ControlMessage::StageBarrier {
                    query_id: QueryId(1),
                    stage_id: StageId(0),
                    node_id: "w1".into(),
                    partition: None,
                },
                101,
            )
            .unwrap();
        let resp = coord
            .handle_message(
                ControlMessage::StageBarrier {
                    query_id: QueryId(1),
                    stage_id: StageId(0),
                    node_id: "w2".into(),
                    partition: None,
                },
                102,
            )
            .unwrap();
        assert!(matches!(
            resp,
            ControlResponse::BarrierStatus { released: true, .. }
        ));

        // Release MAX_RELEASED_STAGES + 64 single-stage queries on w1 without complete_query.
        let single_stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: scan,
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w1".into()],
            estimated_cost: 1.0,
        });
        for i in 2..=(MAX_RELEASED_STAGES as u64 + 65) {
            let qid = QueryId(i);
            coord
                .dispatch_stage(qid, Arc::clone(&single_stage))
                .unwrap();
            coord
                .handle_message(
                    ControlMessage::StageBarrier {
                        query_id: qid,
                        stage_id: StageId(0),
                        node_id: "w1".into(),
                        partition: None,
                    },
                    103,
                )
                .unwrap();
            if i % 2048 == 0 {
                let _ = coord.drain_outbox("w1");
            }
        }
        let _ = coord.drain_outbox("w1");

        // QueryId(1)'s released Stage 0 must still be retained.
        let retry = coord
            .handle_message(
                ControlMessage::StageBarrier {
                    query_id: QueryId(1),
                    stage_id: StageId(0),
                    node_id: "w1".into(),
                    partition: None,
                },
                200,
            )
            .unwrap();
        assert!(matches!(
            retry,
            ControlResponse::BarrierStatus { released: true, .. }
        ));

        // Unregistering w2 must cancel QueryId(1) and notify w1.
        assert!(coord.unregister_worker("w2"));
        assert!(coord.is_cancelled(QueryId(1)));
        assert!(coord.drain_outbox("w1").iter().any(|msg| matches!(
            msg,
            ControlMessage::CancelQuery {
                query_id: QueryId(1),
                ..
            }
        )));
    }

    #[test]
    fn malformed_node_ids_rejected_upfront_in_message_and_outbox_handlers() {
        let control_id = "w1\ninjected";
        let oversized_id = "x".repeat(MAX_NODE_ID_BYTES + 1);

        // handle_authenticated_message rejects malformed sender_node_id with InvalidArgument
        // before token verification (which would return SecurityViolation).
        let auth_coord = Coordinator::with_auth_required();
        for bad_id in [control_id, oversized_id.as_str()] {
            assert!(matches!(
                auth_coord.handle_authenticated_message(
                    bad_id,
                    "wrong-token",
                    ControlMessage::Heartbeat {
                        node_id: bad_id.into(),
                        free_vram_bytes: 0,
                        sm_utilization_pct: 0.0,
                        active_stages: 0,
                    },
                    100,
                ),
                Err(BoltError::InvalidArgument(_))
            ));
            assert!(matches!(
                auth_coord.handle_authenticated_message(
                    bad_id,
                    "wrong-token",
                    ControlMessage::StageBarrier {
                        query_id: QueryId(1),
                        stage_id: StageId(0),
                        node_id: bad_id.into(),
                        partition: None,
                    },
                    100,
                ),
                Err(BoltError::InvalidArgument(_))
            ));

            // Unauthenticated endpoints under require_auth still fail with PermissionDenied first.
            assert!(matches!(
                auth_coord.handle_message(
                    ControlMessage::Heartbeat {
                        node_id: bad_id.into(),
                        free_vram_bytes: 0,
                        sm_utilization_pct: 0.0,
                        active_stages: 0,
                    },
                    100,
                ),
                Err(BoltError::PermissionDenied(_))
            ));
            assert!(matches!(
                auth_coord.handle_message(
                    ControlMessage::StageBarrier {
                        query_id: QueryId(1),
                        stage_id: StageId(0),
                        node_id: bad_id.into(),
                        partition: None,
                    },
                    100,
                ),
                Err(BoltError::PermissionDenied(_))
            ));
            assert!(matches!(
                auth_coord.poll_outbox(bad_id, 0),
                Err(BoltError::PermissionDenied(_))
            ));
        }

        // Without require_auth, handle_message and poll_outbox reject malformed node_id with InvalidArgument.
        let coord = Coordinator::new();
        for bad_id in [control_id, oversized_id.as_str()] {
            assert!(matches!(
                coord.handle_message(
                    ControlMessage::Heartbeat {
                        node_id: bad_id.into(),
                        free_vram_bytes: 0,
                        sm_utilization_pct: 0.0,
                        active_stages: 0,
                    },
                    100,
                ),
                Err(BoltError::InvalidArgument(_))
            ));
            assert!(matches!(
                coord.handle_message(
                    ControlMessage::StageBarrier {
                        query_id: QueryId(1),
                        stage_id: StageId(0),
                        node_id: bad_id.into(),
                        partition: None,
                    },
                    100,
                ),
                Err(BoltError::InvalidArgument(_))
            ));
            assert!(matches!(
                coord.poll_outbox(bad_id, 0),
                Err(BoltError::InvalidArgument(_))
            ));
        }
    }

    #[test]
    fn register_worker_rejects_empty_whitespace_and_control_endpoints() {
        let coord = Coordinator::new();
        for bad_endpoint in [
            "",
            "   ",
            "\t",
            "grpc://w1:50051\n",
            "grpc://w1:50051\x00",
            "grpc://w1:50051\u{0085}",
        ] {
            let res = coord.register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: bad_endpoint.into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 1024,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                },
                10,
            );
            assert!(
                matches!(res, Err(BoltError::InvalidArgument(_))),
                "expected InvalidArgument for endpoint {bad_endpoint:?}, got {res:?}"
            );
        }

        assert!(coord
            .register_worker(
                NodeInfo {
                    node_id: "w1".into(),
                    endpoint: "grpc://w1:50051".into(),
                    gpus: vec![DeviceId(0)],
                    vram_bytes_per_gpu: 1024,
                    rdma_capable: false,
                    nvlink_bandwidth_gbps: 0.0,
                },
                10,
            )
            .is_ok());
    }

    #[test]
    fn cancel_notifies_released_stage_peers_after_query_nodes_eviction() {
        let coord = Coordinator::new();
        for id in ["w1", "w2", "w3"] {
            coord
                .register_worker(
                    NodeInfo {
                        node_id: id.into(),
                        endpoint: format!("grpc://{id}:50051"),
                        gpus: vec![DeviceId(0)],
                        vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
                        rdma_capable: true,
                        nvlink_bandwidth_gbps: 450.0,
                    },
                    100,
                )
                .unwrap();
        }
        let scan = LogicalPlan::TableScan {
            table: TableIdent::new("events"),
            projection: None,
            snapshot: None,
            branch: None,
        };
        let paused_stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: scan.clone(),
            exchange: ExchangeKind::HashPartitionExchange,
            target_nodes: vec!["w1".into(), "w2".into()],
            estimated_cost: 1.0,
        });
        let bg_stage = Arc::new(QueryStage {
            stage_id: StageId(0),
            plan: scan,
            exchange: ExchangeKind::SingleGatherExchange,
            target_nodes: vec!["w3".into()],
            estimated_cost: 1.0,
        });

        // QueryId(1) finishes Stage 0 on w1 and w2, leaving it only in `released` while paused
        // between stages.
        coord.dispatch_stage(QueryId(1), paused_stage).unwrap();
        for id in ["w1", "w2"] {
            coord
                .handle_message(
                    ControlMessage::StageBarrier {
                        query_id: QueryId(1),
                        stage_id: StageId(0),
                        node_id: id.into(),
                        partition: None,
                    },
                    101,
                )
                .unwrap();
        }
        let _ = coord.drain_outbox("w1");
        let _ = coord.drain_outbox("w2");

        // Dispatch enough active background queries on w3 to evict QueryId(1) from `query_nodes`.
        for q in 2..=(MAX_QUERY_NODES_HISTORY as u64 + 8) {
            coord
                .dispatch_stage(QueryId(q), Arc::clone(&bg_stage))
                .unwrap();
            if q % 2048 == 0 {
                let _ = coord.drain_outbox("w3");
            }
        }
        assert!(
            !coord.stages.lock().query_nodes.contains_key(&QueryId(1)),
            "expected QueryId(1) evicted from query_nodes"
        );

        // Unregistering w1 must still detect QueryId(1) via `released` and notify surviving peer w2.
        assert!(coord.unregister_worker("w1"));
        assert!(coord.is_cancelled(QueryId(1)));
        assert!(
            coord.drain_outbox("w2").iter().any(|msg| matches!(
                msg,
                ControlMessage::CancelQuery {
                    query_id: QueryId(1),
                    ..
                }
            )),
            "surviving peer w2 must receive CancelQuery for evicted released-stage query"
        );
    }

    #[test]
    fn worker_outbox_push_cancel_deduplicates_by_query_id() {
        let mut wb = WorkerOutbox::default();
        for i in 1..=(MAX_OUTBOX_PER_WORKER as u64) {
            wb.push_cancel(
                "w1",
                ControlMessage::CancelQuery {
                    query_id: QueryId(i),
                    reason: format!("r{i}"),
                },
            );
        }
        // Duplicate undelivered cancel for QueryId(1) must update in place without evicting others.
        wb.push_cancel(
            "w1",
            ControlMessage::CancelQuery {
                query_id: QueryId(1),
                reason: "updated".into(),
            },
        );
        assert_eq!(wb.cancel_outbox.len(), MAX_OUTBOX_PER_WORKER);
        let batch = wb.poll(0).unwrap();
        assert_eq!(batch.messages.len(), MAX_OUTBOX_PER_WORKER);
        assert_eq!(
            batch.messages[0],
            ControlMessage::CancelQuery {
                query_id: QueryId(1),
                reason: "updated".into(),
            }
        );
        // Once delivered, a new cancel for QueryId(1) is queued normally (distinct delivery).
        wb.push_cancel(
            "w1",
            ControlMessage::CancelQuery {
                query_id: QueryId(1),
                reason: "post-deliver".into(),
            },
        );
        assert_eq!(wb.cancel_outbox.len(), MAX_OUTBOX_PER_WORKER);
        assert!(matches!(
            wb.cancel_outbox.back().map(|(_, m)| m),
            Some(ControlMessage::CancelQuery {
                query_id: QueryId(1),
                reason,
            }) if reason == "post-deliver"
        ));
    }
}
