// SPDX-License-Identifier: BUSL-1.1

//! Stage-level lineage recovery coordinator for mid-query GPU/worker fault handling.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::RangeInclusive;
use std::sync::Arc;

use bolt_core_spi::{BoltError, BoltResult, DeviceId, QueryId, StageId};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::watchdog::GpuHealthWatchdog;

/// Default maximum retry attempts per stage partition before failing the stage.
pub const DEFAULT_MAX_RETRIES_PER_PARTITION: u32 = 8;

/// Default maximum partitions allowed per stage in [`LineageRecoveryCoordinator::execute_stage_with_recovery`].
pub const DEFAULT_MAX_PARTITIONS_PER_STAGE: usize = 65_536;

/// Lifecycle state of a single stage-partition execution attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageExecutionState {
    Running,
    Completed,
    Failed,
}

/// Recorded execution attempt for a `(query_id, stage_id, partition_id)` tuple.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageAttempt {
    pub query_id: QueryId,
    pub stage_id: StageId,
    pub partition_id: u32,
    pub attempt: u32,
    pub assigned_device: DeviceId,
    pub state: StageExecutionState,
    pub upstream_shuffle_outputs: Vec<String>,
    pub error: Option<String>,
}

type PartitionKey = (QueryId, StageId, u32);

/// Remove a key range in O(k log n), without visiting the entries of other queries.
fn remove_range<K: Ord + Copy, V>(map: &mut BTreeMap<K, V>, range: RangeInclusive<K>) {
    let keys: Vec<K> = map.range(range).map(|(key, _)| *key).collect();
    for key in keys {
        map.remove(&key);
    }
}

fn saturating_u32(len: usize) -> u32 {
    u32::try_from(len).unwrap_or(u32::MAX)
}

/// Cordons unhealthy GPUs mid-query and retries only failed stage partitions
/// on surviving workers using deterministic upstream shuffle outputs.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
/// use bolt_core_spi::{DeviceId, QueryId, StageId};
/// use bolt_ha::{GpuHealthWatchdog, LineageRecoveryCoordinator};
///
/// let wd = Arc::new(GpuHealthWatchdog::new());
/// let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd);
/// let completed = coord
///     .execute_stage_with_recovery(QueryId(1), StageId(1), 2, &[], |_| Ok(()))
///     .unwrap();
/// assert_eq!(completed.len(), 2);
/// assert!(coord.is_stage_completed(QueryId(1), StageId(1)));
/// ```
#[derive(Debug)]
pub struct LineageRecoveryCoordinator {
    workers: Vec<DeviceId>,
    watchdog: Arc<GpuHealthWatchdog>,
    max_retries_per_partition: u32,
    max_partitions_per_stage: usize,
    next_worker_idx: usize,
    attempts: BTreeMap<PartitionKey, Vec<StageAttempt>>,
    unstarted_attempts: BTreeMap<(QueryId, StageId, u32, u32), ()>,
    shuffle_outputs: BTreeMap<(QueryId, StageId), Vec<String>>,
    stage_partition_counts: BTreeMap<(QueryId, StageId), u32>,
    stage_dependencies: BTreeMap<(QueryId, StageId), BTreeSet<StageId>>,
}

impl LineageRecoveryCoordinator {
    pub fn new(workers: Vec<DeviceId>, watchdog: Arc<GpuHealthWatchdog>) -> Self {
        let mut seen = BTreeSet::new();
        let workers = workers.into_iter().filter(|d| seen.insert(*d)).collect();
        Self {
            workers,
            watchdog,
            max_retries_per_partition: DEFAULT_MAX_RETRIES_PER_PARTITION,
            max_partitions_per_stage: DEFAULT_MAX_PARTITIONS_PER_STAGE,
            next_worker_idx: 0,
            attempts: BTreeMap::new(),
            unstarted_attempts: BTreeMap::new(),
            shuffle_outputs: BTreeMap::new(),
            stage_partition_counts: BTreeMap::new(),
            stage_dependencies: BTreeMap::new(),
        }
    }

    /// Set the maximum retry attempts per failed partition.
    ///
    /// Values of `0` are clamped to `1`.
    pub fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries_per_partition = max_retries.max(1);
        self
    }

    /// Set the maximum number of partitions accepted per stage execution.
    ///
    /// Values of `0` are clamped to `1`.
    pub fn with_max_partitions_per_stage(mut self, max_partitions: usize) -> Self {
        self.max_partitions_per_stage = max_partitions.max(1);
        self
    }

    pub fn max_partitions_per_stage(&self) -> usize {
        self.max_partitions_per_stage
    }

    /// Register the expected partition count for a stage so completion checks require all partitions.
    ///
    /// Unlike [`Self::execute_stage_with_recovery`], this does not enforce
    /// `max_partitions_per_stage` because it only records metadata without scheduling attempts.
    pub fn register_stage(&mut self, query_id: QueryId, stage_id: StageId, partition_count: u32) {
        self.stage_partition_counts
            .insert((query_id, stage_id), partition_count);
    }

    /// Register upstream stage dependencies for `(query_id, stage_id)`, rejecting
    /// self-cycles and multi-hop cycles with [`BoltError::InvalidArgument`].
    pub fn register_stage_dependencies(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        upstream_stages: &[StageId],
    ) -> BoltResult<()> {
        self.validate_upstream_stages(query_id, stage_id, upstream_stages)?;
        self.persist_upstream_stages(query_id, stage_id, upstream_stages);
        Ok(())
    }

    fn persist_upstream_stages(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        upstream_stages: &[StageId],
    ) {
        if !upstream_stages.is_empty() {
            self.stage_dependencies
                .entry((query_id, stage_id))
                .or_default()
                .extend(upstream_stages.iter().copied());
        }
    }

    fn validate_upstream_stages(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        upstream_stages: &[StageId],
    ) -> BoltResult<()> {
        let mut stack = Vec::with_capacity(upstream_stages.len());
        let mut visited = BTreeSet::new();
        for &upstream in upstream_stages {
            if upstream == stage_id {
                return Err(BoltError::InvalidArgument(format!(
                    "stage {} cannot depend on itself in query {}",
                    stage_id.0, query_id.0
                )));
            }
            if visited.insert(upstream) {
                stack.push(upstream);
            }
        }
        while let Some(node) = stack.pop() {
            if let Some(deps) = self.stage_dependencies.get(&(query_id, node)) {
                for &dep in deps {
                    if dep == stage_id {
                        return Err(BoltError::InvalidArgument(format!(
                            "stage dependency cycle detected involving stage {} in query {}",
                            stage_id.0, query_id.0
                        )));
                    }
                    if visited.insert(dep) {
                        stack.push(dep);
                    }
                }
            }
        }
        Ok(())
    }

    /// Evict all retained attempt history, stage registrations, dependencies, and shuffle output metadata for a completed query.
    pub fn evict_query(&mut self, query_id: QueryId) {
        let (first, last) = (StageId(0), StageId(u64::MAX));
        self.remove_attempts(query_id, first..=last);
        let stages = (query_id, first)..=(query_id, last);
        remove_range(&mut self.shuffle_outputs, stages.clone());
        remove_range(&mut self.stage_partition_counts, stages.clone());
        remove_range(&mut self.stage_dependencies, stages);
    }

    fn remove_attempts(&mut self, query_id: QueryId, stages: RangeInclusive<StageId>) {
        let (first, last) = (*stages.start(), *stages.end());
        remove_range(
            &mut self.attempts,
            (query_id, first, 0)..=(query_id, last, u32::MAX),
        );
        remove_range(
            &mut self.unstarted_attempts,
            (query_id, first, 0, 0)..=(query_id, last, u32::MAX, u32::MAX),
        );
    }

    pub fn watchdog(&self) -> &Arc<GpuHealthWatchdog> {
        &self.watchdog
    }

    pub fn max_retries(&self) -> u32 {
        self.max_retries_per_partition
    }

    pub fn workers(&self) -> &[DeviceId] {
        &self.workers
    }

    pub fn healthy_workers(&self) -> Vec<DeviceId> {
        self.watchdog.filter_healthy(&self.workers)
    }

    /// Record deterministic shuffle outputs produced by a completed upstream stage.
    pub fn record_shuffle_outputs(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        outputs: Vec<String>,
    ) {
        self.shuffle_outputs.insert((query_id, stage_id), outputs);
    }

    pub fn shuffle_outputs(&self, query_id: QueryId, stage_id: StageId) -> Vec<String> {
        self.shuffle_outputs
            .get(&(query_id, stage_id))
            .cloned()
            .unwrap_or_default()
    }

    /// Schedule a partition onto the next healthy worker, capturing upstream shuffle inputs.
    pub fn schedule_partition(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
        upstream_stages: &[StageId],
    ) -> BoltResult<StageAttempt> {
        self.validate_upstream_stages(query_id, stage_id, upstream_stages)?;
        let upstream = self.collect_upstream_outputs(query_id, upstream_stages);
        let attempt =
            self.schedule_partition_with_outputs(query_id, stage_id, partition_id, &upstream)?;
        self.persist_upstream_stages(query_id, stage_id, upstream_stages);
        Ok(attempt)
    }

    /// Mark the latest attempt for a partition as `Completed`.
    pub fn complete_partition(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
    ) -> BoltResult<StageAttempt> {
        let key = (query_id, stage_id, partition_id);
        let latest = self
            .attempts
            .get_mut(&key)
            .and_then(|h| h.last_mut())
            .ok_or_else(|| {
                BoltError::NotFound(format!(
                    "no attempt for query {}, stage {}, partition {}",
                    query_id.0, stage_id.0, partition_id
                ))
            })?;
        if latest.state != StageExecutionState::Running {
            return Err(BoltError::Conflict(format!(
                "partition {partition_id} is {:?}, cannot complete",
                latest.state
            )));
        }
        latest.state = StageExecutionState::Completed;
        Ok(latest.clone())
    }

    /// Cordon `failed_device` and reassign only non-completed partitions among
    /// `failed_partition_ids` to surviving workers using deterministic upstream shuffle outputs.
    pub fn handle_worker_fault(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        failed_partition_ids: &[u32],
        failed_device: DeviceId,
        reason: impl Into<String>,
        upstream_stages: &[StageId],
    ) -> BoltResult<Vec<StageAttempt>> {
        let reason = reason.into();
        self.validate_upstream_stages(query_id, stage_id, upstream_stages)?;
        let unique_pids: BTreeSet<u32> = failed_partition_ids.iter().copied().collect();

        // Pre-validate every partition's existence, state, and device ownership before
        // checking retry limits or mutating/cordoning state.
        let mut to_retry = Vec::new();
        let mut exceeded_partition: Option<u32> = None;
        for partition_id in unique_pids {
            let key = (query_id, stage_id, partition_id);
            let history = self
                .attempts
                .get(&key)
                .filter(|h| !h.is_empty())
                .ok_or_else(|| {
                    BoltError::NotFound(format!(
                        "no scheduled attempt for query {}, stage {}, partition {partition_id}",
                        query_id.0, stage_id.0
                    ))
                })?;
            let latest = history.last().expect("non-empty history");
            if latest.state == StageExecutionState::Completed {
                continue;
            }
            if latest.state != StageExecutionState::Running {
                return Err(BoltError::Conflict(format!(
                    "partition {partition_id} is {:?}, not Running",
                    latest.state
                )));
            }
            if latest.assigned_device != failed_device {
                return Err(BoltError::Conflict(format!(
                    "partition {partition_id} is assigned to device {}, not failed device {}",
                    latest.assigned_device.0, failed_device.0
                )));
            }
            // `attempts_so_far` includes the initial attempt, so retries used = counted_attempts - 1.
            let counted_attempts = history
                .iter()
                .filter(|a| self.is_counted_attempt(query_id, stage_id, partition_id, a.attempt))
                .count();
            let retries_used = saturating_u32(counted_attempts.saturating_sub(1));
            if retries_used >= self.max_retries_per_partition && exceeded_partition.is_none() {
                exceeded_partition = Some(partition_id);
            }
            to_retry.push(partition_id);
        }

        if let Some(partition_id) = exceeded_partition {
            self.watchdog.cordon(failed_device, reason.clone());
            self.fail_partitions(query_id, stage_id, to_retry, &reason);
            return Err(BoltError::HardwareFault {
                device: failed_device.0,
                message: format!(
                    "partition {partition_id} exceeded max retries ({}): {reason}",
                    self.max_retries_per_partition
                ),
            });
        }

        if !to_retry.is_empty()
            && !self
                .watchdog
                .has_healthy_other_than(&self.workers, failed_device)
        {
            self.watchdog.cordon(failed_device, reason.clone());
            self.fail_partitions(query_id, stage_id, to_retry, &reason);
            return Err(BoltError::HardwareFault {
                device: failed_device.0,
                message: format!(
                    "all workers exhausted after cordoning device {}: {reason}",
                    failed_device.0
                ),
            });
        }

        self.watchdog.cordon(failed_device, reason.clone());

        if to_retry.is_empty() {
            self.persist_upstream_stages(query_id, stage_id, upstream_stages);
            return Ok(Vec::new());
        }

        // Snapshot surviving healthy workers BEFORE mutating `self.attempts` so a concurrent
        // watchdog cordon cannot leave attempts partially marked Failed without replacements.
        let healthy = self.watchdog.filter_healthy(&self.workers);
        if healthy.is_empty() {
            self.fail_partitions(query_id, stage_id, to_retry, &reason);
            return Err(BoltError::HardwareFault {
                device: failed_device.0,
                message: format!(
                    "all workers exhausted after cordoning device {}: {reason}",
                    failed_device.0
                ),
            });
        }
        let upstream = self.collect_upstream_outputs(query_id, upstream_stages);
        let start_idx = self.next_worker_idx;
        self.next_worker_idx = self.next_worker_idx.wrapping_add(to_retry.len());

        let mut reassigned = Vec::with_capacity(to_retry.len());
        for (offset, partition_id) in to_retry.into_iter().enumerate() {
            let device = healthy[start_idx.wrapping_add(offset) % healthy.len()];
            let key = (query_id, stage_id, partition_id);
            let history = self
                .attempts
                .get_mut(&key)
                .expect("pre-validated partition history");
            if let Some(latest) = history.last_mut() {
                latest.state = StageExecutionState::Failed;
                latest.error = Some(reason.clone());
            }
            let retry = StageAttempt {
                query_id,
                stage_id,
                partition_id,
                attempt: saturating_u32(history.len()).saturating_add(1),
                assigned_device: device,
                state: StageExecutionState::Running,
                upstream_shuffle_outputs: upstream.clone(),
                error: None,
            };
            history.push(retry.clone());
            warn!(
                query_id = query_id.0,
                stage_id = stage_id.0,
                partition_id,
                attempt = retry.attempt,
                device = retry.assigned_device.0,
                "Reassigned failed stage partition to surviving worker"
            );
            reassigned.push(retry);
        }
        self.persist_upstream_stages(query_id, stage_id, upstream_stages);
        Ok(reassigned)
    }

    /// Execute all partitions of a stage, transparently cordoning faulted workers
    /// and retrying only failed partitions until the stage succeeds or all workers are lost.
    ///
    /// Can be called again after a failure: partitions that already completed are not run again
    /// but are part of the result. With another `partition_count` a stage that is not completed
    /// starts over, because its old partitions hold different rows.
    pub fn execute_stage_with_recovery<F>(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partition_count: u32,
        upstream_stages: &[StageId],
        mut run_partition: F,
    ) -> BoltResult<Vec<StageAttempt>>
    where
        F: FnMut(&StageAttempt) -> Result<(), (DeviceId, String)>,
    {
        self.validate_upstream_stages(query_id, stage_id, upstream_stages)?;
        if partition_count == 0 {
            let has_attempts = self
                .attempts
                .range((query_id, stage_id, 0)..=(query_id, stage_id, u32::MAX))
                .next()
                .is_some();
            let has_nonzero_registered = self
                .stage_partition_counts
                .get(&(query_id, stage_id))
                .is_some_and(|&count| count > 0);
            if has_attempts || has_nonzero_registered {
                return Err(BoltError::Conflict(format!(
                    "cannot execute query {} stage {} with partition_count 0: stage already has recorded attempts or a non-zero registered partition count",
                    query_id.0, stage_id.0
                )));
            }
        }
        // Snapshot healthy workers BEFORE mutating stage metadata so a concurrent cordon
        // between the availability check and initial scheduling cannot leave orphaned metadata.
        let healthy = if partition_count > 0 {
            let healthy = self.healthy_workers();
            if healthy.is_empty() {
                return Err(BoltError::Internal("no healthy workers remaining".into()));
            }
            healthy
        } else {
            Vec::new()
        };
        if usize::try_from(partition_count).map_or(true, |c| c > self.max_partitions_per_stage) {
            return Err(BoltError::InvalidArgument(format!(
                "partition_count {partition_count} exceeds max_partitions_per_stage ({}) for query {} stage {}",
                self.max_partitions_per_stage, query_id.0, stage_id.0
            )));
        }
        // Pre-validate all partitions before persisting dependencies, overwriting partition count,
        // or failing any pre-existing Running attempts.
        let (to_run, mut completed) = if self.is_repartitioned(query_id, stage_id, partition_count)
        {
            self.validate_repartition(query_id, stage_id)?;
            self.remove_attempts(query_id, stage_id..=stage_id);
            ((0..partition_count).collect(), Vec::new())
        } else {
            self.split_unfinished(query_id, stage_id, partition_count)?
        };
        self.persist_upstream_stages(query_id, stage_id, upstream_stages);
        self.register_stage(query_id, stage_id, partition_count);
        let upstream = self.collect_upstream_outputs(query_id, upstream_stages);
        let mut pending =
            self.schedule_initial_partitions(query_id, stage_id, &to_run, &upstream, &healthy);
        struct UnwindGuard<'a> {
            coordinator: &'a mut LineageRecoveryCoordinator,
            query_id: QueryId,
            stage_id: StageId,
            partition_count: u32,
            started: BTreeSet<(u32, u32)>,
            active: bool,
        }
        impl Drop for UnwindGuard<'_> {
            fn drop(&mut self) {
                if self.active && self.partition_count > 0 {
                    self.coordinator.fail_running_attempts(
                        self.query_id,
                        self.stage_id,
                        "stage execution aborted by panic",
                        &self.started,
                    );
                }
            }
        }
        let mut guard = UnwindGuard {
            coordinator: self,
            query_id,
            stage_id,
            partition_count,
            started: BTreeSet::new(),
            active: true,
        };
        let result: BoltResult<Vec<StageAttempt>> = (|| {
            while let Some(mut attempt) = pending.pop_front() {
                // If an earlier fault cordoned this queued partition's device before it ever ran,
                // move the existing Running attempt to a healthy worker without burning a retry.
                if guard
                    .coordinator
                    .watchdog
                    .is_cordoned(attempt.assigned_device)
                {
                    let new_device = guard.coordinator.next_healthy_worker().ok_or_else(|| {
                        BoltError::HardwareFault {
                            device: attempt.assigned_device.0,
                            message: "all workers exhausted during stage recovery".into(),
                        }
                    })?;
                    let key = (query_id, stage_id, attempt.partition_id);
                    if let Some(latest) = guard
                        .coordinator
                        .attempts
                        .get_mut(&key)
                        .and_then(|h| h.last_mut())
                    {
                        latest.assigned_device = new_device;
                    }
                    attempt.assigned_device = new_device;
                }

                guard
                    .started
                    .insert((attempt.partition_id, attempt.attempt));
                match run_partition(&attempt) {
                    Ok(()) => {
                        let done = guard.coordinator.complete_partition(
                            query_id,
                            stage_id,
                            attempt.partition_id,
                        )?;
                        completed.push(done);
                    }
                    Err((faulted_device, reason)) => {
                        let retries = guard.coordinator.handle_worker_fault(
                            query_id,
                            stage_id,
                            &[attempt.partition_id],
                            faulted_device,
                            reason,
                            upstream_stages,
                        )?;
                        pending.extend(retries);
                    }
                }
            }
            Ok(completed)
        })();
        guard.active = false;
        match result {
            Ok(completed) => {
                info!(
                    query_id = query_id.0,
                    stage_id = stage_id.0,
                    partitions = completed.len(),
                    "Stage completed via lineage recovery coordinator"
                );
                Ok(completed)
            }
            Err(err) => {
                if partition_count > 0 {
                    guard.coordinator.fail_running_attempts(
                        query_id,
                        stage_id,
                        &err.to_string(),
                        &guard.started,
                    );
                }
                Err(err)
            }
        }
    }

    fn stage_histories(
        &self,
        query_id: QueryId,
        stage_id: StageId,
    ) -> impl Iterator<Item = (u32, &Vec<StageAttempt>)> {
        self.attempts
            .range((query_id, stage_id, 0)..=(query_id, stage_id, u32::MAX))
            .map(|(&(_, _, partition_id), history)| (partition_id, history))
    }

    fn is_repartitioned(&self, query_id: QueryId, stage_id: StageId, partition_count: u32) -> bool {
        let registered = self.stage_partition_counts.get(&(query_id, stage_id));
        registered.is_some_and(|&count| count != partition_count)
            || self
                .stage_histories(query_id, stage_id)
                .any(|(partition_id, _)| partition_id >= partition_count)
    }

    fn validate_repartition(&self, query_id: QueryId, stage_id: StageId) -> BoltResult<()> {
        let running = self
            .stage_histories(query_id, stage_id)
            .any(|(_, history)| {
                history
                    .last()
                    .is_some_and(|a| a.state == StageExecutionState::Running)
            });
        let completed = self.stage_histories(query_id, stage_id).next().is_some()
            && self.is_stage_completed(query_id, stage_id);
        if running || completed {
            return Err(BoltError::Conflict(format!(
                "cannot change the partition count of query {} stage {}: it is already {}",
                query_id.0,
                stage_id.0,
                if running { "running" } else { "completed" }
            )));
        }
        Ok(())
    }

    /// Partitions still to run, and the completed attempts of the others.
    fn split_unfinished(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        partition_count: u32,
    ) -> BoltResult<(Vec<u32>, Vec<StageAttempt>)> {
        let mut to_run = Vec::new();
        let mut completed = Vec::new();
        for partition_id in 0..partition_count {
            match self.attempts_for(query_id, stage_id, partition_id).last() {
                Some(a) if a.state == StageExecutionState::Completed => completed.push(a.clone()),
                _ => {
                    self.validate_partition_schedulable(query_id, stage_id, partition_id)?;
                    to_run.push(partition_id);
                }
            }
        }
        Ok((to_run, completed))
    }

    fn validate_partition_schedulable(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
    ) -> BoltResult<()> {
        let key = (query_id, stage_id, partition_id);
        if let Some(history) = self.attempts.get(&key) {
            if let Some(latest) = history.last() {
                match latest.state {
                    StageExecutionState::Completed => {
                        return Err(BoltError::Conflict(format!(
                            "partition {partition_id} of query {} stage {} is already completed",
                            query_id.0, stage_id.0
                        )));
                    }
                    StageExecutionState::Running => {
                        return Err(BoltError::Conflict(format!(
                            "partition {partition_id} of query {} stage {} is already running",
                            query_id.0, stage_id.0
                        )));
                    }
                    StageExecutionState::Failed => {
                        let failed_attempts = saturating_u32(
                            history
                                .iter()
                                .filter(|a| {
                                    a.state == StageExecutionState::Failed
                                        && self.is_counted_attempt(
                                            query_id,
                                            stage_id,
                                            partition_id,
                                            a.attempt,
                                        )
                                })
                                .count(),
                        );
                        if failed_attempts > self.max_retries_per_partition {
                            return Err(BoltError::Conflict(format!(
                                "partition {partition_id} of query {} stage {} exceeded max retries ({})",
                                query_id.0, stage_id.0, self.max_retries_per_partition
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn schedule_initial_partitions(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partitions: &[u32],
        upstream: &[String],
        healthy: &[DeviceId],
    ) -> VecDeque<StageAttempt> {
        if healthy.is_empty() {
            return VecDeque::new();
        }
        let mut pending = VecDeque::with_capacity(partitions.len());
        for &partition_id in partitions {
            let device = healthy[self.next_worker_idx % healthy.len()];
            self.next_worker_idx = self.next_worker_idx.wrapping_add(1);
            let attempt =
                self.push_running_attempt(query_id, stage_id, partition_id, device, upstream);
            pending.push_back(attempt);
        }
        pending
    }

    fn schedule_partition_with_outputs(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
        upstream: &[String],
    ) -> BoltResult<StageAttempt> {
        self.validate_partition_schedulable(query_id, stage_id, partition_id)?;
        let device = self
            .next_healthy_worker()
            .ok_or_else(|| BoltError::Internal("no healthy workers remaining".into()))?;
        Ok(self.push_running_attempt(query_id, stage_id, partition_id, device, upstream))
    }

    fn push_running_attempt(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
        device: DeviceId,
        upstream: &[String],
    ) -> StageAttempt {
        let key = (query_id, stage_id, partition_id);
        let history = self.attempts.entry(key).or_default();
        let attempt = StageAttempt {
            query_id,
            stage_id,
            partition_id,
            attempt: saturating_u32(history.len()).saturating_add(1),
            assigned_device: device,
            state: StageExecutionState::Running,
            upstream_shuffle_outputs: upstream.to_vec(),
            error: None,
        };
        history.push(attempt.clone());
        attempt
    }

    fn fail_partitions(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        pids: Vec<u32>,
        reason: &str,
    ) {
        for pid in pids {
            let key = (query_id, stage_id, pid);
            if let Some(latest) = self.attempts.get_mut(&key).and_then(|h| h.last_mut()) {
                latest.state = StageExecutionState::Failed;
                latest.error = Some(reason.to_string());
            }
        }
    }

    fn is_counted_attempt(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
        attempt: u32,
    ) -> bool {
        !self
            .unstarted_attempts
            .contains_key(&(query_id, stage_id, partition_id, attempt))
    }

    /// Mark any remaining `Running` attempts for `(query_id, stage_id)` as `Failed`.
    /// Attempts that never started are exempted from retry accounting (including when
    /// re-queued as `attempt > 1` on consecutive aborts).
    fn fail_running_attempts(
        &mut self,
        query_id: QueryId,
        stage_id: StageId,
        reason: &str,
        started: &BTreeSet<(u32, u32)>,
    ) {
        for (&(_, _, partition_id), history) in self
            .attempts
            .range_mut((query_id, stage_id, 0)..=(query_id, stage_id, u32::MAX))
        {
            let Some(latest) = history.last() else {
                continue;
            };
            if latest.state != StageExecutionState::Running {
                continue;
            }
            let latest_attempt = latest.attempt;
            let exempt = !started.contains(&(partition_id, latest_attempt));
            let latest = history.last_mut().expect("non-empty history");
            latest.state = StageExecutionState::Failed;
            if exempt {
                latest.error = Some(format!("aborted before start: {reason}"));
                self.unstarted_attempts
                    .insert((query_id, stage_id, partition_id, latest_attempt), ());
            } else {
                latest.error = Some(reason.to_string());
            }
        }
    }

    pub fn attempts_for(
        &self,
        query_id: QueryId,
        stage_id: StageId,
        partition_id: u32,
    ) -> &[StageAttempt] {
        self.attempts
            .get(&(query_id, stage_id, partition_id))
            .map_or(&[], Vec::as_slice)
    }

    pub fn is_stage_completed(&self, query_id: QueryId, stage_id: StageId) -> bool {
        let expected = self
            .stage_partition_counts
            .get(&(query_id, stage_id))
            .copied();
        let mut completed_count = 0usize;
        for (&(_, _, partition_id), history) in self
            .attempts
            .range((query_id, stage_id, 0)..=(query_id, stage_id, u32::MAX))
        {
            if expected.is_some_and(|exp| partition_id >= exp) {
                return false;
            }
            if history.last().map(|a| a.state) != Some(StageExecutionState::Completed) {
                return false;
            }
            completed_count += 1;
        }
        match expected {
            Some(exp) => completed_count == exp as usize,
            None => completed_count > 0,
        }
    }

    /// Return `true` if `query_id` has at least one registered or attempted stage and all
    /// such stages are completed.
    ///
    /// Dependency-only stage IDs recorded solely via `upstream_stages` (without being
    /// registered via [`Self::register_stage`] or scheduled on this coordinator) are
    /// intentionally ignored so upstream stages executed externally (with only shuffle
    /// outputs recorded here) do not block query completion.
    pub fn is_query_completed(&self, query_id: QueryId) -> bool {
        let mut found = false;
        for (&(_, stage_id), _) in self
            .stage_partition_counts
            .range((query_id, StageId(0))..=(query_id, StageId(u64::MAX)))
        {
            found = true;
            if !self.is_stage_completed(query_id, stage_id) {
                return false;
            }
        }
        for (_, history) in self
            .attempts
            .range((query_id, StageId(0), 0)..=(query_id, StageId(u64::MAX), u32::MAX))
        {
            found = true;
            if history.last().map(|a| a.state) != Some(StageExecutionState::Completed) {
                return false;
            }
        }
        found
    }

    fn next_healthy_worker(&mut self) -> Option<DeviceId> {
        let chosen = self
            .watchdog
            .nth_healthy(&self.workers, self.next_worker_idx)?;
        self.next_worker_idx = self.next_worker_idx.wrapping_add(1);
        Some(chosen)
    }

    fn collect_upstream_outputs(
        &self,
        query_id: QueryId,
        upstream_stages: &[StageId],
    ) -> Vec<String> {
        if upstream_stages.is_empty() {
            return Vec::new();
        }
        if upstream_stages.len() == 1 {
            return self
                .shuffle_outputs
                .get(&(query_id, upstream_stages[0]))
                .cloned()
                .unwrap_or_default();
        }
        let mut outputs = Vec::new();
        let mut seen = BTreeSet::new();
        for &upstream in upstream_stages {
            if !seen.insert(upstream) {
                continue;
            }
            if let Some(stage_outputs) = self.shuffle_outputs.get(&(query_id, upstream)) {
                outputs.extend(stage_outputs.iter().cloned());
            }
        }
        outputs
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use bolt_core_spi::{DeviceId, QueryId, StageId};

    use super::{saturating_u32, LineageRecoveryCoordinator, StageExecutionState};
    use crate::watchdog::GpuHealthWatchdog;

    #[test]
    fn saturating_u32_clamps_overflowing_history_lengths() {
        assert_eq!(saturating_u32(0), 0);
        assert_eq!(saturating_u32(1), 1);
        assert_eq!(saturating_u32(u32::MAX as usize), u32::MAX);
        assert_eq!(saturating_u32(usize::MAX), u32::MAX);
        assert_eq!(saturating_u32(usize::MAX).saturating_add(1), u32::MAX);
    }

    #[test]
    fn initial_scheduling_uses_snapshot_after_concurrent_cordon() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], wd.clone());
        let healthy = coord.healthy_workers();
        // Simulate a concurrent cordon occurring after healthy_workers() snapshot.
        wd.cordon(DeviceId(0), "race");
        wd.cordon(DeviceId(1), "race");

        let pending = coord.schedule_initial_partitions(
            QueryId(7),
            StageId(2),
            &[0, 1],
            &["shuf-0".into()],
            &healthy,
        );
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].assigned_device, DeviceId(0));
        assert_eq!(pending[1].assigned_device, DeviceId(1));
        assert_eq!(pending[0].state, StageExecutionState::Running);
        assert_eq!(pending[1].state, StageExecutionState::Running);
    }

    #[test]
    fn execute_stage_with_recovery_never_leaves_orphaned_metadata_on_cordon_race() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        wd.cordon(DeviceId(0), "already down");
        let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], wd);
        let qid = QueryId(10);
        let s1 = StageId(1);
        let s2 = StageId(2);
        assert!(coord
            .execute_stage_with_recovery(qid, s2, 1, &[s1], |_| Ok(()))
            .is_err());
        assert!(!coord.stage_partition_counts.contains_key(&(qid, s2)));
        assert!(!coord.stage_dependencies.contains_key(&(qid, s2)));

        // Concurrent race: every failed execution must either fail before writing metadata
        // or have recorded attempts for all partitions.
        for iter in 0..200u64 {
            let wd = Arc::new(GpuHealthWatchdog::new());
            let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], Arc::clone(&wd));
            let wd_bg = Arc::clone(&wd);
            let t = std::thread::spawn(move || {
                wd_bg.cordon(DeviceId(0), "concurrent cordon");
            });
            let qid = QueryId(100 + iter);
            let stage = StageId(2);
            let res = coord.execute_stage_with_recovery(qid, stage, 1, &[StageId(1)], |_| Ok(()));
            t.join().expect("join cordon thread");
            if res.is_err() {
                let has_meta = coord.stage_partition_counts.contains_key(&(qid, stage))
                    || coord.stage_dependencies.contains_key(&(qid, stage));
                let has_attempt = !coord.attempts_for(qid, stage, 0).is_empty();
                assert_eq!(
                    has_meta, has_attempt,
                    "orphaned stage metadata without attempts on iter {iter}"
                );
            }
        }
    }

    #[test]
    fn execute_stage_with_recovery_does_not_burn_retry_on_unstarted_queued_partition() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
                .with_max_retries(1);

        let qid = QueryId(77);
        let stage = StageId(1);
        // Round-robin: p0 -> d0, p1 -> d1, p2 -> d0.
        // p0 faults (cordons d0, queues p0 retry on d1), then p1 faults (exhausts workers).
        // p2 is NEVER started.
        let mut seen = Vec::new();
        let err = coord
            .execute_stage_with_recovery(qid, stage, 3, &[], |attempt| {
                seen.push(attempt.partition_id);
                Err((attempt.assigned_device, "worker fault".into()))
            })
            .expect_err("stage must fail when all workers are exhausted");
        assert!(matches!(
            err,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert!(!seen.contains(&2), "p2 should never have started: {seen:?}");

        // Zero partitions remain in Running state.
        for pid in 0..3 {
            let attempts = coord.attempts_for(qid, stage, pid);
            assert!(!attempts.is_empty());
            assert_ne!(
                attempts.last().unwrap().state,
                StageExecutionState::Running,
                "partition {pid} left in Running state"
            );
            assert_eq!(attempts.last().unwrap().state, StageExecutionState::Failed);
        }

        // Uncordon workers and run p2: it must retain its full max_retries=1 budget.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let rescheduled = coord
            .schedule_partition(qid, stage, 2, &[])
            .expect("unstarted p2 must be reschedulable");
        let retries = coord
            .handle_worker_fault(
                qid,
                stage,
                &[2],
                rescheduled.assigned_device,
                "transient fault",
                &[],
            )
            .expect("unstarted p2 must NOT have burned its 1 retry on earlier stage abort");
        assert_eq!(retries.len(), 1);
        let done = coord
            .complete_partition(qid, stage, 2)
            .expect("complete p2 on retry");
        assert_eq!(done.state, StageExecutionState::Completed);
    }

    #[test]
    fn evict_query_clears_unstarted_attempts_and_preserves_retry_cap_on_reuse() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
                .with_max_retries(1);

        let qid = QueryId(88);
        let stage = StageId(1);
        // p2 never starts before p0 and p1 exhaust all workers, recording (qid, stage, 2, 1) in unstarted_attempts.
        let _ = coord.execute_stage_with_recovery(qid, stage, 3, &[], |attempt| {
            Err((attempt.assigned_device, "worker fault".into()))
        });
        assert!(coord.unstarted_attempts.contains_key(&(qid, stage, 2, 1)));

        coord.evict_query(qid);
        assert!(
            coord.unstarted_attempts.is_empty(),
            "evict_query must clear unstarted_attempts for evicted query"
        );

        // Reusing the same QueryId must enforce max_retries=1 strictly on attempt 1 -> 2.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let a1 = coord
            .schedule_partition(qid, stage, 2, &[])
            .expect("schedule reused qid attempt 1");
        let retries = coord
            .handle_worker_fault(qid, stage, &[2], a1.assigned_device, "fault 1", &[])
            .expect("first fault allows 1 retry");
        assert_eq!(retries.len(), 1);
        let err = coord
            .handle_worker_fault(qid, stage, &[2], retries[0].assigned_device, "fault 2", &[])
            .expect_err("second fault must exceed max_retries=1");
        assert!(matches!(
            err,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
    }

    #[test]
    fn handle_worker_fault_marks_running_attempts_failed_on_retry_exhaustion() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord = LineageRecoveryCoordinator::new(
            vec![DeviceId(0), DeviceId(1), DeviceId(2)],
            Arc::clone(&wd),
        )
        .with_max_retries(1);

        let qid = QueryId(99);
        let stage = StageId(1);
        let p0 = coord.schedule_partition(qid, stage, 0, &[]).unwrap();
        let p1 = coord.schedule_partition(qid, stage, 1, &[]).unwrap();
        let p2 = coord.schedule_partition(qid, stage, 2, &[]).unwrap();
        assert_eq!(p0.assigned_device, DeviceId(0));
        assert_eq!(p1.assigned_device, DeviceId(1));
        assert_eq!(p2.assigned_device, DeviceId(2));

        // Complete p1 on DeviceId(1) so we verify completed partitions are untouched.
        coord.complete_partition(qid, stage, 1).unwrap();

        // Exhaust p0's single retry on DeviceId(0) -> round-robin reassigns to DeviceId(2).
        let retries = coord
            .handle_worker_fault(qid, stage, &[0], DeviceId(0), "first fault", &[])
            .unwrap();
        assert_eq!(retries.len(), 1);
        assert_eq!(retries[0].assigned_device, DeviceId(2));

        // Now p0 (retries_used=1 == max_retries) and p2 (retries_used=0) are both Running on
        // DeviceId(2), while p1 is Completed on DeviceId(1).
        let err = coord
            .handle_worker_fault(
                qid,
                stage,
                &[0, 2],
                DeviceId(2),
                "fatal retry exhaustion",
                &[],
            )
            .expect_err("must fail when p0 exceeds max retries");
        assert!(matches!(
            err,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert!(wd.is_cordoned(DeviceId(2)));

        let p0_latest = coord.attempts_for(qid, stage, 0).last().unwrap();
        assert_eq!(p0_latest.state, StageExecutionState::Failed);
        assert_eq!(p0_latest.error.as_deref(), Some("fatal retry exhaustion"));

        let p2_latest = coord.attempts_for(qid, stage, 2).last().unwrap();
        assert_eq!(p2_latest.state, StageExecutionState::Failed);
        assert_eq!(p2_latest.error.as_deref(), Some("fatal retry exhaustion"));

        let p1_latest = coord.attempts_for(qid, stage, 1).last().unwrap();
        assert_eq!(p1_latest.state, StageExecutionState::Completed);
    }

    #[test]
    fn handle_worker_fault_marks_running_failed_when_all_workers_exhausted_and_recovers() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd));
        let (qid, stage) = (QueryId(120), StageId(1));

        let p0 = coord.schedule_partition(qid, stage, 0, &[]).unwrap();
        let p1 = coord.schedule_partition(qid, stage, 1, &[]).unwrap();
        assert_eq!(p0.assigned_device, DeviceId(0));
        assert_eq!(p1.assigned_device, DeviceId(1));

        // Cordon the only other worker so p0 hits the all-workers-exhausted branch.
        wd.cordon(DeviceId(1), "xid 79");
        let err = coord
            .handle_worker_fault(qid, stage, &[0], DeviceId(0), "ecc fatal", &[])
            .expect_err("must fail when no healthy workers remain");
        assert!(matches!(
            err,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert!(wd.is_cordoned(DeviceId(0)));
        assert_eq!(
            coord.attempts_for(qid, stage, 0).last().unwrap().state,
            StageExecutionState::Failed
        );

        // Uncordon workers and verify p0 can be rescheduled and completed.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let retry = coord
            .schedule_partition(qid, stage, 0, &[])
            .expect("p0 must recover cleanly after uncordon");
        assert_eq!(retry.state, StageExecutionState::Running);
        assert_eq!(
            coord.complete_partition(qid, stage, 0).unwrap().state,
            StageExecutionState::Completed
        );
    }

    #[test]
    fn two_consecutive_stage_aborts_do_not_burn_retry_for_unstarted_partition() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
                .with_max_retries(1);
        let (qid, stage) = (QueryId(121), StageId(1));

        // Abort #1: external cordon on d1 causes p0's fault on d0 to immediately exhaust all workers.
        // p2 (attempt 1) never starts.
        let wd1 = Arc::clone(&wd);
        let err1 = coord
            .execute_stage_with_recovery(qid, stage, 3, &[], |attempt| {
                assert_ne!(attempt.partition_id, 2, "p2 must not start on abort #1");
                wd1.cordon(DeviceId(1), "external fault #1");
                Err((attempt.assigned_device, "fault #1".into()))
            })
            .expect_err("abort #1 must fail");
        assert!(matches!(
            err1,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert_eq!(coord.attempts_for(qid, stage, 2).len(), 1);

        // Abort #2: uncordon and re-run; p0 (retries_used = 0) faults again with d1 cordoned,
        // exhausting workers before p2 (now attempt 2) ever starts.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let wd2 = Arc::clone(&wd);
        let err2 = coord
            .execute_stage_with_recovery(qid, stage, 3, &[], |attempt| {
                assert_ne!(attempt.partition_id, 2, "p2 must not start on abort #2");
                let other = if attempt.assigned_device == DeviceId(0) {
                    DeviceId(1)
                } else {
                    DeviceId(0)
                };
                wd2.cordon(other, "external fault #2");
                Err((attempt.assigned_device, "fault #2".into()))
            })
            .expect_err("abort #2 must fail");
        assert!(matches!(
            err2,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert_eq!(coord.attempts_for(qid, stage, 2).len(), 2);

        // After uncordon, p2 has NEVER started across either abort and must retain its full max_retries=1 budget.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let a3 = coord
            .schedule_partition(qid, stage, 2, &[])
            .expect("unstarted p2 must remain schedulable");
        let retries = coord
            .handle_worker_fault(qid, stage, &[2], a3.assigned_device, "real fault", &[])
            .expect("unstarted p2 must NOT have burned retry on 2nd consecutive stage abort");
        assert_eq!(retries.len(), 1);
        assert_eq!(
            coord.complete_partition(qid, stage, 2).unwrap().state,
            StageExecutionState::Completed
        );
    }

    #[test]
    fn is_stage_completed_rejects_out_of_range_partition_ids() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord = LineageRecoveryCoordinator::new(vec![DeviceId(0)], wd);
        let (qid, stage) = (QueryId(122), StageId(1));

        coord.register_stage(qid, stage, 2);
        coord.schedule_partition(qid, stage, 0, &[]).unwrap();
        coord.complete_partition(qid, stage, 0).unwrap();
        coord.schedule_partition(qid, stage, 99, &[]).unwrap();
        coord.complete_partition(qid, stage, 99).unwrap();

        assert!(
            !coord.is_stage_completed(qid, stage),
            "out-of-range partition 99 must not satisfy expected count 2"
        );
    }

    #[test]
    fn unstarted_queued_retry_does_not_burn_retry_budget() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd))
                .with_max_retries(1);
        let (qid, stage) = (QueryId(123), StageId(1));

        // Run 1: p0 faults on d0 (queues p0 attempt 2 on d1), then p1 faults on d1 (exhausts
        // all workers and aborts before p0 attempt 2 starts).
        let err1 = coord
            .execute_stage_with_recovery(qid, stage, 2, &[], |attempt| {
                Err((
                    attempt.assigned_device,
                    format!("fault p{}", attempt.partition_id),
                ))
            })
            .expect_err("run 1 must exhaust all workers");
        assert!(matches!(
            err1,
            bolt_core_spi::BoltError::HardwareFault { .. }
        ));
        assert_eq!(coord.attempts_for(qid, stage, 0).len(), 2);

        // Uncordon both workers and re-run: p0 must still have its 1 remaining retry and hit
        // max retries only if that retry also faults.
        wd.uncordon(DeviceId(0));
        wd.uncordon(DeviceId(1));
        let mut p0_ran = false;
        let err2 = coord
            .execute_stage_with_recovery(qid, stage, 2, &[], |attempt| {
                if attempt.partition_id == 0 {
                    p0_ran = true;
                    Err((attempt.assigned_device, "retry fault".into()))
                } else {
                    Ok(())
                }
            })
            .expect_err("p0 faulting on its remaining retry must fail");
        assert!(p0_ran, "p0 must run its 1 remaining retry");
        assert!(
            err2.to_string().contains("exceeded max retries (1)"),
            "{err2}"
        );
    }

    #[test]
    fn execute_stage_with_recovery_marks_running_attempts_failed_on_panic() {
        let wd = Arc::new(GpuHealthWatchdog::new());
        let mut coord =
            LineageRecoveryCoordinator::new(vec![DeviceId(0), DeviceId(1)], Arc::clone(&wd));
        let (qid, stage) = (QueryId(456), StageId(1));

        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            coord.execute_stage_with_recovery(qid, stage, 2, &[], |attempt| {
                if attempt.partition_id == 0 {
                    panic!("simulated partition panic");
                }
                Ok(())
            })
        }));
        assert!(panicked.is_err(), "panic must propagate");

        let p0 = coord.attempts_for(qid, stage, 0).last().expect("p0");
        assert_eq!(p0.state, StageExecutionState::Failed);
        let p0_err = p0.error.as_deref().unwrap_or("");
        assert!(p0_err.contains("panic"), "unexpected p0 error: {p0_err}");
        assert!(
            !p0_err.starts_with("aborted before start:"),
            "started panicking partition must not be marked unstarted: {p0_err}"
        );

        let p1 = coord.attempts_for(qid, stage, 1).last().expect("p1");
        assert_eq!(p1.state, StageExecutionState::Failed);
        let p1_err = p1.error.as_deref().unwrap_or("");
        assert!(
            p1_err.starts_with("aborted before start:"),
            "queued partition must be marked aborted before start: {p1_err}"
        );
    }
}
