// SPDX-License-Identifier: BUSL-1.1

//! Weighted Fair Queuing (WFQ) admission control and tenant resource pools
//! mapped onto hardware [`StreamPriority`] levels.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, VecDeque};

use bolt_core_spi::{BoltError, BoltResult, QueryId, StreamPriority, TenantId};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

/// Tenant workload isolation pool definition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResourcePool {
    pub name: String,
    pub vram_fraction: f64,
    pub priority: StreamPriority,
    pub max_concurrency: usize,
    pub preemptible: bool,
}

impl ResourcePool {
    pub fn validate(&self) -> BoltResult<()> {
        let trimmed = self.name.trim();
        if trimmed.is_empty() {
            return Err(BoltError::InvalidArgument(
                "resource pool name cannot be empty".into(),
            ));
        }
        if trimmed != self.name {
            return Err(BoltError::InvalidArgument(format!(
                "resource pool name '{}' cannot have leading or trailing whitespace",
                self.name
            )));
        }
        if self.name.chars().any(char::is_control) {
            return Err(BoltError::InvalidArgument(format!(
                "resource pool name {:?} cannot contain control characters",
                self.name
            )));
        }
        if !self.vram_fraction.is_finite() || self.vram_fraction < 1e-4 || self.vram_fraction > 1.0
        {
            return Err(BoltError::InvalidArgument(format!(
                "vram_fraction must be in [1e-4, 1.0], got {}",
                self.vram_fraction
            )));
        }
        if self.max_concurrency == 0 {
            return Err(BoltError::InvalidArgument(
                "max_concurrency must be at least 1".into(),
            ));
        }
        Ok(())
    }

    /// WFQ scheduling weight combining guaranteed VRAM share and stream priority.
    pub fn weight(&self) -> f64 {
        if !self.vram_fraction.is_finite() || self.vram_fraction <= 0.0 {
            return 0.0;
        }
        let multiplier = match self.priority {
            StreamPriority::Low => 1.0,
            StreamPriority::Normal => 2.0,
            StreamPriority::High => 4.0,
        };
        self.vram_fraction * multiplier
    }

    /// VRAM budget allocated to this pool from `total_vram_bytes`.
    pub fn vram_budget(&self, total_vram_bytes: u64) -> u64 {
        if !self.vram_fraction.is_finite() || self.vram_fraction <= 0.0 {
            return 0;
        }
        let frac = self.vram_fraction.min(1.0);
        if frac == 1.0 {
            return total_vram_bytes;
        }
        ((total_vram_bytes as f64 * frac).floor() as u64).min(total_vram_bytes)
    }
}

/// Query waiting in a [`ResourcePool`] admission queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedQuery {
    pub query_id: QueryId,
    pub tenant_id: TenantId,
    pub pool_name: String,
    pub estimated_vram_bytes: u64,
    pub enqueue_seq: u64,
}

/// Admission permit returned by [`WfqScheduler::try_admit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmittedQuery {
    pub query: QueuedQuery,
    pub stream_priority: StreamPriority,
    pub preemptible: bool,
}

/// Maximum times a pool's head query may be bypassed before head-of-line reservation kicks in.
const MAX_BYPASS_COUNT: usize = 4;
/// Maximum queued entries scanned past a blocked pool head during bypass and rebase checks.
const MAX_BYPASS_LOOKAHEAD: usize = 64;
/// Default upper bound on total queued queries across all pools.
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 65_536;
/// Rebase virtual times under sustained non-idle load before f64 precision degrades (`delta = 0.25`).
const VIRTUAL_TIME_REBASE_THRESHOLD: f64 = 1e12;

#[derive(Debug)]
struct PoolState {
    pool: ResourcePool,
    /// Byte budgets of all pools add up to at most `total_vram_bytes`, so pools never compete for VRAM.
    vram_budget: u64,
    queue: VecDeque<QueuedQuery>,
    active_count: usize,
    active_vram_bytes: u64,
    virtual_time: f64,
    head_bypass_count: usize,
}

impl PoolState {
    fn fits(&self, query: &QueuedQuery) -> bool {
        self.active_vram_bytes
            .checked_add(query.estimated_vram_bytes)
            .is_some_and(|v| v <= self.vram_budget)
    }
}

#[derive(Debug)]
struct ActiveEntry {
    pool_name: String,
    vram_bytes: u64,
    priority: StreamPriority,
    preemptible: bool,
}

#[derive(Debug)]
struct SchedulerInner {
    total_vram_bytes: u64,
    allocated_vram_bytes: u64,
    max_queue_depth: usize,
    allocated_fraction: f64,
    global_virtual_time: f64,
    next_seq: u64,
    pools: BTreeMap<String, PoolState>,
    queued_ids: HashMap<QueryId, String>,
    active: HashMap<QueryId, ActiveEntry>,
}

/// Weighted Fair Queuing scheduler preventing batch jobs from exhausting VRAM
/// or starving high-priority dashboard queries.
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{QueryId, StreamPriority, TenantId};
/// use bolt_distributed::{ResourcePool, WfqScheduler};
///
/// let sched = WfqScheduler::new(1_000);
/// sched
///     .register_pool(ResourcePool {
///         name: "interactive".into(),
///         vram_fraction: 1.0,
///         priority: StreamPriority::High,
///         max_concurrency: 4,
///         preemptible: false,
///     })
///     .unwrap();
/// sched
///     .enqueue(QueryId(1), TenantId(1), "interactive", 250)
///     .unwrap();
/// let admitted = sched.try_admit().unwrap();
/// assert_eq!(admitted.query.query_id, QueryId(1));
/// assert_eq!(admitted.stream_priority, StreamPriority::High);
/// assert!(sched.release(QueryId(1)));
/// ```
#[derive(Debug)]
pub struct WfqScheduler {
    inner: Mutex<SchedulerInner>,
}

impl WfqScheduler {
    pub fn new(total_vram_bytes: u64) -> Self {
        Self {
            inner: Mutex::new(SchedulerInner {
                total_vram_bytes,
                allocated_vram_bytes: 0,
                max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
                allocated_fraction: 0.0,
                global_virtual_time: 0.0,
                next_seq: 0,
                pools: BTreeMap::new(),
                queued_ids: HashMap::new(),
                active: HashMap::new(),
            }),
        }
    }

    /// Override the maximum number of queued queries allowed across all pools.
    /// Each pool may use its `vram_fraction` share of it.
    pub fn with_max_queue_depth(mut self, max: usize) -> Self {
        self.inner.get_mut().max_queue_depth = max;
        self
    }

    /// Register a new resource pool. Rejects duplicate names or over-allocated VRAM fractions.
    pub fn register_pool(&self, pool: ResourcePool) -> BoltResult<()> {
        pool.validate()?;
        let mut inner = self.inner.lock();
        if inner.pools.contains_key(&pool.name) {
            return Err(BoltError::Conflict(format!(
                "resource pool '{}' already exists",
                pool.name
            )));
        }
        if inner.allocated_fraction + pool.vram_fraction > 1.0 + 1e-9 {
            return Err(BoltError::InvalidArgument(format!(
                "adding pool '{}' ({:.2}) exceeds total VRAM fraction 1.0 (currently {:.2})",
                pool.name, pool.vram_fraction, inner.allocated_fraction
            )));
        }
        inner.allocated_fraction += pool.vram_fraction;
        let vram_budget = pool
            .vram_budget(inner.total_vram_bytes)
            .min(inner.total_vram_bytes - inner.allocated_vram_bytes);
        inner.allocated_vram_bytes += vram_budget;
        let vt = inner.global_virtual_time;
        inner.pools.insert(
            pool.name.clone(),
            PoolState {
                pool,
                vram_budget,
                queue: VecDeque::new(),
                active_count: 0,
                active_vram_bytes: 0,
                virtual_time: vt,
                head_bypass_count: 0,
            },
        );
        Ok(())
    }

    /// Enqueue a query into the named pool.
    pub fn enqueue(
        &self,
        query_id: QueryId,
        tenant_id: TenantId,
        pool_name: &str,
        estimated_vram_bytes: u64,
    ) -> BoltResult<QueuedQuery> {
        let mut inner = self.inner.lock();
        let global_vt = inner.global_virtual_time;
        if inner.active.contains_key(&query_id) || inner.queued_ids.contains_key(&query_id) {
            return Err(BoltError::Conflict(format!(
                "query {query_id:?} is already queued or active"
            )));
        }
        if inner.queued_ids.len() >= inner.max_queue_depth {
            return Err(BoltError::Conflict(format!(
                "scheduler queue depth limit ({}) reached",
                inner.max_queue_depth
            )));
        }
        let max_queue_depth = inner.max_queue_depth;
        let seq = inner.next_seq;
        let state = inner
            .pools
            .get_mut(pool_name)
            .ok_or_else(|| BoltError::NotFound(format!("unknown resource pool '{pool_name}'")))?;

        // Per-pool share, so one tenant cannot fill the queue for everybody.
        let max_queued = (max_queue_depth as f64 * state.pool.vram_fraction).ceil() as usize;
        if state.queue.len() >= max_queued {
            return Err(BoltError::Conflict(format!(
                "resource pool '{pool_name}' queue limit ({max_queued}) reached"
            )));
        }
        let budget = state.vram_budget;
        if estimated_vram_bytes > budget {
            return Err(BoltError::OutOfMemory {
                device: 0,
                requested: usize::try_from(estimated_vram_bytes).unwrap_or(usize::MAX),
                available: usize::try_from(budget).unwrap_or(usize::MAX),
            });
        }

        // Prevent idle pools from accumulating unbounded stale credit.
        if state.queue.is_empty() && state.active_count == 0 {
            state.virtual_time = state.virtual_time.max(global_vt);
        }

        let item = QueuedQuery {
            query_id,
            tenant_id,
            pool_name: pool_name.to_string(),
            estimated_vram_bytes,
            enqueue_seq: seq,
        };
        state.queue.push_back(item.clone());
        inner.queued_ids.insert(query_id, pool_name.to_string());
        inner.next_seq += 1;
        Ok(item)
    }

    /// Admit the next eligible query using WFQ virtual finish time, breaking ties
    /// in favor of higher [`StreamPriority`] and then FIFO enqueue order.
    /// Avoids Head-of-Line blocking up to `MAX_BYPASS_COUNT` bypasses, after which
    /// head-of-line reservation prevents large-query starvation.
    pub fn try_admit(&self) -> Option<AdmittedQuery> {
        let mut inner = self.inner.lock();
        Self::try_admit_locked(&mut inner, None)
    }

    /// Admit `query_id` only if it is currently the winning WFQ candidate.
    /// Leaves all other queued queries untouched if another query ranks ahead.
    pub fn try_admit_id(&self, query_id: QueryId) -> Option<AdmittedQuery> {
        let mut inner = self.inner.lock();
        Self::try_admit_locked(&mut inner, Some(query_id))
    }

    fn try_admit_locked(
        inner: &mut SchedulerInner,
        required_query_id: Option<QueryId>,
    ) -> Option<AdmittedQuery> {
        // Fast path: check pool heads first; only scan deeper in pools whose head is blocked
        // and bypass is permitted (and whose pool-level order can still beat the current best).
        let mut best: Option<(&PoolState, usize)> = None;
        let mut bypass_candidates: Vec<&PoolState> = Vec::new();
        for s in inner.pools.values() {
            if s.active_count >= s.pool.max_concurrency {
                continue;
            }
            let Some(head) = s.queue.front() else {
                continue;
            };
            if s.fits(head) {
                if best.is_none_or(|(b, bi)| compare_candidates(s, 0, b, bi) == Ordering::Less) {
                    best = Some((s, 0));
                }
            } else if s.head_bypass_count < MAX_BYPASS_COUNT {
                bypass_candidates.push(s);
            }
        }

        for s in bypass_candidates {
            if best.is_some_and(|(b, _)| compare_pool_order(s, b) == Ordering::Greater) {
                continue;
            }
            if let Some(offset) = s
                .queue
                .iter()
                .skip(1)
                .take(MAX_BYPASS_LOOKAHEAD)
                .position(|q| s.fits(q))
            {
                let idx = offset + 1;
                if best.is_none_or(|(b, bi)| compare_candidates(s, idx, b, bi) == Ordering::Less) {
                    best = Some((s, idx));
                }
            }
        }

        let (chosen_name, chosen_idx) = best.map(|(s, idx)| (s.pool.name.clone(), idx))?;
        if required_query_id
            .is_some_and(|req| inner.pools[&chosen_name].queue[chosen_idx].query_id != req)
        {
            return None;
        }

        Self::admit_candidate_locked(inner, &chosen_name, chosen_idx)
    }

    fn admit_candidate_locked(
        inner: &mut SchedulerInner,
        chosen_name: &str,
        chosen_idx: usize,
    ) -> Option<AdmittedQuery> {
        let state = inner.pools.get_mut(chosen_name)?;
        let query = state.queue.remove(chosen_idx)?;
        if chosen_idx == 0 {
            state.head_bypass_count = 0;
        } else {
            state.head_bypass_count = state.head_bypass_count.saturating_add(1);
        }
        let stream_priority = state.pool.priority;
        let preemptible = state.pool.preemptible;
        let weight = state.pool.weight();

        state.active_count += 1;
        state.active_vram_bytes = state
            .active_vram_bytes
            .saturating_add(query.estimated_vram_bytes);
        let prev_vt = state.virtual_time;
        let delta = 1.0 / weight;
        state.virtual_time = prev_vt + delta;

        inner.queued_ids.remove(&query.query_id);
        inner.global_virtual_time = inner.global_virtual_time.max(prev_vt);
        if inner.global_virtual_time >= VIRTUAL_TIME_REBASE_THRESHOLD {
            rebase_virtual_time_under_load(inner);
        }
        inner.active.insert(
            query.query_id,
            ActiveEntry {
                pool_name: chosen_name.to_string(),
                vram_bytes: query.estimated_vram_bytes,
                priority: stream_priority,
                preemptible,
            },
        );

        tracing::debug!(
            query_id = ?query.query_id,
            pool = %query.pool_name,
            priority = ?stream_priority,
            preemptible,
            "WFQ scheduler admitted query"
        );

        Some(AdmittedQuery {
            query,
            stream_priority,
            preemptible,
        })
    }

    /// Cancel and remove a queued query before admission.
    pub fn cancel_queued(&self, query_id: QueryId) -> bool {
        let mut inner = self.inner.lock();
        let Some(pool_name) = inner.queued_ids.remove(&query_id) else {
            return false;
        };
        if let Some(state) = inner.pools.get_mut(&pool_name) {
            if let Some(pos) = state.queue.iter().position(|q| q.query_id == query_id) {
                state.queue.remove(pos);
                if pos == 0 {
                    state.head_bypass_count = 0;
                }
                maybe_rebase_virtual_time(&mut inner);
                return true;
            }
        }
        maybe_rebase_virtual_time(&mut inner);
        false
    }

    /// Release an active query's concurrency slot and VRAM reservation.
    pub fn release(&self, query_id: QueryId) -> bool {
        let mut inner = self.inner.lock();
        let Some(entry) = inner.active.remove(&query_id) else {
            return false;
        };
        if let Some(state) = inner.pools.get_mut(&entry.pool_name) {
            state.active_count = state.active_count.saturating_sub(1);
            state.active_vram_bytes = state.active_vram_bytes.saturating_sub(entry.vram_bytes);
        }
        maybe_rebase_virtual_time(&mut inner);
        true
    }

    /// Return active queries from preemptible pools ordered lowest priority first.
    pub fn preemptible_active(&self) -> Vec<QueryId> {
        let inner = self.inner.lock();
        let mut victims: Vec<(StreamPriority, QueryId)> = inner
            .active
            .iter()
            .filter(|(_, e)| e.preemptible)
            .map(|(id, e)| (e.priority, *id))
            .collect();
        victims.sort_by_key(|(prio, id)| (*prio, *id));
        victims.into_iter().map(|(_, id)| id).collect()
    }

    pub fn queued_len(&self) -> usize {
        self.inner.lock().queued_ids.len()
    }

    pub fn active_len(&self) -> usize {
        self.inner.lock().active.len()
    }

    pub fn global_virtual_time(&self) -> f64 {
        self.inner.lock().global_virtual_time
    }

    pub fn pool_active_vram(&self, pool_name: &str) -> Option<u64> {
        self.inner
            .lock()
            .pools
            .get(pool_name)
            .map(|p| p.active_vram_bytes)
    }

    pub fn pool_priority(&self, pool_name: &str) -> Option<StreamPriority> {
        self.inner
            .lock()
            .pools
            .get(pool_name)
            .map(|p| p.pool.priority)
    }
}

fn maybe_rebase_virtual_time(inner: &mut SchedulerInner) {
    if inner.active.is_empty() && inner.queued_ids.is_empty() {
        inner.global_virtual_time = 0.0;
        for state in inner.pools.values_mut() {
            state.virtual_time = 0.0;
            state.head_bypass_count = 0;
        }
    }
}

fn rebase_virtual_time_under_load(inner: &mut SchedulerInner) {
    let min_active_or_queued = inner
        .pools
        .values()
        .filter(|s| !s.queue.is_empty() || s.active_count > 0)
        .map(|s| s.virtual_time)
        .fold(inner.global_virtual_time, f64::min);
    let offset = if min_active_or_queued.is_finite()
        && min_active_or_queued >= VIRTUAL_TIME_REBASE_THRESHOLD
    {
        min_active_or_queued
    } else {
        // Exclude long-lived active pools and concurrency/budget-blocked pools at low
        // virtual_time so they cannot suppress rebasing runnable queued pools, while still
        // anchoring against active/queued pools already above threshold to preserve their order.
        inner
            .pools
            .values()
            .filter(|s| {
                if s.virtual_time.is_finite()
                    && s.virtual_time >= VIRTUAL_TIME_REBASE_THRESHOLD
                    && (!s.queue.is_empty() || s.active_count > 0)
                {
                    return true;
                }
                if s.queue.is_empty() || s.active_count >= s.pool.max_concurrency {
                    return false;
                }
                let max_scan = if s.head_bypass_count < MAX_BYPASS_COUNT {
                    s.queue.len().min(1 + MAX_BYPASS_LOOKAHEAD)
                } else {
                    s.queue.len().min(1)
                };
                s.queue.iter().take(max_scan).any(|q| s.fits(q))
            })
            .map(|s| s.virtual_time)
            .fold(inner.global_virtual_time, f64::min)
    };
    if !offset.is_finite() || offset < VIRTUAL_TIME_REBASE_THRESHOLD {
        return;
    }
    let mut min_low = f64::INFINITY;
    let mut max_low = f64::NEG_INFINITY;
    let mut has_low = false;
    for s in inner.pools.values() {
        if (!s.queue.is_empty() || s.active_count > 0) && s.virtual_time < offset {
            if !s.virtual_time.is_finite() {
                return;
            }
            min_low = min_low.min(s.virtual_time);
            max_low = max_low.max(s.virtual_time);
            has_low = true;
        }
    }
    if !has_low {
        inner.global_virtual_time = (inner.global_virtual_time - offset).max(0.0);
        for state in inner.pools.values_mut() {
            state.virtual_time = (state.virtual_time - offset).max(0.0);
        }
        return;
    }
    let span = max_low - min_low;
    if !span.is_finite() || span >= VIRTUAL_TIME_REBASE_THRESHOLD {
        return;
    }
    // Compress the gap between the rebased low-VT group (`0..=span`) and high-VT pools to `1.0`
    // (placing high-VT pools at `>= span + 1.0`). This preserves relative deltas within each group
    // and strict `low < high` virtual-time ordering while keeping values small enough to rebase
    // under sustained load; for very low-weight pools (`1 / weight > 1.0`), a low pool's virtual
    // finish time (`vt + 1 / weight`) can slightly overlap the compressed `1.0` gap, which is an
    // intentional bounded approximation. When `span == 0.0`, high-VT pools intentionally reset to
    // `0.0` alongside the single low-VT point.
    let shift = if span == 0.0 {
        offset
    } else {
        offset - span - 1.0
    };
    if !shift.is_finite() || shift < VIRTUAL_TIME_REBASE_THRESHOLD {
        return;
    }
    inner.global_virtual_time = (inner.global_virtual_time - shift).max(0.0);
    for state in inner.pools.values_mut() {
        if state.virtual_time < offset {
            let rebased = (state.virtual_time - min_low).max(0.0);
            state.virtual_time = if state.queue.is_empty() && state.active_count == 0 {
                rebased.min(inner.global_virtual_time)
            } else {
                rebased
            };
        } else {
            state.virtual_time = (state.virtual_time - shift).max(0.0);
        }
    }
}

fn compare_pool_order(a: &PoolState, b: &PoolState) -> Ordering {
    // Compare WFQ virtual finish time (`virtual_time + 1 / weight`) to match the WFQ spec.
    let finish_a = a.virtual_time + (1.0 / a.pool.weight());
    let finish_b = b.virtual_time + (1.0 / b.pool.weight());
    let vt_ord = finish_a.total_cmp(&finish_b);
    if vt_ord != Ordering::Equal {
        return vt_ord;
    }
    b.pool.priority.cmp(&a.pool.priority)
}

fn compare_candidates(a: &PoolState, idx_a: usize, b: &PoolState, idx_b: usize) -> Ordering {
    let pool_ord = compare_pool_order(a, b);
    if pool_ord != Ordering::Equal {
        return pool_ord;
    }
    let seq_a = a.queue.get(idx_a).map_or(u64::MAX, |q| q.enqueue_seq);
    let seq_b = b.queue.get(idx_b).map_or(u64::MAX, |q| q.enqueue_seq);
    seq_a.cmp(&seq_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn virtual_time_rebases_under_sustained_load_preserving_delta() {
        let sched = WfqScheduler::new(1_000);
        sched
            .register_pool(ResourcePool {
                name: "a".into(),
                vram_fraction: 0.5,
                priority: StreamPriority::Normal,
                max_concurrency: 2,
                preemptible: false,
            })
            .unwrap();
        sched
            .register_pool(ResourcePool {
                name: "b".into(),
                vram_fraction: 0.5,
                priority: StreamPriority::Normal,
                max_concurrency: 2,
                preemptible: false,
            })
            .unwrap();

        sched.enqueue(QueryId(1), TenantId(1), "a", 100).unwrap();
        sched.enqueue(QueryId(2), TenantId(2), "b", 100).unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("a").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("b").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
        }

        let admitted = sched.try_admit().unwrap();
        assert_eq!(admitted.query.query_id, QueryId(1));

        let inner = sched.inner.lock();
        assert!(inner.global_virtual_time < VIRTUAL_TIME_REBASE_THRESHOLD);
        let vt_a = inner.pools["a"].virtual_time;
        let vt_b = inner.pools["b"].virtual_time;
        assert!((vt_a - 1.0).abs() < 1e-9);
        assert!((vt_b - 5.0).abs() < 1e-9);
    }

    #[test]
    fn virtual_time_rebases_when_long_lived_active_pool_is_at_zero() {
        let sched = WfqScheduler::new(1_000);
        for name in ["stuck", "a", "b"] {
            sched
                .register_pool(ResourcePool {
                    name: name.into(),
                    vram_fraction: 0.25,
                    priority: StreamPriority::Normal,
                    max_concurrency: 2,
                    preemptible: false,
                })
                .unwrap();
        }

        // Admit one long-lived query in "stuck" and leave it active at virtual_time = 0.0.
        sched
            .enqueue(QueryId(1), TenantId(1), "stuck", 100)
            .unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));

        sched.enqueue(QueryId(2), TenantId(2), "a", 100).unwrap();
        sched.enqueue(QueryId(3), TenantId(3), "b", 100).unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.pools.get_mut("stuck").unwrap().virtual_time = 0.0;
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("a").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("b").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
        }

        let admitted = sched.try_admit().unwrap();
        assert_eq!(admitted.query.query_id, QueryId(2));

        let inner = sched.inner.lock();
        assert_eq!(inner.global_virtual_time, 0.0);
        assert_eq!(inner.pools["stuck"].virtual_time, 0.0);
        // weight = 0.25 * 2.0 = 0.5 -> exact delta = 2.0.
        assert!((inner.pools["a"].virtual_time - 2.0).abs() < 1e-9);
        assert!((inner.pools["b"].virtual_time - 5.0).abs() < 1e-9);
        drop(inner);

        // Fairness: if "stuck" enqueues again it still runs ahead of "b" (vt 0.0 < 5.0).
        sched
            .enqueue(QueryId(4), TenantId(1), "stuck", 100)
            .unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(4));
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(3));
    }

    #[test]
    fn virtual_time_rebases_ignoring_concurrency_and_budget_blocked_pools_at_zero() {
        let sched = WfqScheduler::new(1_000);
        for (name, max_conc) in [
            ("conc_blocked", 1),
            ("budget_blocked", 2),
            ("a", 2),
            ("b", 2),
        ] {
            sched
                .register_pool(ResourcePool {
                    name: name.into(),
                    vram_fraction: 0.25, // budget = 250 each
                    priority: StreamPriority::Normal,
                    max_concurrency: max_conc,
                    preemptible: false,
                })
                .unwrap();
        }

        // Fill "conc_blocked" to max_concurrency = 1 and queue another query.
        sched
            .enqueue(QueryId(1), TenantId(1), "conc_blocked", 50)
            .unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));
        sched
            .enqueue(QueryId(2), TenantId(1), "conc_blocked", 50)
            .unwrap();

        // Fill "budget_blocked" VRAM budget (250) and queue another query (needs 100).
        sched
            .enqueue(QueryId(3), TenantId(2), "budget_blocked", 200)
            .unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(3));
        sched
            .enqueue(QueryId(4), TenantId(2), "budget_blocked", 100)
            .unwrap();

        // Two runnable pools "a" and "b" at high virtual time.
        sched.enqueue(QueryId(5), TenantId(3), "a", 50).unwrap();
        sched.enqueue(QueryId(6), TenantId(4), "b", 50).unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.pools.get_mut("conc_blocked").unwrap().virtual_time = 0.0;
            inner.pools.get_mut("budget_blocked").unwrap().virtual_time = 0.0;
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("a").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("b").unwrap().virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
        }

        let admitted = sched.try_admit().unwrap();
        assert_eq!(admitted.query.query_id, QueryId(5));

        let inner = sched.inner.lock();
        assert_eq!(inner.global_virtual_time, 0.0);
        // weight = 0.25 * 2.0 = 0.5 -> delta = 2.0.
        assert!((inner.pools["a"].virtual_time - 2.0).abs() < 1e-9);
        assert!((inner.pools["b"].virtual_time - 5.0).abs() < 1e-9);
    }

    #[test]
    fn virtual_time_rebase_fallback_preserves_active_non_queued_pools_above_threshold() {
        let sched = WfqScheduler::new(1_000);
        for name in ["stuck", "active_hi_1", "active_hi_2", "runnable"] {
            sched
                .register_pool(ResourcePool {
                    name: name.into(),
                    vram_fraction: 0.25,
                    priority: StreamPriority::Normal,
                    max_concurrency: 2,
                    preemptible: false,
                })
                .unwrap();
        }

        // Admit one query in each of the three non-queued active pools.
        for (qid, tid, pool) in [
            (1, 1, "stuck"),
            (2, 2, "active_hi_1"),
            (3, 3, "active_hi_2"),
        ] {
            sched
                .enqueue(QueryId(qid), TenantId(tid), pool, 100)
                .unwrap();
            assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(qid));
        }

        sched
            .enqueue(QueryId(4), TenantId(4), "runnable", 100)
            .unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.pools.get_mut("stuck").unwrap().virtual_time = 0.0;
            inner.pools.get_mut("active_hi_1").unwrap().virtual_time =
                VIRTUAL_TIME_REBASE_THRESHOLD + 2.0;
            inner.pools.get_mut("active_hi_2").unwrap().virtual_time =
                VIRTUAL_TIME_REBASE_THRESHOLD + 5.0;
            inner.pools.get_mut("runnable").unwrap().virtual_time =
                VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
        }

        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(4));

        let inner = sched.inner.lock();
        let vt_hi_1 = inner.pools["active_hi_1"].virtual_time;
        let vt_hi_2 = inner.pools["active_hi_2"].virtual_time;
        assert!(
            (vt_hi_1 - 0.0).abs() < 1e-9,
            "expected active_hi_1 to rebase to 0.0, got {vt_hi_1}"
        );
        assert!(
            (vt_hi_2 - 3.0).abs() < 1e-9,
            "expected active_hi_2 to preserve +3.0 delta above active_hi_1, got {vt_hi_2}"
        );
        assert!(
            (inner.pools["runnable"].virtual_time - 10.0).abs() < 1e-9,
            "expected runnable to rebase to 8.0 + 2.0 = 10.0, got {}",
            inner.pools["runnable"].virtual_time
        );
    }

    #[test]
    fn virtual_time_rebase_preserves_order_of_blocked_pools_below_threshold() {
        let sched = WfqScheduler::new(1_000);
        for name in ["low_a", "low_b", "runner"] {
            sched
                .register_pool(ResourcePool {
                    name: name.into(),
                    vram_fraction: 0.25, // weight = 0.5
                    priority: StreamPriority::Normal,
                    max_concurrency: 1,
                    preemptible: false,
                })
                .unwrap();
        }

        // Fill max_concurrency = 1 in both low pools and queue one waiting query in each.
        sched.enqueue(QueryId(1), TenantId(1), "low_a", 50).unwrap();
        sched.enqueue(QueryId(2), TenantId(2), "low_b", 50).unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(2));
        sched.enqueue(QueryId(3), TenantId(1), "low_a", 50).unwrap();
        sched.enqueue(QueryId(4), TenantId(2), "low_b", 50).unwrap();

        // Queue a runnable query in "runner" above the rebase threshold.
        sched
            .enqueue(QueryId(5), TenantId(3), "runner", 50)
            .unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.pools.get_mut("low_a").unwrap().virtual_time = 10.0;
            inner.pools.get_mut("low_b").unwrap().virtual_time = 50.0;
            inner.pools.get_mut("runner").unwrap().virtual_time =
                VIRTUAL_TIME_REBASE_THRESHOLD + 100.0;
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 100.0;
        }

        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(5));
        assert!(
            sched.global_virtual_time() < VIRTUAL_TIME_REBASE_THRESHOLD,
            "global_virtual_time must be rebased, got {}",
            sched.global_virtual_time()
        );
        {
            let inner = sched.inner.lock();
            let vt_a = inner.pools["low_a"].virtual_time;
            let vt_b = inner.pools["low_b"].virtual_time;
            let vt_runner = inner.pools["runner"].virtual_time;
            assert!(
                0.0 <= vt_a && vt_a < vt_b && vt_b < vt_runner,
                "expected 0 <= low_a ({vt_a}) < low_b ({vt_b}) < runner ({vt_runner})"
            );
        }

        // Unblock both low pools: low_a (formerly vt=10) must be admitted before low_b (vt=50).
        assert!(sched.release(QueryId(1)));
        assert!(sched.release(QueryId(2)));
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(3));
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(4));
    }

    #[test]
    fn virtual_time_rebase_ignores_fitting_entry_beyond_bypass_lookahead() {
        let sched = WfqScheduler::new(1_000);
        for name in ["blocked", "runner"] {
            sched
                .register_pool(ResourcePool {
                    name: name.into(),
                    vram_fraction: 0.5, // budget = 500
                    priority: StreamPriority::Normal,
                    max_concurrency: 2,
                    preemptible: false,
                })
                .unwrap();
        }
        // Hold 200 of 500 budget in "blocked" so 300 remains free with 1 concurrency slot open.
        sched
            .enqueue(QueryId(100), TenantId(1), "blocked", 200)
            .unwrap();
        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(100));

        // 65 unfitting queries (400 > 300 free) at indices 0..=64,
        // followed by a fitting query Q66 (100 <= 300 free) at index 65.
        for i in 1..=(1 + MAX_BYPASS_LOOKAHEAD as u64) {
            sched
                .enqueue(QueryId(i), TenantId(1), "blocked", 400)
                .unwrap();
        }
        let q66 = 2 + MAX_BYPASS_LOOKAHEAD as u64;
        sched
            .enqueue(QueryId(q66), TenantId(1), "blocked", 100)
            .unwrap();

        let runner_q = q66 + 1;
        sched
            .enqueue(QueryId(runner_q), TenantId(2), "runner", 100)
            .unwrap();
        {
            let mut inner = sched.inner.lock();
            inner.pools.get_mut("blocked").unwrap().virtual_time = 2.0;
            inner.pools.get_mut("runner").unwrap().virtual_time =
                VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
            inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 10.0;
        }

        assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(runner_q));
        assert!(
            sched.global_virtual_time() < VIRTUAL_TIME_REBASE_THRESHOLD,
            "global_virtual_time must rebase when fitting entry is past MAX_BYPASS_LOOKAHEAD, got {}",
            sched.global_virtual_time()
        );
    }

    #[test]
    fn resource_pool_vram_budget_exact_at_full_fraction_above_2_pow_53() {
        let pool = ResourcePool {
            name: "full".into(),
            vram_fraction: 1.0,
            priority: StreamPriority::Normal,
            max_concurrency: 1,
            preemptible: false,
        };
        let total = (1u64 << 53) + 1;
        assert_eq!(pool.vram_budget(total), total);
    }

    #[test]
    fn virtual_time_rebase_clamps_idle_pool_to_rebased_global_virtual_time() {
        for (low_b_vt, expected_global) in [(None, 0.0), (Some(50.0), 41.0)] {
            let sched = WfqScheduler::new(1_000);
            for name in ["low_a", "low_b", "idle_hi", "runner"] {
                sched
                    .register_pool(ResourcePool {
                        name: name.into(),
                        vram_fraction: 0.25,
                        priority: StreamPriority::Normal,
                        max_concurrency: 2,
                        preemptible: false,
                    })
                    .unwrap();
            }

            // Keep "low_a" active (and optionally "low_b") below threshold while "idle_hi" stays idle.
            sched.enqueue(QueryId(1), TenantId(1), "low_a", 50).unwrap();
            assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(1));
            if low_b_vt.is_some() {
                sched.enqueue(QueryId(2), TenantId(2), "low_b", 50).unwrap();
                assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(2));
            }
            sched
                .enqueue(QueryId(3), TenantId(3), "runner", 50)
                .unwrap();
            {
                let mut inner = sched.inner.lock();
                inner.pools.get_mut("low_a").unwrap().virtual_time = 10.0;
                if let Some(vt_b) = low_b_vt {
                    inner.pools.get_mut("low_b").unwrap().virtual_time = vt_b;
                }
                inner.pools.get_mut("idle_hi").unwrap().virtual_time =
                    VIRTUAL_TIME_REBASE_THRESHOLD * 0.5;
                inner.pools.get_mut("runner").unwrap().virtual_time =
                    VIRTUAL_TIME_REBASE_THRESHOLD + 100.0;
                inner.global_virtual_time = VIRTUAL_TIME_REBASE_THRESHOLD + 100.0;
            }

            assert_eq!(sched.try_admit().unwrap().query.query_id, QueryId(3));

            let inner = sched.inner.lock();
            assert!((inner.global_virtual_time - expected_global).abs() < 1e-9);
            assert!(
                inner.pools["idle_hi"].virtual_time <= inner.global_virtual_time,
                "idle pool must not be stranded above rebased global_virtual_time ({} > {})",
                inner.pools["idle_hi"].virtual_time,
                inner.global_virtual_time
            );
        }
    }
}
