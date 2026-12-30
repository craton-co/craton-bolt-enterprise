// SPDX-License-Identifier: BUSL-1.1

//! Unified L1 VRAM -> L2 NVMe -> Peer RDMA -> ObjectStore distributed block cache.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::task::Poll;

use bolt_core_spi::{BoltError, BoltResult, ExecutionTier};
use bytes::Bytes;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::key::CacheBlockKey;
use crate::l2_nvme::{L2Metrics, L2NvmeCache};
use crate::rendezvous::RendezvousRouter;
pub use crate::tinylfu::{AdmitHint, L1Metrics, L1VramCache};

/// Callback fetching a block from a remote peer node (e.g., via `bolt-shuffle-ucx` RDMA).
pub type PeerFetchFn = Arc<dyn Fn(&CacheBlockKey, &str) -> BoltResult<Option<Bytes>> + Send + Sync>;

/// Callback verifying a remote peer payload before it is cached or returned.
pub type PeerVerifyFn = Arc<dyn Fn(&CacheBlockKey, &[u8]) -> bool + Send + Sync>;

/// Callback loading a block from backing object storage (e.g., S3/GCS).
///
/// Only the store decides how long a block is: it returns fewer than `key.length` bytes only
/// when the object ends inside the block.
pub type ObjectStoreLoadFn = Arc<dyn Fn(&CacheBlockKey) -> BoltResult<Bytes> + Send + Sync>;

/// Tier from which a cache lookup was satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheLookupSource {
    L1Vram,
    L2Nvme,
    PeerRdma,
    ObjectStore,
}

impl CacheLookupSource {
    /// Map the cache hit tier to the corresponding Bolt [`ExecutionTier`].
    pub fn execution_tier(self) -> ExecutionTier {
        match self {
            Self::L1Vram => ExecutionTier::Gpu,
            Self::L2Nvme => ExecutionTier::GpuOutOfCore,
            Self::PeerRdma => ExecutionTier::GpuDistributed,
            Self::ObjectStore => ExecutionTier::Host,
        }
    }
}

/// Result returned by [`DistributedBlockCache::get_or_load`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLookupResult {
    pub data: Bytes,
    pub source: CacheLookupSource,
    pub owner_node: Option<String>,
    pub execution_tier: ExecutionTier,
}

/// Combined observability snapshot across L1, L2, peer RDMA, and object store.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheMetrics {
    pub l1: L1Metrics,
    pub l2: L2Metrics,
    pub peer_hits: u64,
    pub peer_misses: u64,
    pub object_store_loads: u64,
}

struct InflightMap<M> {
    entries: HashMap<CacheBlockKey, Weak<M>>,
    next_prune_at: usize,
    inserts_since_prune: usize,
}

impl<M> InflightMap<M> {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            next_prune_at: 256,
            inserts_since_prune: 0,
        }
    }

    fn prune_dead(&mut self) {
        self.entries.retain(|_, w| w.strong_count() > 0);
        let live = self.entries.len();
        let target_cap = live.saturating_mul(2).max(256);
        if self.entries.capacity() > target_cap.saturating_mul(2) {
            self.entries.shrink_to(target_cap);
        }
        self.next_prune_at = target_cap;
        self.inserts_since_prune = 0;
    }

    fn get_or_insert(&mut self, key: &CacheBlockKey, make: impl FnOnce() -> M) -> Arc<M> {
        if let Some(lock) = self.entries.get(key).and_then(Weak::upgrade) {
            return lock;
        }
        // Amortized periodic pruning: trigger on absolute cap OR after `entries.len()` new
        // misses so a post-burst dead tail is reclaimed without waiting for another peak.
        if self.entries.len() >= self.next_prune_at
            || (self.entries.len() > 256 && self.inserts_since_prune >= self.entries.len())
        {
            self.prune_dead();
        }
        self.inserts_since_prune = self.inserts_since_prune.saturating_add(1);
        let lock = Arc::new(make());
        self.entries.insert(key.clone(), Arc::downgrade(&lock));
        lock
    }

    fn remove_if_dead(&mut self, key: &CacheBlockKey) {
        if self.entries.get(key).is_some_and(|w| w.strong_count() == 0) {
            self.entries.remove(key);
            let live = self.entries.len();
            let target_cap = live.saturating_mul(2).max(256);
            if self.entries.capacity() > target_cap.saturating_mul(2) {
                self.entries.shrink_to(target_cap);
                self.next_prune_at = target_cap;
            }
        }
    }
}

/// Maximum number of remote peer nodes attempted per cache miss.
const MAX_PEER_ATTEMPTS: usize = 2;

/// Default maximum number of concurrent block fetches during [`DistributedBlockCache::prefetch_ranges`].
pub const DEFAULT_PREFETCH_CONCURRENCY: usize = 8;

/// Hard upper bound on concurrent block fetches in [`DistributedBlockCache::run_prefetch_window`].
const MAX_PREFETCH_CONCURRENCY: usize = 256;

/// Per-key single-flight state shared by concurrent sync and async waiters.
///
/// Sharing a leader's `Ok` result with its waiting cohort relies on
/// [`CacheBlockKey::object_uri`] being tenant-namespaced so distinct tenants never collide on the
/// same flight key. `PermissionDenied`/`NotFound` (and other non-timeout errors) remain
/// leader-only so transient or per-call credential failures do not poison waiting callers.
#[derive(Default)]
struct FlightState {
    busy: bool,
    /// Leaders that timed out so far, and the message of the last one.
    timeouts: u64,
    timeout_message: String,
    /// Leaders that succeeded so far, and the last result shared with waiting cohort members.
    completed: u64,
    last_result: Option<(CacheLookupResult, AdmitHint)>,
}

impl FlightState {
    /// Take the lead when free, or return the leader's result/timeout if a leader finished
    /// while this caller was waiting.
    fn try_acquire(
        &mut self,
        timeouts_on_arrival: u64,
        completed_on_arrival: u64,
    ) -> Option<BoltResult<Option<(CacheLookupResult, AdmitHint)>>> {
        if self.completed != completed_on_arrival {
            if let Some(shared) = &self.last_result {
                return Some(Ok(Some(shared.clone())));
            }
        }
        if self.timeouts != timeouts_on_arrival {
            return Some(Err(BoltError::Timeout(self.timeout_message.clone())));
        }
        if self.busy {
            return None;
        }
        self.busy = true;
        Some(Ok(None))
    }
}

enum FlightAcquire {
    Leader(FlightGuard),
    Shared(CacheLookupResult, AdmitHint),
}

/// Message of a store timeout. Nothing else is shared with waiting callers: they may use other
/// loaders or credentials, so a denial (or an error that may hide one) is only the leader's.
fn timeout_message(err: &BoltError) -> Option<String> {
    match err {
        BoltError::Timeout(message) => Some(message.clone()),
        BoltError::Io(io) if io.kind() == std::io::ErrorKind::TimedOut => Some(io.to_string()),
        _ => None,
    }
}

/// Unified per-key single-flight gate usable by both sync and async callers
/// without blocking Tokio worker threads or panicking inside a runtime.
struct Flight {
    state: Mutex<FlightState>,
    sync_waiters: parking_lot::Condvar,
    async_waiters: tokio::sync::Notify,
}

impl Flight {
    fn new() -> Self {
        Self {
            state: Mutex::new(FlightState::default()),
            sync_waiters: parking_lot::Condvar::new(),
            async_waiters: tokio::sync::Notify::new(),
        }
    }

    fn acquire_sync(self: &Arc<Self>) -> BoltResult<FlightAcquire> {
        let mut state = self.state.lock();
        let arrived_timeouts = state.timeouts;
        let arrived_completed = state.completed;
        loop {
            if let Some(res) = state.try_acquire(arrived_timeouts, arrived_completed) {
                return res.map(|shared| match shared {
                    Some((result, leader_hint)) => FlightAcquire::Shared(result, leader_hint),
                    None => FlightAcquire::Leader(FlightGuard(Arc::clone(self))),
                });
            }
            self.sync_waiters.wait(&mut state);
        }
    }

    async fn acquire_async(self: &Arc<Self>) -> BoltResult<FlightAcquire> {
        let (arrived_timeouts, arrived_completed) = {
            let state = self.state.lock();
            (state.timeouts, state.completed)
        };
        loop {
            let notified = self.async_waiters.notified();
            tokio::pin!(notified);
            // Register before inspecting the state so a concurrent drop cannot lose the wakeup.
            notified.as_mut().enable();
            if let Some(res) = self
                .state
                .lock()
                .try_acquire(arrived_timeouts, arrived_completed)
            {
                return res.map(|shared| match shared {
                    Some((result, leader_hint)) => FlightAcquire::Shared(result, leader_hint),
                    None => FlightAcquire::Leader(FlightGuard(Arc::clone(self))),
                });
            }
            notified.await;
        }
    }
}

struct FlightGuard(Arc<Flight>);

impl FlightGuard {
    /// Remember a store timeout for the callers waiting behind this leader.
    fn note_store_error(&self, err: &BoltError) {
        if let Some(message) = timeout_message(err) {
            let mut state = self.0.state.lock();
            state.timeouts += 1;
            state.timeout_message = message;
        }
    }

    /// Share a successful lookup result with callers waiting behind this leader.
    fn note_result(&self, result: &CacheLookupResult, hint: AdmitHint) {
        let mut state = self.0.state.lock();
        state.completed += 1;
        state.last_result = Some((result.clone(), hint));
    }
}

impl Drop for FlightGuard {
    fn drop(&mut self) {
        self.0.state.lock().busy = false;
        self.0.sync_waiters.notify_all();
        self.0.async_waiters.notify_waiters();
    }
}

/// Drops the flight lock and immediately removes the dead `Weak<Flight>` entry
/// when the exiting caller held the final strong reference.
struct FlightCleanup<'a> {
    map: &'a Mutex<InflightMap<Flight>>,
    key: &'a CacheBlockKey,
    flight: Option<Arc<Flight>>,
    guard: Option<FlightGuard>,
}

impl Drop for FlightCleanup<'_> {
    fn drop(&mut self) {
        self.guard.take();
        // Under simultaneous drops both threads may observe `strong_count > 1` and skip eager
        // removal; `InflightMap::get_or_insert` sweeps dead `Weak<Flight>` entries lazily once
        // `entries.len() > 256` and misses accumulate, bounding the dead tail (`<= 256`).
        if let Some(f) = self.flight.take() {
            if Arc::strong_count(&f) == 1 {
                f.state.lock().last_result = None;
                drop(f);
                self.map.lock().remove_if_dead(self.key);
            }
        }
    }
}

/// Two-level node cache (L1 VRAM + L2 NVMe) with Rendezvous peer routing and
/// backing object store fallback.
pub struct DistributedBlockCache {
    local_node_id: String,
    l1: Arc<L1VramCache>,
    l2: Arc<L2NvmeCache>,
    router: Arc<RendezvousRouter>,
    peer_fetch: Option<PeerFetchFn>,
    peer_verify: Option<PeerVerifyFn>,
    backing_loader: ObjectStoreLoadFn,
    /// Unified per-key single-flight gate preventing cache stampedes across sync and async callers.
    inflight: Mutex<InflightMap<Flight>>,
    peer_hits: AtomicU64,
    peer_misses: AtomicU64,
    object_store_loads: AtomicU64,
}

impl DistributedBlockCache {
    /// Create a new distributed block cache without a peer-fetch transport.
    pub fn new(
        local_node_id: impl Into<String>,
        l1: Arc<L1VramCache>,
        l2: Arc<L2NvmeCache>,
        router: Arc<RendezvousRouter>,
        backing_loader: ObjectStoreLoadFn,
    ) -> Self {
        Self {
            local_node_id: local_node_id.into(),
            l1,
            l2,
            router,
            peer_fetch: None,
            peer_verify: None,
            backing_loader,
            inflight: Mutex::new(InflightMap::new()),
            peer_hits: AtomicU64::new(0),
            peer_misses: AtomicU64::new(0),
            object_store_loads: AtomicU64::new(0),
        }
    }

    /// Attach an optional peer RDMA fetch callback for remote owner nodes.
    pub fn with_peer_fetch(mut self, peer_fetch: PeerFetchFn) -> Self {
        self.peer_fetch = Some(peer_fetch);
        self
    }

    /// Attach an optional verifier invoked on remote peer payloads before caching or returning them.
    pub fn with_peer_verifier(mut self, verifier: PeerVerifyFn) -> Self {
        self.peer_verify = Some(verifier);
        self
    }

    /// Identifier of this local worker node.
    pub fn local_node_id(&self) -> &str {
        &self.local_node_id
    }

    /// Access the L1 VRAM cache.
    pub fn l1(&self) -> &Arc<L1VramCache> {
        &self.l1
    }

    /// Access the L2 NVMe cache.
    pub fn l2(&self) -> &Arc<L2NvmeCache> {
        &self.l2
    }

    /// Access the Rendezvous cluster router.
    pub fn router(&self) -> &Arc<RendezvousRouter> {
        &self.router
    }

    /// Trigger instant L1 VRAM eviction under query memory pressure.
    pub fn evict_l1_for_pressure(&self, needed_bytes: usize) -> usize {
        self.l1.evict_for_pressure(needed_bytes)
    }

    fn key_flight(&self, key: &CacheBlockKey) -> Arc<Flight> {
        self.inflight.lock().get_or_insert(key, Flight::new)
    }

    fn select_peers(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
        has_peer_fetch: bool,
    ) -> (Option<String>, Vec<String>) {
        if !has_peer_fetch {
            return (
                self.router.select_node(&key.object_uri, row_group_id),
                Vec::new(),
            );
        }
        let ranked = self
            .router
            .top_k_nodes(&key.object_uri, row_group_id, MAX_PEER_ATTEMPTS + 1);
        let owner = ranked.first().cloned();
        let peers = match owner.as_deref() {
            Some(primary) if primary != self.local_node_id => ranked
                .into_iter()
                .filter(|p| p != &self.local_node_id)
                .take(MAX_PEER_ATTEMPTS)
                .collect(),
            _ => Vec::new(),
        };
        (owner, peers)
    }

    async fn l2_get_async(
        &self,
        digest: &str,
        max_len: u64,
        count_miss: bool,
    ) -> BoltResult<Option<Bytes>> {
        let l2 = Arc::clone(&self.l2);
        let digest = digest.to_string();
        tokio::task::spawn_blocking(move || l2.get_by_digest_max_len(&digest, max_len, count_miss))
            .await
            .map_err(|e| BoltError::Internal(format!("blocking L2 read task failed: {e}")))?
    }

    async fn populate_tiers_async(
        &self,
        key: &CacheBlockKey,
        digest: &str,
        data: &Bytes,
        hint: AdmitHint,
    ) {
        let l2 = Arc::clone(&self.l2);
        let d = digest.to_string();
        let payload = data.clone();
        match tokio::task::spawn_blocking(move || l2.put_by_digest(&d, &payload)).await {
            Ok(Ok(_)) => {}
            Ok(Err(err)) => {
                tracing::warn!(
                    uri = %key.object_uri,
                    error = %err,
                    "failed to populate L2 NVMe cache"
                );
            }
            Err(err) => {
                tracing::warn!(
                    uri = %key.object_uri,
                    error = %err,
                    "blocking L2 write task failed"
                );
            }
        }
        self.l1
            .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
    }

    fn handle_peer_outcome(
        &self,
        key: &CacheBlockKey,
        peer: &str,
        outcome: BoltResult<Option<Bytes>>,
    ) -> Option<Bytes> {
        match outcome {
            // A cut-off block and the real tail of an object look the same here, so only a full
            // block is taken from a peer.
            // shortcut: tail blocks always come from the store, let peers send the object length
            // when these reads cost too much.
            Ok(Some(data)) if data.len() as u64 == key.length => {
                if self
                    .peer_verify
                    .as_ref()
                    .is_some_and(|verify| !verify(key, &data))
                {
                    self.peer_misses.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        peer,
                        uri = %key.object_uri,
                        "peer payload failed verification; trying next fallback"
                    );
                    return None;
                }
                self.peer_hits.fetch_add(1, Ordering::Relaxed);
                Some(data)
            }
            Ok(Some(data)) => {
                self.peer_misses.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    peer,
                    uri = %key.object_uri,
                    payload_len = data.len(),
                    expected_len = key.length,
                    "peer payload is not a full block; trying next fallback"
                );
                None
            }
            Ok(None) => {
                self.peer_misses.fetch_add(1, Ordering::Relaxed);
                None
            }
            Err(err) => {
                self.peer_misses.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    peer,
                    uri = %key.object_uri,
                    error = %err,
                    "peer fetch failed; trying next fallback"
                );
                None
            }
        }
    }

    /// Resolve a block through the waterfall with single-flight deduplication:
    /// L1 VRAM -> L2 NVMe -> Peer RDMA (when remote owner) -> ObjectStore.
    ///
    /// Single-flight `Ok` cohort sharing relies on [`CacheBlockKey::object_uri`] being
    /// tenant-namespaced; `PermissionDenied`/`NotFound` remain leader-only so transient or
    /// per-call credential failures do not poison waiting callers.
    pub fn get_or_load(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
    ) -> BoltResult<CacheLookupResult> {
        self.get_or_load_with_hint(key, row_group_id, AdmitHint::Normal)
    }

    fn l1_lookup(&self, key: &CacheBlockKey, hint: AdmitHint) -> Option<Bytes> {
        match hint {
            AdmitHint::Normal => self.l1.get(key),
            AdmitHint::ScanBypass => self.l1.get_without_increment(key),
        }
    }

    /// Resolve a block through the waterfall while applying an [`AdmitHint`] to L1 admission.
    ///
    /// With [`AdmitHint::ScanBypass`], L2 NVMe is still populated on peer/object-store
    /// loads while L1 VRAM admission and sketch frequency increments are skipped so hot
    /// blocks are preserved.
    ///
    /// Single-flight `Ok` cohort sharing relies on [`CacheBlockKey::object_uri`] being
    /// tenant-namespaced; `PermissionDenied`/`NotFound` remain leader-only so transient or
    /// per-call credential failures do not poison waiting callers.
    pub fn get_or_load_with_hint(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
        hint: AdmitHint,
    ) -> BoltResult<CacheLookupResult> {
        // Check L1 before Rendezvous hashing so hot L1 hits skip node routing.
        if let Some(data) = self.l1_lookup(key, hint) {
            return Ok(build_result(data, CacheLookupSource::L1Vram, None));
        }

        // Compute SHA-256 block digest once per L1 miss and reuse across L2 lookups and fills.
        let digest = key.digest();
        if let Some(data) = l2_or_miss(
            &self.l2,
            key,
            self.l2.get_by_digest_max_len(&digest, key.length, true),
        ) {
            self.l1
                .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
            return Ok(build_result(data, CacheLookupSource::L2Nvme, None));
        }

        // Single-flight: only one concurrent caller (sync or async) fetches a missing block.
        let mut cleanup = FlightCleanup {
            map: &self.inflight,
            key,
            flight: Some(self.key_flight(key)),
            guard: None,
        };
        let acquired = {
            let flight = cleanup.flight.as_ref().expect("flight present");
            flight.acquire_sync()
        };
        let guard = match acquired? {
            FlightAcquire::Leader(guard) => cleanup.guard.insert(guard),
            FlightAcquire::Shared(res, leader_hint) => {
                if hint == AdmitHint::Normal && leader_hint == AdmitHint::ScanBypass {
                    self.l1
                        .admit_without_increment_with_hint(key.clone(), res.data.clone(), hint);
                }
                return Ok(res);
            }
        };

        if let Some(data) = self.l1.get_without_increment(key) {
            let res = build_result(data, CacheLookupSource::L1Vram, None);
            guard.note_result(&res, AdmitHint::Normal);
            return Ok(res);
        }
        if let Some(data) = l2_or_miss(
            &self.l2,
            key,
            self.l2.get_by_digest_max_len(&digest, key.length, false),
        ) {
            self.l1
                .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
            let res = build_result(data, CacheLookupSource::L2Nvme, None);
            guard.note_result(&res, hint);
            return Ok(res);
        }

        let (owner_node, peers) = self.select_peers(key, row_group_id, self.peer_fetch.is_some());
        if let Some(fetch) = &self.peer_fetch {
            for peer in &peers {
                if let Some(data) = self.handle_peer_outcome(key, peer, fetch(key, peer)) {
                    self.populate_tiers(key, &digest, &data, hint);
                    let res = build_result(data, CacheLookupSource::PeerRdma, owner_node);
                    guard.note_result(&res, hint);
                    return Ok(res);
                }
            }
        }

        let data = (self.backing_loader)(key).inspect_err(|err| guard.note_store_error(err))?;
        validate_block_len(key, &data)?;
        self.object_store_loads.fetch_add(1, Ordering::Relaxed);
        self.populate_tiers(key, &digest, &data, hint);
        let res = build_result(data, CacheLookupSource::ObjectStore, owner_node);
        guard.note_result(&res, hint);
        Ok(res)
    }

    /// Async waterfall resolution with unified single-flight deduplication and
    /// offloaded blocking L2 I/O:
    /// L1 VRAM -> L2 NVMe -> async Peer RDMA (when remote owner) -> async ObjectStore.
    ///
    /// Single-flight `Ok` cohort sharing relies on [`CacheBlockKey::object_uri`] being
    /// tenant-namespaced; `PermissionDenied`/`NotFound` remain leader-only so transient or
    /// per-call credential failures do not poison waiting callers.
    pub async fn get_or_load_async<PF, PFut, SF, SFut>(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<CacheLookupResult>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: FnOnce(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        self.get_or_load_async_with_hint(
            key,
            row_group_id,
            AdmitHint::Normal,
            peer_fetch,
            store_load,
        )
        .await
    }

    /// Async waterfall resolution applying an [`AdmitHint`] to L1 admission.
    ///
    /// Single-flight `Ok` cohort sharing relies on [`CacheBlockKey::object_uri`] being
    /// tenant-namespaced; `PermissionDenied`/`NotFound` remain leader-only so transient or
    /// per-call credential failures do not poison waiting callers.
    pub async fn get_or_load_async_with_hint<PF, PFut, SF, SFut>(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
        hint: AdmitHint,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<CacheLookupResult>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: FnOnce(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        self.get_or_load_async_inner(key, row_group_id, hint, peer_fetch, store_load)
            .await
            .map(|(res, _)| res)
    }

    async fn get_or_load_async_inner<PF, PFut, SF, SFut>(
        &self,
        key: &CacheBlockKey,
        row_group_id: u64,
        hint: AdmitHint,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<(CacheLookupResult, bool)>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: FnOnce(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        if let Some(data) = self.l1_lookup(key, hint) {
            return Ok((build_result(data, CacheLookupSource::L1Vram, None), false));
        }

        let digest = key.digest();
        if let Some(data) = l2_or_miss(
            &self.l2,
            key,
            self.l2_get_async(&digest, key.length, true).await,
        ) {
            self.l1
                .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
            return Ok((build_result(data, CacheLookupSource::L2Nvme, None), false));
        }

        let mut cleanup = FlightCleanup {
            map: &self.inflight,
            key,
            flight: Some(self.key_flight(key)),
            guard: None,
        };
        let acquired = {
            let flight = cleanup.flight.as_ref().expect("flight present");
            flight.acquire_async().await
        };
        let guard = match acquired? {
            FlightAcquire::Leader(guard) => cleanup.guard.insert(guard),
            FlightAcquire::Shared(res, leader_hint) => {
                if hint == AdmitHint::Normal && leader_hint == AdmitHint::ScanBypass {
                    self.l1
                        .admit_without_increment_with_hint(key.clone(), res.data.clone(), hint);
                }
                return Ok((res, false));
            }
        };

        if let Some(data) = self.l1.get_without_increment(key) {
            let res = build_result(data, CacheLookupSource::L1Vram, None);
            guard.note_result(&res, AdmitHint::Normal);
            return Ok((res, false));
        }
        if let Some(data) = l2_or_miss(
            &self.l2,
            key,
            self.l2_get_async(&digest, key.length, false).await,
        ) {
            self.l1
                .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
            let res = build_result(data, CacheLookupSource::L2Nvme, None);
            guard.note_result(&res, hint);
            return Ok((res, false));
        }

        let (owner_node, peers) = self.select_peers(key, row_group_id, peer_fetch.is_some());
        if let Some(fetch) = &peer_fetch {
            for peer in &peers {
                if let Some(data) = self.handle_peer_outcome(key, peer, fetch(key, peer).await) {
                    self.populate_tiers_async(key, &digest, &data, hint).await;
                    let res = build_result(data, CacheLookupSource::PeerRdma, owner_node);
                    guard.note_result(&res, hint);
                    return Ok((res, true));
                }
            }
        }

        let data = store_load(key)
            .await
            .inspect_err(|err| guard.note_store_error(err))?;
        validate_block_len(key, &data)?;
        self.object_store_loads.fetch_add(1, Ordering::Relaxed);
        self.populate_tiers_async(key, &digest, &data, hint).await;
        let res = build_result(data, CacheLookupSource::ObjectStore, owner_node);
        guard.note_result(&res, hint);
        Ok((res, true))
    }

    /// Warm L1/L2 cache tiers for a slice of byte ranges
    /// `(object_uri, etag_or_snapshot, offset, length, row_group_id)`.
    ///
    /// Validates every range via [`crate::chunk_keys_for_range`] before issuing I/O,
    /// routes misses through [`RendezvousRouter::top_k_nodes`] when `peer_fetch` is
    /// provided, fans out up to [`DEFAULT_PREFETCH_CONCURRENCY`] concurrent block loads,
    /// and returns the count of blocks newly fetched from Peer RDMA or the backing object
    /// store (blocks already resident in L1 or L2 are skipped).
    pub async fn prefetch_ranges<PF, PFut, SF, SFut>(
        &self,
        ranges: &[(&str, &str, u64, u64, u64)],
        block_size: u64,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<usize>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: Fn(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        self.prefetch_ranges_with_concurrency(
            ranges,
            block_size,
            DEFAULT_PREFETCH_CONCURRENCY,
            peer_fetch,
            store_load,
        )
        .await
    }

    /// Warm L1/L2 cache tiers for a slice of byte ranges using a bounded sliding window
    /// of up to `concurrency.clamp(1, 256)` (clamped to `planned.len()`) concurrent block fetches.
    ///
    /// Validates every range via [`crate::chunk_keys_for_range`] before issuing I/O,
    /// deduplicates identical [`CacheBlockKey`]s across overlapping ranges, and enforces
    /// aggregate planning caps of `MAX_RANGE_CHUNKS` (`1_048_576`) chunks and
    /// `MAX_RANGE_METADATA_BYTES` (`64 MiB`) estimated key metadata (returning
    /// [`BoltError::InvalidArgument`] if exceeded).
    ///
    /// Aborts remaining in-flight futures on the first error. Returns the count of blocks
    /// newly fetched from Peer RDMA or the backing object store.
    pub async fn prefetch_ranges_with_concurrency<PF, PFut, SF, SFut>(
        &self,
        ranges: &[(&str, &str, u64, u64, u64)],
        block_size: u64,
        concurrency: usize,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<usize>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: Fn(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        self.prefetch_ranges_with_hint(
            ranges,
            block_size,
            concurrency,
            AdmitHint::Normal,
            peer_fetch,
            store_load,
        )
        .await
    }

    /// Warm cache tiers with an explicit [`AdmitHint`] and bounded concurrency,
    /// aborting remaining in-flight fetches on the first error.
    pub async fn prefetch_ranges_with_hint<PF, PFut, SF, SFut>(
        &self,
        ranges: &[(&str, &str, u64, u64, u64)],
        block_size: u64,
        concurrency: usize,
        hint: AdmitHint,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<usize>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: Fn(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        let (warmed, _) = self
            .run_prefetch_window(
                ranges,
                block_size,
                concurrency,
                hint,
                true,
                peer_fetch,
                store_load,
            )
            .await?;
        Ok(warmed)
    }

    /// Best-effort bounded-concurrency prefetch that records per-block errors instead
    /// of aborting healthy sibling loads.
    ///
    /// Returns `Err` only if range planning/validation fails before I/O begins;
    /// otherwise returns `Ok((warmed_count, failed_blocks))`.
    pub async fn prefetch_ranges_best_effort<PF, PFut, SF, SFut>(
        &self,
        ranges: &[(&str, &str, u64, u64, u64)],
        block_size: u64,
        concurrency: usize,
        hint: AdmitHint,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<(usize, Vec<(CacheBlockKey, BoltError)>)>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: Fn(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        self.run_prefetch_window(
            ranges,
            block_size,
            concurrency,
            hint,
            false,
            peer_fetch,
            store_load,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_prefetch_window<PF, PFut, SF, SFut>(
        &self,
        ranges: &[(&str, &str, u64, u64, u64)],
        block_size: u64,
        concurrency: usize,
        hint: AdmitHint,
        fail_fast: bool,
        peer_fetch: Option<PF>,
        store_load: SF,
    ) -> BoltResult<(usize, Vec<(CacheBlockKey, BoltError)>)>
    where
        PF: Fn(&CacheBlockKey, &str) -> PFut,
        PFut: Future<Output = BoltResult<Option<Bytes>>>,
        SF: Fn(&CacheBlockKey) -> SFut,
        SFut: Future<Output = BoltResult<Bytes>>,
    {
        let planned = plan_prefetch_ranges(ranges, block_size)?;
        if planned.is_empty() {
            return Ok((0, Vec::new()));
        }

        // Bound in-flight boxed futures to `MAX_PREFETCH_CONCURRENCY` (256) and track ready
        // slot indices via per-slot wakers so wakeups only poll ready futures (O(ready)).
        let limit = concurrency
            .clamp(1, MAX_PREFETCH_CONCURRENCY)
            .min(planned.len());
        let mut next = planned.into_iter();
        type PrefetchFut<'a> = Pin<
            Box<
                dyn Future<Output = Result<(CacheLookupSource, bool), (CacheBlockKey, BoltError)>>
                    + 'a,
            >,
        >;
        struct ReadyQueue {
            parent: std::sync::Mutex<Option<std::task::Waker>>,
            ready: std::sync::Mutex<Vec<usize>>,
            queued: Vec<AtomicBool>,
        }
        struct SlotWaker {
            queue: Arc<ReadyQueue>,
            slot: usize,
        }
        impl std::task::Wake for SlotWaker {
            fn wake(self: Arc<Self>) {
                self.wake_by_ref();
            }
            fn wake_by_ref(self: &Arc<Self>) {
                if !self.queue.queued[self.slot].swap(true, Ordering::AcqRel) {
                    self.queue
                        .ready
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(self.slot);
                    if let Some(w) = self
                        .queue
                        .parent
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .clone()
                    {
                        w.wake();
                    }
                }
            }
        }
        let queue = Arc::new(ReadyQueue {
            parent: std::sync::Mutex::new(None),
            ready: std::sync::Mutex::new(Vec::with_capacity(limit)),
            queued: (0..limit).map(|_| AtomicBool::new(false)).collect(),
        });
        let wakers: Vec<std::task::Waker> = (0..limit)
            .map(|slot| {
                std::task::Waker::from(Arc::new(SlotWaker {
                    queue: Arc::clone(&queue),
                    slot,
                }))
            })
            .collect();
        let mut slots: Vec<Option<PrefetchFut<'_>>> = (0..limit).map(|_| None).collect();
        let mut free_slots: Vec<usize> = (0..limit).rev().collect();
        let mut active = 0usize;
        let pf_ref = peer_fetch.as_ref();
        let sf_ref = &store_load;
        let mut warmed = 0usize;
        let mut errors: Vec<(CacheBlockKey, BoltError)> = Vec::new();
        let mut ready_batch = Vec::with_capacity(limit);

        std::future::poll_fn(|cx| {
            *queue.parent.lock().unwrap_or_else(|e| e.into_inner()) = Some(cx.waker().clone());
            {
                let mut q = queue.ready.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::swap(&mut ready_batch, &mut *q);
            }
            for slot in ready_batch.drain(..) {
                queue.queued[slot].store(false, Ordering::Release);
                if let Some(fut) = slots[slot].as_mut() {
                    let mut slot_cx = std::task::Context::from_waker(&wakers[slot]);
                    match fut.as_mut().poll(&mut slot_cx) {
                        Poll::Ready(Ok((source, led_load))) => {
                            slots[slot] = None;
                            free_slots.push(slot);
                            active -= 1;
                            if led_load
                                && matches!(
                                    source,
                                    CacheLookupSource::PeerRdma | CacheLookupSource::ObjectStore
                                )
                            {
                                warmed += 1;
                            }
                        }
                        Poll::Ready(Err((key, err))) => {
                            slots[slot] = None;
                            active -= 1;
                            if fail_fast {
                                slots.iter_mut().for_each(|s| *s = None);
                                return Poll::Ready(Err(err));
                            }
                            free_slots.push(slot);
                            errors.push((key, err));
                        }
                        Poll::Pending => {}
                    }
                }
            }
            while let Some(slot) = free_slots.pop() {
                let Some((key, row_group_id)) = next.next() else {
                    free_slots.push(slot);
                    break;
                };
                let mut fut: PrefetchFut<'_> = Box::pin(async move {
                    self.get_or_load_async_inner(&key, row_group_id, hint, pf_ref, |k| sf_ref(k))
                        .await
                        .map(|(res, led_load)| (res.source, led_load))
                        .map_err(|err| (key, err))
                });
                let mut slot_cx = std::task::Context::from_waker(&wakers[slot]);
                match fut.as_mut().poll(&mut slot_cx) {
                    Poll::Ready(Ok((source, led_load))) => {
                        free_slots.push(slot);
                        if led_load
                            && matches!(
                                source,
                                CacheLookupSource::PeerRdma | CacheLookupSource::ObjectStore
                            )
                        {
                            warmed += 1;
                        }
                    }
                    Poll::Ready(Err((key, err))) => {
                        if fail_fast {
                            slots.iter_mut().for_each(|s| *s = None);
                            return Poll::Ready(Err(err));
                        }
                        free_slots.push(slot);
                        errors.push((key, err));
                    }
                    Poll::Pending => {
                        slots[slot] = Some(fut);
                        active += 1;
                    }
                }
            }
            if active == 0 {
                Poll::Ready(Ok((warmed, std::mem::take(&mut errors))))
            } else {
                Poll::Pending
            }
        })
        .await
    }

    /// Snapshot metrics across all cache tiers.
    pub fn metrics(&self) -> CacheMetrics {
        CacheMetrics {
            l1: self.l1.metrics(),
            l2: self.l2.metrics(),
            peer_hits: self.peer_hits.load(Ordering::Relaxed),
            peer_misses: self.peer_misses.load(Ordering::Relaxed),
            object_store_loads: self.object_store_loads.load(Ordering::Relaxed),
        }
    }

    fn populate_tiers(&self, key: &CacheBlockKey, digest: &str, data: &Bytes, hint: AdmitHint) {
        if let Err(err) = self.l2.put_by_digest(digest, data) {
            tracing::warn!(
                uri = %key.object_uri,
                error = %err,
                "failed to populate L2 NVMe cache"
            );
        }
        self.l1
            .admit_without_increment_with_hint(key.clone(), data.clone(), hint);
    }
}

fn plan_prefetch_ranges(
    ranges: &[(&str, &str, u64, u64, u64)],
    block_size: u64,
) -> BoltResult<Vec<(CacheBlockKey, u64)>> {
    if block_size == 0 {
        return Err(BoltError::InvalidArgument(
            "block_size must be greater than zero".to_string(),
        ));
    }
    let mut covered_by_obj: HashMap<(&str, &str), BTreeMap<u64, u64>> = HashMap::new();
    let mut planned: Vec<(CacheBlockKey, u64)> = Vec::new();
    let mut total_meta_bytes = 0u64;
    for &(uri, etag, offset, length, row_group_id) in ranges {
        let Some((start_block, last_block, _)) =
            crate::key::range_chunk_bounds(uri, etag, offset, length, block_size)?
        else {
            continue;
        };
        let covered = covered_by_obj.entry((uri, etag)).or_default();
        let mut merge_start = start_block;
        let mut merge_end = last_block;
        let mut cur = start_block;
        if let Some((&prev_s, &prev_e)) = covered.range(..=start_block).next_back() {
            if prev_e >= last_block {
                continue;
            }
            if prev_e >= start_block {
                cur = prev_e + block_size;
                merge_start = prev_s;
            } else if start_block - prev_e <= block_size {
                merge_start = prev_s;
            }
        }
        let per_key = (uri.len() as u64)
            .saturating_add(etag.len() as u64)
            .saturating_add(64);
        while cur <= last_block {
            let next = covered
                .range(cur..=last_block)
                .next()
                .map(|(&s, &e)| (s, e));
            if next.is_none_or(|(next_s, _)| next_s > cur) {
                let gap_last = next.map_or(last_block, |(next_s, _)| next_s - block_size);
                let mut cur_offset = cur;
                loop {
                    total_meta_bytes = total_meta_bytes.saturating_add(per_key);
                    if planned.len() >= crate::key::MAX_RANGE_CHUNKS as usize
                        || total_meta_bytes > crate::key::MAX_RANGE_METADATA_BYTES
                    {
                        return Err(BoltError::InvalidArgument(format!(
                            "prefetch ranges exceed aggregate planning limit (chunks={}, meta_bytes={total_meta_bytes})",
                            planned.len() + 1
                        )));
                    }
                    planned.push((
                        CacheBlockKey::new(uri, etag, cur_offset, block_size),
                        row_group_id,
                    ));
                    if cur_offset == gap_last {
                        break;
                    }
                    cur_offset += block_size;
                }
            }
            let Some((_, next_e)) = next else {
                break;
            };
            if next_e >= last_block {
                break;
            }
            cur = next_e + block_size;
        }
        while let Some((&s, &e)) = covered.range(merge_start..).next() {
            if s > merge_end && s - merge_end > block_size {
                break;
            }
            covered.remove(&s);
            merge_end = merge_end.max(e);
        }
        covered.insert(merge_start, merge_end);
    }
    Ok(planned)
}

/// L2 is a rebuildable cache: an unreadable or oversized block must not fail a query
/// the store can serve, nor poison L1 VRAM.
fn l2_or_miss(
    l2: &L2NvmeCache,
    key: &CacheBlockKey,
    res: BoltResult<Option<Bytes>>,
) -> Option<Bytes> {
    let data = match res {
        Ok(data) => data?,
        Err(err) => {
            tracing::warn!(uri = %key.object_uri, error = %err, "L2 NVMe read failed; treating as miss");
            return None;
        }
    };
    if (data.len() as u64) > key.length {
        tracing::warn!(
            uri = %key.object_uri,
            actual_len = data.len(),
            key_len = key.length,
            "L2 NVMe entry exceeds key length; evicting and treating as miss"
        );
        let _ = l2.remove(key);
        return None;
    }
    Some(data)
}

fn validate_block_len(key: &CacheBlockKey, data: &Bytes) -> BoltResult<()> {
    if (data.len() as u64) > key.length {
        return Err(BoltError::InvalidArgument(format!(
            "loaded block length {} exceeds key length {}",
            data.len(),
            key.length
        )));
    }
    Ok(())
}

fn build_result(
    data: Bytes,
    source: CacheLookupSource,
    owner_node: Option<String>,
) -> CacheLookupResult {
    CacheLookupResult {
        data,
        source,
        owner_node,
        execution_tier: source.execution_tier(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[tokio::test]
    async fn unreadable_l2_block_falls_back_to_object_store() {
        struct KeyedCipher(u8);
        impl crate::l2_nvme::L2BlockCipher for KeyedCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok([&[self.0], plaintext].concat())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                match ciphertext.split_first() {
                    Some((k, rest)) if *k == self.0 => Ok(rest.to_vec()),
                    _ => Err(BoltError::SecurityViolation("wrong L2 key".into())),
                }
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let open = |k| {
            L2NvmeCache::open(dir.path(), 4096)
                .unwrap()
                .with_cipher(Arc::new(KeyedCipher(k)))
        };
        let k_sync = CacheBlockKey::new("s3://b/rotated.parquet", "v1", 0, 16);
        let k_async = CacheBlockKey::new("s3://b/rotated.parquet", "v1", 16, 16);
        let old = open(1);
        old.put(&k_sync, &[7; 16]).unwrap();
        old.put(&k_async, &[7; 16]).unwrap();
        drop(old);

        // Restart with a rotated key: L2 is only a cache, so the store must still serve the block.
        let cache = DistributedBlockCache::new(
            "node-a",
            Arc::new(L1VramCache::new(0)),
            Arc::new(open(2)),
            Arc::new(RendezvousRouter::new(["node-a"])),
            Arc::new(|_: &CacheBlockKey| Ok(Bytes::from(vec![7u8; 16]))),
        );
        let no_peer: Option<fn(&CacheBlockKey, &str) -> std::future::Ready<_>> = None;
        let load = |_: &CacheBlockKey| async { Ok(Bytes::from(vec![7u8; 16])) };
        for want in [CacheLookupSource::ObjectStore, CacheLookupSource::L2Nvme] {
            assert_eq!(cache.get_or_load(&k_sync, 0).unwrap().source, want);
            let res = cache.get_or_load_async(&k_async, 0, no_peer, load).await;
            assert_eq!(res.unwrap().source, want);
        }
    }

    #[tokio::test]
    async fn async_waterfall_and_single_flight_dedup() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(1024));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec![
            "node-a".to_string(),
            "node-b".to_string(),
        ]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = Arc::new(DistributedBlockCache::new(
            "node-a",
            Arc::clone(&l1),
            Arc::clone(&l2),
            Arc::clone(&router),
            sync_loader,
        ));

        // 1. Concurrent async misses on same key dedup to a single store load.
        let key1 = CacheBlockKey::new("s3://bucket/async-dedup.parquet", "v1", 0, 64);
        let store_calls = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let k = key1.clone();
            let calls = Arc::clone(&store_calls);
            handles.push(tokio::spawn(async move {
                c.get_or_load_async(
                    &k,
                    0,
                    None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                    |_| {
                        let calls = Arc::clone(&calls);
                        async move {
                            calls.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(Duration::from_millis(20)).await;
                            Ok(Bytes::from_static(b"store-payload"))
                        }
                    },
                )
                .await
                .unwrap()
            }));
        }
        let mut sources = Vec::new();
        for h in handles {
            let res = h.await.unwrap();
            assert_eq!(res.data, Bytes::from_static(b"store-payload"));
            sources.push(res.source);
        }
        assert_eq!(store_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.metrics().object_store_loads, 1);
        assert!(sources.contains(&CacheLookupSource::ObjectStore));
        assert!(sources.iter().all(|s| matches!(
            s,
            CacheLookupSource::ObjectStore | CacheLookupSource::L1Vram
        )));

        // 2. Subsequent hit comes from L1 VRAM.
        let l1_res = cache
            .get_or_load_async(
                &key1,
                0,
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                |_| async { panic!("store should not be called on L1 hit") },
            )
            .await
            .unwrap();
        assert_eq!(l1_res.source, CacheLookupSource::L1Vram);

        // 3. Clearing L1 falls through to L2 NVMe.
        l1.clear();
        let l2_res = cache
            .get_or_load_async(
                &key1,
                0,
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                |_| async { panic!("store should not be called on L2 hit") },
            )
            .await
            .unwrap();
        assert_eq!(l2_res.source, CacheLookupSource::L2Nvme);

        // 4. Find a row_group owned by remote peer "node-b" and verify async PeerRdma hit.
        let remote_rg = (0u64..100)
            .find(|&rg| {
                router
                    .select_node("s3://bucket/remote.parquet", rg)
                    .as_deref()
                    == Some("node-b")
            })
            .expect("node-b owns at least one row group");
        let key2 = CacheBlockKey::new("s3://bucket/remote.parquet", "v1", 0, 12);
        let peer_res = cache
            .get_or_load_async(
                &key2,
                remote_rg,
                Some(|_: &CacheBlockKey, peer: &str| {
                    let peer = peer.to_string();
                    async move {
                        assert_eq!(peer, "node-b");
                        Ok(Some(Bytes::from_static(b"peer-payload")))
                    }
                }),
                |_| async { panic!("store should not be called on PeerRdma hit") },
            )
            .await
            .unwrap();
        assert_eq!(peer_res.source, CacheLookupSource::PeerRdma);
        assert_eq!(peer_res.data, Bytes::from_static(b"peer-payload"));
    }

    #[tokio::test]
    async fn unified_single_flight_coalesces_sync_and_async_callers() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(1024));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let total_loads = Arc::new(AtomicUsize::new(0));
        let sync_loads = Arc::clone(&total_loads);
        let sync_entered = Arc::new(tokio::sync::Notify::new());
        let sync_entered_loader = Arc::clone(&sync_entered);

        let sync_loader: ObjectStoreLoadFn = Arc::new(move |_| {
            sync_loads.fetch_add(1, Ordering::SeqCst);
            sync_entered_loader.notify_one();
            std::thread::sleep(Duration::from_millis(80));
            Ok(Bytes::from_static(b"coalesced-payload"))
        });
        let cache = Arc::new(DistributedBlockCache::new(
            "node-a",
            l1,
            l2,
            router,
            sync_loader,
        ));
        let key = CacheBlockKey::new("s3://bucket/unified-flight.parquet", "v1", 0, 64);

        let notified = sync_entered.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        let c_sync = Arc::clone(&cache);
        let k_sync = key.clone();
        let sync_handle = std::thread::spawn(move || c_sync.get_or_load(&k_sync, 0).unwrap());

        // Wait until the sync caller is actively inside the loader holding the flight lock.
        notified.await;

        let async_loads = Arc::clone(&total_loads);
        let r_async = cache
            .get_or_load_async(
                &key,
                0,
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                |_| {
                    let async_loads = Arc::clone(&async_loads);
                    async move {
                        async_loads.fetch_add(1, Ordering::SeqCst);
                        tokio::time::sleep(Duration::from_millis(80)).await;
                        Ok(Bytes::from_static(b"coalesced-payload"))
                    }
                },
            )
            .await
            .unwrap();

        let r_sync = tokio::task::spawn_blocking(move || sync_handle.join().unwrap())
            .await
            .unwrap();
        assert_eq!(r_sync.data, Bytes::from_static(b"coalesced-payload"));
        assert_eq!(r_async.data, Bytes::from_static(b"coalesced-payload"));
        assert_eq!(
            total_loads.load(Ordering::SeqCst),
            1,
            "concurrent sync and async cold misses must coalesce onto a single loader fetch"
        );
    }

    #[tokio::test]
    async fn prefetch_ranges_warms_misses_skips_hits_and_validates_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec![
            "node-a".to_string(),
            "node-b".to_string(),
            "node-c".to_string(),
        ]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = DistributedBlockCache::new("node-a", Arc::clone(&l1), l2, router, sync_loader);

        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;
        let store_calls = Arc::new(AtomicUsize::new(0));
        let store_load = |k: &CacheBlockKey| {
            let calls = Arc::clone(&store_calls);
            let payload = Bytes::from(vec![(k.offset % 251) as u8; 16]);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(payload)
            }
        };

        // Empty slice and zero-length range return 0 without calling loader.
        assert_eq!(
            cache
                .prefetch_ranges(&[], 64, no_peer, store_load)
                .await
                .unwrap(),
            0
        );
        assert_eq!(
            cache
                .prefetch_ranges(
                    &[("s3://b/t.parquet", "v1", 0, 0, 0)],
                    64,
                    no_peer,
                    store_load
                )
                .await
                .unwrap(),
            0
        );
        assert_eq!(store_calls.load(Ordering::SeqCst), 0);

        // Invalid range (block_size == 0 and u64 overflow) fails fast before loading anything.
        assert!(matches!(
            cache
                .prefetch_ranges(
                    &[("s3://b/t.parquet", "v1", 0, 128, 0)],
                    0,
                    no_peer,
                    store_load
                )
                .await,
            Err(BoltError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache
                .prefetch_ranges(
                    &[("s3://b/t.parquet", "v1", u64::MAX - 4, 16, 0)],
                    64,
                    no_peer,
                    store_load
                )
                .await,
            Err(BoltError::InvalidArgument(_))
        ));
        assert_eq!(store_calls.load(Ordering::SeqCst), 0);

        // Warm 2 blocks via range [0, 128) with block_size = 64 -> both cold misses warmed.
        let ranges = [("s3://b/t.parquet", "v1", 0u64, 128u64, 0u64)];
        let warmed = cache
            .prefetch_ranges(&ranges, 64, no_peer, store_load)
            .await
            .unwrap();
        assert_eq!(warmed, 2);
        assert_eq!(store_calls.load(Ordering::SeqCst), 2);

        // Re-running on warm L1 returns 0 and makes no new store calls.
        let warmed_again = cache
            .prefetch_ranges(&ranges, 64, no_peer, store_load)
            .await
            .unwrap();
        assert_eq!(warmed_again, 0);
        assert_eq!(store_calls.load(Ordering::SeqCst), 2);

        // Clearing L1 still hits L2 NVMe -> 0 newly warmed blocks.
        l1.clear();
        let warmed_l2 = cache
            .prefetch_ranges(&ranges, 64, no_peer, store_load)
            .await
            .unwrap();
        assert_eq!(warmed_l2, 0);
        assert_eq!(store_calls.load(Ordering::SeqCst), 2);

        // Extending range to [0, 192) warms only the 1 new block via PeerRdma when remote-owned.
        let remote_rg = (0u64..100)
            .find(|&rg| {
                cache
                    .router()
                    .top_k_nodes("s3://b/remote.parquet", rg, 1)
                    .first()
                    .map(String::as_str)
                    != Some("node-a")
            })
            .expect("remote-owned row group");
        let peer_calls = Arc::new(AtomicUsize::new(0));
        let peer_fetch = Some(|_: &CacheBlockKey, _peer: &str| {
            let calls = Arc::clone(&peer_calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(Some(Bytes::from_static(b"warm-peer")))
            }
        });
        let mixed = [
            ("s3://b/t.parquet", "v1", 0u64, 192u64, 0u64),
            ("s3://b/remote.parquet", "v1", 0u64, 64u64, remote_rg),
        ];
        let warmed_mixed = cache
            .prefetch_ranges(&mixed, 64, peer_fetch, store_load)
            .await
            .unwrap();
        assert_eq!(warmed_mixed, 2);
        assert!(peer_calls.load(Ordering::SeqCst) >= 1);
    }

    #[tokio::test]
    async fn prefetch_ranges_with_concurrency_overlaps_caps_and_aborts_on_err() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = DistributedBlockCache::new("node-a", l1, l2, router, sync_loader);
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        // 1. concurrency = 3 across 6 blocks must overlap exactly 3 at a time (barrier proves overlap).
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(3));
        let store_load = |k: &CacheBlockKey| {
            let cur_in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&max_in_flight);
            let b = Arc::clone(&barrier);
            let payload = Bytes::from(vec![(k.offset % 251) as u8; 16]);
            async move {
                let now = cur_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                b.wait().await;
                tokio::task::yield_now().await;
                cur_in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(payload)
            }
        };
        let ranges = [("s3://b/concurrent.parquet", "v1", 0u64, 6 * 64u64, 0u64)];
        let warmed = tokio::time::timeout(
            Duration::from_secs(5),
            cache.prefetch_ranges_with_concurrency(&ranges, 64, 3, no_peer, store_load),
        )
        .await
        .expect("barrier must not deadlock with concurrency=3")
        .unwrap();
        assert_eq!(warmed, 6);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 3);

        // 2. concurrency = 0 clamps to 1 (strictly sequential).
        in_flight.store(0, Ordering::SeqCst);
        max_in_flight.store(0, Ordering::SeqCst);
        let seq_load = |_k: &CacheBlockKey| {
            let cur_in_flight = Arc::clone(&in_flight);
            let peak = Arc::clone(&max_in_flight);
            async move {
                let now = cur_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::task::yield_now().await;
                cur_in_flight.fetch_sub(1, Ordering::SeqCst);
                Ok(Bytes::from_static(b"seq"))
            }
        };
        let seq_ranges = [("s3://b/seq.parquet", "v1", 0u64, 3 * 64u64, 0u64)];
        let warmed_seq = cache
            .prefetch_ranges_with_concurrency(&seq_ranges, 64, 0, no_peer, seq_load)
            .await
            .unwrap();
        assert_eq!(warmed_seq, 3);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 1);

        // 3. Error in one fetch returns Err cleanly and drops pending siblings.
        let err_load = |k: &CacheBlockKey| {
            let offset = k.offset;
            async move {
                if offset == 64 {
                    Err(BoltError::Internal("boom".into()))
                } else {
                    std::future::pending::<BoltResult<Bytes>>().await
                }
            }
        };
        let err_ranges = [("s3://b/err.parquet", "v1", 0u64, 4 * 64u64, 0u64)];
        let err = tokio::time::timeout(
            Duration::from_secs(5),
            cache.prefetch_ranges_with_concurrency(&err_ranges, 64, 4, no_peer, err_load),
        )
        .await
        .expect("error must abort pending siblings promptly")
        .unwrap_err();
        assert!(matches!(err, BoltError::Internal(msg) if msg == "boom"));
    }

    #[tokio::test]
    async fn prefetch_clamps_huge_concurrency_and_dedups_overlapping_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = DistributedBlockCache::new("node-a", l1, l2, router, sync_loader);
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        let calls = Arc::new(AtomicUsize::new(0));
        let store_load = |k: &CacheBlockKey| {
            let calls = Arc::clone(&calls);
            let payload = Bytes::from(vec![(k.offset % 251) as u8; 16]);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(payload)
            }
        };

        // concurrency = usize::MAX must clamp to planned.len() instead of overflowing Vec::with_capacity.
        // Overlapping ranges covering [0, 128) with block_size = 64 must dedup to 2 unique block loads.
        let ranges = [
            ("s3://b/overlap.parquet", "v1", 0u64, 128u64, 0u64),
            ("s3://b/overlap.parquet", "v1", 32u64, 96u64, 0u64),
            ("s3://b/overlap.parquet", "v1", 0u64, 64u64, 0u64),
        ];
        let warmed = cache
            .prefetch_ranges_with_concurrency(&ranges, 64, usize::MAX, no_peer, store_load)
            .await
            .unwrap();
        assert_eq!(warmed, 2);
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn single_flight_releases_on_async_cancellation_and_sync_panic() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let panic_once = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let p_flag = Arc::clone(&panic_once);
        let sync_loader: ObjectStoreLoadFn = Arc::new(move |_| {
            if p_flag.swap(false, Ordering::SeqCst) {
                panic!("simulated loader panic");
            }
            Ok(Bytes::from_static(b"after-panic"))
        });
        let cache = Arc::new(DistributedBlockCache::new(
            "node-a",
            l1,
            l2,
            router,
            sync_loader,
        ));
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        // 1. Sync leader panic drops FlightGuard and wakes waiting caller without deadlock.
        let k_panic = CacheBlockKey::new("s3://b/panic.parquet", "v1", 0, 64);
        let c1 = Arc::clone(&cache);
        let k1 = k_panic.clone();
        let panicked = std::thread::spawn(move || c1.get_or_load(&k1, 0)).join();
        assert!(panicked.is_err());
        let recovered = cache.get_or_load(&k_panic, 0).unwrap();
        assert_eq!(recovered.data, Bytes::from_static(b"after-panic"));

        // 2. Async leader cancelled mid-load drops FlightGuard so next caller completes cleanly.
        let k_cancel = CacheBlockKey::new("s3://b/cancel.parquet", "v1", 0, 64);
        let entered = Arc::new(tokio::sync::Notify::new());
        let entered_leader = Arc::clone(&entered);
        let e_wait = entered.notified();
        tokio::pin!(e_wait);
        e_wait.as_mut().enable();
        let c_leader = Arc::clone(&cache);
        let k_leader = k_cancel.clone();
        let leader = tokio::spawn(async move {
            c_leader
                .get_or_load_async(&k_leader, 0, no_peer, |_| async {
                    entered_leader.notify_one();
                    std::future::pending::<BoltResult<Bytes>>().await
                })
                .await
        });
        e_wait.await;
        leader.abort();
        let _ = leader.await;

        let after_cancel = tokio::time::timeout(
            Duration::from_secs(5),
            cache.get_or_load_async(&k_cancel, 0, no_peer, |_| async {
                Ok(Bytes::from_static(b"after-cancel"))
            }),
        )
        .await
        .expect("cancelled leader must release FlightGuard")
        .unwrap();
        assert_eq!(after_cancel.data, Bytes::from_static(b"after-cancel"));
        assert!(cache.inflight.lock().entries.is_empty());

        // 3. Async waiter cancelled while parked in acquire_async() removes dead Weak<Flight> immediately.
        let k_wait_cancel = CacheBlockKey::new("s3://b/wait-cancel.parquet", "v1", 0, 64);
        let holder_guard = {
            let f = cache.key_flight(&k_wait_cancel);
            f.acquire_sync().unwrap()
        };
        let c_waiter = Arc::clone(&cache);
        let k_waiter = k_wait_cancel.clone();
        let waiter = tokio::spawn(async move {
            c_waiter
                .get_or_load_async(&k_waiter, 0, no_peer, |_| async {
                    Ok(Bytes::from_static(b"never-reached"))
                })
                .await
        });
        while cache
            .inflight
            .lock()
            .entries
            .get(&k_wait_cancel)
            .is_some_and(|w| w.strong_count() < 2)
        {
            tokio::task::yield_now().await;
        }
        // Release holder so waiter is the sole strong owner, then abort waiter before it resumes.
        drop(holder_guard);
        waiter.abort();
        let _ = waiter.await;
        assert!(
            cache.inflight.lock().entries.is_empty(),
            "cancelled async waiter must immediately remove dead Weak<Flight>"
        );
    }

    #[test]
    fn inflight_map_reclaims_dead_keys_and_resets_prune_threshold_after_burst() {
        let mut map: InflightMap<u64> = InflightMap::new();
        let held: Vec<Arc<u64>> = (0..600u64)
            .map(|i| {
                let k = CacheBlockKey::new(format!("s3://b/burst-{i}"), "v1", 0, 16);
                map.get_or_insert(&k, || i)
            })
            .collect();
        assert_eq!(map.entries.len(), 600);
        assert!(map.next_prune_at >= 600);

        // Drop all burst Arcs; subsequent misses must proactively prune dead entries
        // and reset next_prune_at back down to baseline (256).
        drop(held);
        for i in 0..601u64 {
            let k = CacheBlockKey::new(format!("s3://b/after-{i}"), "v1", 0, 16);
            let _ = map.get_or_insert(&k, || i);
        }
        assert!(
            map.entries.len() <= 256,
            "dead Weak entries should be reclaimed after burst, got {}",
            map.entries.len()
        );
        assert!(
            map.entries.capacity() <= 512,
            "map capacity should shrink after burst, got {}",
            map.entries.capacity()
        );
        assert_eq!(map.next_prune_at, 256);
    }

    #[tokio::test]
    async fn scan_bypass_and_best_effort_prefetch_behave_correctly() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(64));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from(vec![0xAAu8; 32])));
        let cache = DistributedBlockCache::new(
            "node-a",
            Arc::clone(&l1),
            Arc::clone(&l2),
            router,
            sync_loader,
        );
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        // Warm a hot block in L1.
        let hot = CacheBlockKey::new("s3://b/hot.parquet", "v1", 0, 32);
        assert_eq!(
            cache.get_or_load(&hot, 0).unwrap().source,
            CacheLookupSource::ObjectStore
        );
        assert!(l1.contains(&hot));

        // Load a sequential scan block with ScanBypass -> warms L2, skips L1, preserves hot.
        let scan = CacheBlockKey::new("s3://b/scan.parquet", "v1", 0, 32);
        let res = cache
            .get_or_load_with_hint(&scan, 0, AdmitHint::ScanBypass)
            .unwrap();
        assert_eq!(res.source, CacheLookupSource::ObjectStore);
        assert!(l1.contains(&hot));
        assert!(!l1.contains(&scan));
        assert!(l2.contains(&scan));

        // Dead single-flight Weak keys should be cleaned up immediately on completion.
        assert!(cache.inflight.lock().entries.is_empty());

        // Best-effort prefetch warms healthy blocks even when one block returns an error,
        // and ScanBypass keeps hot resident in L1 while caching healthy blocks in L2.
        let ranges = [("s3://b/be.parquet", "v1", 0u64, 4 * 32u64, 0u64)];
        let (warmed, errors) = cache
            .prefetch_ranges_best_effort(&ranges, 32, 2, AdmitHint::ScanBypass, no_peer, |k| {
                let offset = k.offset;
                async move {
                    if offset == 32 {
                        Err(BoltError::Timeout("transient glitch".into()))
                    } else {
                        Ok(Bytes::from(vec![(offset as u8).wrapping_add(1); 32]))
                    }
                }
            })
            .await
            .unwrap();

        assert_eq!(warmed, 3);
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].0.offset, 32);
        assert!(matches!(errors[0].1, BoltError::Timeout(_)));
        assert!(
            l1.contains(&hot),
            "ScanBypass prefetch must keep hot block in L1"
        );
        assert!(l2.contains(&CacheBlockKey::new("s3://b/be.parquet", "v1", 0, 32)));
        assert!(l2.contains(&CacheBlockKey::new("s3://b/be.parquet", "v1", 64, 32)));
        assert!(l2.contains(&CacheBlockKey::new("s3://b/be.parquet", "v1", 96, 32)));
        assert!(!l2.contains(&CacheBlockKey::new("s3://b/be.parquet", "v1", 32, 32)));
    }

    #[tokio::test]
    async fn prefetch_rejects_zero_block_size_even_with_empty_ranges() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(1024));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = DistributedBlockCache::new("node-a", l1, l2, router, sync_loader);
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        let err = cache
            .prefetch_ranges(&[], 0, no_peer, |_| async { Ok(Bytes::new()) })
            .await
            .unwrap_err();
        assert!(matches!(err, BoltError::InvalidArgument(_)));
    }

    #[tokio::test]
    async fn prefetch_caps_concurrency_at_256() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(1024));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = DistributedBlockCache::new("node-a", l1, l2, router, sync_loader);
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        let total_blocks = 272u64;
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));
        let store_load = |_k: &CacheBlockKey| {
            let cur = Arc::clone(&in_flight);
            let peak = Arc::clone(&max_in_flight);
            async move {
                let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(25)).await;
                cur.fetch_sub(1, Ordering::SeqCst);
                Ok(Bytes::from_static(b"x"))
            }
        };
        let ranges = [("s3://b/cap.parquet", "v1", 0u64, total_blocks * 16, 0u64)];
        let warmed = cache
            .prefetch_ranges_with_concurrency(&ranges, 16, usize::MAX, no_peer, store_load)
            .await
            .unwrap();
        assert_eq!(warmed, total_blocks as usize);
        let peak = max_in_flight.load(Ordering::SeqCst);
        assert!(
            peak <= 256,
            "prefetch concurrency must be capped at 256, observed peak {peak}"
        );
    }

    #[tokio::test]
    async fn scan_bypass_does_not_pollute_l1_sketch_or_advance_global_epoch() {
        let dir = tempfile::tempdir().unwrap();
        let sketch = crate::tinylfu::CountMinSketch::new(256, 4, 4);
        let l1 = Arc::new(L1VramCache::with_sketch(32, sketch));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let sync_loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from(vec![0xBBu8; 16])));
        let cache = DistributedBlockCache::new(
            "node-a",
            Arc::clone(&l1),
            Arc::clone(&l2),
            router,
            sync_loader,
        );
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;

        // Warm hot blocks in L1 so their frequency beats a fresh one-hit wonder.
        let hot = CacheBlockKey::new("s3://b/hot-keep.parquet", "v1", 0, 16);
        let filler = CacheBlockKey::new("s3://b/hot-keep-2.parquet", "v1", 0, 16);
        cache.get_or_load(&hot, 0).unwrap();
        cache.get_or_load(&filler, 0).unwrap();
        for _ in 0..3 {
            cache.get_or_load(&hot, 0).unwrap();
            cache.get_or_load(&filler, 0).unwrap();
        }
        assert!(l1.contains(&hot));
        assert!(l1.contains(&filler));

        // Run a large sequential ScanBypass pass through both sync and async paths.
        // Without skipping L1 sketch increments, this advances global_epoch and decays
        // hot/filler frequencies to 0 so the one-hit wonder below evicts them.
        for i in 0..200u64 {
            let scan_k = CacheBlockKey::new(format!("s3://b/scan-{i}.parquet"), "v1", 0, 16);
            cache
                .get_or_load_with_hint(&scan_k, 0, AdmitHint::ScanBypass)
                .unwrap();
        }
        for i in 200..400u64 {
            let scan_k = CacheBlockKey::new(format!("s3://b/scan-{i}.parquet"), "v1", 0, 16);
            cache
                .get_or_load_async_with_hint(
                    &scan_k,
                    0,
                    AdmitHint::ScanBypass,
                    no_peer,
                    |_| async { Ok(Bytes::from(vec![0xCCu8; 16])) },
                )
                .await
                .unwrap();
        }

        let one_hit = CacheBlockKey::new("s3://b/one-hit.parquet", "v1", 0, 16);
        cache.get_or_load(&one_hit, 0).unwrap();
        assert!(
            l1.contains(&hot) && l1.contains(&filler),
            "ScanBypass reads must not decay hot block frequencies via sketch aging"
        );
        assert!(!l1.contains(&one_hit));
    }

    #[test]
    fn plan_prefetch_ranges_coalesces_duplicates_and_gaps_without_rescanning() {
        let block_size = 64u64;
        // Repeated full ranges and shifted overlaps spanning [0, 1024) must emit each block once.
        let mut ranges: Vec<(&str, &str, u64, u64, u64)> =
            vec![("s3://b/dup.parquet", "v1", 0, 1024, 1); 200];
        // Adjacent/overlapping bridge ranges with a gap and near-u64::MAX boundary.
        ranges.push(("s3://b/gap.parquet", "v1", 0, 64, 10));
        ranges.push(("s3://b/gap.parquet", "v1", 192, 64, 20));
        ranges.push(("s3://b/gap.parquet", "v1", 0, 320, 30));
        ranges.push(("s3://b/gap.parquet", "v1", 128, 64, 40));
        ranges.push(("s3://b/max.parquet", "v1", u64::MAX - 3, 3, 50));
        ranges.push(("s3://b/max.parquet", "v1", u64::MAX - 3, 3, 51));

        let planned = plan_prefetch_ranges(&ranges, block_size).unwrap();
        let dup_keys: Vec<(u64, u64)> = planned
            .iter()
            .filter(|(k, _)| k.object_uri == "s3://b/dup.parquet")
            .map(|(k, rg)| (k.offset, *rg))
            .collect();
        assert_eq!(dup_keys.len(), 16);
        assert_eq!(dup_keys[0], (0, 1));
        assert_eq!(dup_keys[15], (960, 1));

        let gap_keys: Vec<(u64, u64)> = planned
            .iter()
            .filter(|(k, _)| k.object_uri == "s3://b/gap.parquet")
            .map(|(k, rg)| (k.offset, *rg))
            .collect();
        assert_eq!(
            gap_keys,
            vec![(0, 10), (192, 20), (64, 30), (128, 30), (256, 30)]
        );

        let max_keys: Vec<(u64, u64)> = planned
            .iter()
            .filter(|(k, _)| k.object_uri == "s3://b/max.parquet")
            .map(|(k, rg)| (k.offset, *rg))
            .collect();
        assert_eq!(max_keys, vec![((u64::MAX / block_size) * block_size, 50)]);
    }

    type NoPeer = fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>;

    fn single_node_cache(
        dir: &std::path::Path,
        loader: ObjectStoreLoadFn,
    ) -> DistributedBlockCache {
        DistributedBlockCache::new(
            "node-a",
            Arc::new(L1VramCache::new(4096)),
            Arc::new(L2NvmeCache::open(dir, 16 * 1024).unwrap()),
            Arc::new(RendezvousRouter::new(["node-a"])),
            loader,
        )
    }

    /// Callers currently holding the flight of `key` (the leader counts twice: flight + guard).
    fn flight_refs(cache: &DistributedBlockCache, key: &CacheBlockKey) -> usize {
        let map = cache.inflight.lock();
        map.entries.get(key).map_or(0, Weak::strong_count)
    }

    #[tokio::test]
    async fn waiters_share_the_leaders_timeout_and_new_callers_retry() {
        const WAITERS: usize = 8;
        let dir = tempfile::tempdir().unwrap();
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let sync_calls_in = Arc::clone(&sync_calls);
        let cache = Arc::new(single_node_cache(
            dir.path(),
            Arc::new(move |_| {
                sync_calls_in.fetch_add(1, Ordering::SeqCst);
                Err(BoltError::Timeout("sync store".into()))
            }),
        ));
        let key = CacheBlockKey::new("s3://b/slow.parquet", "v1", 0, 64);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut callers = Vec::new();
        for _ in 0..=WAITERS {
            let (c, k, calls) = (Arc::clone(&cache), key.clone(), Arc::clone(&calls));
            callers.push(tokio::spawn(async move {
                let store = |k: &CacheBlockKey| {
                    let (c, k) = (Arc::clone(&c), k.clone());
                    let first = calls.fetch_add(1, Ordering::SeqCst) == 0;
                    async move {
                        // Every other caller, async and sync, must already wait for this one.
                        while first && flight_refs(&c, &k) < WAITERS + 3 {
                            tokio::time::sleep(Duration::from_millis(1)).await;
                        }
                        tokio::time::sleep(Duration::from_millis(50)).await;
                        Err(BoltError::Timeout("store down".into()))
                    }
                };
                c.get_or_load_async(&k, 0, None::<NoPeer>, store).await
            }));
        }
        let (c, k) = (Arc::clone(&cache), key.clone());
        let sync_caller = tokio::task::spawn_blocking(move || {
            while flight_refs(&c, &k) == 0 {
                std::thread::yield_now();
            }
            c.get_or_load(&k, 0)
        });
        for caller in callers {
            let err = caller.await.unwrap().unwrap_err();
            assert!(
                matches!(&err, BoltError::Timeout(m) if m == "store down"),
                "{err}"
            );
        }
        let err = sync_caller.await.unwrap().unwrap_err();
        assert!(
            matches!(&err, BoltError::Timeout(m) if m == "store down"),
            "{err}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(sync_calls.load(Ordering::SeqCst), 0);

        let retried = cache
            .get_or_load_async(&key, 0, None::<NoPeer>, |_| async {
                Ok(Bytes::from_static(b"recovered"))
            })
            .await
            .unwrap();
        assert_eq!(retried.data, Bytes::from_static(b"recovered"));
    }

    #[tokio::test]
    async fn waiters_do_not_inherit_a_permission_denial() {
        let denials = [
            BoltError::PermissionDenied("tenant a".into()),
            BoltError::Io(std::io::ErrorKind::PermissionDenied.into()),
            BoltError::NotFound("hidden by the store's access policy".into()),
        ];
        for denied in denials {
            let dir = tempfile::tempdir().unwrap();
            let cache = single_node_cache(dir.path(), Arc::new(|_| Ok(Bytes::new())));
            let key = CacheBlockKey::new("s3://b/acl.parquet", "v1", 0, 64);
            let leader = cache.get_or_load_async(&key, 0, None::<NoPeer>, |k| {
                let k = k.clone();
                let cache = &cache;
                async move {
                    while flight_refs(cache, &k) < 3 {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                    Err(denied)
                }
            });
            let waiter = async {
                while flight_refs(&cache, &key) == 0 {
                    tokio::task::yield_now().await;
                }
                cache
                    .get_or_load_async(&key, 0, None::<NoPeer>, |_| async {
                        Ok(Bytes::from_static(b"allowed"))
                    })
                    .await
            };
            let (leader, waiter) = tokio::join!(leader, waiter);
            assert!(leader.is_err());
            assert_eq!(waiter.unwrap().data, Bytes::from_static(b"allowed"));
        }
    }

    #[tokio::test]
    async fn with_peer_verifier_rejects_tampered_peer_without_caching() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(["local", "remote"]));
        let uri = "s3://b/verify.parquet";
        let remote_rg = (0u64..1000)
            .find(|&rg| router.select_node(uri, rg).as_deref() == Some("remote"))
            .expect("remote rg");

        let valid_payload = Bytes::from_static(b"good-16-byte-blk");
        let tampered_payload = Bytes::from_static(b"evil-16-byte-blk");
        let expected = valid_payload.clone();
        let verifier: PeerVerifyFn = Arc::new(move |_k, bytes| bytes == expected.as_ref());
        let bad_for_sync = tampered_payload.clone();
        let peer_fetch: PeerFetchFn = Arc::new(move |_, _| Ok(Some(bad_for_sync.clone())));
        let good_for_sync = valid_payload.clone();
        let cache = DistributedBlockCache::new(
            "local",
            Arc::clone(&l1),
            Arc::clone(&l2),
            router,
            Arc::new(move |_| Ok(good_for_sync.clone())),
        )
        .with_peer_fetch(peer_fetch)
        .with_peer_verifier(verifier);

        // Sync path rejects tampered peer block, skips L1/L2 caching of bad bytes, falls back to store.
        let k_sync = CacheBlockKey::new(uri, "v1", 0, 16);
        let res_sync = cache.get_or_load(&k_sync, remote_rg).unwrap();
        assert_eq!(res_sync.source, CacheLookupSource::ObjectStore);
        assert_eq!(res_sync.data, valid_payload);
        assert_eq!(l1.get(&k_sync), Some(valid_payload.clone()));
        assert_eq!(l2.get(&k_sync).unwrap(), Some(valid_payload.clone()));

        // Verify a rejected peer block does NOT populate L1 or L2 when object store fails.
        let k_fail = CacheBlockKey::new(uri, "v1", 32, 16);
        let err_dir = tempfile::tempdir().unwrap();
        let err_l1 = Arc::new(L1VramCache::new(4096));
        let err_l2 = Arc::new(L2NvmeCache::open(err_dir.path(), 16 * 1024).unwrap());
        let err_router = Arc::new(RendezvousRouter::new(["local", "remote"]));
        let bad_peer = tampered_payload.clone();
        let err_cache = DistributedBlockCache::new(
            "local",
            Arc::clone(&err_l1),
            Arc::clone(&err_l2),
            err_router,
            Arc::new(|_| Err(BoltError::Internal("store unavailable".into()))),
        )
        .with_peer_fetch(Arc::new(move |_, _| Ok(Some(bad_peer.clone()))))
        .with_peer_verifier(Arc::new(|_, bytes| bytes.starts_with(b"good-")));
        assert!(err_cache.get_or_load(&k_fail, remote_rg).is_err());
        assert!(!err_l1.contains(&k_fail));
        assert!(!err_l2.contains(&k_fail));

        // Async path also rejects tampered peer block and falls back to store.
        let k_async = CacheBlockKey::new(uri, "v1", 16, 16);
        let bad_for_async = tampered_payload;
        let res_async = cache
            .get_or_load_async(
                &k_async,
                remote_rg,
                Some(|_: &CacheBlockKey, _: &str| {
                    let b = bad_for_async.clone();
                    async move { Ok(Some(b)) }
                }),
                |_| {
                    let g = valid_payload.clone();
                    async move { Ok(g) }
                },
            )
            .await
            .unwrap();
        assert_eq!(res_async.source, CacheLookupSource::ObjectStore);
        assert_eq!(res_async.data, valid_payload);
        assert_eq!(cache.metrics().peer_hits, 0);
        assert_eq!(cache.metrics().peer_misses, 2);
    }

    #[tokio::test]
    async fn oversized_l2_entry_is_evicted_and_reloaded_from_store() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 16 * 1024).unwrap());
        let router = Arc::new(RendezvousRouter::new(["local"]));
        let valid_payload = Bytes::from_static(b"ok-8byte");
        let oversized_payload = Bytes::from(vec![b'X'; 64]);

        let store_payload = valid_payload.clone();
        let cache = DistributedBlockCache::new(
            "local",
            Arc::clone(&l1),
            Arc::clone(&l2),
            router,
            Arc::new(move |_| Ok(store_payload.clone())),
        );

        let k_sync = CacheBlockKey::new("s3://b/oversized.parquet", "v1", 0, 8);
        assert!(l2.put(&k_sync, &oversized_payload).unwrap());
        let res_sync = cache.get_or_load(&k_sync, 0).unwrap();
        assert_eq!(res_sync.source, CacheLookupSource::ObjectStore);
        assert_eq!(res_sync.data, valid_payload);
        assert_eq!(l1.get(&k_sync), Some(valid_payload.clone()));
        assert_eq!(l2.get(&k_sync).unwrap(), Some(valid_payload.clone()));

        let k_async = CacheBlockKey::new("s3://b/oversized.parquet", "v1", 8, 8);
        assert!(l2.put(&k_async, &oversized_payload).unwrap());
        let res_async = cache
            .get_or_load_async(
                &k_async,
                0,
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                |_| {
                    let v = valid_payload.clone();
                    async move { Ok(v) }
                },
            )
            .await
            .unwrap();
        assert_eq!(res_async.source, CacheLookupSource::ObjectStore);
        assert_eq!(res_async.data, valid_payload);
        assert_eq!(l1.get(&k_async), Some(valid_payload.clone()));
        assert_eq!(l2.get(&k_async).unwrap(), Some(valid_payload));
    }

    #[tokio::test]
    async fn single_flight_shares_result_across_cohort_even_with_zero_capacity_or_scan_bypass() {
        // 1. L1=0, L2=0: 8 concurrent async waiters share the leader's result with 1 store load.
        let dir = tempfile::tempdir().unwrap();
        let store_calls = Arc::new(AtomicUsize::new(0));
        let cache = Arc::new(DistributedBlockCache::new(
            "local",
            Arc::new(L1VramCache::new(0)),
            Arc::new(L2NvmeCache::open(dir.path(), 0).unwrap()),
            Arc::new(RendezvousRouter::new(["local"])),
            Arc::new(|_| Ok(Bytes::from_static(b"sync-zero-cap"))),
        ));
        let key = CacheBlockKey::new("s3://b/zero-cap.parquet", "v1", 0, 32);
        let barrier = Arc::new(tokio::sync::Barrier::new(8));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let c = Arc::clone(&cache);
            let k = key.clone();
            let b = Arc::clone(&barrier);
            let calls = Arc::clone(&store_calls);
            handles.push(tokio::spawn(async move {
                b.wait().await;
                c.get_or_load_async(
                    &k,
                    0,
                    None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                    |_| {
                        let calls = Arc::clone(&calls);
                        async move {
                            calls.fetch_add(1, Ordering::SeqCst);
                            tokio::time::sleep(Duration::from_millis(30)).await;
                            Ok(Bytes::from_static(b"shared-cohort-payload"))
                        }
                    },
                )
                .await
                .unwrap()
            }));
        }
        for h in handles {
            let res = h.await.unwrap();
            assert_eq!(res.data, Bytes::from_static(b"shared-cohort-payload"));
            assert_eq!(res.source, CacheLookupSource::ObjectStore);
        }
        assert_eq!(store_calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.metrics().object_store_loads, 1);

        // 2. Sync path with L1=0, L2=0: 8 concurrent threads perform only 1 backing load.
        let sync_calls = Arc::new(AtomicUsize::new(0));
        let sync_calls_loader = Arc::clone(&sync_calls);
        let sync_dir = tempfile::tempdir().unwrap();
        let sync_cache = Arc::new(DistributedBlockCache::new(
            "local",
            Arc::new(L1VramCache::new(0)),
            Arc::new(L2NvmeCache::open(sync_dir.path(), 0).unwrap()),
            Arc::new(RendezvousRouter::new(["local"])),
            Arc::new(move |_| {
                sync_calls_loader.fetch_add(1, Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(30));
                Ok(Bytes::from_static(b"sync-shared-payload"))
            }),
        ));
        let sync_barrier = Arc::new(std::sync::Barrier::new(8));
        let sync_handles: Vec<_> = (0..8)
            .map(|_| {
                let c = Arc::clone(&sync_cache);
                let k = key.clone();
                let b = Arc::clone(&sync_barrier);
                std::thread::spawn(move || {
                    b.wait();
                    c.get_or_load(&k, 0).unwrap()
                })
            })
            .collect();
        for h in sync_handles {
            let res = h.join().unwrap();
            assert_eq!(res.data, Bytes::from_static(b"sync-shared-payload"));
            assert_eq!(res.source, CacheLookupSource::ObjectStore);
        }
        assert_eq!(sync_calls.load(Ordering::SeqCst), 1);

        // 3. ScanBypass leader + Normal waiter: 1 store load, and Normal waiter still admits to L1.
        let sb_dir = tempfile::tempdir().unwrap();
        let sb_l1 = Arc::new(L1VramCache::new(4096));
        let sb_cache = Arc::new(DistributedBlockCache::new(
            "local",
            Arc::clone(&sb_l1),
            Arc::new(L2NvmeCache::open(sb_dir.path(), 0).unwrap()),
            Arc::new(RendezvousRouter::new(["local"])),
            Arc::new(|_| Ok(Bytes::from_static(b"unused"))),
        ));
        let sb_key = CacheBlockKey::new("s3://b/scan-bypass.parquet", "v1", 0, 32);
        let sb_calls = Arc::new(AtomicUsize::new(0));
        let c_leader = Arc::clone(&sb_cache);
        let k_leader = sb_key.clone();
        let calls_leader = Arc::clone(&sb_calls);
        let leader = tokio::spawn(async move {
            let c_check = Arc::clone(&c_leader);
            c_leader
                .get_or_load_async_with_hint(
                    &k_leader,
                    0,
                    AdmitHint::ScanBypass,
                    None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                    |k| {
                        let calls = Arc::clone(&calls_leader);
                        let c_check = Arc::clone(&c_check);
                        let k = k.clone();
                        async move {
                            calls.fetch_add(1, Ordering::SeqCst);
                            while flight_refs(&c_check, &k) < 3 {
                                tokio::time::sleep(Duration::from_millis(1)).await;
                            }
                            Ok(Bytes::from_static(b"scan-bypass-payload"))
                        }
                    },
                )
                .await
                .unwrap()
        });
        while flight_refs(&sb_cache, &sb_key) == 0 {
            tokio::task::yield_now().await;
        }
        let waiter_res = sb_cache
            .get_or_load_async_with_hint(
                &sb_key,
                0,
                AdmitHint::Normal,
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>,
                |_| async { panic!("waiter must not call store") },
            )
            .await
            .unwrap();
        let leader_res = leader.await.unwrap();
        assert_eq!(leader_res.data, Bytes::from_static(b"scan-bypass-payload"));
        assert_eq!(waiter_res.data, Bytes::from_static(b"scan-bypass-payload"));
        assert_eq!(sb_calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            sb_l1.get(&sb_key),
            Some(Bytes::from_static(b"scan-bypass-payload")),
            "Normal waiter must still admit shared payload to L1 after ScanBypass leader"
        );
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;
        use std::collections::HashSet;

        proptest! {
            #[test]
            fn plan_prefetch_ranges_invariants(
                block_size in 1u64..=256,
                raw_ranges in prop::collection::vec(
                    (0u8..3, 0u8..2, 0u64..1024, 0u64..512, 0u64..10),
                    0..24
                )
            ) {
                let uris = ["s3://b/a.parquet", "s3://b/b.parquet", "s3://b/c.parquet"];
                let etags = ["v1", "v2"];
                let ranges: Vec<(&str, &str, u64, u64, u64)> = raw_ranges
                    .iter()
                    .map(|&(u, e, off, len, rg)| (uris[u as usize], etags[e as usize], off, len, rg))
                    .collect();

                let planned = plan_prefetch_ranges(&ranges, block_size).unwrap();

                // Every emitted chunk is aligned, exact block_size, and globally unique (non-overlapping).
                let mut seen: HashSet<(String, String, u64)> = HashSet::new();
                for (key, _rg) in &planned {
                    prop_assert_eq!(key.length, block_size);
                    prop_assert_eq!(key.offset % block_size, 0);
                    let id = (key.object_uri.clone(), key.etag_or_snapshot.clone(), key.offset);
                    prop_assert!(seen.insert(id), "duplicate/overlapping chunk emitted");
                }

                // Every consecutive run for the same (uri, etag) inside a gap must advance cleanly by block_size
                // and every requested byte in every input range must be covered by some emitted chunk.
                for &(uri, etag, off, len, _rg) in &ranges {
                    if len == 0 {
                        continue;
                    }
                    let start_blk = (off / block_size) * block_size;
                    let last_blk = ((off + len - 1) / block_size) * block_size;
                    let mut cur = start_blk;
                    loop {
                        prop_assert!(
                            seen.contains(&(uri.to_string(), etag.to_string(), cur)),
                            "missing covering chunk ({uri}, {etag}, {cur})"
                        );
                        if cur == last_blk {
                            break;
                        }
                        cur += block_size;
                    }
                }
            }
        }
    }

    #[test]
    fn oversized_l2_entry_counts_as_miss_not_hit() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let store_calls = Arc::new(AtomicUsize::new(0));
        let sc = Arc::clone(&store_calls);
        let loader: ObjectStoreLoadFn = Arc::new(move |_| {
            sc.fetch_add(1, Ordering::SeqCst);
            Ok(Bytes::from(vec![0x55u8; 16]))
        });
        let cache = DistributedBlockCache::new("node-a", l1, Arc::clone(&l2), router, loader);

        let key = CacheBlockKey::new("s3://b/oversized-l2.parquet", "v1", 0, 16);
        assert!(l2.put_by_digest(&key.digest(), &[0xAAu8; 32]).unwrap());
        assert!(l2.contains(&key));

        let res = cache.get_or_load(&key, 0).unwrap();
        assert_eq!(res.source, CacheLookupSource::ObjectStore);
        assert_eq!(res.data.len(), 16);
        assert_eq!(store_calls.load(Ordering::SeqCst), 1);
        assert_eq!(l2.metrics().hits, 0);
        assert_eq!(l2.metrics().misses, 1);
    }

    #[tokio::test]
    async fn oversized_encrypted_l2_entry_counts_as_miss_not_hit() {
        struct XorCipher(u8);
        impl crate::L2BlockCipher for XorCipher {
            fn encrypt(&self, _digest: &str, plaintext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(plaintext.iter().map(|b| b ^ self.0).collect())
            }
            fn decrypt(&self, _digest: &str, ciphertext: &[u8]) -> BoltResult<Vec<u8>> {
                Ok(ciphertext.iter().map(|b| b ^ self.0).collect())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(
            L2NvmeCache::open(dir.path(), 4096)
                .unwrap()
                .with_cipher(Arc::new(XorCipher(0x5A))),
        );
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from(vec![0x55u8; 16])));
        let cache = DistributedBlockCache::new("node-a", l1, Arc::clone(&l2), router, loader);

        let key = CacheBlockKey::new("s3://b/oversized-enc-l2.parquet", "v1", 0, 16);
        assert!(l2.put_by_digest(&key.digest(), &[0xBBu8; 32]).unwrap());
        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;
        let res = cache
            .get_or_load_async(&key, 0, no_peer, |_| async {
                Ok(Bytes::from(vec![0x55u8; 16]))
            })
            .await
            .unwrap();
        assert_eq!(res.source, CacheLookupSource::ObjectStore);
        assert_eq!(res.data.len(), 16);
        assert_eq!(l2.metrics().hits, 0);
        assert_eq!(l2.metrics().misses, 1);
    }

    #[tokio::test]
    async fn prefetch_does_not_count_shared_inflight_miss_as_warmed() {
        let dir = tempfile::tempdir().unwrap();
        let l1 = Arc::new(L1VramCache::new(4096));
        let l2 = Arc::new(L2NvmeCache::open(dir.path(), 4096).unwrap());
        let router = Arc::new(RendezvousRouter::new(vec!["node-a".to_string()]));
        let loader: ObjectStoreLoadFn = Arc::new(|_| Ok(Bytes::from_static(b"unused")));
        let cache = Arc::new(DistributedBlockCache::new("node-a", l1, l2, router, loader));

        let key = CacheBlockKey::new("s3://b/shared.parquet", "v1", 0, 64);
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let store_calls = Arc::new(AtomicUsize::new(0));

        let leader_cache = Arc::clone(&cache);
        let leader_key = key.clone();
        let leader_started = Arc::clone(&started);
        let leader_release = Arc::clone(&release);
        let leader_calls = Arc::clone(&store_calls);
        let leader = tokio::spawn(async move {
            let no_peer =
                None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;
            leader_cache
                .get_or_load_async(&leader_key, 0, no_peer, |_| {
                    let s = Arc::clone(&leader_started);
                    let r = Arc::clone(&leader_release);
                    let c = Arc::clone(&leader_calls);
                    async move {
                        c.fetch_add(1, Ordering::SeqCst);
                        s.notify_one();
                        r.notified().await;
                        Ok(Bytes::from(vec![0x42u8; 64]))
                    }
                })
                .await
        });

        started.notified().await;

        let releaser = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            release.notify_one();
        });

        let no_peer =
            None::<fn(&CacheBlockKey, &str) -> std::future::Ready<BoltResult<Option<Bytes>>>>;
        let ranges = [("s3://b/shared.parquet", "v1", 0u64, 64u64, 0u64)];
        let pf_calls = Arc::clone(&store_calls);
        let warmed = cache
            .prefetch_ranges_with_concurrency(&ranges, 64, 1, no_peer, |_| {
                let c = Arc::clone(&pf_calls);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(Bytes::from(vec![0x99u8; 64]))
                }
            })
            .await
            .unwrap();

        releaser.await.unwrap();
        let leader_res = leader.await.unwrap().unwrap();
        assert_eq!(leader_res.source, CacheLookupSource::ObjectStore);
        assert_eq!(store_calls.load(Ordering::SeqCst), 1);
        assert_eq!(warmed, 0);
    }
}
