// SPDX-License-Identifier: BUSL-1.1

//! Fixed-size morsels and a work-stealing intra-node GPU morsel scheduler.

use std::cell::Cell;
use std::collections::VecDeque;
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use bolt_core_spi::{BoltError, BoltResult, CudaStream, DeviceContext, StreamPriority};
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::topology::TopologyMatrix;

/// Default lower bound for production morsel sizing (4M rows).
pub const DEFAULT_MIN_MORSEL_ROWS: usize = 4_000_000;

/// Default upper bound for production morsel sizing (16M rows).
pub const DEFAULT_MAX_MORSEL_ROWS: usize = 16_000_000;

const TARGET_MORSEL_BYTES: usize = 64 * 1024 * 1024;

/// Compute a morsel row count targeting ~64 MiB per batch, capped at 16M rows.
///
/// For small inputs below the target morsel size, rows are divided evenly across
/// `num_gpus` so every worker participates.
pub fn recommended_morsel_rows(total_rows: usize, num_gpus: usize, bytes_per_row: usize) -> usize {
    if total_rows == 0 {
        return 1;
    }
    let gpus = num_gpus.max(1);
    let ideal = TARGET_MORSEL_BYTES
        .checked_div(bytes_per_row)
        .map_or(DEFAULT_MIN_MORSEL_ROWS, |rows| {
            rows.clamp(1, DEFAULT_MAX_MORSEL_ROWS)
        });
    // Ensure all GPUs receive work instead of dropping to 2 morsels just above `ideal`.
    let per_gpu_cap = total_rows.div_ceil(gpus).max(1);
    ideal.min(per_gpu_cap)
}

/// Contiguous horizontal batch of input rows dispatched to a GPU worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Morsel<T> {
    pub id: usize,
    pub row_offset: usize,
    pub rows: Vec<T>,
}

impl<T> Morsel<T> {
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// Split a slice into contiguous morsels of at most `morsel_rows` elements.
pub fn partition_into_morsels<T: Clone>(rows: &[T], morsel_rows: usize) -> Vec<Morsel<T>> {
    if rows.is_empty() {
        return Vec::new();
    }
    let step = morsel_rows.max(1);
    rows.chunks(step)
        .enumerate()
        .map(|(id, chunk)| Morsel {
            id,
            row_offset: id * step,
            rows: chunk.to_vec(),
        })
        .collect()
}

/// Execution telemetry recorded for a scheduler dispatch wave.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MorselStats {
    pub total_morsels: usize,
    pub per_worker_executed: Vec<usize>,
    /// Number of morsels stolen from peer deques in [`MorselScheduler::execute`].
    /// Always `0` for [`MorselScheduler::execute_ranges`], which uses lock-free
    /// atomic work-sharing instead of per-worker deques.
    pub stolen_count: usize,
}

thread_local! {
    static IN_MORSEL_WORKER: Cell<bool> = const { Cell::new(false) };
}

struct MorselWorkerGuard {
    prev: bool,
}

impl MorselWorkerGuard {
    fn enter() -> Self {
        Self {
            prev: IN_MORSEL_WORKER.replace(true),
        }
    }
}

impl Drop for MorselWorkerGuard {
    fn drop(&mut self) {
        IN_MORSEL_WORKER.set(self.prev);
    }
}

fn check_not_reentrant() -> BoltResult<()> {
    if IN_MORSEL_WORKER.get() {
        return Err(BoltError::InvalidArgument(
            "re-entrant MorselScheduler call is not supported".into(),
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct PoolJob {
    run: fn(*const (), usize),
    ctx: *const (),
    active_workers: usize,
}

// SAFETY: `PoolJob` is immutable (`Copy`) and `PoolJob::ctx` points to a `Sync` closure
// on the caller's stack; `ScopedWorkerPool::execute` blocks on `ActiveJob::done_cv` until
// all `active_workers` finish before returning.
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

struct ActiveJob {
    job: PoolJob,
    done_workers: Mutex<usize>,
    done_cv: Condvar,
}

struct PoolState {
    next_job_id: u64,
    jobs: VecDeque<(u64, Arc<ActiveJob>)>,
    shutdown: bool,
}

struct ScopedWorkerPool {
    shared: Arc<(Mutex<PoolState>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

impl fmt::Debug for ScopedWorkerPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScopedWorkerPool")
            .field("workers", &self.threads.len())
            .finish()
    }
}

impl ScopedWorkerPool {
    fn new(num_workers: usize) -> BoltResult<Self> {
        let shared = Arc::new((
            Mutex::new(PoolState {
                next_job_id: 1,
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let mut threads: Vec<JoinHandle<()>> = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let worker_shared = Arc::clone(&shared);
            let handle = std::thread::Builder::new()
                .name(format!("bolt-morsel-{worker_idx}"))
                .spawn(move || {
                    let (lock, work_cv) = &*worker_shared;
                    let mut last_job_id = 0u64;
                    loop {
                        let next = {
                            let mut state = lock.lock();
                            loop {
                                if let Some((id, active)) = state
                                    .jobs
                                    .iter()
                                    .find(|(id, _)| (id.wrapping_sub(last_job_id) as i64) > 0)
                                    .map(|(id, a)| (*id, Arc::clone(a)))
                                {
                                    last_job_id = id;
                                    break Some(active);
                                }
                                if state.shutdown {
                                    break None;
                                }
                                work_cv.wait(&mut state);
                            }
                        };
                        let Some(active) = next else {
                            break;
                        };
                        if worker_idx < active.job.active_workers {
                            let _worker_guard = MorselWorkerGuard::enter();
                            (active.job.run)(active.job.ctx, worker_idx);
                            drop(_worker_guard);
                            let mut done = active.done_workers.lock();
                            *done += 1;
                            if *done == active.job.active_workers {
                                active.done_cv.notify_one();
                            }
                        }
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
                        "failed to spawn morsel worker thread {worker_idx}: {e}"
                    ))
                })?;
            threads.push(handle);
        }
        Ok(Self { shared, threads })
    }

    /// Dispatch `f(worker_idx)` across `active_workers` pool threads and wait until all finish.
    ///
    /// Non-reentrant: calling `execute` from inside a morsel worker thread panics.
    fn execute<F>(&self, active_workers: usize, f: &F)
    where
        F: Fn(usize) + Sync,
    {
        assert!(
            !IN_MORSEL_WORKER.get(),
            "re-entrant ScopedWorkerPool::execute call is not supported"
        );
        assert!(
            active_workers <= self.threads.len(),
            "active_workers ({active_workers}) exceeds worker pool size ({})",
            self.threads.len()
        );

        fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), worker_idx: usize) {
            // SAFETY: `ctx` is a valid `&F` alive until `execute` returns, and `execute`
            // blocks on `active.done_cv` until all `active_workers` finish.
            let func = unsafe { &*ctx.cast::<F>() };
            let _ = catch_unwind(AssertUnwindSafe(|| func(worker_idx)));
        }

        let active = Arc::new(ActiveJob {
            job: PoolJob {
                run: trampoline::<F>,
                ctx: std::ptr::from_ref(f).cast::<()>(),
                active_workers,
            },
            done_workers: Mutex::new(0),
            done_cv: Condvar::new(),
        });

        let (lock, work_cv) = &*self.shared;
        let job_id = {
            let mut state = lock.lock();
            let id = state.next_job_id;
            state.next_job_id = state.next_job_id.wrapping_add(1);
            state.jobs.push_back((id, Arc::clone(&active)));
            work_cv.notify_all();
            id
        };

        let mut done = active.done_workers.lock();
        while *done < active_workers {
            active.done_cv.wait(&mut done);
        }
        drop(done);

        let mut state = lock.lock();
        if let Some(pos) = state.jobs.iter().position(|(id, _)| *id == job_id) {
            state.jobs.remove(pos);
        }
    }
}

impl Drop for ScopedWorkerPool {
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

/// Work-stealing scheduler dispatching morsels across one persistent thread per GPU context.
///
/// Supports concurrent waves without a global serialization lock: each wave submits an
/// independent job so workers begin the next wave as soon as they finish their local morsels.
///
/// Non-reentrant: calling scheduler execution methods from inside a morsel worker closure
/// returns `Err(BoltError::InvalidArgument(_))` instead of deadlocking.
/// Do not block a worker thread waiting on another thread that calls the same scheduler.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "cuda-stub")]
/// # {
/// use bolt_core_spi::{DeviceContext, DeviceId, StreamPriority};
/// use bolt_multi_gpu::MorselScheduler;
///
/// let devs = vec![
///     DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
///     DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90"),
/// ];
/// let scheduler = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
/// let (sums, stats) = scheduler
///     .execute_ranges(10, 5, |_ctx, _stream, range| Ok(range.sum::<usize>()))
///     .unwrap();
/// assert_eq!(stats.total_morsels, 2);
/// assert_eq!(sums.into_iter().sum::<usize>(), 45);
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct MorselScheduler {
    devices: Vec<Arc<DeviceContext>>,
    streams: Arc<[CudaStream]>,
    stream_priority: StreamPriority,
    pool: Option<Arc<ScopedWorkerPool>>,
    inline_stream_lock: Arc<Mutex<()>>,
    victim_orders: Arc<[Vec<usize>]>,
}

fn build_victim_orders(
    devices: &[Arc<DeviceContext>],
    topology: Option<&TopologyMatrix>,
) -> Arc<[Vec<usize>]> {
    let n = devices.len();
    (0..n)
        .map(|thief| {
            let mut victims: Vec<usize> = (1..n).map(|off| (thief + off) % n).collect();
            if let Some(topo) = topology {
                let dst = devices[thief].device();
                victims.sort_by(|&a, &b| {
                    let rank = |victim: usize| match topo.edge(devices[victim].device(), dst) {
                        Some(edge) => (edge.kind.is_p2p(), edge.bandwidth_gbps),
                        None => (false, -1.0),
                    };
                    let (a_p2p, a_bw) = rank(a);
                    let (b_p2p, b_bw) = rank(b);
                    b_p2p
                        .cmp(&a_p2p)
                        .then_with(|| b_bw.total_cmp(&a_bw))
                        .then_with(|| ((a + n - thief) % n).cmp(&((b + n - thief) % n)))
                });
            }
            victims
        })
        .collect()
}

fn try_alloc_results<R>(device: u32, cap: usize) -> BoltResult<Vec<R>> {
    let mut results = Vec::new();
    results
        .try_reserve_exact(cap)
        .map_err(|_| BoltError::OutOfMemory {
            device,
            requested: cap.saturating_mul(std::mem::size_of::<R>()),
            available: 0,
        })?;
    Ok(results)
}

impl MorselScheduler {
    pub fn new(
        devices: Vec<Arc<DeviceContext>>,
        stream_priority: StreamPriority,
    ) -> BoltResult<Self> {
        Self::build(devices, stream_priority, None)
    }

    pub fn from_topology(
        topology: &TopologyMatrix,
        stream_priority: StreamPriority,
    ) -> BoltResult<Self> {
        Self::build(topology.devices().to_vec(), stream_priority, Some(topology))
    }

    fn build(
        devices: Vec<Arc<DeviceContext>>,
        stream_priority: StreamPriority,
        topology: Option<&TopologyMatrix>,
    ) -> BoltResult<Self> {
        if devices.is_empty() {
            return Err(BoltError::InvalidArgument(
                "morsel scheduler requires at least one device".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(devices.len());
        for d in &devices {
            if !seen.insert(d.device()) {
                return Err(BoltError::InvalidArgument(format!(
                    "duplicate DeviceContext in MorselScheduler for GPU {}",
                    d.device().0
                )));
            }
        }
        let streams: Arc<[CudaStream]> = devices
            .iter()
            .map(|d| d.create_stream(stream_priority))
            .collect();
        let victim_orders = build_victim_orders(&devices, topology);
        let pool = if devices.len() > 1 {
            Some(Arc::new(ScopedWorkerPool::new(devices.len())?))
        } else {
            None
        };
        Ok(Self {
            devices,
            streams,
            stream_priority,
            pool,
            inline_stream_lock: Arc::new(Mutex::new(())),
            victim_orders,
        })
    }

    pub fn num_workers(&self) -> usize {
        self.devices.len()
    }

    pub fn devices(&self) -> &[Arc<DeviceContext>] {
        &self.devices
    }

    pub fn stream_priority(&self) -> StreamPriority {
        self.stream_priority
    }

    /// Run single-GPU inline work on `streams[0]` under a dedicated mutex,
    /// guaranteeing `stream.synchronize()` completes before releasing the lock
    /// even on error or panic.
    fn with_inline_stream<R>(
        &self,
        f: impl FnOnce(&DeviceContext, &CudaStream) -> BoltResult<R>,
    ) -> BoltResult<R> {
        struct SyncOnDrop<'a> {
            stream: &'a CudaStream,
            armed: bool,
        }
        impl Drop for SyncOnDrop<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let _ = sync_worker_stream(self.stream, 0, true);
            }
        }
        let _guard = self.inline_stream_lock.lock();
        let _worker_guard = MorselWorkerGuard::enter();
        let stream = &self.streams[0];
        let mut sync_guard = SyncOnDrop {
            stream,
            armed: true,
        };
        let res = f(&self.devices[0], stream);
        sync_guard.armed = false;
        let sync_err = sync_worker_stream(stream, 0, res.is_err());
        match (res, sync_err) {
            (Err(e), _) => Err(e),
            (Ok(_), Some(e)) => Err(e),
            (Ok(v), None) => Ok(v),
        }
    }

    /// Execute index-range morsels `[start..end)` across GPU workers with lock-free
    /// dynamic work-sharing and zero input-row copying.
    ///
    /// Note: the returned `Vec<R>` order is non-deterministic (worker completion order),
    /// and [`MorselStats::stolen_count`] is `0` because ranges are claimed from a shared
    /// atomic cursor rather than stolen across per-worker deques.
    /// Non-reentrant: returns `Err(BoltError::InvalidArgument(_))` if called from a worker closure.
    pub fn execute_ranges<R, F>(
        &self,
        total_rows: usize,
        morsel_rows: usize,
        work: F,
    ) -> BoltResult<(Vec<R>, MorselStats)>
    where
        R: Send,
        F: Fn(&DeviceContext, &CudaStream, std::ops::Range<usize>) -> BoltResult<R> + Sync,
    {
        check_not_reentrant()?;
        if total_rows == 0 {
            return Ok((
                Vec::new(),
                MorselStats {
                    total_morsels: 0,
                    per_worker_executed: vec![0; self.devices.len()],
                    stolen_count: 0,
                },
            ));
        }
        let step = morsel_rows.max(1);
        let total_morsels = total_rows.div_ceil(step);
        let num_workers = self.devices.len();
        if self.pool.is_none() {
            let mut results = try_alloc_results(self.devices[0].device().0, total_morsels)?;
            let results = self.with_inline_stream(|ctx, stream| {
                let mut start = 0usize;
                while start < total_rows {
                    let end = start.saturating_add(step).min(total_rows);
                    results.push(work(ctx, stream, start..end)?);
                    start = end;
                }
                Ok(results)
            })?;
            return Ok((
                results,
                MorselStats {
                    total_morsels,
                    per_worker_executed: vec![total_morsels],
                    stolen_count: 0,
                },
            ));
        }

        let active_workers = num_workers.min(total_morsels);
        let next_morsel = AtomicUsize::new(0);
        let stolen = AtomicUsize::new(0);
        self.run_worker_pool(
            total_morsels,
            active_workers,
            &stolen,
            |_worker_idx| {
                let idx = next_morsel.fetch_add(1, Ordering::Relaxed);
                if idx >= total_morsels {
                    return None;
                }
                let start = idx * step;
                let end = start.saturating_add(step).min(total_rows);
                Some(start..end)
            },
            work,
        )
    }

    fn execute_items<Item, R, F>(
        &self,
        items: Vec<Item>,
        work: F,
    ) -> BoltResult<(Vec<R>, MorselStats)>
    where
        Item: Send,
        R: Send,
        F: Fn(&DeviceContext, &CudaStream, Item) -> BoltResult<R> + Sync,
    {
        check_not_reentrant()?;
        let num_workers = self.devices.len();
        let total_morsels = items.len();
        if total_morsels == 0 {
            return Ok((
                Vec::new(),
                MorselStats {
                    total_morsels: 0,
                    per_worker_executed: vec![0; num_workers],
                    stolen_count: 0,
                },
            ));
        }
        if self.pool.is_none() {
            let mut results = try_alloc_results(self.devices[0].device().0, total_morsels)?;
            let results = self.with_inline_stream(|ctx, stream| {
                for item in items {
                    results.push(work(ctx, stream, item)?);
                }
                Ok(results)
            })?;
            return Ok((
                results,
                MorselStats {
                    total_morsels,
                    per_worker_executed: vec![total_morsels],
                    stolen_count: 0,
                },
            ));
        }

        let active_workers = num_workers.min(total_morsels);
        let per_worker_cap = total_morsels.div_ceil(active_workers);
        let mut raw_queues: Vec<VecDeque<Item>> = (0..active_workers)
            .map(|_| VecDeque::with_capacity(per_worker_cap))
            .collect();
        for (idx, item) in items.into_iter().enumerate() {
            raw_queues[idx % active_workers].push_back(item);
        }
        let queues: Vec<Mutex<VecDeque<Item>>> = raw_queues.into_iter().map(Mutex::new).collect();
        let stolen = AtomicUsize::new(0);
        self.run_worker_pool(
            total_morsels,
            active_workers,
            &stolen,
            |worker_idx| {
                if let Some(m) = queues[worker_idx].lock().pop_front() {
                    return Some(m);
                }
                for &victim in &self.victim_orders[worker_idx] {
                    if victim >= active_workers {
                        continue;
                    }
                    if let Some(m) = queues[victim].lock().pop_back() {
                        stolen.fetch_add(1, Ordering::Relaxed);
                        return Some(m);
                    }
                }
                None
            },
            work,
        )
    }

    fn run_worker_pool<Item, R, P, F>(
        &self,
        total_morsels: usize,
        active_workers: usize,
        stolen: &AtomicUsize,
        pull: P,
        work: F,
    ) -> BoltResult<(Vec<R>, MorselStats)>
    where
        R: Send,
        P: Fn(usize) -> Option<Item> + Sync,
        F: Fn(&DeviceContext, &CudaStream, Item) -> BoltResult<R> + Sync,
    {
        let num_workers = self.devices.len();
        let executed: Vec<AtomicUsize> = (0..num_workers).map(|_| AtomicUsize::new(0)).collect();
        let abort = AtomicBool::new(false);
        let results: Mutex<Vec<R>> = Mutex::new(try_alloc_results(
            self.devices[0].device().0,
            total_morsels,
        )?);
        let first_err: Mutex<Option<BoltError>> = Mutex::new(None);
        let record_err = |err: BoltError| {
            abort.store(true, Ordering::Release);
            let mut guard = first_err.lock();
            if guard.is_none() {
                *guard = Some(err);
            }
        };

        let run_worker = |worker_idx: usize| {
            let ctx = &self.devices[worker_idx];
            let stream = &self.streams[worker_idx];
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                struct PanicAbortGuard<'a> {
                    abort: &'a AtomicBool,
                    armed: bool,
                }
                impl Drop for PanicAbortGuard<'_> {
                    fn drop(&mut self) {
                        if self.armed {
                            self.abort.store(true, Ordering::Release);
                        }
                    }
                }

                let mut panic_guard = PanicAbortGuard {
                    abort: &abort,
                    armed: true,
                };
                let mut local_results = Vec::new();
                let mut local_executed = 0usize;
                let mut had_err = false;
                loop {
                    if abort.load(Ordering::Acquire) {
                        break;
                    }
                    let Some(item) = pull(worker_idx) else {
                        break;
                    };
                    match work(ctx, stream, item) {
                        Ok(val) => {
                            local_executed += 1;
                            local_results.push(val);
                        }
                        Err(err) => {
                            record_err(err);
                            had_err = true;
                            break;
                        }
                    }
                }
                executed[worker_idx].store(local_executed, Ordering::Relaxed);
                panic_guard.armed = false;
                (local_results, had_err)
            }));

            let (local_results, self_failed) = match outcome {
                Ok((local_results, had_err)) => (local_results, had_err),
                Err(_) => {
                    // Record failure before stream sync so a panicking synchronize_stream
                    // cannot leave `first_err` empty and swallow the worker panic.
                    record_err(BoltError::Internal("morsel worker thread panicked".into()));
                    (Vec::new(), true)
                }
            };

            // Catch stream sync panics separately so each worker syncs exactly once
            // and cannot mask an earlier work/pull error or panic.
            if let Some(sync_err) = sync_worker_stream(stream, worker_idx, self_failed) {
                record_err(sync_err);
            }

            if !self_failed && !local_results.is_empty() && !abort.load(Ordering::Acquire) {
                results.lock().extend(local_results);
            }
        };

        self.pool
            .as_ref()
            .expect("multi-device scheduler initializes worker pool")
            .execute(active_workers, &run_worker);

        if let Some(err) = first_err.into_inner() {
            return Err(err);
        }
        let per_worker_executed: Vec<usize> =
            executed.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        let stolen_count = stolen.load(Ordering::Relaxed);
        debug!(total_morsels, stolen_count, "morsel wave complete");
        Ok((
            results.into_inner(),
            MorselStats {
                total_morsels,
                per_worker_executed,
                stolen_count,
            },
        ))
    }

    /// Execute one closure invocation per worker on the persistent pool (inline for 1 GPU).
    pub(crate) fn run_per_worker<R, F>(&self, work: F) -> BoltResult<Vec<R>>
    where
        R: Send,
        F: Fn(usize, &DeviceContext, &CudaStream) -> BoltResult<R> + Sync,
    {
        let abort = AtomicBool::new(false);
        self.run_per_worker_abortable_limited(self.devices.len(), &abort, work)
    }

    /// Execute one closure invocation per active worker up to `max_workers` on the persistent pool.
    pub(crate) fn run_per_worker_limited<R, F>(
        &self,
        max_workers: usize,
        work: F,
    ) -> BoltResult<Vec<R>>
    where
        R: Send,
        F: Fn(usize, &DeviceContext, &CudaStream) -> BoltResult<R> + Sync,
    {
        let abort = AtomicBool::new(false);
        self.run_per_worker_abortable_limited(max_workers, &abort, work)
    }

    /// Execute one closure invocation per worker, setting `abort` as soon as any worker fails.
    pub(crate) fn run_per_worker_abortable<R, F>(
        &self,
        abort: &AtomicBool,
        work: F,
    ) -> BoltResult<Vec<R>>
    where
        R: Send,
        F: Fn(usize, &DeviceContext, &CudaStream) -> BoltResult<R> + Sync,
    {
        self.run_per_worker_abortable_limited(self.devices.len(), abort, work)
    }

    /// Execute one closure invocation per active worker up to `max_workers`, setting `abort`
    /// as soon as any worker fails. Idle workers beyond `active_workers` are not woken or synced.
    pub(crate) fn run_per_worker_abortable_limited<R, F>(
        &self,
        max_workers: usize,
        abort: &AtomicBool,
        work: F,
    ) -> BoltResult<Vec<R>>
    where
        R: Send,
        F: Fn(usize, &DeviceContext, &CudaStream) -> BoltResult<R> + Sync,
    {
        check_not_reentrant()?;
        let active_workers = self.devices.len().min(max_workers);
        if active_workers == 0 {
            return Ok(Vec::new());
        }
        if self.pool.is_none() {
            let res = self.with_inline_stream(|ctx, stream| work(0, ctx, stream));
            if res.is_err() {
                abort.store(true, Ordering::Release);
            }
            return Ok(vec![res?]);
        }

        let slots: Vec<Mutex<Option<BoltResult<R>>>> =
            (0..active_workers).map(|_| Mutex::new(None)).collect();
        let run_worker = |worker_idx: usize| {
            let ctx = &self.devices[worker_idx];
            let stream = &self.streams[worker_idx];
            let work_outcome = catch_unwind(AssertUnwindSafe(|| work(worker_idx, ctx, stream)));
            let mut slot = match work_outcome {
                Ok(res) => res,
                Err(_) => Err(BoltError::Internal("morsel worker thread panicked".into())),
            };
            if slot.is_err() {
                abort.store(true, Ordering::Release);
            }
            // Catch stream sync panics separately so they cannot mask the work outcome.
            if let Some(sync_err) = sync_worker_stream(stream, worker_idx, slot.is_err()) {
                abort.store(true, Ordering::Release);
                slot = Err(sync_err);
            }
            *slots[worker_idx].lock() = Some(slot);
        };

        self.pool
            .as_ref()
            .expect("multi-device scheduler initializes worker pool")
            .execute(active_workers, &run_worker);

        let mut out = Vec::with_capacity(active_workers);
        for slot in slots {
            match slot.into_inner() {
                Some(Ok(v)) => out.push(v),
                Some(Err(e)) => return Err(e),
                None => {
                    return Err(BoltError::Internal(
                        "morsel worker did not produce a result".into(),
                    ))
                }
            }
        }
        Ok(out)
    }

    /// Execute one pure host-CPU closure per worker on the persistent pool without
    /// touching or synchronizing any CUDA stream (inline for 1 worker).
    pub(crate) fn run_host_per_worker<R, F>(&self, work: F) -> BoltResult<Vec<R>>
    where
        R: Send,
        F: Fn(usize) -> BoltResult<R> + Sync,
    {
        check_not_reentrant()?;
        let num_workers = self.devices.len();
        if self.pool.is_none() {
            let _worker_guard = MorselWorkerGuard::enter();
            return Ok(vec![work(0)?]);
        }

        let slots: Vec<Mutex<Option<BoltResult<R>>>> =
            (0..num_workers).map(|_| Mutex::new(None)).collect();
        let run_worker = |worker_idx: usize| {
            let slot = match catch_unwind(AssertUnwindSafe(|| work(worker_idx))) {
                Ok(res) => res,
                Err(_) => Err(BoltError::Internal("morsel worker thread panicked".into())),
            };
            *slots[worker_idx].lock() = Some(slot);
        };

        self.pool
            .as_ref()
            .expect("multi-device scheduler initializes worker pool")
            .execute(num_workers, &run_worker);

        let mut out = Vec::with_capacity(num_workers);
        for slot in slots {
            match slot.into_inner() {
                Some(Ok(v)) => out.push(v),
                Some(Err(e)) => return Err(e),
                None => {
                    return Err(BoltError::Internal(
                        "morsel worker did not produce a result".into(),
                    ))
                }
            }
        }
        Ok(out)
    }

    /// Execute `morsels` across all GPU workers with work-stealing on idle queues.
    ///
    /// Note: the returned `Vec<R>` order is non-deterministic (work-stealing completion order).
    /// Non-reentrant: returns `Err(BoltError::InvalidArgument(_))` if called from a worker closure.
    pub fn execute<T, R, F>(
        &self,
        morsels: Vec<Morsel<T>>,
        work: F,
    ) -> BoltResult<(Vec<R>, MorselStats)>
    where
        T: Send,
        R: Send,
        F: Fn(&DeviceContext, &CudaStream, Morsel<T>) -> BoltResult<R> + Sync,
    {
        self.execute_items(morsels, work)
    }
}

fn sync_worker_stream(
    stream: &CudaStream,
    worker_idx: usize,
    already_failed: bool,
) -> Option<BoltError> {
    match catch_unwind(AssertUnwindSafe(|| stream.synchronize())) {
        Ok(Ok(())) => None,
        Ok(Err(err)) => {
            if already_failed {
                warn!(error = %err, worker_idx, "morsel worker stream synchronize failed after error");
                None
            } else {
                Some(err)
            }
        }
        Err(_) => {
            if already_failed {
                warn!(
                    worker_idx,
                    "morsel worker stream synchronize panicked after error"
                );
                None
            } else {
                Some(BoltError::Internal(
                    "morsel worker stream synchronize panicked".into(),
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bolt_core_spi::DeviceId;

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn single_gpu_inline_paths_serialize_stream0_across_clones() {
        let dev = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
        let sched = MorselScheduler::new(vec![dev], StreamPriority::Normal).unwrap();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_conc = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for t in 0..6usize {
            let s = sched.clone();
            let active = Arc::clone(&in_flight);
            let peak = Arc::clone(&max_conc);
            handles.push(std::thread::spawn(move || {
                for iter in 0..12usize {
                    let enter_leave = || {
                        let cur = active.fetch_add(1, Ordering::AcqRel) + 1;
                        peak.fetch_max(cur, Ordering::AcqRel);
                        std::thread::yield_now();
                        active.fetch_sub(1, Ordering::AcqRel);
                    };
                    match (t + iter) % 3 {
                        0 => {
                            s.execute_ranges(4, 2, |_, _, r| {
                                enter_leave();
                                Ok(r.len())
                            })
                            .unwrap();
                        }
                        1 => {
                            let ms = partition_into_morsels(&[1i64, 2, 3], 2);
                            s.execute(ms, |_, _, m| {
                                enter_leave();
                                Ok(m.len())
                            })
                            .unwrap();
                        }
                        _ => {
                            s.run_per_worker(|_, _, _| {
                                enter_leave();
                                Ok(1usize)
                            })
                            .unwrap();
                        }
                    }
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            max_conc.load(Ordering::Acquire),
            1,
            "single-GPU inline paths must never run concurrently on streams[0]"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn reentrant_morsel_calls_fail_cleanly_instead_of_deadlocking() {
        // Multi-GPU worker pool path.
        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90"),
        ];
        let multi = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
        let err = multi
            .execute_ranges(4, 2, |_, _, _| {
                multi.execute_ranges(2, 1, |_, _, r| Ok(r.len()))
            })
            .unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(ref msg) if msg.contains("re-entrant")),
            "expected re-entrant InvalidArgument, got {err:?}"
        );

        let err_exec = multi
            .execute(partition_into_morsels(&[1i64, 2], 1), |_, _, _| {
                multi.execute(partition_into_morsels(&[3i64], 1), |_, _, m| Ok(m.len()))
            })
            .unwrap_err();
        assert!(matches!(err_exec, BoltError::InvalidArgument(_)));

        let err_per_worker = multi
            .run_per_worker(|_, _, _| multi.run_per_worker(|_, _, _| Ok(1usize)))
            .unwrap_err();
        assert!(matches!(err_per_worker, BoltError::InvalidArgument(_)));

        // Guard must reset cleanly after re-entrant errors so subsequent calls succeed.
        let (ok_vals, _) = multi.execute_ranges(4, 2, |_, _, r| Ok(r.len())).unwrap();
        assert_eq!(ok_vals.into_iter().sum::<usize>(), 4);

        // Single-GPU inline path must also fail cleanly instead of deadlocking on inline_stream_lock.
        let single = MorselScheduler::new(
            vec![DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90")],
            StreamPriority::Normal,
        )
        .unwrap();
        let err_single = single
            .execute_ranges(2, 1, |_, _, _| {
                single.execute_ranges(1, 1, |_, _, r| Ok(r.len()))
            })
            .unwrap_err();
        assert!(matches!(err_single, BoltError::InvalidArgument(_)));
        let (ok_single, _) = single.execute_ranges(2, 1, |_, _, r| Ok(r.len())).unwrap();
        assert_eq!(ok_single.into_iter().sum::<usize>(), 2);

        // Direct ScopedWorkerPool::execute re-entrancy panics clearly instead of deadlocking.
        let pool = ScopedWorkerPool::new(2).unwrap();
        let panicked = AtomicBool::new(false);
        pool.execute(1, &|_| {
            let res = catch_unwind(AssertUnwindSafe(|| pool.execute(1, &|_| {})));
            if res.is_err() {
                panicked.store(true, Ordering::Release);
            }
        });
        assert!(panicked.load(Ordering::Acquire));
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn worker_panic_is_reported_even_if_recovery_stream_sync_panics() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct PanicOnSyncBackend;

        impl DeviceBackend for PanicOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                panic!("simulated synchronize_stream panic during recovery");
            }
        }

        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::with_backend(
                DeviceId(1),
                1024 * 1024,
                "sm_90",
                Arc::new(PanicOnSyncBackend),
            ),
        ];
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
        let err = sched
            .execute_ranges(4, 1, |ctx, _stream, _range| {
                if ctx.device() == DeviceId(1) {
                    panic!("initial worker panic");
                }
                Ok(1usize)
            })
            .unwrap_err();
        assert!(
            matches!(err, BoltError::Internal(ref msg) if msg.contains("panicked")),
            "expected panicked worker error even when synchronize_stream panics, got {err:?}"
        );

        let err_per_worker = sched
            .run_per_worker(|worker_idx, _ctx, _stream| {
                if worker_idx == 1 {
                    panic!("initial run_per_worker panic");
                }
                Ok(1usize)
            })
            .unwrap_err();
        assert!(
            matches!(err_per_worker, BoltError::Internal(ref msg) if msg.contains("panicked")),
            "expected panicked worker error from run_per_worker even when synchronize_stream panics, got {err_per_worker:?}"
        );
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn run_per_worker_preserves_work_error_when_stream_sync_panics() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct PanicOnSyncBackend;

        impl DeviceBackend for PanicOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                panic!("simulated synchronize_stream panic after work error");
            }
        }

        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::with_backend(
                DeviceId(1),
                1024 * 1024,
                "sm_90",
                Arc::new(PanicOnSyncBackend),
            ),
        ];
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();

        let err = sched
            .run_per_worker(|worker_idx, _ctx, _stream| {
                if worker_idx == 1 {
                    return Err(BoltError::InvalidArgument("work boom".into()));
                }
                Ok(1usize)
            })
            .unwrap_err();
        assert!(
            matches!(err, BoltError::InvalidArgument(ref msg) if msg == "work boom"),
            "expected work error to take precedence over stream sync panic, got {err:?}"
        );

        let err_sync_only = sched
            .run_per_worker(|_worker_idx, _ctx, _stream| Ok(1usize))
            .unwrap_err();
        assert!(
            matches!(err_sync_only, BoltError::Internal(ref msg) if msg.contains("synchronize panicked")),
            "expected sync panic error when work succeeds, got {err_sync_only:?}"
        );
    }

    #[derive(Debug)]
    struct NoopBackend;

    impl bolt_core_spi::DeviceBackend for NoopBackend {
        fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
            Ok(0)
        }

        fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

        fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
            Ok(())
        }

        fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
            Ok(())
        }
    }

    #[test]
    fn morsel_scheduler_rejects_duplicate_physical_device() {
        let devs = vec![
            DeviceContext::new(DeviceId(0), 4096, "sm_90"),
            DeviceContext::new(DeviceId(0), 4096, "sm_90"),
        ];
        assert!(matches!(
            MorselScheduler::new(devs, StreamPriority::Normal),
            Err(BoltError::InvalidArgument(_))
        ));
    }

    #[test]
    fn run_per_worker_abortable_sets_abort_for_siblings_on_error() {
        for failing_worker in [0usize, 1] {
            let devs = vec![
                DeviceContext::with_backend(
                    DeviceId(0),
                    1024 * 1024,
                    "sm_90",
                    Arc::new(NoopBackend),
                ),
                DeviceContext::with_backend(
                    DeviceId(1),
                    1024 * 1024,
                    "sm_90",
                    Arc::new(NoopBackend),
                ),
            ];
            let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();
            let abort = AtomicBool::new(false);
            let sibling_saw_abort = AtomicBool::new(false);

            let err = sched
                .run_per_worker_abortable(&abort, |worker_idx, _ctx, _stream| {
                    if worker_idx == failing_worker {
                        return Err(BoltError::InvalidArgument("abort trigger".into()));
                    }
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
                    while std::time::Instant::now() < deadline {
                        if abort.load(Ordering::Acquire) {
                            sibling_saw_abort.store(true, Ordering::Release);
                            break;
                        }
                        std::thread::yield_now();
                    }
                    Ok(1usize)
                })
                .unwrap_err();
            assert!(matches!(err, BoltError::InvalidArgument(ref msg) if msg == "abort trigger"));
            assert!(
                sibling_saw_abort.load(Ordering::Acquire),
                "sibling worker should observe abort flag after worker {failing_worker} returns Err"
            );
        }
    }

    #[test]
    fn single_gpu_inline_paths_propagate_stream_sync_error() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct FailOnSyncBackend;

        impl DeviceBackend for FailOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                Err(BoltError::Internal("inline sync boom".into()))
            }
        }

        let dev = DeviceContext::with_backend(
            DeviceId(0),
            1024 * 1024,
            "sm_90",
            Arc::new(FailOnSyncBackend),
        );
        let sched = MorselScheduler::new(vec![dev], StreamPriority::Normal).unwrap();

        let err_ranges = sched
            .execute_ranges(4, 2, |_ctx, _stream, r| Ok(r.len()))
            .unwrap_err();
        assert!(
            matches!(err_ranges, BoltError::Internal(ref msg) if msg == "inline sync boom"),
            "expected sync error from execute_ranges, got {err_ranges:?}"
        );

        let err_exec = sched
            .execute(partition_into_morsels(&[1i64, 2], 1), |_ctx, _stream, m| {
                Ok(m.len())
            })
            .unwrap_err();
        assert!(
            matches!(err_exec, BoltError::Internal(ref msg) if msg == "inline sync boom"),
            "expected sync error from execute, got {err_exec:?}"
        );

        let err_per_worker = sched.run_per_worker(|_, _, _| Ok(1usize)).unwrap_err();
        assert!(
            matches!(err_per_worker, BoltError::Internal(ref msg) if msg == "inline sync boom"),
            "expected sync error from run_per_worker, got {err_per_worker:?}"
        );

        // Work error takes precedence over stream sync error.
        let err_work = sched
            .execute_ranges(2, 2, |_ctx, _stream, _r| {
                Err::<usize, _>(BoltError::InvalidArgument("work boom".into()))
            })
            .unwrap_err();
        assert!(matches!(err_work, BoltError::InvalidArgument(ref msg) if msg == "work boom"));
    }

    #[cfg(feature = "cuda-stub")]
    #[test]
    fn run_worker_pool_calls_synchronize_stream_once_when_sync_panics() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct CountingPanicSyncBackend {
            sync_calls: AtomicUsize,
        }

        impl DeviceBackend for CountingPanicSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                self.sync_calls.fetch_add(1, Ordering::AcqRel);
                panic!("simulated synchronize_stream panic");
            }
        }

        let backend = Arc::new(CountingPanicSyncBackend {
            sync_calls: AtomicUsize::new(0),
        });
        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::with_backend(
                DeviceId(1),
                1024 * 1024,
                "sm_90",
                Arc::clone(&backend) as _,
            ),
        ];
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();

        let err = sched
            .execute_ranges(4, 2, |_ctx, _stream, _range| Ok(1usize))
            .unwrap_err();
        assert!(
            matches!(err, BoltError::Internal(ref msg) if msg.contains("panicked")),
            "expected panic error from worker pool, got {err:?}"
        );
        assert_eq!(
            backend.sync_calls.load(Ordering::Acquire),
            1,
            "synchronize_stream must be called once, not twice"
        );

        // Also confirm work error is preserved and synchronize_stream is still called once.
        // Use a deterministic per-worker pull so worker 0 cannot steal worker 1's item.
        backend.sync_calls.store(0, Ordering::Release);
        let pulled = [AtomicBool::new(false), AtomicBool::new(false)];
        let stolen = AtomicUsize::new(0);
        let err_work = sched
            .run_worker_pool(
                2,
                2,
                &stolen,
                |worker_idx| (!pulled[worker_idx].swap(true, Ordering::AcqRel)).then_some(()),
                |ctx, _stream, ()| {
                    if ctx.device() == DeviceId(1) {
                        return Err(BoltError::InvalidArgument("work error".into()));
                    }
                    Ok(1usize)
                },
            )
            .unwrap_err();
        assert!(
            matches!(err_work, BoltError::InvalidArgument(ref msg) if msg == "work error"),
            "expected work error to take precedence over sync panic, got {err_work:?}"
        );
        assert_eq!(backend.sync_calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn single_gpu_execute_ranges_returns_oom_on_results_capacity_overflow() {
        let dev = DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90");
        let sched = MorselScheduler::new(vec![dev], StreamPriority::Normal).unwrap();

        let err = sched
            .execute_ranges(usize::MAX, 1, |_ctx, _stream, _r| Ok(0u64))
            .unwrap_err();
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: usize::MAX,
                    available: 0
                }
            ),
            "expected OutOfMemory on single-GPU results capacity overflow, got {err:?}"
        );
    }

    #[test]
    fn single_gpu_inline_preserves_errors_and_avoids_abort_on_sync_panic() {
        use bolt_core_spi::DeviceBackend;

        #[derive(Debug)]
        struct PanicOnSyncBackend;

        impl DeviceBackend for PanicOnSyncBackend {
            fn alloc(&self, _device: DeviceId, _bytes: usize) -> BoltResult<u64> {
                Ok(0)
            }

            fn free(&self, _device: DeviceId, _handle: u64, _bytes: usize) {}

            fn enable_peer_access(&self, _src: DeviceId, _dst: DeviceId) -> BoltResult<()> {
                Ok(())
            }

            fn synchronize_stream(&self, _device: DeviceId, _stream_id: u64) -> BoltResult<()> {
                panic!("simulated inline synchronize_stream panic");
            }
        }

        let dev = DeviceContext::with_backend(
            DeviceId(0),
            1024 * 1024,
            "sm_90",
            Arc::new(PanicOnSyncBackend),
        );
        let sched = MorselScheduler::new(vec![dev], StreamPriority::Normal).unwrap();

        // Work error is preserved even when stream.synchronize() panics.
        let err_work = sched
            .execute_ranges(2, 2, |_ctx, _stream, _r| {
                Err::<usize, _>(BoltError::InvalidArgument("inline work boom".into()))
            })
            .unwrap_err();
        assert!(
            matches!(err_work, BoltError::InvalidArgument(ref msg) if msg == "inline work boom")
        );

        // Sync panic after Ok work returns Internal error instead of panicking.
        let err_sync = sched.run_per_worker(|_, _, _| Ok(1usize)).unwrap_err();
        assert!(
            matches!(err_sync, BoltError::Internal(ref msg) if msg.contains("synchronize panicked")),
            "expected sync panic error, got {err_sync:?}"
        );

        // Work panic + sync panic in SyncOnDrop must unwind cleanly instead of aborting.
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = sched.run_per_worker(|_, _, _| -> BoltResult<()> {
                panic!("inline work panic");
            });
        }));
        assert!(panicked.is_err());
    }

    #[test]
    fn run_worker_pool_returns_oom_on_results_capacity_overflow() {
        let devs = vec![
            DeviceContext::new(DeviceId(0), 1024 * 1024, "sm_90"),
            DeviceContext::new(DeviceId(1), 1024 * 1024, "sm_90"),
        ];
        let sched = MorselScheduler::new(devs, StreamPriority::Normal).unwrap();

        let err = sched
            .execute_ranges(usize::MAX, 1, |_ctx, _stream, _r| Ok(0u64))
            .unwrap_err();
        assert!(
            matches!(
                err,
                BoltError::OutOfMemory {
                    device: 0,
                    requested: usize::MAX,
                    available: 0
                }
            ),
            "expected OutOfMemory on results capacity overflow, got {err:?}"
        );
    }
}
