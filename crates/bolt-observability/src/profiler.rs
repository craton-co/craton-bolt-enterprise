// SPDX-License-Identifier: BUSL-1.1

//! Per-query PTX compilation, kernel launch, and CUPTI activity profiler with
//! collapsed-stack, Speedscope JSON, SVG flamegraph, and EXPLAIN JSON exporters.

use std::collections::{HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bolt_core_spi::{BoltError, BoltResult, KernelProfilerSpi, QueryId};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use tracing::trace;

use crate::metrics::{otlp_kv, unix_nanos_now, OtlpKv};
use crate::BoundedLruMap;

/// Upper bounds preventing unbounded memory growth in long-running deployments.
const MAX_COMPILE_RECORDS: usize = 16_384;
const MAX_TRACKED_QUERIES: usize = 4_096;
const MAX_EVENTS_PER_QUERY: usize = 16_384;
const MAX_EVENT_NAME_BYTES: usize = 256;
const MIN_SVG_FRAME_WIDTH: f64 = 0.01;

fn cap_event_name(mut name: String) -> String {
    let end = crate::floor_char_boundary(&name, MAX_EVENT_NAME_BYTES);
    name.truncate(end);
    if name.capacity() > name.len().saturating_mul(2).max(MAX_EVENT_NAME_BYTES) {
        name.shrink_to_fit();
    }
    name
}

/// Activity category mirroring NVIDIA CUPTI activity records.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CuptiActivityKind {
    Kernel,
    Memcpy,
}

/// Recorded CUPTI kernel or memory-copy activity attached to a query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CuptiActivityRecord {
    pub kind: CuptiActivityKind,
    pub name: String,
    pub duration_ns: u64,
    pub bytes: Option<usize>,
}

/// Recorded PTX compilation event received from `KernelProfilerSpi`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PtxCompileRecord {
    pub spec_hash: u64,
    pub ptx_bytes: usize,
    pub compile_ns: u64,
    pub cache_hit: bool,
}

/// Recorded GPU kernel launch event attached to a query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelLaunchRecord {
    pub query_id: QueryId,
    pub spec_hash: u64,
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    pub elapsed_ns: u64,
}

/// Named query execution phase (e.g., `SQL Parse`, `CBO Plan`, `PTX Codegen`, `UCX RDMA Shuffle`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseRecord {
    pub name: String,
    pub duration_ns: u64,
}

/// Aggregated execution profile for a single query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryProfile {
    pub query_id: QueryId,
    pub total_ns: u64,
    pub compile_hits: u64,
    pub compile_misses: u64,
    pub launches: Vec<KernelLaunchRecord>,
    pub phases: Vec<PhaseRecord>,
}

#[derive(Debug, Default)]
struct QueryState {
    compile_hits: u64,
    compile_misses: u64,
    launches: VecDeque<KernelLaunchRecord>,
    phases: VecDeque<PhaseRecord>,
    /// Standalone CUPTI activities (e.g., `Memcpy`), kept separate from `launches` so
    /// high launch volume never evicts them from `total_ns()` or exports.
    standalone_activities: VecDeque<CuptiActivityRecord>,
    /// Wall-clock time of the last recorded event, which anchors exported OTLP spans.
    last_event_unix_ns: u64,
}

impl QueryState {
    fn push_launch(&mut self, rec: KernelLaunchRecord) -> bool {
        let evicted = if self.launches.len() >= MAX_EVENTS_PER_QUERY {
            self.launches.pop_front();
            true
        } else {
            false
        };
        self.launches.push_back(rec);
        evicted
    }

    fn push_phase(&mut self, rec: PhaseRecord) -> bool {
        let evicted = if self.phases.len() >= MAX_EVENTS_PER_QUERY {
            self.phases.pop_front();
            true
        } else {
            false
        };
        self.phases.push_back(rec);
        evicted
    }

    fn push_standalone_activity(&mut self, rec: CuptiActivityRecord) -> bool {
        let evicted = if self.standalone_activities.len() >= MAX_EVENTS_PER_QUERY {
            self.standalone_activities.pop_front();
            true
        } else {
            false
        };
        self.standalone_activities.push_back(rec);
        evicted
    }

    fn merged_activities(&self) -> Vec<CuptiActivityRecord> {
        let mut out = Vec::with_capacity(self.launches.len() + self.standalone_activities.len());
        out.extend(self.launches.iter().map(|l| CuptiActivityRecord {
            kind: CuptiActivityKind::Kernel,
            name: format!("kernel:0x{:016x}", l.spec_hash),
            duration_ns: l.elapsed_ns,
            bytes: None,
        }));
        out.extend(self.standalone_activities.iter().cloned());
        out
    }

    fn total_ns(&self) -> u64 {
        let phase_ns = self
            .phases
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.duration_ns));
        let launch_ns = self
            .launches
            .iter()
            .fold(0u64, |acc, l| acc.saturating_add(l.elapsed_ns));
        let activity_ns = self
            .standalone_activities
            .iter()
            .fold(0u64, |acc, a| acc.saturating_add(a.duration_ns));
        phase_ns
            .saturating_add(launch_ns)
            .saturating_add(activity_ns)
    }
}

#[derive(Debug, Default)]
struct CompileState {
    compiles: VecDeque<PtxCompileRecord>,
    /// Pending SPI compiles (`(query_id, spec_hash) -> (hits, misses)`) awaiting `on_kernel_launched`.
    pending_spi_compiles: BoundedLruMap<(Option<QueryId>, u64), (u64, u64), MAX_COMPILE_RECORDS>,
    dropped_compiles: u64,
}

impl CompileState {
    fn push_compile(&mut self, rec: PtxCompileRecord) {
        if self.compiles.len() >= MAX_COMPILE_RECORDS {
            self.compiles.pop_front();
            self.dropped_compiles = self.dropped_compiles.saturating_add(1);
        }
        self.compiles.push_back(rec);
    }

    fn record_spi_compile(
        &mut self,
        query_id: Option<QueryId>,
        spec_hash: u64,
        ptx_bytes: usize,
        compile_ns: u64,
        cache_hit: bool,
    ) {
        self.push_compile(PtxCompileRecord {
            spec_hash,
            ptx_bytes,
            compile_ns,
            cache_hit,
        });
        let entry = self
            .pending_spi_compiles
            .get_or_insert_default((query_id, spec_hash));
        if cache_hit {
            entry.0 = entry.0.saturating_add(1);
        } else {
            entry.1 = entry.1.saturating_add(1);
        }
    }

    fn drain_pending_for_query(&mut self, query_id: QueryId) -> bool {
        let stale_keys: Vec<(Option<QueryId>, u64)> = self
            .pending_spi_compiles
            .range((Some(query_id), 0)..=(Some(query_id), u64::MAX))
            .map(|(k, _)| *k)
            .collect();
        let removed_pending = !stale_keys.is_empty();
        for key in stale_keys {
            self.pending_spi_compiles.remove(&key);
        }
        removed_pending
    }
}

/// Thread-safe profiler sink implementing [`KernelProfilerSpi`].
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{KernelProfilerSpi, QueryId};
/// use bolt_observability::EnterpriseProfiler;
///
/// let profiler = EnterpriseProfiler::new();
/// let qid = QueryId(7);
/// profiler.record_phase(qid, "CBO Plan", 50_000);
/// profiler.on_kernel_launched(qid, 0xABCD, (4, 1, 1), (128, 1, 1), 150_000);
///
/// let profile = profiler.query_profile(qid).expect("profile exists");
/// assert_eq!(profile.total_ns, 200_000);
/// assert!(profiler.export_collapsed_stacks(qid).contains("query_7;CBO Plan 50000"));
/// ```
#[derive(Debug, Default)]
pub struct EnterpriseProfiler {
    compiles: Mutex<CompileState>,
    queries: Mutex<BoundedLruMap<QueryId, Arc<Mutex<QueryState>>, MAX_TRACKED_QUERIES>>,
    dropped_events: AtomicU64,
}

impl EnterpriseProfiler {
    pub fn new() -> Self {
        Self::default()
    }

    fn acquire_query(&self, query_id: QueryId) -> Arc<Mutex<QueryState>> {
        let (handle, evicted_qid) = {
            let mut guard = self.queries.lock();
            let (slot, evicted) = guard.get_or_insert_default_with_evicted(query_id);
            (Arc::clone(slot), evicted)
        };
        if let Some(qid) = evicted_qid {
            self.compiles.lock().drain_pending_for_query(qid);
        }
        handle
    }

    /// Total number of records evicted due to capacity limits across tracked queries,
    /// pending SPI compile entries, global compile records, and per-query event rings.
    pub fn evicted_records_count(&self) -> u64 {
        let (pending_evicted, dropped_compiles) = {
            let guard = self.compiles.lock();
            (
                guard.pending_spi_compiles.evicted_count(),
                guard.dropped_compiles,
            )
        };
        let query_evicted = self.queries.lock().evicted_count();
        query_evicted
            .saturating_add(pending_evicted)
            .saturating_add(dropped_compiles)
            .saturating_add(self.dropped_events.load(Ordering::Relaxed))
    }

    /// Evict a completed query's profile data and any unconsumed query-scoped
    /// `pending_spi_compiles` entries to bound memory usage and prevent stale attribution
    /// if the `QueryId` is reused.
    pub fn evict_query(&self, query_id: QueryId) -> bool {
        let removed_query = self.queries.lock().remove(&query_id).is_some();
        let removed_pending = self.compiles.lock().drain_pending_for_query(query_id);
        removed_query || removed_pending
    }

    /// Record a query-scoped execution phase (e.g., `SQL Parse`, `CBO Plan`, `GDS/H2D DMA`).
    pub fn record_phase(&self, query_id: QueryId, name: impl Into<String>, duration_ns: u64) {
        let capped = cap_event_name(name.into());
        let handle = self.acquire_query(query_id);
        let evicted = {
            let mut state = handle.lock();
            state.last_event_unix_ns = unix_nanos_now();
            state.push_phase(PhaseRecord {
                name: capped,
                duration_ns,
            })
        };
        if evicted {
            self.dropped_events.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a PTX cache hit or miss attributed to a specific query.
    pub fn record_query_compile(
        &self,
        query_id: QueryId,
        spec_hash: u64,
        ptx_bytes: usize,
        compile_ns: u64,
        cache_hit: bool,
    ) {
        self.compiles.lock().push_compile(PtxCompileRecord {
            spec_hash,
            ptx_bytes,
            compile_ns,
            cache_hit,
        });
        let handle = self.acquire_query(query_id);
        let mut state = handle.lock();
        state.last_event_unix_ns = unix_nanos_now();
        if cache_hit {
            state.compile_hits = state.compile_hits.saturating_add(1);
        } else {
            state.compile_misses = state.compile_misses.saturating_add(1);
        }
    }

    /// Record a CUPTI activity (`Kernel` or `Memcpy`) associated with a query.
    pub fn record_cupti_activity(
        &self,
        query_id: QueryId,
        kind: CuptiActivityKind,
        name: impl Into<String>,
        duration_ns: u64,
        bytes: Option<usize>,
    ) {
        let capped = cap_event_name(name.into());
        let handle = self.acquire_query(query_id);
        let evicted = {
            let mut state = handle.lock();
            state.last_event_unix_ns = unix_nanos_now();
            state.push_standalone_activity(CuptiActivityRecord {
                kind,
                name: capped,
                duration_ns,
                bytes,
            })
        };
        if evicted {
            self.dropped_events.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Return all global PTX compilation records captured so far.
    pub fn compile_records(&self) -> Vec<PtxCompileRecord> {
        self.compiles.lock().compiles.iter().cloned().collect()
    }

    /// Return all CUPTI activities recorded for a query.
    pub fn cupti_activities(&self, query_id: QueryId) -> Vec<CuptiActivityRecord> {
        let handle = self.queries.lock().get(&query_id).cloned();
        handle
            .map(|h| h.lock().merged_activities())
            .unwrap_or_default()
    }

    /// Snapshot the profile for a given query, if any events were recorded for it.
    pub fn query_profile(&self, query_id: QueryId) -> Option<QueryProfile> {
        let handle = self.queries.lock().get(&query_id).cloned()?;
        let state = handle.lock();
        Some(QueryProfile {
            query_id,
            total_ns: state.total_ns(),
            compile_hits: state.compile_hits,
            compile_misses: state.compile_misses,
            launches: state.launches.iter().cloned().collect(),
            phases: state.phases.iter().cloned().collect(),
        })
    }

    fn snapshot_for_export(
        &self,
        query_id: QueryId,
        include_launch_activities: bool,
    ) -> (QueryProfile, Vec<CuptiActivityRecord>, Option<u64>) {
        let handle = self.queries.lock().get(&query_id).cloned();
        match handle {
            Some(handle) => {
                let state = handle.lock();
                let activities = if include_launch_activities {
                    state.merged_activities()
                } else {
                    state.standalone_activities.iter().cloned().collect()
                };
                (
                    QueryProfile {
                        query_id,
                        total_ns: state.total_ns(),
                        compile_hits: state.compile_hits,
                        compile_misses: state.compile_misses,
                        launches: state.launches.iter().cloned().collect(),
                        phases: state.phases.iter().cloned().collect(),
                    },
                    activities,
                    (state.last_event_unix_ns != 0).then_some(state.last_event_unix_ns),
                )
            }
            None => (
                QueryProfile {
                    query_id,
                    total_ns: 0,
                    compile_hits: 0,
                    compile_misses: 0,
                    launches: Vec::new(),
                    phases: Vec::new(),
                },
                Vec::new(),
                None,
            ),
        }
    }

    /// Export a query profile in Brendan Gregg's collapsed-stack text format.
    pub fn export_collapsed_stacks(&self, query_id: QueryId) -> String {
        let (profile, standalone_activities, _) = self.snapshot_for_export(query_id, false);

        let root = format!("query_{}", query_id.0);
        let mut out = String::new();

        for phase in &profile.phases {
            let _ = writeln!(
                out,
                "{root};{} {}",
                sanitize_stack_label(&phase.name),
                phase.duration_ns
            );
        }
        for launch in &profile.launches {
            let _ = writeln!(
                out,
                "{root};kernel;0x{:016x} {}",
                launch.spec_hash, launch.elapsed_ns
            );
        }
        for act in &standalone_activities {
            let kind = match act.kind {
                CuptiActivityKind::Kernel => "cupti_kernel",
                CuptiActivityKind::Memcpy => "cupti_memcpy",
            };
            let _ = writeln!(
                out,
                "{root};{kind};{} {}",
                sanitize_stack_label(&act.name),
                act.duration_ns
            );
        }
        out
    }

    /// Export a query profile as Speedscope sampled JSON with deduplicated frames.
    pub fn export_speedscope_json(&self, query_id: QueryId) -> BoltResult<String> {
        let (profile, standalone_activities, _) = self.snapshot_for_export(query_id, false);

        let root_name = format!("query_{}", query_id.0);
        let mut frames: Vec<serde_json::Value> = vec![serde_json::json!({ "name": root_name })];
        // Reserve index 0 for the root frame without interning its name so matching phases get their own frame.
        let mut frame_indices: HashMap<String, usize> = HashMap::new();
        let mut samples: Vec<Vec<usize>> = Vec::new();
        let mut weights: Vec<u64> = Vec::new();

        let mut intern = |name: String| -> usize {
            if let Some(&idx) = frame_indices.get(&name) {
                return idx;
            }
            let idx = frames.len();
            frames.push(serde_json::json!({ "name": name }));
            frame_indices.insert(name, idx);
            idx
        };

        for phase in &profile.phases {
            let idx = intern(phase.name.clone());
            samples.push(vec![0, idx]);
            weights.push(phase.duration_ns);
        }
        for launch in &profile.launches {
            let idx = intern(format!("kernel:0x{:016x}", launch.spec_hash));
            samples.push(vec![0, idx]);
            weights.push(launch.elapsed_ns);
        }
        for act in &standalone_activities {
            let prefix = match act.kind {
                CuptiActivityKind::Kernel => "cupti_kernel",
                CuptiActivityKind::Memcpy => "cupti_memcpy",
            };
            let idx = intern(format!("{prefix}:{}", act.name));
            samples.push(vec![0, idx]);
            weights.push(act.duration_ns);
        }

        let doc = serde_json::json!({
            "$schema": "https://www.speedscope.app/file-format-schema.json",
            "version": "0.0.1",
            "shared": { "frames": frames },
            "profiles": [
                {
                    "type": "sampled",
                    "name": format!("query-{}", query_id.0),
                    "unit": "nanoseconds",
                    "startValue": 0,
                    "endValue": profile.total_ns,
                    "samples": samples,
                    "weights": weights
                }
            ]
        });

        serde_json::to_string_pretty(&doc).map_err(|e| BoltError::Serialization(e.to_string()))
    }

    /// Export a query profile as a self-contained SVG flamegraph with clipped labels.
    pub fn export_svg_flamegraph(&self, query_id: QueryId) -> String {
        let (profile, standalone_activities, _) = self.snapshot_for_export(query_id, false);

        const WIDTH: f64 = 1200.0;
        const ROW_H: f64 = 24.0;
        const HEIGHT: f64 = 96.0;
        let title = format!("Craton Bolt GPU Profile - Query {}", query_id.0);

        let mut svg = String::new();
        let mut clip_id = 0usize;
        let _ = writeln!(
            svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">"#
        );
        let _ = writeln!(
            svg,
            r##"<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#1a1d23"/>"##
        );
        let _ = writeln!(
            svg,
            r##"<text x="10" y="20" font-family="monospace" font-size="14" fill="#f0f4f8">{}</text>"##,
            xml_escape(&title)
        );

        let root_y = 32.0;
        let root_label = format!("query_{} ({} ns)", query_id.0, profile.total_ns);
        write_svg_frame(
            &mut svg,
            query_id.0,
            &mut clip_id,
            0.0,
            root_y,
            WIDTH,
            ROW_H,
            "#3b82f6",
            &root_label,
            &root_label,
        );

        let child_y = root_y + ROW_H + 2.0;
        if profile.total_ns > 0 {
            let total = profile.total_ns as f64;
            let mut x = 0.0;
            let mut draw_child = |dur: u64, fill: &str, label: &str| {
                let pct = (dur as f64 / total) * 100.0;
                let w = ((dur as f64 / total) * WIDTH).min((WIDTH - x).max(0.0));
                if w.is_finite() && w >= MIN_SVG_FRAME_WIDTH {
                    let tip = format!("{label} ({dur} ns, {pct:.1}%)");
                    write_svg_frame(
                        &mut svg,
                        query_id.0,
                        &mut clip_id,
                        x,
                        child_y,
                        w,
                        ROW_H,
                        fill,
                        label,
                        &tip,
                    );
                }
                x = (x + w).min(WIDTH);
            };

            for phase in &profile.phases {
                draw_child(phase.duration_ns, "#10b981", &phase.name);
            }
            for launch in &profile.launches {
                let label = format!("kernel:0x{:016x}", launch.spec_hash);
                draw_child(launch.elapsed_ns, "#f59e0b", &label);
            }
            for act in &standalone_activities {
                let label = format!("cupti:{}", act.name);
                draw_child(act.duration_ns, "#8b5cf6", &label);
            }
        }

        let _ = writeln!(svg, "</svg>");
        svg
    }

    /// Export a query profile in `EXPLAIN (ANALYZE, GPU_PROFILE, FORMAT JSON)` format.
    pub fn export_explain_json(&self, query_id: QueryId) -> BoltResult<String> {
        let (profile, activities, _) = self.snapshot_for_export(query_id, true);

        let doc = serde_json::json!({
            "format": "EXPLAIN (ANALYZE, GPU_PROFILE, FORMAT JSON)",
            "query_id": profile.query_id.0,
            "total_ns": profile.total_ns,
            "total_ms": profile.total_ns as f64 / 1_000_000.0,
            "compile_hits": profile.compile_hits,
            "compile_misses": profile.compile_misses,
            "phases": profile.phases,
            "launches": profile.launches,
            "cupti_activities": activities,
        });

        serde_json::to_string_pretty(&doc).map_err(|e| BoltError::Serialization(e.to_string()))
    }

    /// Export a query profile as an OpenTelemetry OTLP/JSON `resourceSpans` payload.
    pub fn export_otlp_spans(&self, query_id: QueryId) -> BoltResult<String> {
        let (profile, standalone_activities, last_event_unix_ns) =
            self.snapshot_for_export(query_id, false);
        // OpenTelemetry forbids an all-zero traceId; remap QueryId(0) to bit 127 so it is
        // deterministic, non-zero, and cannot collide with any valid u64 QueryId.
        let trace_id_val: u128 = if query_id.0 == 0 {
            1u128 << 127
        } else {
            u128::from(query_id.0)
        };
        let trace_id = format!("{trace_id_val:032x}");
        let root_span_id = format!("{:016x}", 1u64);
        let mut next_span_id = 2u64;
        // Events carry only durations, so the spans are laid out back from the last event.
        let end_ns = last_event_unix_ns.unwrap_or_else(unix_nanos_now);
        let start_ns = end_ns.saturating_sub(profile.total_ns);
        let mut cursor_ns = start_ns;

        #[derive(Serialize)]
        struct ResourceSpansPayload<'a> {
            #[serde(rename = "resourceSpans")]
            resource_spans: [ResourceSpans<'a>; 1],
        }
        #[derive(Serialize)]
        struct ResourceSpans<'a> {
            resource: AttrWrap<'a>,
            #[serde(rename = "scopeSpans")]
            scope_spans: [ScopeSpans<'a>; 1],
        }
        #[derive(Serialize)]
        struct AttrWrap<'a> {
            attributes: Vec<OtlpKv<'a>>,
        }
        #[derive(Serialize)]
        struct ScopeName<'a> {
            name: &'a str,
        }
        #[derive(Serialize)]
        struct ScopeSpans<'a> {
            scope: ScopeName<'a>,
            spans: Vec<OtlpSpan<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpStatus {
            code: u8,
        }
        #[derive(Serialize)]
        struct OtlpSpan<'a> {
            #[serde(rename = "traceId")]
            trace_id: &'a str,
            #[serde(rename = "spanId")]
            span_id: String,
            #[serde(rename = "parentSpanId", skip_serializing_if = "Option::is_none")]
            parent_span_id: Option<&'a str>,
            name: String,
            kind: u8,
            #[serde(rename = "startTimeUnixNano")]
            start_time_unix_nano: String,
            #[serde(rename = "endTimeUnixNano")]
            end_time_unix_nano: String,
            attributes: Vec<OtlpKv<'a>>,
            status: OtlpStatus,
        }

        let mut spans = Vec::with_capacity(
            1 + profile.phases.len() + profile.launches.len() + standalone_activities.len(),
        );
        spans.push(OtlpSpan {
            trace_id: &trace_id,
            span_id: root_span_id.clone(),
            parent_span_id: None,
            name: format!("query_{}", profile.query_id.0),
            kind: 1,
            start_time_unix_nano: start_ns.to_string(),
            end_time_unix_nano: start_ns.saturating_add(profile.total_ns).to_string(),
            attributes: vec![
                otlp_kv("bolt.query_id", profile.query_id.0.to_string()),
                otlp_kv("bolt.compile_hits", profile.compile_hits.to_string()),
                otlp_kv("bolt.compile_misses", profile.compile_misses.to_string()),
            ],
            status: OtlpStatus { code: 1 },
        });

        let mut push_child = |name: String, duration_ns: u64, attributes: Vec<OtlpKv<'static>>| {
            let span_id = format!("{next_span_id:016x}");
            next_span_id = next_span_id.wrapping_add(1);
            let start = cursor_ns;
            let end = start.saturating_add(duration_ns);
            cursor_ns = end;
            spans.push(OtlpSpan {
                trace_id: &trace_id,
                span_id,
                parent_span_id: Some(&root_span_id),
                name,
                kind: 1,
                start_time_unix_nano: start.to_string(),
                end_time_unix_nano: end.to_string(),
                attributes,
                status: OtlpStatus { code: 1 },
            });
        };

        for phase in &profile.phases {
            push_child(
                phase.name.clone(),
                phase.duration_ns,
                vec![otlp_kv("bolt.span_type", "phase".to_string())],
            );
        }
        for launch in &profile.launches {
            push_child(
                format!("kernel:0x{:016x}", launch.spec_hash),
                launch.elapsed_ns,
                vec![
                    otlp_kv("bolt.span_type", "kernel_launch".to_string()),
                    otlp_kv("bolt.spec_hash", format!("0x{:016x}", launch.spec_hash)),
                    otlp_kv(
                        "bolt.grid",
                        format!("{},{},{}", launch.grid.0, launch.grid.1, launch.grid.2),
                    ),
                    otlp_kv(
                        "bolt.block",
                        format!("{},{},{}", launch.block.0, launch.block.1, launch.block.2),
                    ),
                ],
            );
        }
        for act in &standalone_activities {
            let kind = match act.kind {
                CuptiActivityKind::Kernel => "cupti_kernel",
                CuptiActivityKind::Memcpy => "cupti_memcpy",
            };
            let mut attrs = vec![
                otlp_kv("bolt.span_type", "cupti_activity".to_string()),
                otlp_kv("bolt.activity_kind", kind.to_string()),
            ];
            if let Some(bytes) = act.bytes {
                attrs.push(otlp_kv("bolt.bytes", bytes.to_string()));
            }
            push_child(format!("{kind}:{}", act.name), act.duration_ns, attrs);
        }

        let payload = ResourceSpansPayload {
            resource_spans: [ResourceSpans {
                resource: AttrWrap {
                    attributes: vec![otlp_kv(
                        "service.name",
                        "craton-bolt-enterprise".to_string(),
                    )],
                },
                scope_spans: [ScopeSpans {
                    scope: ScopeName {
                        name: "bolt-observability",
                    },
                    spans,
                }],
            }],
        };

        serde_json::to_string_pretty(&payload).map_err(|e| BoltError::Serialization(e.to_string()))
    }
}

impl KernelProfilerSpi for EnterpriseProfiler {
    fn on_ptx_compiled(&self, spec_hash: u64, ptx_bytes: usize, compile_ns: u64, cache_hit: bool) {
        trace!(spec_hash, ptx_bytes, compile_ns, cache_hit, "PTX compiled");
        self.compiles
            .lock()
            .record_spi_compile(None, spec_hash, ptx_bytes, compile_ns, cache_hit);
    }

    fn on_ptx_compiled_for_query(
        &self,
        query_id: QueryId,
        spec_hash: u64,
        ptx_bytes: usize,
        compile_ns: u64,
        cache_hit: bool,
    ) {
        trace!(
            query_id = query_id.0,
            spec_hash,
            ptx_bytes,
            compile_ns,
            cache_hit,
            "PTX compiled for query"
        );
        self.compiles.lock().record_spi_compile(
            Some(query_id),
            spec_hash,
            ptx_bytes,
            compile_ns,
            cache_hit,
        );
    }

    fn on_kernel_launched(
        &self,
        query_id: QueryId,
        spec_hash: u64,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        elapsed_ns: u64,
    ) {
        trace!(
            query_id = query_id.0,
            spec_hash,
            ?grid,
            ?block,
            elapsed_ns,
            "kernel launched"
        );
        let pending = {
            let mut compiles = self.compiles.lock();
            compiles
                .pending_spi_compiles
                .remove(&(Some(query_id), spec_hash))
                .or_else(|| compiles.pending_spi_compiles.remove(&(None, spec_hash)))
        };
        let handle = self.acquire_query(query_id);
        let evicted_launch = {
            let mut state = handle.lock();
            state.last_event_unix_ns = unix_nanos_now();
            if let Some((hits, misses)) = pending {
                state.compile_hits = state.compile_hits.saturating_add(hits);
                state.compile_misses = state.compile_misses.saturating_add(misses);
            }
            state.push_launch(KernelLaunchRecord {
                query_id,
                spec_hash,
                grid,
                block,
                elapsed_ns,
            })
        };
        if evicted_launch {
            self.dropped_events.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn sanitize_stack_label(label: &str) -> String {
    if label.trim().is_empty() {
        return "_".to_string();
    }
    label.replace([';', '\n', '\r'], "_")
}

fn xml_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            // Replace XML 1.0 illegal control characters and non-characters with spaces so the SVG stays well-formed.
            '\x00'..='\x08' | '\x0b' | '\x0c' | '\x0e'..='\x1f' | '\u{fffe}' | '\u{ffff}' => {
                out.push(' ')
            }
            _ => out.push(ch),
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_svg_frame(
    svg: &mut String,
    query_id: u64,
    clip_id: &mut usize,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    fill: &str,
    label: &str,
    tooltip: &str,
) {
    if !width.is_finite() || width < MIN_SVG_FRAME_WIDTH {
        return;
    }
    let _ = write!(svg, "<g><title>{}</title>", xml_escape(tooltip));
    let cid = if width >= 48.0 {
        let cid = *clip_id;
        *clip_id += 1;
        let _ = write!(
            svg,
            r#"<clipPath id="clip-q{query_id}-{cid}"><rect x="{x:.2}" y="{y:.2}" width="{width:.2}" height="{height:.2}"/></clipPath>"#,
        );
        Some(cid)
    } else {
        None
    };
    let _ = writeln!(
        svg,
        r##"<rect x="{x:.2}" y="{y:.2}" width="{width:.2}" height="{height:.2}" fill="{fill}" stroke="#1a1d23" stroke-width="1"/>"##,
    );
    if let Some(cid) = cid {
        let _ = writeln!(
            svg,
            r##"<text x="{:.2}" y="{:.2}" clip-path="url(#clip-q{query_id}-{cid})" font-family="monospace" font-size="11" fill="#111827">{}</text>"##,
            x + 4.0,
            y + 16.0,
            xml_escape(label)
        );
    }
    let _ = writeln!(svg, "</g>");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_event_name_shrinks_excess_capacity() {
        let huge = "x".repeat(16 * 1024);
        assert!(huge.capacity() >= 16 * 1024);
        let capped = cap_event_name(huge);
        assert_eq!(capped.len(), MAX_EVENT_NAME_BYTES);
        assert!(
            capped.capacity() <= capped.len() * 2,
            "expected excess capacity shrunk, got {}",
            capped.capacity()
        );

        let small = "y".repeat(300);
        let capped_small = cap_event_name(small);
        assert_eq!(capped_small.len(), MAX_EVENT_NAME_BYTES);
    }

    #[test]
    fn export_collapsed_stacks_maps_empty_or_whitespace_labels_to_underscore() {
        let profiler = EnterpriseProfiler::new();
        let qid = QueryId(99);
        profiler.record_phase(qid, "", 100);
        profiler.record_phase(qid, "   \t  ", 200);
        profiler.record_cupti_activity(qid, CuptiActivityKind::Memcpy, " \n\r ", 300, Some(64));

        let stacks = profiler.export_collapsed_stacks(qid);
        let lines: Vec<&str> = stacks.lines().collect();
        assert_eq!(
            lines,
            vec![
                "query_99;_ 100",
                "query_99;_ 200",
                "query_99;cupti_memcpy;_ 300",
            ]
        );
    }
}
