// SPDX-License-Identifier: BUSL-1.1

//! Enterprise telemetry registry exporting exact blueprint metric names in
//! Prometheus, OpenTelemetry (OTLP/JSON), and DogStatsD formats.

use std::borrow::Cow;
use std::collections::{HashSet, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use bolt_core_spi::{DeviceId, TenantId};
use parking_lot::Mutex;
use serde::Serialize;

use crate::{floor_char_boundary, BoundedLruMap};

pub const METRIC_VRAM_POOL_ALLOCATED: &str = "bolt.vram.pool.allocated_bytes";
pub const METRIC_SPILL_BYTES_WRITTEN: &str = "bolt.spill.bytes_written_total";
pub const METRIC_JIT_CACHE_HIT_RATIO: &str = "bolt.jit.cache_hit_ratio";
pub const METRIC_PTX_COMPILE_DURATION: &str = "bolt.ptx.compile_duration_seconds";
pub const METRIC_GDS_DMA_THROUGHPUT: &str = "bolt.gds.dma_throughput_bytes_per_sec";
pub const METRIC_UCX_RDMA_BYTES: &str = "bolt.ucx.rdma_bytes_total";

/// Spill storage tier label for `bolt.spill.bytes_written_total`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpillTier {
    HostPinned,
    Nvme,
}

impl SpillTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HostPinned => "host_pinned",
            Self::Nvme => "nvme",
        }
    }
}

/// Fixed PTX compile latency histogram bucket upper bounds in milliseconds.
pub const PTX_LATENCY_BUCKETS_MS: [f64; 7] = [1.0, 5.0, 25.0, 100.0, 500.0, 2000.0, 10000.0];

/// Maximum tracked `(device, tenant, tier)` VRAM series to prevent unbounded cardinality growth.
const MAX_VRAM_SERIES: usize = 16_384;
/// Maximum tracked `(device, tier)` spill series to prevent unbounded cardinality growth.
const MAX_SPILL_DEVICES: usize = 1_024;
/// Maximum buffered PTX compile duration samples retained between DogStatsD flushes.
const MAX_PENDING_PTX_SAMPLES: usize = 1_024;
/// Maximum byte length of a custom VRAM `tier` label before UTF-8-safe truncation.
const MAX_TIER_NAME_BYTES: usize = 256;
/// Upper bound on accepted PTX compile durations (seconds) so `sum * 1000.0` cannot overflow to `+Inf`.
const MAX_PTX_COMPILE_DURATION_SECONDS: f64 = 1e12;

type VramKey = (u32, u64, Arc<str>);
type SpillKey = (u32, SpillTier);
type VramSnapshot = Vec<(u32, u64, Arc<str>, u64)>;
type SpillSnapshot = Vec<(u32, SpillTier, u64)>;

#[derive(Debug, Default)]
struct MetricsState {
    vram_allocated: BoundedLruMap<VramKey, u64, MAX_VRAM_SERIES>,
    spill_bytes_written: BoundedLruMap<SpillKey, u64, MAX_SPILL_DEVICES>,
    tier_intern: HashSet<Arc<str>>,
}

/// Bounded FIFO buffer retaining recent PTX compile durations for DogStatsD flushes.
#[derive(Debug, Default)]
struct PendingSampleRing {
    samples: Mutex<VecDeque<f64>>,
}

impl PendingSampleRing {
    fn push(&self, seconds: f64) {
        let mut samples = self.samples.lock();
        if samples.len() >= MAX_PENDING_PTX_SAMPLES {
            samples.pop_front();
        }
        samples.push_back(seconds);
    }

    fn snapshot(&self, drain: bool) -> Vec<f64> {
        let mut samples = self.samples.lock();
        if drain {
            samples.drain(..).collect()
        } else {
            samples.iter().copied().collect()
        }
    }
}

fn cap_tier(tier: &str) -> &str {
    &tier[..floor_char_boundary(tier, MAX_TIER_NAME_BYTES)]
}

fn static_tier(tier: &str) -> Option<Arc<str>> {
    static HBM: OnceLock<Arc<str>> = OnceLock::new();
    static POOL: OnceLock<Arc<str>> = OnceLock::new();
    static CACHE: OnceLock<Arc<str>> = OnceLock::new();
    static SCRATCH: OnceLock<Arc<str>> = OnceLock::new();
    match tier {
        "hbm" => Some(Arc::clone(HBM.get_or_init(|| Arc::from("hbm")))),
        "pool" => Some(Arc::clone(POOL.get_or_init(|| Arc::from("pool")))),
        "cache" => Some(Arc::clone(CACHE.get_or_init(|| Arc::from("cache")))),
        "scratch" => Some(Arc::clone(SCRATCH.get_or_init(|| Arc::from("scratch")))),
        _ => None,
    }
}

fn intern_tier(state: &mut MetricsState, tier: &str) -> Arc<str> {
    if let Some(arc) = static_tier(tier) {
        return arc;
    }
    if let Some(existing) = state.tier_intern.get(tier) {
        return Arc::clone(existing);
    }
    if state.tier_intern.len() > MAX_VRAM_SERIES {
        state.tier_intern.retain(|k| Arc::strong_count(k) > 1);
        // Only rebuild from live map if concurrent snapshots pinned enough evicted tiers to double capacity.
        if state.tier_intern.len() >= MAX_VRAM_SERIES.saturating_mul(2) {
            state.tier_intern = state
                .vram_allocated
                .iter()
                .filter(|((_, _, k), _)| static_tier(k).is_none())
                .map(|((_, _, k), _)| Arc::clone(k))
                .collect();
        }
    }
    let arc: Arc<str> = Arc::from(tier);
    state.tier_intern.insert(Arc::clone(&arc));
    arc
}

#[derive(Debug, Default)]
struct PtxCompileStats {
    buckets: [u64; PTX_LATENCY_BUCKETS_MS.len() + 1],
    count: u64,
    sum: f64,
}

/// Thread-safe enterprise metrics collector with Prometheus, OTLP/JSON, and DogStatsD renderers.
///
/// # Examples
///
/// ```
/// use bolt_core_spi::{DeviceId, TenantId};
/// use bolt_observability::{EnterpriseMetrics, SpillTier};
///
/// let metrics = EnterpriseMetrics::new();
/// metrics.set_vram_allocated(DeviceId(0), TenantId(1), "hbm", 4096);
/// metrics.add_spill_bytes_written(DeviceId(0), SpillTier::Nvme, 1024);
/// metrics.record_ptx_compile_duration_seconds(0.012);
///
/// let prom = metrics.render_prometheus();
/// assert!(prom.contains("bolt.vram.pool.allocated_bytes"));
/// assert!(prom.contains("bolt_jit_ptx_compile_ms_count 1"));
/// ```
#[derive(Debug)]
pub struct EnterpriseMetrics {
    state: Mutex<MetricsState>,
    start_time_unix_ns: u64,
    jit_cache_hits: AtomicU64,
    jit_cache_misses: AtomicU64,
    ptx_compile: Mutex<PtxCompileStats>,
    ptx_compile_pending: PendingSampleRing,
    gds_dma_throughput_bps_bits: AtomicU64,
    ucx_rdma_bytes_total: AtomicU64,
}

impl Default for EnterpriseMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl EnterpriseMetrics {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(MetricsState::default()),
            start_time_unix_ns: unix_nanos_now(),
            jit_cache_hits: AtomicU64::new(0),
            jit_cache_misses: AtomicU64::new(0),
            ptx_compile: Mutex::new(PtxCompileStats::default()),
            ptx_compile_pending: PendingSampleRing::default(),
            gds_dma_throughput_bps_bits: AtomicU64::new(0),
            ucx_rdma_bytes_total: AtomicU64::new(0),
        }
    }

    /// Approximate gauge computed from two independent relaxed atomic loads
    /// (`jit_cache_hits` and `jit_cache_misses`); may momentarily lag or overshoot
    /// under concurrent updates.
    fn jit_hit_ratio(&self) -> f64 {
        let hits = self.jit_cache_hits.load(Ordering::Relaxed);
        let misses = self.jit_cache_misses.load(Ordering::Relaxed);
        let total = hits as f64 + misses as f64;
        if total == 0.0 {
            0.0
        } else {
            hits as f64 / total
        }
    }

    fn gds_dma_throughput_bps(&self) -> f64 {
        f64::from_bits(self.gds_dma_throughput_bps_bits.load(Ordering::Relaxed))
    }

    fn ucx_rdma_bytes_total(&self) -> u64 {
        self.ucx_rdma_bytes_total.load(Ordering::Relaxed)
    }

    fn set_vram_allocated_locked(
        state: &mut MetricsState,
        device: DeviceId,
        tenant: TenantId,
        tier: &str,
        bytes: u64,
    ) {
        let tier_key = intern_tier(state, cap_tier(tier));
        if let Some((_, _, evicted_tier)) = state
            .vram_allocated
            .insert((device.0, tenant.0, tier_key), bytes)
        {
            if Arc::strong_count(&evicted_tier) == 2 && static_tier(&evicted_tier).is_none() {
                state.tier_intern.remove(&evicted_tier);
            }
        }
    }

    pub fn set_vram_allocated(
        &self,
        device: DeviceId,
        tenant: TenantId,
        tier: impl AsRef<str>,
        bytes: u64,
    ) {
        let mut guard = self.state.lock();
        Self::set_vram_allocated_locked(&mut guard, device, tenant, tier.as_ref(), bytes);
    }

    /// Update multiple `(device, tenant, tier, bytes)` VRAM allocation gauges atomically under a
    /// single lock acquisition.
    pub fn set_vram_allocated_batch(&self, entries: &[(DeviceId, TenantId, &str, u64)]) {
        if entries.is_empty() {
            return;
        }
        let mut guard = self.state.lock();
        for &(device, tenant, tier, bytes) in entries {
            Self::set_vram_allocated_locked(&mut guard, device, tenant, tier, bytes);
        }
    }

    pub fn remove_vram_series(&self, device: DeviceId, tenant: TenantId, tier: &str) -> bool {
        let tier = cap_tier(tier);
        let mut guard = self.state.lock();
        let (tier_key, interned) = if let Some(arc) = static_tier(tier) {
            (arc, false)
        } else if let Some(arc) = guard.tier_intern.get(tier) {
            (Arc::clone(arc), true)
        } else {
            return false;
        };
        let removed = guard
            .vram_allocated
            .remove(&(device.0, tenant.0, Arc::clone(&tier_key)))
            .is_some();
        if removed && interned && Arc::strong_count(&tier_key) == 2 {
            guard.tier_intern.remove(&tier_key);
        }
        removed
    }

    pub fn add_spill_bytes_written(&self, device: DeviceId, tier: SpillTier, bytes: u64) {
        let key = (device.0, tier);
        let mut guard = self.state.lock();
        let entry = guard.spill_bytes_written.get_or_insert_default(key);
        *entry = entry.saturating_add(bytes);
    }

    pub fn record_jit_cache_hit(&self) {
        saturating_fetch_add(&self.jit_cache_hits, 1);
    }

    pub fn record_jit_cache_miss(&self) {
        saturating_fetch_add(&self.jit_cache_misses, 1);
    }

    /// Total number of VRAM and spill series evicted due to cardinality limits.
    pub fn dropped_series_count(&self) -> u64 {
        let guard = self.state.lock();
        guard
            .vram_allocated
            .evicted_count()
            .saturating_add(guard.spill_bytes_written.evicted_count())
    }

    fn snapshot_state(&self) -> (VramSnapshot, SpillSnapshot) {
        let guard = self.state.lock();
        let mut vram = Vec::with_capacity(guard.vram_allocated.len());
        vram.extend(
            guard
                .vram_allocated
                .iter()
                .map(|((device, tenant, tier), &bytes)| {
                    (*device, *tenant, Arc::clone(tier), bytes)
                }),
        );
        let mut spill = Vec::with_capacity(guard.spill_bytes_written.len());
        spill.extend(
            guard
                .spill_bytes_written
                .iter()
                .map(|((device, tier), &bytes)| (*device, *tier, bytes)),
        );
        (vram, spill)
    }

    fn ptx_compile_snapshot(&self) -> (u64, f64, [u64; PTX_LATENCY_BUCKETS_MS.len() + 1]) {
        let stats = self.ptx_compile.lock();
        (stats.count, stats.sum, stats.buckets)
    }

    pub fn record_ptx_compile_duration_seconds(&self, seconds: f64) {
        if !(0.0..=MAX_PTX_COMPILE_DURATION_SECONDS).contains(&seconds) {
            return;
        }
        let seconds = if seconds == 0.0 { 0.0 } else { seconds };
        let ms = seconds * 1000.0;
        let bucket_idx = PTX_LATENCY_BUCKETS_MS
            .iter()
            .position(|&bound| ms <= bound)
            .unwrap_or(PTX_LATENCY_BUCKETS_MS.len());
        {
            let mut stats = self.ptx_compile.lock();
            stats.buckets[bucket_idx] = stats.buckets[bucket_idx].saturating_add(1);
            stats.count = stats.count.saturating_add(1);
            stats.sum += seconds;
        }
        self.ptx_compile_pending.push(seconds);
    }

    pub fn set_gds_dma_throughput_bytes_per_sec(&self, bytes_per_sec: f64) {
        if !bytes_per_sec.is_finite() || bytes_per_sec < 0.0 {
            return;
        }
        let bytes_per_sec = if bytes_per_sec == 0.0 {
            0.0
        } else {
            bytes_per_sec
        };
        self.gds_dma_throughput_bps_bits
            .store(bytes_per_sec.to_bits(), Ordering::Relaxed);
    }

    pub fn add_ucx_rdma_bytes(&self, bytes: u64) {
        saturating_fetch_add(&self.ucx_rdma_bytes_total, bytes);
    }

    /// Render metrics in Prometheus 3.0 UTF-8 text exposition format using exact blueprint dotted names.
    ///
    /// Both the quoted `"bolt.ptx.compile_duration_seconds"` summary (seconds) and the
    /// `bolt_jit_ptx_compile_ms` histogram (cumulative millisecond buckets, `_sum`, and `_count`)
    /// are derived from the same atomic snapshot of PTX compile statistics so their counts and
    /// sums never skew relative to each other under concurrent writes.
    pub fn render_prometheus(&self) -> String {
        let (vram_snapshot, spill_snapshot) = self.snapshot_state();
        let mut out =
            String::with_capacity(768 + vram_snapshot.len() * 96 + spill_snapshot.len() * 80);

        // Prometheus 3.0 UTF-8 quoted metric names for dotted blueprint identifiers.
        let _ = writeln!(
            out,
            "# HELP \"{METRIC_VRAM_POOL_ALLOCATED}\" Allocated VRAM pool bytes."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_VRAM_POOL_ALLOCATED}\" gauge");
        for (device, tenant, tier, bytes) in &vram_snapshot {
            let _ = writeln!(
                out,
                "{{\"{METRIC_VRAM_POOL_ALLOCATED}\",device=\"{device}\",tenant=\"{tenant}\",tier=\"{}\"}} {bytes}",
                escape_label_value(tier)
            );
        }

        let _ = writeln!(
            out,
            "# HELP \"{METRIC_SPILL_BYTES_WRITTEN}\" Total spilled bytes written."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_SPILL_BYTES_WRITTEN}\" counter");
        for (device, tier, bytes) in &spill_snapshot {
            let _ = writeln!(
                out,
                "{{\"{METRIC_SPILL_BYTES_WRITTEN}\",device=\"{device}\",tier=\"{}\"}} {bytes}",
                tier.as_str()
            );
        }
        let (ptx_count, ptx_sum, ptx_buckets) = self.ptx_compile_snapshot();

        let _ = writeln!(
            out,
            "# HELP \"{METRIC_JIT_CACHE_HIT_RATIO}\" PTX JIT cache hit ratio."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_JIT_CACHE_HIT_RATIO}\" gauge");
        let _ = write!(out, "{{\"{METRIC_JIT_CACHE_HIT_RATIO}\"}} ");
        format_prom_f64(&mut out, self.jit_hit_ratio(), 6);
        out.push('\n');

        let _ = writeln!(
            out,
            "# HELP \"{METRIC_PTX_COMPILE_DURATION}\" PTX compilation duration in seconds."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_PTX_COMPILE_DURATION}\" summary");
        let _ = write!(out, "{{\"{METRIC_PTX_COMPILE_DURATION}_sum\"}} ");
        format_prom_f64(&mut out, ptx_sum, 9);
        out.push('\n');
        let _ = writeln!(
            out,
            "{{\"{METRIC_PTX_COMPILE_DURATION}_count\"}} {}",
            ptx_count
        );

        let _ = writeln!(
            out,
            "# HELP bolt_jit_ptx_compile_ms PTX compilation duration in milliseconds."
        );
        let _ = writeln!(out, "# TYPE bolt_jit_ptx_compile_ms histogram");
        let mut cumulative = 0u64;
        for (bound, &count) in PTX_LATENCY_BUCKETS_MS.iter().zip(&ptx_buckets) {
            cumulative = cumulative.saturating_add(count);
            let _ = writeln!(
                out,
                "bolt_jit_ptx_compile_ms_bucket{{le=\"{bound}\"}} {cumulative}"
            );
        }
        cumulative = cumulative.saturating_add(ptx_buckets[PTX_LATENCY_BUCKETS_MS.len()]);
        let _ = writeln!(
            out,
            "bolt_jit_ptx_compile_ms_bucket{{le=\"+Inf\"}} {cumulative}"
        );
        let _ = write!(out, "bolt_jit_ptx_compile_ms_sum ");
        format_prom_f64(&mut out, ptx_sum * 1000.0, 6);
        out.push('\n');
        let _ = writeln!(out, "bolt_jit_ptx_compile_ms_count {cumulative}");

        let _ = writeln!(
            out,
            "# HELP \"{METRIC_GDS_DMA_THROUGHPUT}\" GDS DMA throughput in bytes per second."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_GDS_DMA_THROUGHPUT}\" gauge");
        let _ = write!(out, "{{\"{METRIC_GDS_DMA_THROUGHPUT}\"}} ");
        format_prom_f64(&mut out, self.gds_dma_throughput_bps(), 2);
        out.push('\n');

        let _ = writeln!(
            out,
            "# HELP \"{METRIC_UCX_RDMA_BYTES}\" Total UCX RDMA bytes transferred."
        );
        let _ = writeln!(out, "# TYPE \"{METRIC_UCX_RDMA_BYTES}\" counter");
        let _ = writeln!(
            out,
            "{{\"{METRIC_UCX_RDMA_BYTES}\"}} {}",
            self.ucx_rdma_bytes_total()
        );

        out
    }

    /// Render metrics as an OpenTelemetry OTLP/JSON `resourceMetrics` payload.
    pub fn render_otlp_json(&self) -> String {
        #[derive(Serialize)]
        struct ResourceMetricsPayload<'a> {
            #[serde(rename = "resourceMetrics")]
            resource_metrics: [ResourceMetrics<'a>; 1],
        }
        #[derive(Serialize)]
        struct ResourceMetrics<'a> {
            resource: AttrWrap<'a>,
            #[serde(rename = "scopeMetrics")]
            scope_metrics: [ScopeMetrics<'a>; 1],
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
        struct ScopeMetrics<'a> {
            scope: ScopeName<'a>,
            metrics: Vec<OtlpMetric<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpMetric<'a> {
            name: &'a str,
            unit: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            gauge: Option<OtlpGauge<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            sum: Option<OtlpSum<'a>>,
            #[serde(skip_serializing_if = "Option::is_none")]
            histogram: Option<OtlpHistogram<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpGauge<'a> {
            #[serde(rename = "dataPoints")]
            data_points: Vec<OtlpPoint<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpSum<'a> {
            #[serde(rename = "aggregationTemporality")]
            aggregation_temporality: u8,
            #[serde(rename = "isMonotonic")]
            is_monotonic: bool,
            #[serde(rename = "dataPoints")]
            data_points: Vec<OtlpPoint<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpHistogram<'a> {
            #[serde(rename = "aggregationTemporality")]
            aggregation_temporality: u8,
            #[serde(rename = "dataPoints")]
            data_points: [OtlpHistPoint<'a>; 1],
        }
        #[derive(Serialize)]
        struct OtlpPoint<'a> {
            #[serde(rename = "startTimeUnixNano", skip_serializing_if = "Option::is_none")]
            start_time_unix_nano: Option<&'a str>,
            #[serde(rename = "timeUnixNano")]
            time_unix_nano: &'a str,
            #[serde(rename = "asInt", skip_serializing_if = "Option::is_none")]
            as_int: Option<String>,
            #[serde(rename = "asDouble", skip_serializing_if = "Option::is_none")]
            as_double: Option<f64>,
            #[serde(skip_serializing_if = "Vec::is_empty")]
            attributes: Vec<OtlpKv<'a>>,
        }
        #[derive(Serialize)]
        struct OtlpHistPoint<'a> {
            #[serde(rename = "startTimeUnixNano")]
            start_time_unix_nano: &'a str,
            #[serde(rename = "timeUnixNano")]
            time_unix_nano: &'a str,
            count: String,
            sum: f64,
            #[serde(rename = "bucketCounts")]
            bucket_counts: Vec<String>,
            #[serde(rename = "explicitBounds")]
            explicit_bounds: Vec<f64>,
        }

        let start = self.start_time_unix_ns.to_string();
        let now = unix_nanos_now().to_string();
        let (vram_snapshot, spill_snapshot) = self.snapshot_state();
        let (_ptx_count, ptx_sum, ptx_buckets) = self.ptx_compile_snapshot();
        let ptx_bucket_total = ptx_buckets.iter().copied().fold(0u64, u64::saturating_add);
        let ptx_bucket_counts: Vec<String> = ptx_buckets.iter().map(u64::to_string).collect();
        let ptx_explicit_bounds: Vec<f64> = PTX_LATENCY_BUCKETS_MS
            .iter()
            .map(|&ms| ms / 1000.0)
            .collect();

        let vram_points: Vec<OtlpPoint<'_>> = vram_snapshot
            .into_iter()
            .map(|(device, tenant, tier, bytes)| OtlpPoint {
                start_time_unix_nano: None,
                time_unix_nano: &now,
                as_int: Some(otlp_as_int(bytes)),
                as_double: None,
                attributes: vec![
                    otlp_kv("device", device.to_string()),
                    otlp_kv("tenant", tenant.to_string()),
                    otlp_kv("tier", tier.to_string()),
                ],
            })
            .collect();

        let spill_points: Vec<OtlpPoint<'_>> = spill_snapshot
            .into_iter()
            .map(|(device, tier, bytes)| OtlpPoint {
                start_time_unix_nano: Some(&start),
                time_unix_nano: &now,
                as_int: Some(otlp_as_int(bytes)),
                as_double: None,
                attributes: vec![
                    otlp_kv("device", device.to_string()),
                    otlp_kv("tier", tier.as_str().to_string()),
                ],
            })
            .collect();

        let payload = ResourceMetricsPayload {
            resource_metrics: [ResourceMetrics {
                resource: AttrWrap {
                    attributes: vec![otlp_kv(
                        "service.name",
                        "craton-bolt-enterprise".to_string(),
                    )],
                },
                scope_metrics: [ScopeMetrics {
                    scope: ScopeName {
                        name: "bolt-observability",
                    },
                    metrics: vec![
                        OtlpMetric {
                            name: METRIC_VRAM_POOL_ALLOCATED,
                            unit: "By",
                            gauge: Some(OtlpGauge {
                                data_points: vram_points,
                            }),
                            sum: None,
                            histogram: None,
                        },
                        OtlpMetric {
                            name: METRIC_SPILL_BYTES_WRITTEN,
                            unit: "By",
                            gauge: None,
                            sum: Some(OtlpSum {
                                aggregation_temporality: 2,
                                is_monotonic: true,
                                data_points: spill_points,
                            }),
                            histogram: None,
                        },
                        OtlpMetric {
                            name: METRIC_JIT_CACHE_HIT_RATIO,
                            unit: "1",
                            gauge: Some(OtlpGauge {
                                data_points: vec![OtlpPoint {
                                    start_time_unix_nano: None,
                                    time_unix_nano: &now,
                                    as_int: None,
                                    as_double: Some(finite_or_zero(self.jit_hit_ratio())),
                                    attributes: Vec::new(),
                                }],
                            }),
                            sum: None,
                            histogram: None,
                        },
                        OtlpMetric {
                            name: METRIC_PTX_COMPILE_DURATION,
                            unit: "s",
                            gauge: None,
                            sum: None,
                            histogram: Some(OtlpHistogram {
                                aggregation_temporality: 2,
                                data_points: [OtlpHistPoint {
                                    start_time_unix_nano: &start,
                                    time_unix_nano: &now,
                                    count: ptx_bucket_total.to_string(),
                                    sum: finite_or_zero(ptx_sum),
                                    bucket_counts: ptx_bucket_counts,
                                    explicit_bounds: ptx_explicit_bounds,
                                }],
                            }),
                        },
                        OtlpMetric {
                            name: METRIC_GDS_DMA_THROUGHPUT,
                            unit: "By/s",
                            gauge: Some(OtlpGauge {
                                data_points: vec![OtlpPoint {
                                    start_time_unix_nano: None,
                                    time_unix_nano: &now,
                                    as_int: None,
                                    as_double: Some(finite_or_zero(self.gds_dma_throughput_bps())),
                                    attributes: Vec::new(),
                                }],
                            }),
                            sum: None,
                            histogram: None,
                        },
                        OtlpMetric {
                            name: METRIC_UCX_RDMA_BYTES,
                            unit: "By",
                            gauge: None,
                            sum: Some(OtlpSum {
                                aggregation_temporality: 2,
                                is_monotonic: true,
                                data_points: vec![OtlpPoint {
                                    start_time_unix_nano: Some(&start),
                                    time_unix_nano: &now,
                                    as_int: Some(otlp_as_int(self.ucx_rdma_bytes_total())),
                                    as_double: None,
                                    attributes: Vec::new(),
                                }],
                            }),
                            histogram: None,
                        },
                    ],
                }],
            }],
        };

        serde_json::to_string_pretty(&payload).expect("OTLP JSON serialization is infallible")
    }

    /// Render metrics in DogStatsD wire format (`metric:value|type|#tags`).
    ///
    /// Drains and emits all buffered `bolt.ptx.compile_duration_seconds|h` samples recorded
    /// since the previous DogStatsD flush.
    pub fn render_dogstatsd(&self) -> String {
        self.render_dogstatsd_inner(true)
    }

    /// Render metrics in DogStatsD wire format without draining buffered PTX compile samples.
    pub fn render_dogstatsd_peek(&self) -> String {
        self.render_dogstatsd_inner(false)
    }

    fn render_dogstatsd_inner(&self, drain_pending: bool) -> String {
        let (vram_snapshot, spill_snapshot) = self.snapshot_state();
        let mut out =
            String::with_capacity(256 + vram_snapshot.len() * 80 + spill_snapshot.len() * 72);
        for (device, tenant, tier, bytes) in &vram_snapshot {
            let _ = writeln!(
                out,
                "{METRIC_VRAM_POOL_ALLOCATED}:{bytes}|g|#device:{device},tenant:{tenant},tier:{}",
                escape_dogstatsd_tag(tier)
            );
        }
        for (device, tier, bytes) in &spill_snapshot {
            // Cumulative lifetime totals are emitted as gauges (`|g`) in DogStatsD so repeated
            // flushes do not quadratically overcount as deltas (`|c`).
            let _ = writeln!(
                out,
                "{METRIC_SPILL_BYTES_WRITTEN}:{bytes}|g|#device:{device},tier:{}",
                tier.as_str()
            );
        }
        let pending_compiles = self.ptx_compile_pending.snapshot(drain_pending);
        let _ = writeln!(
            out,
            "{METRIC_JIT_CACHE_HIT_RATIO}:{:.6}|g",
            finite_or_zero(self.jit_hit_ratio())
        );
        for seconds in pending_compiles {
            let _ = writeln!(
                out,
                "{METRIC_PTX_COMPILE_DURATION}:{:.6}|h",
                finite_or_zero(seconds)
            );
        }
        let _ = writeln!(
            out,
            "{METRIC_GDS_DMA_THROUGHPUT}:{:.2}|g",
            finite_or_zero(self.gds_dma_throughput_bps())
        );
        let _ = writeln!(
            out,
            "{METRIC_UCX_RDMA_BYTES}:{}|g",
            self.ucx_rdma_bytes_total()
        );

        out
    }
}

fn format_prom_f64(out: &mut String, val: f64, decimals: usize) {
    if val.is_nan() {
        out.push_str("NaN");
    } else if val == f64::INFINITY {
        out.push_str("+Inf");
    } else if val == f64::NEG_INFINITY {
        out.push_str("-Inf");
    } else {
        let _ = write!(out, "{val:.decimals$}");
    }
}

fn otlp_as_int(v: u64) -> String {
    v.min(i64::MAX as u64).to_string()
}

fn finite_or_zero(val: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

pub(crate) fn unix_nanos_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

#[derive(Serialize)]
pub(crate) struct OtlpKv<'a> {
    pub(crate) key: &'a str,
    pub(crate) value: OtlpStringValue,
}

#[derive(Serialize)]
pub(crate) struct OtlpStringValue {
    #[serde(rename = "stringValue")]
    pub(crate) string_value: String,
}

pub(crate) fn otlp_kv(key: &str, value: String) -> OtlpKv<'_> {
    OtlpKv {
        key,
        value: OtlpStringValue {
            string_value: value,
        },
    }
}

fn escape_label_value(v: &str) -> Cow<'_, str> {
    if !v.contains(['\\', '"', '\n', '\r']) {
        return Cow::Borrowed(v);
    }
    let mut out = String::with_capacity(v.len() + 4);
    for ch in v.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push(' '),
            other => out.push(other),
        }
    }
    Cow::Owned(out)
}

fn saturating_fetch_add(counter: &AtomicU64, delta: u64) {
    let mut cur = counter.load(Ordering::Relaxed);
    while let Err(actual) = counter.compare_exchange_weak(
        cur,
        cur.saturating_add(delta),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = actual;
    }
}

fn is_dogstatsd_tag_special(c: char) -> bool {
    matches!(c, ',' | ':' | '|' | '\u{0085}' | '\u{2028}' | '\u{2029}') || c.is_ascii_control()
}

fn escape_dogstatsd_tag(v: &str) -> Cow<'_, str> {
    if !v.chars().any(is_dogstatsd_tag_special) {
        return Cow::Borrowed(v);
    }
    Cow::Owned(
        v.chars()
            .map(|c| if is_dogstatsd_tag_special(c) { '_' } else { c })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn lock_free_ptx_compile_histogram_concurrent_accuracy() {
        let metrics = Arc::new(EnterpriseMetrics::new());
        // 4 threads × 400 samples across distinct buckets (0.5ms, 10ms, 250ms, 15000ms).
        let per_thread = 400usize;
        let samples_sec = [0.0005, 0.010, 0.250, 15.0];
        let handles: Vec<_> = (0..4)
            .map(|tid| {
                let m = Arc::clone(&metrics);
                let val = samples_sec[tid];
                thread::spawn(move || {
                    for _ in 0..per_thread {
                        m.record_ptx_compile_duration_seconds(val);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }

        let (count, sum, buckets) = metrics.ptx_compile_snapshot();
        let expected_count = (4 * per_thread) as u64;
        assert_eq!(count, expected_count);
        assert_eq!(buckets.iter().sum::<u64>(), expected_count);
        // Bucket indices: 0.5ms -> 0 (<=1), 10ms -> 2 (<=25), 250ms -> 4 (<=500), 15000ms -> 7 (+Inf).
        assert_eq!(buckets, [400, 0, 400, 0, 400, 0, 0, 400]);

        let expected_sum: f64 = samples_sec.iter().map(|&s| s * per_thread as f64).sum();
        assert!(
            (sum - expected_sum).abs() < 1e-6,
            "sum mismatch: got {sum}, expected {expected_sum}"
        );

        let prom = metrics.render_prometheus();
        assert!(prom.contains(&format!("bolt_jit_ptx_compile_ms_count {expected_count}")));
        assert!(prom.contains("bolt_jit_ptx_compile_ms_bucket{le=\"1\"} 400"));
        assert!(prom.contains("bolt_jit_ptx_compile_ms_bucket{le=\"25\"} 800"));
        assert!(prom.contains("bolt_jit_ptx_compile_ms_bucket{le=\"500\"} 1200"));
        assert!(prom.contains("bolt_jit_ptx_compile_ms_bucket{le=\"+Inf\"} 1600"));
    }

    #[test]
    fn hbm_is_interned_and_updating_existing_custom_tier_reuses_arc() {
        let metrics = EnterpriseMetrics::new();
        let d0 = DeviceId(0);
        let t1 = TenantId(1);
        let t2 = TenantId(2);

        metrics.set_vram_allocated(d0, t1, "hbm", 100);
        metrics.set_vram_allocated(d0, t2, "hbm", 200);
        metrics.set_vram_allocated(d0, t1, "nvlink_custom", 300);

        let (hbm1, hbm2, custom_before) = {
            let guard = metrics.state.lock();
            let find = |tenant: u64, tier: &str| {
                guard
                    .vram_allocated
                    .iter()
                    .find(|((d, t, k), _)| *d == 0 && *t == tenant && k.as_ref() == tier)
                    .map(|((_, _, k), _)| Arc::clone(k))
                    .unwrap()
            };
            (find(1, "hbm"), find(2, "hbm"), find(1, "nvlink_custom"))
        };
        assert!(
            Arc::ptr_eq(&hbm1, &hbm2),
            "expected \"hbm\" to share interned Arc<str>"
        );

        metrics.set_vram_allocated(d0, t1, "nvlink_custom", 400);
        let custom_after = {
            let guard = metrics.state.lock();
            let found = guard
                .vram_allocated
                .iter()
                .find(|((d, t, k), _)| *d == 0 && *t == 1 && k.as_ref() == "nvlink_custom")
                .map(|((_, _, k), _)| Arc::clone(k))
                .unwrap();
            drop(guard);
            found
        };
        assert!(
            Arc::ptr_eq(&custom_before, &custom_after),
            "expected updating existing custom tier to reuse Arc<str>"
        );
        assert!(metrics.remove_vram_series(d0, t1, "nvlink_custom"));
        assert!(!metrics.remove_vram_series(d0, t1, "nvlink_custom"));
    }

    #[test]
    fn set_vram_allocated_batch_matches_individual_updates_and_reuses_interned_arcs() {
        let batch_metrics = EnterpriseMetrics::new();
        let single_metrics = EnterpriseMetrics::new();

        // Empty batch is a no-op.
        batch_metrics.set_vram_allocated_batch(&[]);
        assert_eq!(
            batch_metrics.render_prometheus(),
            single_metrics.render_prometheus()
        );

        let initial = [
            (DeviceId(0), TenantId(1), "hbm", 1024),
            (DeviceId(0), TenantId(2), "hbm", 2048),
            (DeviceId(1), TenantId(1), "pool", 4096),
            (DeviceId(1), TenantId(2), "custom_nvlink", 8192),
        ];
        batch_metrics.set_vram_allocated_batch(&initial);
        for &(device, tenant, tier, bytes) in &initial {
            single_metrics.set_vram_allocated(device, tenant, tier, bytes);
        }
        assert_eq!(
            batch_metrics.render_prometheus(),
            single_metrics.render_prometheus()
        );
        assert_eq!(
            batch_metrics.render_dogstatsd_peek(),
            single_metrics.render_dogstatsd_peek()
        );

        let (hbm1, hbm2, custom_before) = {
            let guard = batch_metrics.state.lock();
            let find = |device: u32, tenant: u64, tier: &str| {
                guard
                    .vram_allocated
                    .iter()
                    .find(|((d, t, k), _)| *d == device && *t == tenant && k.as_ref() == tier)
                    .map(|((_, _, k), _)| Arc::clone(k))
                    .unwrap()
            };
            (
                find(0, 1, "hbm"),
                find(0, 2, "hbm"),
                find(1, 2, "custom_nvlink"),
            )
        };
        assert!(Arc::ptr_eq(&hbm1, &hbm2));

        // Second batch overwrites existing entries and reuses existing custom tier Arc<str>.
        let updates = [
            (DeviceId(0), TenantId(1), "hbm", 5555),
            (DeviceId(1), TenantId(2), "custom_nvlink", 9999),
        ];
        batch_metrics.set_vram_allocated_batch(&updates);
        for &(device, tenant, tier, bytes) in &updates {
            single_metrics.set_vram_allocated(device, tenant, tier, bytes);
        }
        assert_eq!(
            batch_metrics.render_prometheus(),
            single_metrics.render_prometheus()
        );
        let custom_after = {
            let guard = batch_metrics.state.lock();
            let found = guard
                .vram_allocated
                .iter()
                .find(|((d, t, k), _)| *d == 1 && *t == 2 && k.as_ref() == "custom_nvlink")
                .map(|((_, _, k), _)| Arc::clone(k))
                .unwrap();
            drop(guard);
            found
        };
        assert!(Arc::ptr_eq(&custom_before, &custom_after));
    }

    #[test]
    fn histogram_count_matches_inf_bucket_under_concurrent_writes() {
        let metrics = Arc::new(EnterpriseMetrics::new());
        let writer_metrics = Arc::clone(&metrics);
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let done_writer = Arc::clone(&done);
        let writer = thread::spawn(move || {
            for _ in 0..5_000 {
                writer_metrics.record_ptx_compile_duration_seconds(0.01);
            }
            done_writer.store(true, Ordering::Release);
        });

        while !done.load(Ordering::Acquire) {
            let prom = metrics.render_prometheus();
            let summary_count: u64 = prom
                .lines()
                .find_map(|l| {
                    l.strip_prefix(&format!("{{\"{METRIC_PTX_COMPILE_DURATION}_count\"}} "))
                })
                .unwrap()
                .parse()
                .unwrap();
            let summary_sum_s: f64 = prom
                .lines()
                .find_map(|l| {
                    l.strip_prefix(&format!("{{\"{METRIC_PTX_COMPILE_DURATION}_sum\"}} "))
                })
                .unwrap()
                .parse()
                .unwrap();
            let inf_val: u64 = prom
                .lines()
                .find_map(|l| l.strip_prefix("bolt_jit_ptx_compile_ms_bucket{le=\"+Inf\"} "))
                .unwrap()
                .parse()
                .unwrap();
            let count_val: u64 = prom
                .lines()
                .find_map(|l| l.strip_prefix("bolt_jit_ptx_compile_ms_count "))
                .unwrap()
                .parse()
                .unwrap();
            let hist_sum_ms: f64 = prom
                .lines()
                .find_map(|l| l.strip_prefix("bolt_jit_ptx_compile_ms_sum "))
                .unwrap()
                .parse()
                .unwrap();
            assert_eq!(
                summary_count, count_val,
                "Prometheus summary != histogram count"
            );
            assert_eq!(inf_val, count_val, "Prometheus histogram +Inf != count");
            let expected_ms = summary_count as f64 * 10.0;
            assert!(
                (hist_sum_ms - expected_ms).abs() < 1e-2,
                "histogram sum skewed: got {hist_sum_ms}, expected {expected_ms} for count {summary_count}"
            );
            assert!(
                (summary_sum_s * 1000.0 - hist_sum_ms).abs() < 1e-2,
                "summary sum skewed vs histogram sum: {summary_sum_s}s vs {hist_sum_ms}ms"
            );

            let otlp: serde_json::Value =
                serde_json::from_str(&metrics.render_otlp_json()).unwrap();
            let dp = &otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["name"] == METRIC_PTX_COMPILE_DURATION)
                .unwrap()["histogram"]["dataPoints"][0];
            let otlp_count: u64 = dp["count"].as_str().unwrap().parse().unwrap();
            let otlp_sum: u64 = dp["bucketCounts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap().parse::<u64>().unwrap())
                .sum();
            assert_eq!(otlp_count, otlp_sum, "OTLP histogram count != sum(buckets)");
        }
        writer.join().unwrap();
    }

    #[test]
    fn custom_tiers_intern_o1_reuse_arc_and_stay_bounded() {
        let metrics = EnterpriseMetrics::new();
        let d0 = DeviceId(0);
        let d1 = DeviceId(1);
        let t1 = TenantId(1);
        let t2 = TenantId(2);

        // Same custom tier across distinct (device, tenant) pairs reuses one interned Arc<str>.
        metrics.set_vram_allocated(d0, t1, "nvlink_shared", 10);
        metrics.set_vram_allocated(d1, t2, "nvlink_shared", 20);
        let (a, b, intern_len) = {
            let guard = metrics.state.lock();
            let find = |device: u32, tenant: u64| {
                guard
                    .vram_allocated
                    .iter()
                    .find(|((d, t, k), _)| {
                        *d == device && *t == tenant && k.as_ref() == "nvlink_shared"
                    })
                    .map(|((_, _, k), _)| Arc::clone(k))
                    .unwrap()
            };
            (find(0, 1), find(1, 2), guard.tier_intern.len())
        };
        assert!(
            Arc::ptr_eq(&a, &b),
            "expected distinct series with same custom tier to share interned Arc<str>"
        );
        assert_eq!(intern_len, 1);
        drop((a, b));

        // Removing one series keeps the interned entry alive; removing the last prunes it.
        assert!(metrics.remove_vram_series(d0, t1, "nvlink_shared"));
        assert_eq!(metrics.state.lock().tier_intern.len(), 1);
        assert!(metrics.remove_vram_series(d1, t2, "nvlink_shared"));
        assert_eq!(metrics.state.lock().tier_intern.len(), 0);

        // Static tiers never enter tier_intern; many unique custom tiers stay bounded to MAX_VRAM_SERIES.
        metrics.set_vram_allocated(d0, t1, "hbm", 1);
        assert_eq!(metrics.state.lock().tier_intern.len(), 0);
        let custom_count = MAX_VRAM_SERIES + 64;
        for i in 0..custom_count {
            let name = format!("tier_{i}");
            metrics.set_vram_allocated(d0, t1, &name, i as u64);
        }
        let guard = metrics.state.lock();
        assert!(
            guard.tier_intern.len() <= MAX_VRAM_SERIES,
            "tier_intern grew unbounded: {}",
            guard.tier_intern.len()
        );
        assert!(!guard.tier_intern.contains("tier_0"));
        let last_name = format!("tier_{}", custom_count - 1);
        assert!(guard.tier_intern.contains(last_name.as_str()));
        drop(guard);

        // Re-inserting an active custom tier on another device reuses its existing Arc<str>.
        let before = {
            let guard = metrics.state.lock();
            Arc::clone(guard.tier_intern.get(last_name.as_str()).unwrap())
        };
        metrics.set_vram_allocated(d1, t2, &last_name, 999);
        let after = {
            let guard = metrics.state.lock();
            let found = guard
                .vram_allocated
                .iter()
                .find(|((d, t, k), _)| *d == 1 && *t == 2 && k.as_ref() == last_name)
                .map(|((_, _, k), _)| Arc::clone(k))
                .unwrap();
            drop(guard);
            found
        };
        assert!(Arc::ptr_eq(&before, &after));
    }

    #[test]
    fn jit_cache_counters_saturate_at_u64_max() {
        let metrics = EnterpriseMetrics::new();
        metrics.jit_cache_hits.store(u64::MAX, Ordering::Relaxed);
        metrics.jit_cache_misses.store(u64::MAX, Ordering::Relaxed);
        metrics.record_jit_cache_hit();
        metrics.record_jit_cache_miss();
        assert_eq!(metrics.jit_cache_hits.load(Ordering::Relaxed), u64::MAX);
        assert_eq!(metrics.jit_cache_misses.load(Ordering::Relaxed), u64::MAX);
    }

    #[test]
    fn custom_tiers_eviction_stays_linear_past_capacity() {
        let metrics = EnterpriseMetrics::new();
        let d0 = DeviceId(0);
        let t1 = TenantId(1);
        let total = MAX_VRAM_SERIES + 2_000;
        let start = std::time::Instant::now();
        for i in 0..total {
            metrics.set_vram_allocated(d0, t1, format!("custom_{i}"), i as u64);
        }
        assert!(
            start.elapsed().as_secs() < 5,
            "intern_tier exhibited superlinear slowdown: {:?}",
            start.elapsed()
        );
        let guard = metrics.state.lock();
        assert!(guard.tier_intern.len() <= MAX_VRAM_SERIES);
        assert!(!guard.tier_intern.contains("custom_0"));
        assert!(guard
            .tier_intern
            .contains(&*format!("custom_{}", total - 1)));
    }

    #[test]
    fn tier_labels_are_capped_at_char_boundary_and_removable() {
        let metrics = EnterpriseMetrics::new();
        let d0 = DeviceId(0);
        let t1 = TenantId(1);

        // Oversized ASCII tier is capped at MAX_TIER_NAME_BYTES (256) and matched on remove.
        let long_ascii = "a".repeat(300);
        let expected_ascii = "a".repeat(256);
        metrics.set_vram_allocated(d0, t1, &long_ascii, 100);
        // Batch setter must apply the exact same cap and update the existing series.
        metrics.set_vram_allocated_batch(&[(d0, t1, &long_ascii, 200)]);

        // Multibyte UTF-8 straddling byte 256 ('é' is 2 bytes at 255..257) floors to 255 bytes.
        let mut split_utf8 = "b".repeat(255);
        split_utf8.push('é');
        let expected_utf8 = "b".repeat(255);
        metrics.set_vram_allocated(d0, t1, &split_utf8, 300);

        {
            let guard = metrics.state.lock();
            let mut tiers: Vec<(&str, u64)> = guard
                .vram_allocated
                .iter()
                .map(|((_, _, k), &v)| (k.as_ref(), v))
                .collect();
            tiers.sort_unstable();
            assert_eq!(
                tiers,
                vec![
                    (expected_ascii.as_str(), 200),
                    (expected_utf8.as_str(), 300),
                ]
            );
            assert!(guard.tier_intern.contains(expected_ascii.as_str()));
            assert!(guard.tier_intern.contains(expected_utf8.as_str()));
            assert!(guard.tier_intern.iter().all(|k| k.len() <= 256));
        }

        // Removing with the original uncapped strings matches the capped keys and prunes interned Arcs.
        assert!(metrics.remove_vram_series(d0, t1, &long_ascii));
        assert!(!metrics.remove_vram_series(d0, t1, &long_ascii));
        assert!(metrics.remove_vram_series(d0, t1, &split_utf8));
        assert!(!metrics.remove_vram_series(d0, t1, &split_utf8));
        assert!(metrics.state.lock().tier_intern.is_empty());
    }

    #[test]
    fn jit_hit_ratio_avoids_u64_max_saturation_distortion() {
        let metrics = EnterpriseMetrics::new();
        assert_eq!(metrics.jit_hit_ratio(), 0.0);

        metrics
            .jit_cache_hits
            .store(u64::MAX / 2, Ordering::Relaxed);
        metrics.jit_cache_misses.store(u64::MAX, Ordering::Relaxed);
        let ratio = metrics.jit_hit_ratio();
        let expected = 1.0 / 3.0;
        assert!(
            (ratio - expected).abs() < 1e-12,
            "expected ~{expected}, got {ratio}"
        );
    }

    #[test]
    fn otlp_cumulative_metrics_emit_start_time_and_clamp_as_int_to_sfixed64() {
        let metrics = EnterpriseMetrics::new();
        metrics.set_vram_allocated(DeviceId(0), TenantId(1), "hbm", u64::MAX);
        metrics.add_spill_bytes_written(DeviceId(0), SpillTier::Nvme, u64::MAX);
        metrics.add_ucx_rdma_bytes(u64::MAX);
        metrics.record_ptx_compile_duration_seconds(0.01);

        let otlp: serde_json::Value = serde_json::from_str(&metrics.render_otlp_json()).unwrap();
        let list = otlp["resourceMetrics"][0]["scopeMetrics"][0]["metrics"]
            .as_array()
            .unwrap();
        let find = |name: &str| list.iter().find(|m| m["name"] == name).unwrap();
        let expected_start = metrics.start_time_unix_ns.to_string();
        let max_i64 = i64::MAX.to_string();

        // Gauge omits startTimeUnixNano and clamps asInt to i64::MAX.
        let vram_dp = &find(METRIC_VRAM_POOL_ALLOCATED)["gauge"]["dataPoints"][0];
        assert!(vram_dp.get("startTimeUnixNano").is_none());
        assert_eq!(vram_dp["asInt"], max_i64);

        // Cumulative sums emit startTimeUnixNano and clamp asInt to i64::MAX.
        for name in [METRIC_SPILL_BYTES_WRITTEN, METRIC_UCX_RDMA_BYTES] {
            let dp = &find(name)["sum"]["dataPoints"][0];
            assert_eq!(dp["startTimeUnixNano"], expected_start);
            assert_eq!(dp["asInt"], max_i64);
        }

        // Cumulative histogram emits startTimeUnixNano.
        let hist_dp = &find(METRIC_PTX_COMPILE_DURATION)["histogram"]["dataPoints"][0];
        assert_eq!(hist_dp["startTimeUnixNano"], expected_start);
    }

    #[test]
    fn dogstatsd_sanitizes_non_finite_float_gauges() {
        let metrics = EnterpriseMetrics::new();
        for bits in [
            f64::NAN.to_bits(),
            f64::INFINITY.to_bits(),
            f64::NEG_INFINITY.to_bits(),
        ] {
            metrics
                .gds_dma_throughput_bps_bits
                .store(bits, Ordering::Relaxed);
            let out = metrics.render_dogstatsd_peek();
            assert!(
                out.contains(&format!("{METRIC_GDS_DMA_THROUGHPUT}:0.00|g")),
                "expected finite 0.00 for bits={bits:#x}, got:\n{out}"
            );
            assert!(
                out.contains(&format!("{METRIC_JIT_CACHE_HIT_RATIO}:0.000000|g")),
                "expected finite hit ratio for bits={bits:#x}, got:\n{out}"
            );
        }
    }
}
