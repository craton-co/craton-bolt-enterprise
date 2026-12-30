// SPDX-License-Identifier: BUSL-1.1

//! GPU hardware health watchdog monitoring ECC errors, thermals, NVLink lanes, and CUDA Xid faults.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use bolt_core_spi::DeviceId;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tracing::{error, info, warn};

/// Default NVML polling cadence in milliseconds (see `docs/ARCHITECTURE.md`).
pub const DEFAULT_POLL_INTERVAL_MS: u64 = 500;

/// Default thermal throttling warning threshold in Celsius.
pub const DEFAULT_THERMAL_WARNING_C: u32 = 82;

/// Default critical thermal cordon threshold in Celsius.
pub const DEFAULT_THERMAL_CORDON_C: u32 = 90;

/// CUDA fatal Xid fault codes that require immediate device cordoning
/// (includes Ampere/Hopper ECC, page-retirement, NVLink, and containment faults).
pub const FATAL_XID_CODES: &[u32] = &[31, 48, 63, 64, 74, 79, 94, 95];

/// Point-in-time GPU telemetry sample polled from NVML (or stubbed in `cuda-stub` builds).
///
/// `xid_code: Some(0)` is treated as no Xid event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuHealthSample {
    pub device: DeviceId,
    pub ecc_uncorrectable_errors: u64,
    pub temp_celsius: u32,
    pub nvlink_down_lanes: u32,
    pub xid_code: Option<u32>,
}

/// Health classification emitted by [`GpuHealthWatchdog`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HealthVerdict {
    Healthy,
    Warning(String),
    Cordoned { reason: String },
}

#[derive(Debug, Default)]
struct WatchdogState {
    cordoned: BTreeMap<DeviceId, String>,
    last_verdicts: BTreeMap<DeviceId, HealthVerdict>,
    thermal_warn_streaks: BTreeMap<DeviceId, u32>,
    last_sample_ms: BTreeMap<DeviceId, u64>,
}

/// Evaluates GPU health samples and tracks cordoned devices until explicitly uncordoned.
///
/// # Examples
///
/// ```
/// use bolt_core_spi::DeviceId;
/// use bolt_ha::{GpuHealthSample, GpuHealthWatchdog, HealthVerdict};
///
/// let wd = GpuHealthWatchdog::new();
/// let sample = GpuHealthSample {
///     device: DeviceId(0),
///     ecc_uncorrectable_errors: 0,
///     temp_celsius: 65,
///     nvlink_down_lanes: 0,
///     xid_code: None,
/// };
/// assert_eq!(wd.evaluate(&sample), HealthVerdict::Healthy);
/// ```
#[derive(Debug)]
pub struct GpuHealthWatchdog {
    thermal_warning_c: u32,
    thermal_cordon_c: u32,
    thermal_clear_c: Option<u32>,
    thermal_warning_samples: u32,
    any_cordoned: AtomicBool,
    state: RwLock<WatchdogState>,
}

impl Default for GpuHealthWatchdog {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuHealthWatchdog {
    pub fn new() -> Self {
        Self::with_thresholds(DEFAULT_THERMAL_WARNING_C, DEFAULT_THERMAL_CORDON_C)
    }

    pub fn with_thresholds(thermal_warning_c: u32, thermal_cordon_c: u32) -> Self {
        let warn_c = thermal_warning_c.min(thermal_cordon_c);
        Self {
            thermal_warning_c: warn_c,
            thermal_cordon_c,
            thermal_clear_c: None,
            thermal_warning_samples: 1,
            any_cordoned: AtomicBool::new(false),
            state: RwLock::new(WatchdogState::default()),
        }
    }

    /// Require `consecutive_samples` consecutive thermal-warning samples before emitting
    /// a thermal `Warning` verdict. Fatal conditions always cordon immediately.
    ///
    /// Values of `0` are clamped to `1`.
    pub fn with_thermal_warning_samples(mut self, consecutive_samples: u32) -> Self {
        self.thermal_warning_samples = consecutive_samples.max(1);
        self
    }

    /// Set a thermal exit hysteresis threshold in Celsius.
    ///
    /// When configured, a device's thermal warning streak clears only once
    /// `temp_celsius <= clear_c`. Temperatures strictly between `clear_c` and
    /// `thermal_warning_c` hold the streak without flapping. Values above
    /// `thermal_warning_c` are clamped to `thermal_warning_c`.
    pub fn with_thermal_clear_celsius(mut self, clear_c: u32) -> Self {
        self.thermal_clear_c = Some(clear_c.min(self.thermal_warning_c));
        self
    }

    pub fn thermal_warning_samples(&self) -> u32 {
        self.thermal_warning_samples
    }

    pub fn poll_interval_ms(&self) -> u64 {
        DEFAULT_POLL_INTERVAL_MS
    }

    /// Evaluate a health sample, automatically cordoning on fatal conditions.
    ///
    /// Once cordoned, a device stays cordoned (preserving its original root cause)
    /// until [`Self::uncordon`] is explicitly called after driver/pod reset.
    pub fn evaluate(&self, sample: &GpuHealthSample) -> HealthVerdict {
        self.evaluate_inner(sample, None)
    }

    /// Evaluate a health sample and record its monotonic observation timestamp (in ms)
    /// for staleness tracking via [`Self::stale_devices`].
    pub fn evaluate_at(&self, sample: &GpuHealthSample, observed_at_ms: u64) -> HealthVerdict {
        self.evaluate_inner(sample, Some(observed_at_ms))
    }

    /// Return devices whose last observed sample timestamp (from [`Self::evaluate_at`])
    /// is older than `max_stale_ms` relative to `now_ms`.
    pub fn stale_devices(&self, now_ms: u64, max_stale_ms: u64) -> Vec<DeviceId> {
        let state = self.state.read();
        state
            .last_sample_ms
            .iter()
            .filter(|(_, &last_ms)| now_ms.saturating_sub(last_ms) > max_stale_ms)
            .map(|(&dev, _)| dev)
            .collect()
    }

    fn record_sample_ts(state: &mut WatchdogState, device: DeviceId, observed_at_ms: Option<u64>) {
        if let Some(ts) = observed_at_ms {
            state
                .last_sample_ms
                .entry(device)
                .and_modify(|prev| *prev = (*prev).max(ts))
                .or_insert(ts);
        }
    }

    fn finish_already_cordoned(
        &self,
        device: DeviceId,
        observed_at_ms: Option<u64>,
    ) -> Option<HealthVerdict> {
        let mut state = self.state.write();
        let existing = state.cordoned.get(&device)?.clone();
        Self::record_sample_ts(&mut state, device, observed_at_ms);
        let verdict = HealthVerdict::Cordoned { reason: existing };
        state.last_verdicts.insert(device, verdict.clone());
        Some(verdict)
    }

    fn evaluate_inner(
        &self,
        sample: &GpuHealthSample,
        observed_at_ms: Option<u64>,
    ) -> HealthVerdict {
        let xid = sample.xid_code.filter(|&c| c != 0);
        // Fast path: check cordoned/healthy/deadband status before allocating any diagnostic Strings.
        let already_cordoned = {
            let state = self.state.read();
            let ts_up_to_date = observed_at_ms.is_none_or(|ts| {
                state
                    .last_sample_ms
                    .get(&sample.device)
                    .is_some_and(|&prev| prev >= ts)
            });
            if let Some(existing) = state.cordoned.get(&sample.device) {
                if ts_up_to_date {
                    return HealthVerdict::Cordoned {
                        reason: existing.clone(),
                    };
                }
                true
            } else {
                let has_fatal = sample.ecc_uncorrectable_errors > 0
                    || xid.is_some_and(|c| FATAL_XID_CODES.contains(&c))
                    || sample.nvlink_down_lanes > 0
                    || sample.temp_celsius >= self.thermal_cordon_c;
                let has_warn = sample.temp_celsius >= self.thermal_warning_c || xid.is_some();
                let in_deadband = !has_fatal
                    && !has_warn
                    && self
                        .thermal_clear_c
                        .is_some_and(|clear_c| sample.temp_celsius > clear_c);
                let streak = state
                    .thermal_warn_streaks
                    .get(&sample.device)
                    .copied()
                    .unwrap_or(0);
                if !has_fatal
                    && !has_warn
                    && (streak == 0 || in_deadband)
                    && ts_up_to_date
                    && state.last_verdicts.get(&sample.device) == Some(&HealthVerdict::Healthy)
                {
                    return HealthVerdict::Healthy;
                }
                false
            }
        };

        if already_cordoned {
            if let Some(verdict) = self.finish_already_cordoned(sample.device, observed_at_ms) {
                return verdict;
            }
        }

        let fatal_reason = if sample.ecc_uncorrectable_errors > 0 {
            Some(format!(
                "uncorrectable ECC errors detected: {}",
                sample.ecc_uncorrectable_errors
            ))
        } else if let Some(xid) = xid.filter(|c| FATAL_XID_CODES.contains(c)) {
            Some(format!("fatal CUDA Xid {xid} fault"))
        } else if sample.nvlink_down_lanes > 0 {
            Some(format!(
                "NVLink lane drop detected: {} lane(s) down",
                sample.nvlink_down_lanes
            ))
        } else if sample.temp_celsius >= self.thermal_cordon_c {
            Some(format!(
                "critical thermal throttling: {}C >= {}C",
                sample.temp_celsius, self.thermal_cordon_c
            ))
        } else {
            None
        };

        let raw_thermal_warn =
            fatal_reason.is_none() && sample.temp_celsius >= self.thermal_warning_c;
        let xid_warn = fatal_reason
            .is_none()
            .then(|| xid.map(|code| format!("non-fatal CUDA Xid {code} event")))
            .flatten();

        let mut state = self.state.write();
        Self::record_sample_ts(&mut state, sample.device, observed_at_ms);
        let verdict = if let Some(existing) = state.cordoned.get(&sample.device).cloned() {
            HealthVerdict::Cordoned { reason: existing }
        } else if let Some(reason) = fatal_reason {
            error!(device = sample.device.0, reason = %reason, "Cordoning unhealthy GPU");
            state.cordoned.insert(sample.device, reason.clone());
            self.any_cordoned.store(true, Ordering::Release);
            state.thermal_warn_streaks.remove(&sample.device);
            HealthVerdict::Cordoned { reason }
        } else {
            let thermal_warn = if raw_thermal_warn {
                let streak = state.thermal_warn_streaks.entry(sample.device).or_insert(0);
                *streak = streak.saturating_add(1);
                (*streak >= self.thermal_warning_samples).then(|| {
                    format!(
                        "thermal throttling warning: {}C >= {}C",
                        sample.temp_celsius, self.thermal_warning_c
                    )
                })
            } else {
                if self
                    .thermal_clear_c
                    .is_none_or(|clear_c| sample.temp_celsius <= clear_c)
                {
                    state.thermal_warn_streaks.remove(&sample.device);
                }
                None
            };
            match (thermal_warn, xid_warn) {
                (Some(t), Some(x)) => {
                    let msg = format!("{t}; {x}");
                    warn!(device = sample.device.0, "{msg}");
                    HealthVerdict::Warning(msg)
                }
                (Some(w), None) | (None, Some(w)) => {
                    warn!(device = sample.device.0, "{w}");
                    HealthVerdict::Warning(w)
                }
                (None, None) => HealthVerdict::Healthy,
            }
        };

        state.last_verdicts.insert(sample.device, verdict.clone());
        verdict
    }

    /// Manually cordon a GPU device with the given reason (preserving any existing root cause).
    pub fn cordon(&self, device: DeviceId, reason: impl Into<String>) {
        let reason = reason.into();
        let mut state = self.state.write();
        let preserved = state
            .cordoned
            .entry(device)
            .or_insert_with(|| {
                error!(device = device.0, reason = %reason, "Cordoning unhealthy GPU");
                reason
            })
            .clone();
        self.any_cordoned.store(true, Ordering::Release);
        state.thermal_warn_streaks.remove(&device);
        state
            .last_verdicts
            .insert(device, HealthVerdict::Cordoned { reason: preserved });
    }

    /// Clear a device's cordon status (returns `true` if it was previously cordoned).
    pub fn uncordon(&self, device: DeviceId) -> bool {
        let mut state = self.state.write();
        let removed = state.cordoned.remove(&device).is_some();
        if removed {
            self.any_cordoned
                .store(!state.cordoned.is_empty(), Ordering::Release);
            info!(device = device.0, "Uncordoned recovered GPU");
            state.last_verdicts.remove(&device);
            state.thermal_warn_streaks.remove(&device);
            state.last_sample_ms.remove(&device);
        }
        removed
    }

    /// Lock-free check returning `true` if any device is currently cordoned.
    pub fn has_cordoned(&self) -> bool {
        self.any_cordoned.load(Ordering::Acquire)
    }

    pub fn is_cordoned(&self, device: DeviceId) -> bool {
        self.state.read().cordoned.contains_key(&device)
    }

    pub fn cordon_reason(&self, device: DeviceId) -> Option<String> {
        self.state.read().cordoned.get(&device).cloned()
    }

    pub fn cordoned_devices(&self) -> Vec<(DeviceId, String)> {
        self.state
            .read()
            .cordoned
            .iter()
            .map(|(&dev, reason)| (dev, reason.clone()))
            .collect()
    }

    pub fn last_verdict(&self, device: DeviceId) -> Option<HealthVerdict> {
        self.state.read().last_verdicts.get(&device).cloned()
    }

    /// Remove all tracked state for a decommissioned/unplugged GPU device.
    ///
    /// Callers using ephemeral or synthetic [`DeviceId`] values should invoke this
    /// method (or [`Self::prune_healthy_verdicts`]) periodically so `last_verdicts`
    /// and `thermal_warn_streaks` do not grow unboundedly.
    pub fn remove_device(&self, device: DeviceId) {
        let mut state = self.state.write();
        state.cordoned.remove(&device);
        self.any_cordoned
            .store(!state.cordoned.is_empty(), Ordering::Release);
        state.last_verdicts.remove(&device);
        state.thermal_warn_streaks.remove(&device);
        state.last_sample_ms.remove(&device);
    }

    /// Prune cached [`HealthVerdict::Healthy`] entries that have no active thermal
    /// warning streak so ephemeral device IDs do not accumulate unboundedly.
    ///
    /// Cordoned devices and devices with active warnings or thermal streaks are
    /// retained. Returns the number of entries removed.
    pub fn prune_healthy_verdicts(&self) -> usize {
        let mut state = self.state.write();
        let st = &mut *state;
        let before = st.last_verdicts.len();
        let cordoned = &st.cordoned;
        let streaks = &st.thermal_warn_streaks;
        let last_sample_ms = &mut st.last_sample_ms;
        st.last_verdicts.retain(|dev, verdict| {
            let keep = cordoned.contains_key(dev)
                || streaks.contains_key(dev)
                || !matches!(verdict, HealthVerdict::Healthy);
            if !keep {
                last_sample_ms.remove(dev);
            }
            keep
        });
        before - st.last_verdicts.len()
    }

    /// Return all non-cordoned devices from `devices` under a single read lock.
    pub fn filter_healthy(&self, devices: &[DeviceId]) -> Vec<DeviceId> {
        let state = self.state.read();
        devices
            .iter()
            .copied()
            .filter(|d| !state.cordoned.contains_key(d))
            .collect()
    }

    /// Count non-cordoned devices in `devices` under a single read lock without heap allocation.
    pub fn count_healthy(&self, devices: &[DeviceId]) -> usize {
        let state = self.state.read();
        devices
            .iter()
            .filter(|d| !state.cordoned.contains_key(d))
            .count()
    }

    /// Select the `idx`-th (modulo healthy count) non-cordoned device under a single read lock
    /// without heap allocation.
    pub fn nth_healthy(&self, devices: &[DeviceId], idx: usize) -> Option<DeviceId> {
        let state = self.state.read();
        let count = devices
            .iter()
            .filter(|d| !state.cordoned.contains_key(d))
            .count();
        if count == 0 {
            return None;
        }
        devices
            .iter()
            .copied()
            .filter(|d| !state.cordoned.contains_key(d))
            .nth(idx % count)
    }

    /// Return `true` if at least one device in `devices` other than `excluded` is not cordoned.
    pub(crate) fn has_healthy_other_than(&self, devices: &[DeviceId], excluded: DeviceId) -> bool {
        let state = self.state.read();
        devices
            .iter()
            .any(|&d| d != excluded && !state.cordoned.contains_key(&d))
    }
}

#[cfg(test)]
mod tests {
    use super::GpuHealthWatchdog;
    use bolt_core_spi::DeviceId;

    #[test]
    fn count_healthy_matches_filter_healthy_without_allocation() {
        let wd = GpuHealthWatchdog::new();
        let devices = [DeviceId(0), DeviceId(1), DeviceId(2), DeviceId(1)];

        assert_eq!(wd.count_healthy(&[]), 0);
        assert_eq!(
            wd.count_healthy(&devices),
            wd.filter_healthy(&devices).len()
        );
        assert_eq!(wd.count_healthy(&devices), 4);

        // Cordoning a device outside the slice does not affect the count.
        wd.cordon(DeviceId(99), "external");
        assert_eq!(wd.count_healthy(&devices), 4);

        // Cordoning a duplicated device removes all matching occurrences from the count.
        wd.cordon(DeviceId(1), "ecc");
        assert_eq!(wd.count_healthy(&devices), 2);
        assert_eq!(
            wd.count_healthy(&devices),
            wd.filter_healthy(&devices).len()
        );

        wd.cordon(DeviceId(0), "xid");
        wd.cordon(DeviceId(2), "thermal");
        assert_eq!(wd.count_healthy(&devices), 0);

        assert!(wd.uncordon(DeviceId(1)));
        assert_eq!(wd.count_healthy(&devices), 2);
        assert_eq!(
            wd.count_healthy(&devices),
            wd.filter_healthy(&devices).len()
        );
    }

    #[test]
    fn evaluate_at_tracks_monotonic_staleness_and_cleans_up() {
        use super::{GpuHealthSample, HealthVerdict};

        let sample = |dev, temp_celsius| GpuHealthSample {
            device: DeviceId(dev),
            ecc_uncorrectable_errors: 0,
            temp_celsius,
            nvlink_down_lanes: 0,
            xid_code: None,
        };
        let wd = GpuHealthWatchdog::with_thresholds(80, 90)
            .with_thermal_warning_samples(2)
            .with_thermal_clear_celsius(75);

        assert_eq!(
            wd.evaluate_at(&sample(1, 60), 1_000),
            HealthVerdict::Healthy
        );
        assert_eq!(
            wd.evaluate_at(&sample(2, 60), 1_500),
            HealthVerdict::Healthy
        );
        // Out-of-order older sample must not regress freshness timestamp.
        assert_eq!(wd.evaluate_at(&sample(2, 60), 500), HealthVerdict::Healthy);
        // Boundary: age == max_stale_ms is not stale; age > max_stale_ms is stale.
        assert_eq!(wd.stale_devices(1_500, 500), Vec::<DeviceId>::new());
        assert_eq!(wd.stale_devices(1_501, 500), vec![DeviceId(1)]);
        assert_eq!(wd.stale_devices(2_100, 500), vec![DeviceId(1), DeviceId(2)]);

        // Cordoned device timestamp still advances when evaluate_at observes a newer sample.
        wd.cordon(DeviceId(2), "ecc");
        assert!(matches!(
            wd.evaluate_at(&sample(2, 60), 2_000),
            HealthVerdict::Cordoned { .. }
        ));
        assert_eq!(wd.stale_devices(2_100, 500), vec![DeviceId(1)]);

        // Deadband sample keeps thermal streak without flapping to warning or clearing early.
        assert_eq!(
            wd.evaluate_at(&sample(3, 85), 2_000),
            HealthVerdict::Healthy
        );
        assert_eq!(
            wd.evaluate_at(&sample(3, 78), 2_000),
            HealthVerdict::Healthy
        );
        assert_eq!(
            wd.evaluate_at(&sample(3, 78), 2_000),
            HealthVerdict::Healthy
        );
        assert!(matches!(
            wd.evaluate_at(&sample(3, 85), 2_000),
            HealthVerdict::Warning(_)
        ));

        // prune_healthy_verdicts removes healthy dev 1 (and its timestamp), retains dev 2 & 3.
        assert_eq!(wd.prune_healthy_verdicts(), 1);
        assert!(wd.stale_devices(10_000, 100).contains(&DeviceId(2)));
        assert!(!wd.stale_devices(10_000, 100).contains(&DeviceId(1)));

        // remove_device clears last_sample_ms so removed devices are no longer reported stale.
        wd.remove_device(DeviceId(2));
        assert_eq!(wd.stale_devices(10_000, 100), vec![DeviceId(3)]);
    }

    #[test]
    fn uncordon_clears_verdict_and_pre_quarantine_sample_timestamp() {
        use super::{GpuHealthSample, HealthVerdict};

        let dev = DeviceId(7);
        let wd = GpuHealthWatchdog::new();
        let fatal = GpuHealthSample {
            device: dev,
            ecc_uncorrectable_errors: 1,
            temp_celsius: 60,
            nvlink_down_lanes: 0,
            xid_code: None,
        };
        assert!(matches!(
            wd.evaluate_at(&fatal, 1_000),
            HealthVerdict::Cordoned { .. }
        ));
        assert!(wd.uncordon(dev));
        assert_eq!(wd.stale_devices(60_050, 2_000), Vec::<DeviceId>::new());
        assert_eq!(wd.last_verdict(dev), None);

        let healthy = GpuHealthSample {
            device: dev,
            ecc_uncorrectable_errors: 0,
            temp_celsius: 60,
            nvlink_down_lanes: 0,
            xid_code: None,
        };
        assert_eq!(wd.evaluate_at(&healthy, 60_500), HealthVerdict::Healthy);
        assert_eq!(wd.last_verdict(dev), Some(HealthVerdict::Healthy));
        assert_eq!(wd.stale_devices(63_000, 2_000), vec![dev]);
    }

    #[test]
    fn finish_already_cordoned_skips_timestamp_after_uncordon_and_stays_monotonic() {
        use super::{GpuHealthSample, HealthVerdict};

        let dev = DeviceId(9);
        let wd = GpuHealthWatchdog::new();
        let fatal = GpuHealthSample {
            device: dev,
            ecc_uncorrectable_errors: 1,
            temp_celsius: 60,
            nvlink_down_lanes: 0,
            xid_code: None,
        };
        assert!(matches!(
            wd.evaluate_at(&fatal, 5_000),
            HealthVerdict::Cordoned { .. }
        ));

        // While cordoned, older timestamp does not regress and newer timestamp advances.
        assert!(matches!(
            wd.finish_already_cordoned(dev, Some(1_000)),
            Some(HealthVerdict::Cordoned { .. })
        ));
        assert_eq!(wd.state.read().last_sample_ms.get(&dev), Some(&5_000));
        assert!(matches!(
            wd.finish_already_cordoned(dev, Some(6_000)),
            Some(HealthVerdict::Cordoned { .. })
        ));
        assert_eq!(wd.state.read().last_sample_ms.get(&dev), Some(&6_000));

        // After concurrent uncordon, in-flight already_cordoned path does not resurrect timestamp.
        assert!(wd.uncordon(dev));
        assert_eq!(wd.finish_already_cordoned(dev, Some(2_000)), None);
        assert_eq!(wd.state.read().last_sample_ms.get(&dev), None);
    }
}
