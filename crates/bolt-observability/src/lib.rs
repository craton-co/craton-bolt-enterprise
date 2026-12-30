// SPDX-License-Identifier: BUSL-1.1

//! Enterprise GPU profiling, telemetry exporters, and PII-scrubbing diagnostics
//! for Craton Bolt Enterprise (see `docs/ARCHITECTURE.md`).

use std::collections::{BTreeMap, BTreeSet};

pub mod diag;
pub mod metrics;
pub mod profiler;

pub use diag::{
    collect_diagnostic_bundle, collect_diagnostic_bundle_with_rules, scrub_pii,
    scrub_pii_with_high_entropy, scrub_pii_with_rules, CustomRedactionRule, DiagnosticBundle,
    DEFAULT_MAX_DIAG_BUNDLE_BYTES,
};
pub use metrics::{EnterpriseMetrics, SpillTier, PTX_LATENCY_BUCKETS_MS};
pub use profiler::{
    CuptiActivityKind, CuptiActivityRecord, EnterpriseProfiler, KernelLaunchRecord, PhaseRecord,
    PtxCompileRecord, QueryProfile,
};

/// Return the largest UTF-8 character boundary `<= max_bytes` (MSRV 1.85 safe).
pub(crate) fn floor_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Bounded-capacity ordered map with write/insertion-LRU eviction via monotonic generation tracking.
///
/// Only mutating operations (`insert`, `get_or_insert_default`) refresh a key's recency;
/// read-only [`get`](Self::get) does not refresh eviction order.
#[derive(Debug)]
pub(crate) struct BoundedLruMap<K, V, const MAX_LEN: usize> {
    entries: BTreeMap<K, (V, u64)>,
    order: BTreeSet<(u64, K)>,
    next_gen: u64,
    evicted: u64,
}

impl<K, V, const MAX_LEN: usize> Default for BoundedLruMap<K, V, MAX_LEN> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
            order: BTreeSet::new(),
            next_gen: 0,
            evicted: 0,
        }
    }
}

impl<K: Ord + Clone, V, const MAX_LEN: usize> BoundedLruMap<K, V, MAX_LEN> {
    fn touch(&mut self, key: &K) -> (u64, Option<K>) {
        const { assert!(MAX_LEN > 0) };
        let mut evicted = None;
        if let Some((_, old_gen)) = self.entries.get(key) {
            self.order.remove(&(*old_gen, key.clone()));
        } else if self.entries.len() >= MAX_LEN {
            if let Some((_, oldest)) = self.order.pop_first() {
                self.entries.remove(&oldest);
                self.evicted = self.evicted.saturating_add(1);
                evicted = Some(oldest);
            }
        }
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.order.insert((gen, key.clone()));
        (gen, evicted)
    }

    pub(crate) fn insert(&mut self, key: K, value: V) -> Option<K> {
        let (gen, evicted) = self.touch(&key);
        self.entries.insert(key, (value, gen));
        evicted
    }

    pub(crate) fn get_or_insert_default(&mut self, key: K) -> &mut V
    where
        V: Default,
    {
        self.get_or_insert_default_with_evicted(key).0
    }

    pub(crate) fn get_or_insert_default_with_evicted(&mut self, key: K) -> (&mut V, Option<K>)
    where
        V: Default,
    {
        let (gen, evicted) = self.touch(&key);
        let entry = self
            .entries
            .entry(key)
            .and_modify(|(_, g)| *g = gen)
            .or_insert_with(|| (V::default(), gen));
        (&mut entry.0, evicted)
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|(v, _)| v)
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let (value, gen) = self.entries.remove(key)?;
        self.order.remove(&(gen, key.clone()));
        Some(value)
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn evicted_count(&self) -> u64 {
        self.evicted
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(k, (v, _))| (k, v))
    }

    pub(crate) fn range<R>(&self, range: R) -> impl Iterator<Item = (&K, &V)>
    where
        R: std::ops::RangeBounds<K>,
    {
        self.entries.range(range).map(|(k, (v, _))| (k, v))
    }
}
