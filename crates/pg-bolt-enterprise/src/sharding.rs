// SPDX-License-Identifier: BUSL-1.1

//! Multi-GPU table sharding across local NVLink GPUs for `pg-bolt-enterprise`.

use std::collections::{BTreeMap, HashSet};

use bolt_core_spi::{BoltError, BoltResult, DeviceId, ExecutionTier};
use serde::{Deserialize, Serialize};

/// Partitioning strategy matching `bolt.cache_table_distributed(...)` and
/// PostgreSQL declarative partitioning.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardStrategy {
    Hash { key_col: String },
    DeclarativeRange,
    DeclarativeHash,
}

/// Specification for caching a PostgreSQL relation across GPUs `0..N`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DistributedCacheSpec {
    pub table_name: String,
    pub strategy: ShardStrategy,
    pub gpus: Vec<DeviceId>,
    /// Optional strictly ascending inclusive lower bounds separating range shards.
    /// When provided, `range_bounds.len()` must be `< gpus.len()`.
    #[serde(default)]
    pub range_bounds: Vec<i64>,
}

impl DistributedCacheSpec {
    pub fn new(
        table_name: impl Into<String>,
        strategy: ShardStrategy,
        gpus: Vec<DeviceId>,
    ) -> Self {
        Self {
            table_name: table_name.into(),
            strategy,
            gpus,
            range_bounds: Vec::new(),
        }
    }

    pub fn with_range_bounds(mut self, bounds: Vec<i64>) -> Self {
        self.range_bounds = bounds;
        self
    }
}

/// Validated sharding plan mapping PostgreSQL rows onto GPU ordinals `0..N`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardedTablePlan {
    spec: DistributedCacheSpec,
}

impl ShardedTablePlan {
    /// Validate `spec` and construct a physical sharding plan.
    pub fn new(spec: DistributedCacheSpec) -> BoltResult<Self> {
        if spec.table_name.trim().is_empty() {
            return Err(BoltError::InvalidArgument(
                "distributed cache table_name must not be empty".to_string(),
            ));
        }
        if let ShardStrategy::Hash { key_col } = &spec.strategy {
            if key_col.trim().is_empty() {
                return Err(BoltError::InvalidArgument(
                    "Hash shard strategy requires a non-empty key_col".to_string(),
                ));
            }
        }
        if spec.gpus.is_empty() {
            return Err(BoltError::InvalidArgument(
                "distributed cache requires at least one GPU".to_string(),
            ));
        }
        let unique_gpus: HashSet<DeviceId> = spec.gpus.iter().copied().collect();
        if unique_gpus.len() != spec.gpus.len() {
            return Err(BoltError::InvalidArgument(
                "distributed cache GPU list contains duplicate DeviceId entries".to_string(),
            ));
        }
        if !spec.range_bounds.is_empty()
            && matches!(
                spec.strategy,
                ShardStrategy::Hash { .. } | ShardStrategy::DeclarativeHash
            )
        {
            return Err(BoltError::InvalidArgument(
                "range_bounds is only valid for DeclarativeRange shard strategy".to_string(),
            ));
        }
        if matches!(spec.strategy, ShardStrategy::DeclarativeRange)
            && spec.gpus.len() > 1
            && spec.range_bounds.is_empty()
        {
            return Err(BoltError::InvalidArgument(
                "multi-GPU DeclarativeRange requires non-empty range_bounds".to_string(),
            ));
        }
        if spec.range_bounds.len() >= spec.gpus.len() {
            return Err(BoltError::InvalidArgument(format!(
                "range_bounds length ({}) must be less than GPU count ({})",
                spec.range_bounds.len(),
                spec.gpus.len()
            )));
        }
        if spec.range_bounds.windows(2).any(|w| w[0] >= w[1]) {
            return Err(BoltError::InvalidArgument(
                "range_bounds must be strictly ascending".to_string(),
            ));
        }
        Ok(Self { spec })
    }

    pub fn spec(&self) -> &DistributedCacheSpec {
        &self.spec
    }

    pub fn table_name(&self) -> &str {
        &self.spec.table_name
    }

    pub fn strategy(&self) -> &ShardStrategy {
        &self.spec.strategy
    }

    pub fn gpus(&self) -> &[DeviceId] {
        &self.spec.gpus
    }

    pub fn shard_count(&self) -> usize {
        self.spec.gpus.len()
    }

    pub fn execution_tier(&self) -> ExecutionTier {
        if self.spec.gpus.len() > 1 {
            ExecutionTier::GpuDistributed
        } else {
            ExecutionTier::Gpu
        }
    }

    fn route_index(&self, key: i64) -> usize {
        let n = self.spec.gpus.len();
        match &self.spec.strategy {
            ShardStrategy::Hash { .. } | ShardStrategy::DeclarativeHash => {
                (mix_i64(key) % (n as u64)) as usize
            }
            ShardStrategy::DeclarativeRange => self
                .spec
                .range_bounds
                .partition_point(|&bound| key >= bound)
                .min(n - 1),
        }
    }

    /// Deterministically route a single integer partition key to its owning GPU.
    pub fn route_key(&self, key: i64) -> DeviceId {
        self.spec.gpus[self.route_index(key)]
    }

    /// Fit strictly ascending quantile `range_bounds` from sample keys so
    /// [`Self::route_key`] and [`Self::partition_rows`] agree on `DeclarativeRange` plans.
    ///
    /// When all sample keys equal `i64::MAX`, `floor.saturating_add(1)` produces `[i64::MAX]`,
    /// co-locating all `i64::MAX` keys on GPU index `1` (`self.gpus()[1]`) while keeping
    /// `range_bounds` non-empty so `ShardedTablePlan::new` round-trips.
    pub fn fit_quantile_bounds(&mut self, sample_keys: &[i64]) {
        let n = self.spec.gpus.len();
        if !matches!(self.spec.strategy, ShardStrategy::DeclarativeRange)
            || n <= 1
            || sample_keys.is_empty()
        {
            return;
        }
        let mut data = sample_keys.to_vec();
        let total = data.len();
        let mut bounds = Vec::with_capacity(n - 1);
        let mut start = 0usize;
        let (_, &mut mut floor, _) = data.select_nth_unstable(0);
        // `select_nth_unstable(0)` placed the global minimum at index 0.
        for s in 1..n {
            let pos = ((s as u128 * total as u128) / n as u128) as usize;
            let target = pos.min(total - 1).max(start);
            let rel = target - start;
            let (_, &mut mut cand, _) = data[start..].select_nth_unstable(rel);
            // Advance past duplicates at `floor` so skewed prefixes still split distinct keys
            // without leaving shard 0 empty or separating equal keys.
            if cand <= floor {
                match data[start..].iter().copied().filter(|&k| k > floor).min() {
                    Some(next_val) => cand = next_val,
                    None => break,
                }
            }
            bounds.push(cand);
            floor = cand;
            start = target;
        }
        if bounds.is_empty() {
            // Preserve the multi-GPU DeclarativeRange non-empty range_bounds invariant
            // so `ShardedTablePlan::new(plan.spec().clone())` always round-trips.
            bounds.push(floor.saturating_add(1));
        }
        self.spec.range_bounds = bounds;
    }

    /// Partition `(row_id, key)` pairs across every configured GPU using [`Self::route_key`],
    /// guaranteeing `partition_rows` and `route_key` always agree.
    ///
    /// For `DeclarativeRange`, call [`Self::fit_quantile_bounds`] or provide explicit
    /// `range_bounds` to distribute keys across multiple GPUs.
    pub fn partition_rows(&self, rows: &[(u64, i64)]) -> BTreeMap<DeviceId, Vec<u64>> {
        let mut buckets: Vec<Vec<u64>> = vec![Vec::new(); self.spec.gpus.len()];
        for &(row_id, key) in rows {
            let idx = self.route_index(key);
            buckets[idx].push(row_id);
        }
        self.spec.gpus.iter().copied().zip(buckets).collect()
    }
}

/// SplitMix64 finalizer for stable, cross-process hash partitioning.
fn mix_i64(key: i64) -> u64 {
    let mut z = (key as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_gpu_declarative_range_rejects_empty_bounds() {
        let err = ShardedTablePlan::new(DistributedCacheSpec::new(
            "public.events",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0), DeviceId(1)],
        ))
        .expect_err("multi-GPU DeclarativeRange with empty bounds must fail");
        assert!(matches!(err, BoltError::InvalidArgument(_)));

        // Single-GPU DeclarativeRange with empty bounds remains valid.
        let single = ShardedTablePlan::new(DistributedCacheSpec::new(
            "public.events",
            ShardStrategy::DeclarativeRange,
            vec![DeviceId(0)],
        ))
        .expect("single-GPU DeclarativeRange allowed");
        assert_eq!(single.route_key(123), DeviceId(0));
    }

    #[test]
    fn fit_quantile_bounds_all_i64_max_colocates_on_gpu_1() {
        let mut plan = ShardedTablePlan::new(
            DistributedCacheSpec::new(
                "public.max_keys",
                ShardStrategy::DeclarativeRange,
                vec![DeviceId(0), DeviceId(1), DeviceId(2)],
            )
            .with_range_bounds(vec![0]),
        )
        .unwrap();
        plan.fit_quantile_bounds(&[i64::MAX, i64::MAX, i64::MAX]);
        assert_eq!(plan.spec().range_bounds, vec![i64::MAX]);
        assert!(ShardedTablePlan::new(plan.spec().clone()).is_ok());
        assert_eq!(plan.route_key(i64::MAX), DeviceId(1));
        assert_eq!(plan.route_key(i64::MAX - 1), DeviceId(0));
        let partitioned = plan.partition_rows(&[(1, i64::MAX), (2, i64::MAX), (3, 0)]);
        assert_eq!(partitioned[&DeviceId(0)], vec![3]);
        assert_eq!(partitioned[&DeviceId(1)], vec![1, 2]);
        assert!(partitioned[&DeviceId(2)].is_empty());
    }
}
