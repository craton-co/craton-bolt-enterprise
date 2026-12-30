// SPDX-License-Identifier: BUSL-1.1

//! Single-node multi-GPU execution engine for Craton Bolt Enterprise.

pub mod morsel;
pub mod operators;
pub mod topology;

pub use morsel::{
    partition_into_morsels, recommended_morsel_rows, Morsel, MorselScheduler, MorselStats,
    DEFAULT_MAX_MORSEL_ROWS, DEFAULT_MIN_MORSEL_ROWS,
};
pub use operators::{
    multi_gpu_filter_sum, multi_gpu_group_by_sum, multi_gpu_group_by_sum_with_threshold,
    multi_gpu_hash_join, multi_gpu_hash_join_with_threshold, FilterSumResult, GroupByResult,
    GroupByStrategy, HashJoinResult, JoinRow, JoinStrategy, BROADCAST_JOIN_THRESHOLD_BYTES,
    LOW_CARD_GROUP_BY_THRESHOLD, MAX_JOIN_OUTPUT_ROWS,
};
pub use topology::{InterconnectKind, TopologyEdge, TopologyMatrix};
