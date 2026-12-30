// SPDX-License-Identifier: BUSL-1.1

//! Multi-node distributed query engine, GPU Cost-Based Optimizer (CBO),
//! Weighted Fair Queuing (WFQ) scheduler, and coordinator control protocol.

pub mod cbo;
pub mod planner;
pub mod protocol;
pub mod scheduler;

pub use cbo::{
    BandwidthProfile, ColumnStats, CostVector, CostWeights, DistributedCbo, JoinDecision,
    JoinStrategy, DEFAULT_BROADCAST_THRESHOLD_BYTES,
};
pub use planner::{
    DistributedPhysicalPlanner, ExchangeKind, JoinSide, QueryStage, StageDag, TableStats,
    DEFAULT_MAX_STAGE_PAYLOAD_BYTES,
};
pub use protocol::{
    ControlMessage, ControlResponse, Coordinator, OutboxBatch, WorkerState, MAX_ACTIVE_STAGES,
};
pub use scheduler::{
    AdmittedQuery, QueuedQuery, ResourcePool, WfqScheduler, DEFAULT_MAX_QUEUE_DEPTH,
};
