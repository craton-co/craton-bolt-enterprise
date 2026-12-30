// SPDX-License-Identifier: BUSL-1.1

//! High availability (Raft control plane), GPU health watchdog, and
//! stage-level lineage recovery for Craton Bolt Enterprise.

pub mod raft;
pub mod recovery;
pub mod watchdog;

pub use raft::{
    AppendEntriesRequest, AppendEntriesResponse, DriverAction, LogEntry, NodeRole, RaftCluster,
    RaftClusterState, RaftCommand, RaftDriver, RaftNode, RaftTransport, RaftWal,
    RequestVoteRequest, RequestVoteResponse, ResourcePoolConfig,
};
pub use recovery::{LineageRecoveryCoordinator, StageAttempt, StageExecutionState};
pub use watchdog::{
    GpuHealthSample, GpuHealthWatchdog, HealthVerdict, DEFAULT_POLL_INTERVAL_MS,
    DEFAULT_THERMAL_CORDON_C, DEFAULT_THERMAL_WARNING_C, FATAL_XID_CODES,
};
