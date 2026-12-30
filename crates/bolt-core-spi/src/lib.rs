// SPDX-License-Identifier: Apache-2.0

//! Open-Core Apache-2.0 extension SPI and device-tagged CUDA-Oxide primitives.
//!
//! Mirrors the upstream `craton_bolt::spi` boundary defined in the enterprise
//! architecture blueprint. This crate MUST never depend on any BSL-1.1 crate.

pub mod crc32c;
pub mod device;
pub mod error;
pub mod fast_hash;
pub mod fs_atomic;
pub mod memory;
pub mod plan;
pub mod spi;

pub use crc32c::crc32c;
#[cfg(feature = "cuda-stub")]
pub use device::StubDeviceBackend;
pub use device::{
    ptx_cache_key, CudaEvent, CudaStream, DeviceBackend, DeviceContext, DeviceContextId, DeviceId,
    DeviceMemPool, ExecutionTier, PeerAccessibleToken, StreamPriority,
};
pub use error::{BoltError, BoltResult};
pub use fast_hash::{FastBuildHasher, FastHashMap, FastHashSet, FastHasher};
pub use fs_atomic::{atomic_temp_path, write_file_atomic, write_file_atomic_with_seq};
pub use memory::{validate_kernel_view_context, GpuBuffer, GpuVec, GpuView, GpuViewMut};
pub use plan::{
    AuditRecord, BinaryOp, ClusterTopology, ColumnDef, DataType, DistributedExecutionPlan, Expr,
    LiteralValue, LogicalPlan, NodeInfo, QueryId, QueryMemoryContext, RawDeviceAllocation,
    ReservationPermit, ResolvedTableHandle, Schema, SessionContext, SnapshotId, StageId,
    TableIdent, TableTransaction, TenantId, MAX_LOGICAL_PLAN_DEPTH,
};
pub use spi::{
    CatalogProviderSpi, DeviceAllocatorSpi, DirectStorageSpi, KernelProfilerSpi,
    PhysicalPlannerSpi, ScopedDeviceAllocation, ScopedReservationPermit, SecurityAndGovernanceHook,
    ShuffleTransportSpi,
};
