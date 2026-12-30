// SPDX-License-Identifier: BUSL-1.1

//! Enterprise PostgreSQL GPU acceleration (`pg-bolt` Enterprise, Pillar E).
//!
//! Provides multi-GPU table sharding, WAL delta bitmap synchronization with
//! Read-Your-LSN consistency, per-role VRAM quota enforcement, warm-up manifest
//! persistence, and zero-copy sidecar rolling-upgrade handoff state modeling.

pub mod quotas;
pub mod sharding;
pub mod wal_sync;
pub mod warmup;

pub use quotas::{
    decode_tenant_id, encode_tenant_id, DeviceAndTenantUsage, RoleQuota, RoleQuotaCatalog,
    ScopedCacheAllocation, ScopedScratchPermit,
};
pub use sharding::{DistributedCacheSpec, ShardStrategy, ShardedTablePlan};
pub use wal_sync::{
    Ctid, DeletionBitmap, LiveRowView, Lsn, ReplicaWalTailer, RowEntry, WalDeltaOp,
};
pub use warmup::{
    load_warm_manifest, load_warm_manifest_strict, save_warm_manifest, SidecarHandoffState,
    WarmManifest, WarmupState, WARM_MANIFEST_FILENAME, WARM_MANIFEST_SCHEMA_VERSION,
};
