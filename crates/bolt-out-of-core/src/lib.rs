// SPDX-License-Identifier: BUSL-1.1

//! 3-tier out-of-core VRAM spilling engine for Craton Bolt Enterprise.
//!
//! Provides watermarked per-device allocation ([`WatermarkedAllocator`]), a
//! 3-tier spill hierarchy ([`SpillManager`]) with optional AES-256-GCM encrypted
//! NVMe spill storage (4 KiB slab-packed files for small blocks `< 4 MiB` and
//! 4 KiB-aligned standalone files for large blocks `>= 4 MiB`, using `O_DIRECT`
//! only when built with `linux-direct-io` on Linux and buffered I/O elsewhere), and
//! spillable physical operators ([`grace_hash_join`], [`spillable_group_by_sum`],
//! [`external_radix_sort`]).

pub mod allocator;
pub mod operators;
pub mod spill;

pub use allocator::{DeviceMemoryStats, Watermark, WatermarkedAllocator};
pub use operators::{
    external_radix_sort, external_radix_sort_f64, f64_to_ordered_u64, grace_hash_join,
    ordered_u64_to_f64, spillable_group_by_sum, GroupByConfig, GroupByStats, JoinConfig, JoinRow,
    JoinStats, SortConfig, SortStats,
};
pub use spill::{
    reap_orphaned_spill_dirs, Aes256GcmSpillCipher, BlockCipherHook, SpillBudgetReservation,
    SpillConfig, SpillHandle, SpillIoMode, SpillManager, SpillStats, SpillTier,
    MAX_GCM_INVOCATIONS, NVME_ALIGNMENT,
};
