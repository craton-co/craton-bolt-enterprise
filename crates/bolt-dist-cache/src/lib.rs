// SPDX-License-Identifier: BUSL-1.1

//! Distributed persistent block cache for Craton Bolt Enterprise.
//!
//! Combines a TinyLFU-managed L1 VRAM slack cache, a directory-backed L2 NVMe
//! cache with LRU eviction, and Rendezvous (HRW) cluster routing with peer RDMA
//! fetch and object-store fallback.

pub mod cache;
pub mod key;
pub mod l2_nvme;
pub mod rendezvous;
pub mod tinylfu;

pub use cache::{
    CacheLookupResult, CacheLookupSource, CacheMetrics, DistributedBlockCache, ObjectStoreLoadFn,
    PeerFetchFn, PeerVerifyFn, DEFAULT_PREFETCH_CONCURRENCY,
};
pub use key::{chunk_keys_for_range, CacheBlockKey, DEFAULT_BLOCK_SIZE_BYTES};
pub use l2_nvme::{L2BlockCipher, L2Metrics, L2NvmeCache};
pub use rendezvous::RendezvousRouter;
pub use tinylfu::{
    AdmitHint, CountMinSketch, L1Metrics, L1VramCache, DEFAULT_CMS_DEPTH,
    DEFAULT_CMS_SAMPLE_WINDOW, DEFAULT_CMS_WIDTH,
};
