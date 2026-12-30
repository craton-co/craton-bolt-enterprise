// SPDX-License-Identifier: BUSL-1.1

//! High-speed GPU-to-GPU shuffle transport (`ShuffleTransportSpi`) for Craton
//! Bolt Enterprise with GPUDirect RDMA, NCCL collective, and pinned-host TCP
//! fallback support.
//!
//! Note: the current implementation is an in-process host-stub modeling
//! UCX/NCCL/TCP backend selection, byte accounting, and borrow-checker RDMA
//! lifetime safety (real `libucp`/NCCL/socket FFI is not yet linked).

pub mod transport;

pub use transport::{
    HostStubUcxBackend, MrCacheStats, MrKey, MrLease, PendingRdmaBorrow, RdmaDrainHandle,
    RdmaSendFuture, ShuffleBackendKind, UcxDriverBackend, UcxEndpoint, UcxTransport,
    UcxTransportConfig, MAX_PEERS, MAX_UCX_ADDRESS_BYTES, MAX_UCX_NODE_ID_BYTES,
};
