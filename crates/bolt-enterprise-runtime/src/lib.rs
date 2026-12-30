// SPDX-License-Identifier: BUSL-1.1

//! Top-level assembly crate for Craton Bolt Enterprise.
//!
//! Wires together multi-device contexts, out-of-core watermarked memory,
//! GPUDirect Storage, UCX shuffle transport, distributed physical planning,
//! RBAC/ABAC/RLS/CLS security governance, HA health watchdog & lineage recovery,
//! role VRAM quotas, observability profiler/metrics, FIPS startup self-tests,
//! and runtime license verification into [`EnterpriseEngine`].

pub mod engine;
pub mod license;

pub use engine::{
    EngineStatusSnapshot, EnterpriseEngine, EnterpriseEngineBuilder, ExecutedQuery, PlannedQuery,
    QueryProfileScope,
};
pub use license::{
    verify_runtime_license, verify_runtime_license_with_crl, LicenseMode, LicenseStatus,
    RuntimeLicenseConfig, DEFAULT_MAX_CRL_AGE_MS,
};
