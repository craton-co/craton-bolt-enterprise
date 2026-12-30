# Craton Bolt Enterprise

[![CI](https://github.com/craton-co/craton-bolt-enterprise/actions/workflows/ci.yml/badge.svg)](https://github.com/craton-co/craton-bolt-enterprise/actions/workflows/ci.yml)
[![License: BSL 1.1](https://img.shields.io/badge/License-BSL%201.1-blue.svg)](LICENSE)
[![Core SPI: Apache-2.0](https://img.shields.io/badge/bolt--core--spi-Apache--2.0-green.svg)](LICENSE-APACHE)
[![MSRV: 1.85](https://img.shields.io/badge/MSRV-1.85-orange.svg)](Cargo.toml)

Enterprise GPU SQL & Lakehouse engine built on top of the open-source Apache-2.0 `craton-bolt` core extension SPI, maintained by **Craton Software Company** (<https://craton.com.ar>).

## Architecture & Licensing

- **`crates/bolt-core-spi`** (`Apache-2.0`, see [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE)): Excluded from BSL 1.1; mirrors the open-core extension SPI (`craton_bolt::spi`) — device-tagged CUDA-Oxide memory types (`GpuBuffer`, `GpuVec`, `GpuView`, `GpuViewMut`), per-context `DeviceMemPool`, and the seven stable extension SPI traits. Zero dependency on any BSL-1.1 crate.
- **Enterprise Crates** (`BSL 1.1` / `BUSL-1.1`, Change Date **`2030-12-23`** → `Apache-2.0`, see [LICENSE](LICENSE) and [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md)):
  - **Multi-GPU & Distributed**: `bolt-multi-gpu`, `bolt-shuffle-ucx`, `bolt-distributed`
  - **Out-of-Core & Storage**: `bolt-out-of-core`, `bolt-gds`, `bolt-dist-cache`
  - **Enterprise PostgreSQL**: `pg-bolt-enterprise`
  - **Security & Compliance**: `bolt-security`
  - **Operations, Cloud & HA**: `bolt-ha`, `bolt-observability`, `craton-operator`
  - **Runtime Assembly**: `bolt-enterprise-runtime`
  - *(Apache Iceberg/Lakehouse and Apache Spark/Streaming integrations live in dedicated sibling repositories.)*
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [crates/bolt-core-spi/README.md](crates/bolt-core-spi/README.md), [docs/PHASE0_REPO1_INTEGRATION.md](docs/PHASE0_REPO1_INTEGRATION.md), and [docs/internal/retired/PERFORMANCE_ROADMAP.md](docs/internal/retired/PERFORMANCE_ROADMAP.md) for architecture, upstream integration, and retired performance roadmap notes.

## Quickstart (`EnterpriseEngine`)

```rust
use std::collections::BTreeMap;
use std::sync::Arc;

use bolt_core_spi::{
    ClusterTopology, DeviceId, LogicalPlan, NodeInfo, QueryId, SessionContext, TableIdent, TenantId,
};
use bolt_enterprise_runtime::EnterpriseEngine;
use bolt_security::{AbacPolicy, UnifiedPolicyEngine};

fn main() -> bolt_core_spi::BoltResult<()> {
    let policy = Arc::new(UnifiedPolicyEngine::with_ephemeral_audit()?);
    policy.try_add_abac_policy(
        AbacPolicy::allow("allow-analysts", "prod.sales.orders").with_role("analyst"),
    )?;

    // Defaults to LicenseMode::NonProductionBsl and a single stub GPU device.
    let engine = EnterpriseEngine::builder()
        .with_policy_engine(policy)
        .build()?;

    let cluster = ClusterTopology {
        nodes: vec![NodeInfo {
            node_id: "node-0".to_string(),
            endpoint: "127.0.0.1:50051".to_string(),
            gpus: vec![DeviceId(0)],
            vram_bytes_per_gpu: 80 * 1024 * 1024 * 1024,
            rdma_capable: true,
            nvlink_bandwidth_gbps: 900.0,
        }],
    };
    let session = SessionContext {
        query_id: QueryId(1),
        tenant_id: TenantId(42),
        user: "alice".to_string(),
        roles: vec!["analyst".to_string()],
        attributes: BTreeMap::new(),
        source_ip: Some("10.0.0.9".to_string()),
    };
    let plan = LogicalPlan::TableScan {
        table: TableIdent::qualified("prod", "sales", "orders"),
        projection: Some(vec!["id".to_string(), "amount".to_string()]),
        snapshot: None,
        branch: None,
    };

    let planned = engine.plan_and_authorize(&session, plan, &cluster)?;
    let _executed = engine.execute_planned(&session, &planned)?;
    let _status = engine.status_snapshot();
    Ok(())
}
```

## Build & Verification

> **Note:** All 13 crates currently run pure-Rust host-stub/simulated GPU, GDS, UCX, NVML, and Raft backends (`cuda-stub` is enabled by default; Linux `O_DIRECT` spilling is opt-in via `--features linux-direct-io`) so the full architecture, SPI contracts, security/governance rules, and tests verify cleanly on CPU-only developer and CI machines prior to native `cudarc`/`cufile`/`ucx`/`nvml` FFI binding. `--all-features` (or `-p bolt-security --features fips` / `-p bolt-enterprise-runtime --features fips`) runs NIST/RFC Known-Answer Tests (KATs) against the pure-Rust crypto primitives; full CMVP FIPS 140-3 deployments swap the crypto backend via `FipsCryptoProvider` (e.g., to `aws-lc-rs` or a validated HSM — not bundled in this workspace).

```bash
# Format & test suite (default features + all features incl. FIPS KATs & doctests)
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo test --workspace --all-features
cargo check --workspace --no-default-features
cargo check -p bolt-gds --no-default-features
# Linux only:
# cargo check -p bolt-out-of-core --features linux-direct-io

# Strict lint & rustdoc gates
cargo clippy --workspace --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

# License, ban & advisory check
cargo deny check licenses bans advisories

# Confirm zero BSL-1.1 / enterprise leakage into Apache-2.0 core SPI
cargo tree -p bolt-core-spi --all-features

# Microbenchmark suite (14 target groups across workspace crates)
cargo bench -p bolt-enterprise-runtime --bench perf_suite
```

### Building for Maximum Hardware Performance

Default builds stay portable across baseline CPUs so distributable binaries never trap with `SIGILL` on older hardware. For deployment-specific builds, opt into target CPU features via `RUSTFLAGS` (see commented templates in [.cargo/config.toml](.cargo/config.toml)):

- **Single-host / source builds** (enables AVX2, BMI2, AES-NI, CRC32, and other host extensions; non-portable):
  ```bash
  RUSTFLAGS="-C target-cpu=native" cargo build --workspace --release
  ```
- **Fleet / cloud portable baseline** (x86-64-v3: AVX2/BMI2/FMA on Haswell+ / Zen+):
  ```bash
  RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --workspace --release
  ```

## Security & Support

- Code Owner: **Craton Software Company** — <https://craton.com.ar>
- Contributing & Changelog: [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [CHANGELOG.md](CHANGELOG.md)
- Security disclosures: see [SECURITY.md](SECURITY.md) (`security@craton.com.ar`)
- Commercial & OEM licensing: see [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) (`enterprise@craton.com.ar`)
