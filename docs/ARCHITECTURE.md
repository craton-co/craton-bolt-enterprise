# Architecture — Craton Bolt Enterprise

**Craton Bolt Enterprise** is structured as a 13-crate Rust workspace with a strict unidirectional licensing boundary:

```mermaid
flowchart TD
    SPI["bolt-core-spi (Apache-2.0)"]
    RT["bolt-enterprise-runtime (BSL 1.1)"]

    MGPU["bolt-multi-gpu"]
    UCX["bolt-shuffle-ucx"]
    DIST["bolt-distributed"]
    OOC["bolt-out-of-core"]
    GDS["bolt-gds"]
    CACHE["bolt-dist-cache"]
    PG["pg-bolt-enterprise"]
    SEC["bolt-security"]
    HA["bolt-ha"]
    OBS["bolt-observability"]
    OP["craton-operator"]

    RT --> SPI
    RT --> MGPU & UCX & DIST & OOC & GDS & CACHE & PG & SEC & HA & OBS & OP
    MGPU & UCX & DIST & OOC & GDS & CACHE & PG & SEC & HA & OBS & OP --> SPI
```

## Licensing Boundary

- **`crates/bolt-core-spi` (`Apache-2.0`)**: Defines the open-core extension seam (`DeviceContext`, `GpuBuffer`/`GpuVec`/`GpuView`/`GpuViewMut`, `LogicalPlan`/`Expr`, and 7 SPI traits). Enforced by CI (`cargo tree -p bolt-core-spi --all-features`) to have zero dependencies on any BSL 1.1 crate.
- **Enterprise Crates (`BUSL-1.1` / BSL 1.1)**: Owned by **Craton Software Company** (`https://craton.com.ar`). Free for Non-Production Use; converts to Apache-2.0 on Change Date `2030-12-23` (or four years after initial release publication, whichever comes first).

## Execution & Governance Pipeline

1. **Core Device Seam (`bolt-core-spi`)**: Isolates host-stub vs. native GPU execution behind the `DeviceBackend` trait (with fallible `synchronize_stream`) inside `DeviceContext`, iterative `Drop` for `Expr`/`LogicalPlan`, and `GpuViewMut` reborrow guards.
2. **Authorization & Rewriting (`bolt-security`)**: Verifies SSO identity via TTL-bounded `JwksCache` wired into `FederationGateway` (EdDSA/HMAC OIDC/SAML/LDAP federation), enforces RBAC/ABAC policies, injects RLS predicates above `TableScan` (below `Aggregate`/`Join`), applies Dynamic Data Masking (DDM), appends `SqlDialect`-scrubbed SQL events to the HMAC-SHA256 Merkle WORM audit log (`0x00`-prefixed leaf domain separation, `tree_size`-bound checkpoints & inclusion proofs, and durable WORM watermark tracking; `EnterpriseEngineBuilder::with_audit_checkpoints` seals it with a KMS key so that a fail-closed log keeps accepting events), binds each `PlannedQuery` to the session identity and policy version it was authorized under, and runs startup KATs via `FipsCryptoProvider` when `--features fips` is enabled.
3. **Planning & Scheduling (`bolt-distributed`, `bolt-multi-gpu`, `bolt-shuffle-ucx`)**: Validates combined plan/expression depth (`validate_combined_depth` in `EnterpriseEngine`, `bolt-distributed`, and `bolt-security`), evaluates the overflow-safe 4-term CBO cost model against healthy (non-cordoned) GPUs with skew-aware low-NDV routing, fragments the DAG via collision-free `ExchangeScan` stages, enforces lease-epoch worker registration, admits queries via bounded Weighted Fair Queuing (`WfqScheduler`), runs one task per healthy GPU and stage on the engine's own stage worker pool, offers topology-weighted morsel stealing (`MorselScheduler`, used by the `bolt-multi-gpu` operators and exposed as `EnterpriseEngine::morsel_scheduler`, not used by `execute_planned`) and HyperLogLog cardinality estimation, and uses cancel-safe UCX RDMA transport hooks.
4. **Storage, Caching & Spill (`bolt-out-of-core`, `bolt-gds`, `bolt-dist-cache`)**: Manages 3-tier VRAM/Pinned/NVMe spilling via the split `spill/{mod,io,cipher,reap}.rs` modules (optional `libc::O_DIRECT` + 4 KiB-aligned bounce buffers on Linux with `--features linux-direct-io`, buffered I/O elsewhere, optional AES-256-GCM encryption, streaming Grace hash join, `external_radix_sort_f64`, multi-pass k-way merge), GPUDirect Storage / pure-Rust Parquet decoding (`DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`), and TinyLFU + Rendezvous block caching with persistent L2 NVMe manifest (`l2_manifest.bin`), unified sync/async single-flight, and `prefetch_ranges`.
5. **HA, Observability & Operations (`bolt-ha`, `bolt-observability`, `craton-operator`, `pg-bolt-enterprise`)**: CRC32-framed `RaftWal` with single-pass torn-tail recovery, Pre-Vote, one-at-a-time voter changes, and `RaftDriver` for leader election & liveness only (CheckQuorum; it sends no log entries or snapshots, so replication over a network is up to the application); GPU health watchdog with thermal exit hysteresis & atomic-cordon lineage recovery; CUPTI/Prometheus/OTLP/DogStatsD telemetry with cardinality eviction counters; split `diag/{mod,redact}.rs` PII-scrubbing diagnostic bundles with O(n log n) binary-search byte budgets; Kubernetes CRDs and `ScaleToZeroGateway` (bounded request queue, wake timeout, Ed25519-signed PTX manifests); and PostgreSQL WAL delta sync & RAII-scoped role quotas.
6. **CI & Release Hygiene**: `.gitattributes` enforces LF line endings; reusable `.github/workflows/_verify.yml` runs all verification gates (including `--no-default-features`, `bolt-gds --no-default-features`, Linux `bolt-out-of-core --features linux-direct-io`, strict `rustdoc`, MSRV `1.85 --all-targets`, coverage floor, SPDX headers, zero BSL leakage, and `bolt-core-spi` `LICENSE`/`NOTICE` packaging) for both `ci.yml` and `release.yml`; Dependabot groups RustCrypto crates into `rustcrypto`; `release.yml` packages `bolt-core-spi` with SHA-256 checksums and creates draft GitHub Releases.
