# `bolt-core-spi`

Apache-2.0 Open-Core extension Service Provider Interface (SPI) and device-tagged CUDA-Oxide memory primitives for **Craton Bolt**, maintained by **Craton Software Company** (<https://craton.com.ar>).

## Overview

`bolt-core-spi` defines the strict unidirectional boundary between the open-source `craton-bolt` core engine and enterprise extensions (`craton-bolt-enterprise`):

- **Per-context device state**: `DeviceContext`, `DeviceContextId`, `PeerAccessibleToken`, `CudaStream`, `CudaEvent`, and per-context `DeviceMemPool`.
- **Device-tagged CUDA-Oxide memory**: `GpuBuffer`, `GpuVec<T>`, `GpuView<'a, T>`, and `!Send`/`!Sync` `GpuViewMut<'a, T>` enforcing compile-time non-aliasing and runtime device-context verification.
- **Shared plan & AST types**: `LogicalPlan`, `Expr` (with iterative depth validation), `SessionContext`, `AuditRecord`, and `ClusterTopology`.
- **Seven stable extension SPI traits**: `DeviceAllocatorSpi`, `SecurityAndGovernanceHook`, `PhysicalPlannerSpi`, `ShuffleTransportSpi`, `DirectStorageSpi`, `CatalogProviderSpi`, and `KernelProfilerSpi`.

## Quickstart

```rust
use bolt_core_spi::{DeviceContext, DeviceId, GpuVec};

let ctx = DeviceContext::new(DeviceId(0), 64 * 1024 * 1024, "sm_90");
let gpu_vec = GpuVec::from_slice(&ctx, &[1i64, 2, 3, 4]).unwrap();
assert_eq!(gpu_vec.copy_to_vec(), vec![1, 2, 3, 4]);
```

## License

Licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)).  
This crate has **zero** dependencies on any BSL-1.1 crate.
