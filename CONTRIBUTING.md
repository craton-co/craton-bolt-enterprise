# Contributing to Craton Bolt Enterprise

Thank you for your interest in contributing to **Craton Bolt Enterprise**, maintained by
**Craton Software Company** (<https://craton.com.ar>).

## Licensing & Boundary Rules

- **`crates/bolt-core-spi`** is licensed under **Apache-2.0** and must have **zero**
  dependencies on any BSL-1.1 enterprise crate (`cargo tree -p bolt-core-spi --all-features`).
- All other crates in `crates/` are licensed under **BSL 1.1** (see `LICENSE`).
- Third-party dependencies must satisfy the permissive allow-list in `deny.toml`
  (no AGPL/GPL leakage).
- Contributions require a Developer Certificate of Origin (DCO) sign-off (`git commit -s`)
  or an executed Craton Software Company CLA.

## Local Verification

Before opening a pull request, run the checks in [Build & Verification](README.md#build--verification).
