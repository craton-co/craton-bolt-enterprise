## Summary
Describe the change, root cause (if a bug fix), and affected crates.

## Licensing & Boundary Checklist
- [ ] `crates/bolt-core-spi` remains `Apache-2.0` with zero BSL-1.1 dependencies (`cargo tree -p bolt-core-spi --all-features`).
- [ ] New enterprise source files include `// SPDX-License-Identifier: BUSL-1.1`.
- [ ] Commits are signed off with DCO (`git commit -s`) or covered by a Craton Software Company CLA.

## Verification
- [ ] `cargo fmt --all -- --check`
- [ ] `cargo test --workspace --all-targets`
- [ ] `cargo test --workspace --all-features`
- [ ] `cargo check --workspace --no-default-features`
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features`
- [ ] `cargo deny check licenses bans advisories`
