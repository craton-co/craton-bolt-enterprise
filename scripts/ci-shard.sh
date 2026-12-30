#!/usr/bin/env bash
set -euo pipefail

shard="${1:-}"
export CARGO_TERM_COLOR=always

run_step() {
  echo ""
  echo "==> [$shard] $1"
  shift
  "$@"
}

case "$shard" in
  tests)
    run_step "Test default features" \
      cargo test --locked --workspace --all-targets
    run_step "Test all features (including FIPS KATs & doctests)" \
      cargo test --locked --workspace --all-features
    run_step "Line coverage (>= 85%)" \
      cargo llvm-cov --locked --workspace --all-features --summary-only --fail-under-lines 85
    ;;
  checks)
    run_step "Format check" \
      cargo fmt --all -- --check
    run_step "Check no-default-features" \
      cargo check --locked --workspace --no-default-features
    run_step "Check bolt-gds no-default-features" \
      cargo check --locked -p bolt-gds --no-default-features
    run_step "Check bolt-enterprise-runtime fips standalone" \
      cargo check --locked -p bolt-enterprise-runtime --features fips
    run_step "Check bolt-out-of-core linux-direct-io" \
      cargo check --locked -p bolt-out-of-core --features linux-direct-io
    run_step "Clippy strict" \
      cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
    run_step "Rustdoc strict" \
      env RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --no-deps --all-features
    run_step "MSRV 1.85 check (all targets & features)" \
      cargo +1.85.0 check --locked --workspace --all-targets --all-features
    run_step "MSRV 1.85 check (no-default-features)" \
      cargo +1.85.0 check --locked --workspace --no-default-features
    run_step "cargo-deny (licenses, bans, advisories)" \
      cargo deny --all-features --locked check licenses bans advisories

    run_step "Verify SPDX-License-Identifier headers" bash -euo pipefail -c '
      fail=0
      while IFS= read -r -d "" file; do
        if [[ "$file" == crates/bolt-core-spi/* ]]; then
          expected="// SPDX-License-Identifier: Apache-2.0"
        else
          expected="// SPDX-License-Identifier: BUSL-1.1"
        fi
        IFS= read -r first < "$file" || first=""
        first="${first%$'\''\r'\''}"
        if [[ "$first" != "$expected" ]]; then
          echo "ERROR: $file starts with '\''$first'\'' (expected '\''$expected'\'')"
          fail=1
        fi
      done < <(find crates -type f -name "*.rs" -print0 | sort -z)
      exit "$fail"
    '

    run_step "Verify bolt-core-spi crates.io package list" bash -euo pipefail -c '
      pkg_list="$(cargo package --locked --list -p bolt-core-spi --allow-dirty)"
      printf "%s\n" "$pkg_list"
      printf "%s\n" "$pkg_list" | grep -Fxq "LICENSE" || { echo "ERROR: LICENSE missing from bolt-core-spi package"; exit 1; }
      printf "%s\n" "$pkg_list" | grep -Fxq "NOTICE" || { echo "ERROR: NOTICE missing from bolt-core-spi package"; exit 1; }
    '

    run_step "Verify bolt-core-spi has zero BSL-1.1 dependencies" bash -euo pipefail -c '
      tree="$(cargo tree --locked -p bolt-core-spi --all-features)"
      printf "%s\n" "$tree"
      if printf "%s\n" "$tree" | grep -Eq "bolt-(multi-gpu|distributed|shuffle-ucx|out-of-core|gds|dist-cache|security|ha|observability|enterprise-runtime)|pg-bolt-enterprise|craton-operator"; then
        echo "ERROR: BSL-1.1 crate leaked into Apache-2.0 bolt-core-spi!"
        exit 1
      fi
    '
    ;;
  *)
    echo "usage: $0 <tests|checks>" >&2
    exit 2
    ;;
esac

echo ""
echo "==> [$shard] PASSED"
