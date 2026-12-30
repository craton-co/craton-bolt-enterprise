# Pin stable toolchain to match local dev; Rust 1.101+ deprecates fetch_update which MSRV 1.85 still needs.
ARG RUST_VERSION=1.97.1
FROM rust:${RUST_VERSION}-bookworm

RUN rustup component add rustfmt clippy llvm-tools-preview \
 && rustup toolchain install 1.85.0 --profile minimal

# Install cargo-llvm-cov and cargo-deny from prebuilt GitHub releases for fast image builds.
RUN set -eux; \
    arch="$(uname -m)"; \
    case "$arch" in \
      x86_64)  llvm_target="x86_64-unknown-linux-gnu"; deny_target="x86_64-unknown-linux-musl" ;; \
      aarch64) llvm_target="aarch64-unknown-linux-gnu"; deny_target="aarch64-unknown-linux-musl" ;; \
      *) echo "unsupported arch: $arch" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/taiki-e/cargo-llvm-cov/releases/latest/download/cargo-llvm-cov-${llvm_target}.tar.gz" \
      | tar -xz -C /usr/local/cargo/bin; \
    deny_ver="$(curl -fsSL https://api.github.com/repos/EmbarkStudios/cargo-deny/releases/latest | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n1)"; \
    curl -fsSL "https://github.com/EmbarkStudios/cargo-deny/releases/download/${deny_ver}/cargo-deny-${deny_ver#v}-${deny_target}.tar.gz" \
      | tar -xz --strip-components=1 -C /usr/local/cargo/bin "cargo-deny-${deny_ver#v}-${deny_target}/cargo-deny"; \
    cargo llvm-cov --version; \
    cargo deny --version

WORKDIR /src
