#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

rustup target add wasm32-wasip2 >/dev/null
cargo build --release --target wasm32-wasip2

# Honor CARGO_TARGET_DIR (CI and shared build caches set it) instead of
# assuming the crate-local target directory.
target_dir="${CARGO_TARGET_DIR:-target}"

# wit-bindgen + wasm32-wasip2 already emits a component.
cp -f "$target_dir/wasm32-wasip2/release/thinking_decision.wasm" \
  ./thinking_decision.component.wasm

echo "Built $(pwd)/thinking_decision.component.wasm"
