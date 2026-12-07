#!/bin/sh
# Builds twilight-nanite.wasm: platform-nanite as a position-independent wasm library (dylink.0) that imports its memory, its
# table, its stack pointer and where its data and functions go (__memory_base, __table_base), as nanite's visor loads it into a
# process (nanite/visor/src/twilight.ts). Rust's standard library is built again for it (-Zbuild-std: the shipped one is not
# position-independent), which needs a nightly toolchain with rust-src.
#
#   crates/platform-nanite/build-wasm.sh [OUT]      (default OUT: target/twilight-nanite.wasm)
set -eu
cd "$(dirname "$0")/../.."
out=${1:-target/twilight-nanite.wasm}
# (the generated files are in the tree: without node or python3 they are used as they are)
if command -v node >/dev/null 2>&1; then node crates/platform-nanite/gen-vk.mjs; fi
if command -v python3 >/dev/null 2>&1; then python3 crates/platform-nanite/gen.py; fi
export RUSTFLAGS="-C relocation-model=pic -C link-arg=--experimental-pic -C link-arg=-shared -C link-arg=--import-memory -C link-arg=--unresolved-symbols=import-dynamic"
cargo +nightly build -p platform-nanite --target wasm32-unknown-unknown --profile wasm -Zbuild-std=std,panic_abort
mkdir -p "$(dirname "$out")"
cp "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/wasm/platform_nanite.wasm" "$out"
if command -v wasm-opt >/dev/null 2>&1; then
	wasm-opt -O3 --enable-bulk-memory --enable-mutable-globals --enable-sign-ext --enable-nontrapping-float-to-int --enable-simd "$out" -o "$out"
fi
# the signatures as a custom section (twilight.sigs), which the visor reads before anything is instantiated
python3 crates/platform-nanite/add-section.py "$out" twilight.sigs crates/platform-nanite/src/gen/sigs.txt
ls -l "$out"
