#!/bin/sh
set -eu

base=${CLIPPY_BASE:-origin/main}
git rev-parse --verify "$base" >/dev/null

for manifest in crates/*/Cargo.toml; do
    crate=${manifest%/Cargo.toml}
    git diff --quiet "$base" -- "$crate" && continue
    package=shallot-${crate##*/}
    cargo clippy -p "$package" --all-targets -- -D warnings
    # Native declares shell binaries and no library, and its two backends exclude each other.
    # The other crates build WASM libraries.
    if [ "$crate" = crates/native ]; then
        cargo clippy -p "$package" --all-targets --no-default-features --features portable -- -D warnings
    else
        cargo clippy -p "$package" --lib --target wasm32-unknown-unknown -- -D warnings
        # MSVC's link.exe resolves every symbol before dropping dead code, so a native test that reaches an
        # unresolved wasm import fails only on Windows; ld64 and GNU ld strip it first. Keeping dead code models it.
        RUSTFLAGS="-C link-dead-code" CARGO_TARGET_DIR=target/link-dead-code cargo test -p "$package" --no-run
    fi
done
