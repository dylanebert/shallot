Read `CONTRIBUTING.md`.

Pre-land check: `bun check && bun run lint && bun test --timeout 2500 --parallel=4 --no-isolate --path-ignore-patterns '**/*.gpu.test.ts' && CI=1 bun test --todo ./scripts/check-*.node.ts && { git diff --quiet origin/main -- crates || cargo fmt --check; } && sh scripts/clippy.sh`.
