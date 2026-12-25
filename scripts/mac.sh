#!/bin/sh
# The Mac's half of CI, run before a release (CONTRIBUTING, CI and hosts). Every tier runs, then any failure exits 1.
set -u
cd "$(dirname "$0")/.."
# As hosted: scripts/test-hosts.ts picks the Mac's paths, and time limits catch hangs rather than slow work.
export CI=true GITHUB_ACTIONS=true

# Another checkout's Playwright deletes builds it does not use.
bunx playwright install chromium webkit || exit 1

status=0
bun run test --path-ignore-patterns '**/*.gpu.test.ts' || status=1
bun scripts/gpu-compile.oracle.ts || status=1
bun test $(bun scripts/test-hosts.ts $(find ./src ./examples ./scripts ./diagnostics -name '*.node.ts' | sort)) || status=1
bun test ./scripts/compile.oracle.ts || status=1
sh scripts/browser.sh || status=1
exit "$status"
