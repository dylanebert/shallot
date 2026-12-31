#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 || ( $1 != build && $1 != upload ) || $3 != /* ]]; then
  echo 'Usage: bash scripts/release-mac-shells.sh {build|upload} v<version> <absolute-output-directory>' >&2
  exit 1
fi
command=$1
tag=$2
script_dir=$(cd "$(dirname "$0")" && pwd -P)
cd "$(git rev-parse --show-toplevel)"
if [[ -n $(git status --porcelain) ]]; then
  echo 'Release builds require a clean tree.' >&2
  exit 1
fi
if [[ $(git rev-parse HEAD) != "$(git rev-parse --verify --quiet "refs/tags/$tag^{commit}")" ||
      $tag != "v$(node -p 'require("./package.json").version')" ]]; then
  echo "Check out $tag with a matching package.json version." >&2
  exit 1
fi

out=$3/$tag
export TARGET=aarch64-apple-darwin BINARY=shallot-native
prefix=$out/shallot-native-$TARGET
if [[ $command == upload ]]; then
  for mode in system portable; do
    test -f "$prefix-$mode.tar.gz"
  done
  exec bash "$script_dir/publish-native-archives.sh" "$tag" "$prefix-system.tar.gz" "$prefix-portable.tar.gz"
fi

if [[ $(uname -sm) != 'Darwin arm64' ]]; then
  echo 'Build on an Apple Silicon Mac.' >&2
  exit 1
fi
mkdir -p "$out"
work=$(mktemp -d "$out/.build.XXXXXX")
trap 'rm -rf "$work"' EXIT
export MACOSX_DEPLOYMENT_TARGET=11.0 SHALLOT_ASSETS=disk
unset SHALLOT_DIST
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=$HOME=/build-user"$'\x1f'"--remap-path-prefix=$(pwd -P)=/source"
export CARGO_MESSAGES=$work/cargo-messages.json STAGE=$work/stage
for MODE in system portable; do
  export MODE ARCHIVE=$work/shallot-native-$TARGET-$MODE.tar.gz
  features=()
  if [[ $MODE == portable ]]; then features=(--no-default-features --features portable); fi
  (cd crates/native; time cargo build --locked --release --target-dir target --target "$TARGET" \
    ${features[@]+"${features[@]}"} --message-format=json-render-diagnostics > "$CARGO_MESSAGES")
  bash scripts/assemble-native-archive.sh
done
mv "$work"/*.tar.gz "$out/"
