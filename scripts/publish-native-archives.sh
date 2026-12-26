#!/usr/bin/env bash
# Add missing archives only. Compute checksums from the assets GitHub actually serves.
set -euo pipefail

tag=$1
shift
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

read_assets() {
  gh release view "$tag" --json assets --jq \
    '.assets[] | select(.state == "uploaded") | [.name, .digest] | @tsv'
}
has_asset() {
  cut -f1 "$work/assets" | grep -Fxq "$1"
}

read_assets > "$work/assets"
for target in x86_64-pc-windows-msvc x86_64-unknown-linux-gnu; do
  for mode in portable system; do
    name=shallot-native-$target-$mode.tar.gz
    if ! has_asset "$name"; then
      found=false
      for archive in "$@"; do
        if [[ ${archive##*/} == "$name" && -f "$archive" ]]; then found=true; fi
      done
      if ! $found; then
        echo "Missing hosted archive: $name" >&2
        exit 1
      fi
    fi
  done
done

for archive in "$@"; do
  if ! has_asset "${archive##*/}"; then
    gh release upload "$tag" "$archive"
  fi
done
read_assets > "$work/assets"
for archive in "$@"; do
  if ! has_asset "${archive##*/}"; then
    echo "Upload did not produce ${archive##*/}" >&2
    exit 1
  fi
done
awk -F '\t' '
  $1 ~ /^shallot-native-(aarch64-apple-darwin|x86_64-pc-windows-msvc|x86_64-unknown-linux-gnu)-(portable|system)\.tar\.gz$/ {
    if ($2 !~ /^sha256:[0-9a-f]+$/ || length($2) != 71) {
      print "Missing SHA-256 digest for " $1 > "/dev/stderr"
      exit 1
    }
    print substr($2, 8) "  " $1
  }
' "$work/assets" | LC_ALL=C sort -k2 > "$work/SHA256SUMS"
gh release upload "$tag" --clobber "$work/SHA256SUMS"
