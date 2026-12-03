#!/bin/bash
# Download the pinned official Sparkle 2 release into build/vendor/ (git-ignored) and verify it.
#
#   tools/fetch_sparkle.sh               fetch + verify; prints the directory (build/vendor/Sparkle-<ver>)
#   tools/fetch_sparkle.sh --print-dir   just print that directory
#
# The archive's sha256 must match the digest GitHub publishes for the release asset
# (gh api repos/sparkle-project/Sparkle/releases/tags/<ver> --jq '.assets[].digest').
# Upstream ships Sparkle.framework ad-hoc signed; tools/build_release.sh re-signs it with our
# identity. Idempotent: an already verified copy is reused. Progress goes to stderr.
#
# To move to a newer Sparkle: change SPARKLE_VERSION and SPARKLE_SHA256 together.
set -euo pipefail

SPARKLE_VERSION="2.10.1"
SPARKLE_SHA256="1a856d2a9edb8e628de88121d7be04cf0e2167f8641650b78fca00b14244cf27"

HERE="$(cd "$(dirname "$0")/.." && pwd)"
VENDOR="$HERE/build/vendor"
DEST="$VENDOR/Sparkle-$SPARKLE_VERSION"
ARCHIVE="$VENDOR/Sparkle-$SPARKLE_VERSION.tar.xz"
URL="https://github.com/sparkle-project/Sparkle/releases/download/$SPARKLE_VERSION/Sparkle-$SPARKLE_VERSION.tar.xz"

if [ "${1:-}" = --print-dir ]; then     # where it goes, without downloading
  echo "$DEST"
  exit 0
fi
if [ -f "$DEST/.verified" ] && [ -d "$DEST/Sparkle.framework" ]; then
  echo "$DEST"
  exit 0
fi

mkdir -p "$VENDOR"
if [ ! -f "$ARCHIVE" ] || [ "$(shasum -a 256 "$ARCHIVE" | cut -d' ' -f1)" != "$SPARKLE_SHA256" ]; then
  echo "==> downloading Sparkle $SPARKLE_VERSION" >&2
  curl -fsSL --retry 3 --proto '=https' -o "$ARCHIVE.part" "$URL" >&2
  mv "$ARCHIVE.part" "$ARCHIVE"
fi
GOT="$(shasum -a 256 "$ARCHIVE" | cut -d' ' -f1)"
if [ "$GOT" != "$SPARKLE_SHA256" ]; then
  echo "Sparkle archive checksum mismatch: got $GOT, expected $SPARKLE_SHA256" >&2
  rm -f "$ARCHIVE"
  exit 1
fi

rm -rf "$DEST"
mkdir -p "$DEST"
tar -xJf "$ARCHIVE" -C "$DEST"
[ -d "$DEST/Sparkle.framework" ] && [ -x "$DEST/bin/generate_appcast" ] \
  || { echo "unexpected Sparkle archive layout in $DEST" >&2; exit 1; }
# Upstream's own (ad-hoc) signature must be intact: catches a damaged extraction.
codesign --verify --deep --strict "$DEST/Sparkle.framework" \
  || { echo "Sparkle.framework from the archive fails codesign --verify" >&2; exit 1; }
echo "$SPARKLE_VERSION $SPARKLE_SHA256" > "$DEST/.verified"
echo "    Sparkle $SPARKLE_VERSION verified (sha256 $SPARKLE_SHA256)" >&2
echo "$DEST"
