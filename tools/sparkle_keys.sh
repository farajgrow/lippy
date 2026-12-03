#!/bin/bash
# One-time: create Lippy's Sparkle EdDSA signing key and print the public half.
#
#   tools/sparkle_keys.sh
#
# Runs Sparkle's generate_keys, which stores the PRIVATE key in your login Keychain (item
# "https://sparkle-project.org", account "ed25519") and reuses it if one is already there. Nothing
# is written to the repo. Copy the printed public key into your shell profile / CI secrets:
#
#   export LIPPY_SPARKLE_PUBLIC_KEY="<base64 key>"
#
# tools/build_release.sh writes it into Info.plist as SUPublicEDKey; tools/release.sh signs each
# update with the private key from the Keychain (generate_appcast). Back the private key up
# somewhere safe and offline - lose it and installed copies can no longer be updated:
#
#   build/vendor/Sparkle-*/bin/generate_keys -x ~/lippy-sparkle-private-key   (then move it off disk)
#
# Env: LIPPY_SPARKLE_ACCOUNT  keychain account name (default ed25519, Sparkle's default)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SPARKLE_DIR="$("$HERE/tools/fetch_sparkle.sh")"
GEN="$SPARKLE_DIR/bin/generate_keys"
ACCOUNT="${LIPPY_SPARKLE_ACCOUNT:-ed25519}"

echo "==> Sparkle generate_keys (the Keychain may ask for permission)"
"$GEN" --account "$ACCOUNT"
PUB="$("$GEN" --account "$ACCOUNT" -p)"
echo
echo "Public key (safe to share / commit to CI config):"
echo "  export LIPPY_SPARKLE_PUBLIC_KEY=\"$PUB\""
