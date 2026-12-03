#!/bin/bash
# Notarise and staple a release build. Needs a "Developer ID Application" certificate (an
# "Apple Development" one can't be notarised) and an app-specific password or API key.
#
#   LIPPY_SIGN_IDENTITY="Developer ID Application: Example Pty Ltd (TEAMID1234)" tools/build_release.sh
#   tools/notarize.sh                          # notarise dist/Lippy.app, staple, rebuild + notarise the DMG
#
# Credentials (pick one):
#   LIPPY_NOTARY_PROFILE   a keychain profile made once with
#                          xcrun notarytool store-credentials lippy-notary --apple-id you@x.com --team-id TEAMID1234
#   APPLE_ID + APPLE_TEAM_ID + APPLE_APP_PASSWORD   (app-specific password from appleid.apple.com)
#   APPLE_API_KEY_PATH + APPLE_API_KEY_ID + APPLE_API_ISSUER   (App Store Connect API key, for CI)
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
APP="${1:-$HERE/dist/Lippy.app}"
DMG="${2:-$HERE/dist/Lippy.dmg}"
[ -d "$APP" ] || { echo "no app at $APP (run tools/build_release.sh)" >&2; exit 1; }

AUTH=()
if [ -n "${LIPPY_NOTARY_PROFILE:-}" ]; then
  AUTH=(--keychain-profile "$LIPPY_NOTARY_PROFILE")
elif [ -n "${APPLE_ID:-}" ] && [ -n "${APPLE_TEAM_ID:-}" ] && [ -n "${APPLE_APP_PASSWORD:-}" ]; then
  AUTH=(--apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD")
elif [ -n "${APPLE_API_KEY_PATH:-}" ] && [ -n "${APPLE_API_KEY_ID:-}" ] && [ -n "${APPLE_API_ISSUER:-}" ]; then
  AUTH=(--key "$APPLE_API_KEY_PATH" --key-id "$APPLE_API_KEY_ID" --issuer "$APPLE_API_ISSUER")
else
  echo "no notary credentials: set LIPPY_NOTARY_PROFILE, or APPLE_ID/APPLE_TEAM_ID/APPLE_APP_PASSWORD," >&2
  echo "or APPLE_API_KEY_PATH/APPLE_API_KEY_ID/APPLE_API_ISSUER (see the top of this script)" >&2
  exit 2
fi

SIGINFO="$(codesign -dvv "$APP" 2>&1 || true)"
AUTHORITY="$(awk -F= '/^Authority=/ {print $2}' <<<"$SIGINFO" | sed -n 1p)"
if [[ "$AUTHORITY" != Developer\ ID\ Application* ]]; then
  echo "$APP is signed by '$AUTHORITY', not a Developer ID Application certificate." >&2
  echo "Rebuild with LIPPY_SIGN_IDENTITY=\"Developer ID Application: ...\" tools/build_release.sh" >&2
  exit 1
fi
grep -q "^Timestamp=" <<<"$SIGINFO" \
  || { echo "$APP has no secure timestamp: rebuild with LIPPY_TIMESTAMP=1" >&2; exit 1; }
codesign --verify --deep --strict "$APP"

submit() {   # submit FILE: wait for the verdict, print the log on failure
  local out id
  out="$(xcrun notarytool submit "$1" "${AUTH[@]}" --wait --output-format plist)"
  id="$(/usr/libexec/PlistBuddy -c 'Print :id' /dev/stdin <<<"$out" 2>/dev/null || true)"
  if ! /usr/libexec/PlistBuddy -c 'Print :status' /dev/stdin <<<"$out" | grep -q Accepted; then
    echo "notarisation of $1 failed:" >&2
    [ -n "$id" ] && xcrun notarytool log "$id" "${AUTH[@]}" >&2 || echo "$out" >&2
    exit 1
  fi
  echo "    accepted ($id)"
}

echo "==> notarise app"
ZIP="$(mktemp -d)/Lippy.zip"
ditto -c -k --keepParent "$APP" "$ZIP"
submit "$ZIP"
xcrun stapler staple "$APP"

echo "==> DMG with the stapled app"
"$HERE/tools/make_dmg.sh" "$APP" "$DMG" "$AUTHORITY"
echo "==> notarise DMG"
submit "$DMG"
xcrun stapler staple "$DMG"

echo "==> Gatekeeper check"
spctl -a -vv -t exec "$APP"
spctl -a -vv -t open --context context:primary-signature "$DMG"
echo "==> done: $DMG is signed, notarised and stapled"
