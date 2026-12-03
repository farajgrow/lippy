#!/bin/bash
# Cut a Lippy release: build -> notarise -> DMG -> signed Sparkle appcast -> GitHub release.
#
#   tools/release.sh                         dry run: print every step, run nothing (the default)
#   tools/release.sh --local                 run build, notarise and appcast; print the gh command
#   tools/release.sh --local --no-notarize   same, skipping notarisation (test runs; not for users)
#   tools/release.sh --publish               everything, then `gh release create vX.Y.Z ...`
#
# The version is lippy/__init__.__version__ (or LIPPY_VERSION); the release notes are its section
# in CHANGELOG.md. Outputs: dist/Lippy.dmg, dist/appcast.xml, dist/release-notes.md.
#
# Hosting: each GitHub release carries Lippy.dmg and appcast.xml. The app's feed (SUFeedURL) is
# https://github.com/<repo>/releases/latest/download/appcast.xml, which always resolves to the
# newest release's appcast, whose single item points at that release's Lippy.dmg.
#
# Needs: everything tools/build_release.sh needs, a Developer ID + notary credentials
# (tools/notarize.sh), the Sparkle private key in the Keychain (tools/sparkle_keys.sh) and its
# public key in LIPPY_SPARKLE_PUBLIC_KEY, and for --publish an authenticated `gh`.
#
# Env:
#   LIPPY_RELEASE_REPO      GitHub owner/repo (default: parsed from the origin remote, else
#                           farajgrow/lippy); also baked into the app's Info.plist (LippyRepo)
#   LIPPY_SPARKLE_KEY_FILE  private EdDSA key file for generate_appcast instead of the Keychain
#                           (CI); never commit it
#   LIPPY_SPARKLE_ACCOUNT   keychain account of the key (default ed25519)
#   LIPPY_ALLOW_NO_UPDATES=1  (--local only) test build without the Sparkle keys: passed on to
#                           tools/build_release.sh, and an unsigned appcast is a warning, not an error
#   plus tools/build_release.sh's (LIPPY_SIGN_IDENTITY, ...) and tools/notarize.sh's credentials
set -euo pipefail

MODE=dry        # dry | local | publish
NOTARIZE=1
for a in "$@"; do
  case "$a" in
    --local) [ "$MODE" = publish ] || MODE=local ;;
    --publish) MODE=publish ;;
    --no-notarize) NOTARIZE=0 ;;
    -h|--help) sed -n '2,27p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done
if [ "$MODE" = publish ] && [ "$NOTARIZE" = 0 ]; then
  echo "--publish needs notarisation: un-notarised builds are blocked by Gatekeeper on users' Macs" >&2
  exit 2
fi

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || PY="${LIPPY_BUILD_PYTHON:-python3}"
VERSION="${LIPPY_VERSION:-$("$PY" "$HERE/packaging/bundle.py" --print-version)}"
TAG="v$VERSION"
DIST="$HERE/dist"
STAGE="$HERE/build/appcast"

SLUG="${LIPPY_RELEASE_REPO:-}"
if [ -z "$SLUG" ]; then
  ORIGIN="$(git -C "$HERE" remote get-url origin 2>/dev/null || true)"
  SLUG="$(sed -nE 's#^(https://|git@|ssh://git@)github\.com[:/]([^/]+/[^/]+)$#\2#p' <<<"$ORIGIN" | sed 's/\.git$//')"
fi
[ -n "$SLUG" ] || SLUG="farajgrow/lippy"
APPCAST_URL="${LIPPY_APPCAST_URL:-https://github.com/$SLUG/releases/latest/download/appcast.xml}"
DOWNLOAD_PREFIX="https://github.com/$SLUG/releases/download/$TAG/"

say() { printf '\n==> %s\n' "$*"; }
run() {   # print the command; execute it unless this is a dry run
  printf '+'; printf ' %q' "$@"; printf '\n'
  [ "$MODE" = dry ] || "$@"
}

# ----------------------------------------------------------------------------- checks
NOTES="$(awk -v v="$VERSION" '
  /^## \[/ { if (f) exit; if (index($0, "## [" v "]") == 1) { f = 1; next } }
  f && !/^\[[^]]+\]: / { print }' "$HERE/CHANGELOG.md" | sed -e '/./,$!d')"
if [ -z "$(tr -d '[:space:]' <<<"$NOTES")" ]; then
  echo "CHANGELOG.md has no '## [$VERSION]' section with entries: add one before releasing" >&2
  [ "$MODE" = dry ] || exit 1
fi
if [[ "$SLUG" == OWNER/REPO ]] || [[ "$APPCAST_URL" == *OWNER/REPO* ]]; then
  echo "warning: no GitHub repo known (set LIPPY_RELEASE_REPO=owner/repo or add an origin remote)" >&2
  [ "$MODE" != publish ] || exit 1
fi
if [ "$MODE" = publish ]; then
  command -v gh >/dev/null || { echo "gh (GitHub CLI) not found" >&2; exit 1; }
  [ -z "$(git -C "$HERE" status --porcelain --untracked-files=no)" ] \
    || { echo "uncommitted changes: commit them so the tag matches the build" >&2; exit 1; }
  if gh release view "$TAG" --repo "$SLUG" >/dev/null 2>&1; then
    echo "release $TAG already exists on $SLUG: bump __version__ in lippy/__init__.py" >&2
    exit 1
  fi
fi

echo "Lippy $VERSION ($TAG)  repo=$SLUG  mode=$MODE  notarise=$NOTARIZE"
echo "feed:     $APPCAST_URL"
echo "download: ${DOWNLOAD_PREFIX}Lippy.dmg"

# ----------------------------------------------------------------------------- build
say "build (tools/build_release.sh)"
export LIPPY_APPCAST_URL="$APPCAST_URL" LIPPY_VERSION="$VERSION" LIPPY_RELEASE_REPO="$SLUG"
run "$HERE/tools/build_release.sh"
if [ "$MODE" != dry ]; then
  # No placeholder repo may ship: Help > Report a Problem and the feed URL come from these.
  LEFT="$( { grep -lE 'OWNER/(lippy|REPO)' "$DIST/Lippy.app/Contents/Info.plist"
             grep -rlIE --include='*.py' 'OWNER/(lippy|REPO)' "$DIST/Lippy.app/Contents/Resources/app/lippy"; } 2>/dev/null || true)"
  if [ -n "$LEFT" ]; then
    echo "placeholder 'OWNER/' left in the built app:" >&2
    echo "$LEFT" | sed 's/^/    /' >&2
    exit 1
  fi
fi

if [ "$NOTARIZE" = 1 ]; then
  say "notarise app + DMG (tools/notarize.sh)"
  run "$HERE/tools/notarize.sh" "$DIST/Lippy.app" "$DIST/Lippy.dmg"
else
  say "notarisation skipped (--no-notarize): this build is for testing only"
fi

# ----------------------------------------------------------------------------- appcast
say "release notes -> dist/release-notes.md"
if [ "$MODE" = dry ]; then
  printf '%s\n' "$NOTES" | sed 's/^/    | /'
else
  mkdir -p "$DIST"
  printf '%s\n' "$NOTES" > "$DIST/release-notes.md"
fi

say "Sparkle appcast (generate_appcast signs the DMG with the EdDSA key)"
if [ "$MODE" = dry ]; then
  SPARKLE_DIR="$("$HERE/tools/fetch_sparkle.sh" --print-dir)"
else
  SPARKLE_DIR="$("$HERE/tools/fetch_sparkle.sh")"
fi
KEYARGS=(--account "${LIPPY_SPARKLE_ACCOUNT:-ed25519}")
[ -z "${LIPPY_SPARKLE_KEY_FILE:-}" ] || KEYARGS=(--ed-key-file "$LIPPY_SPARKLE_KEY_FILE")
run rm -rf "$STAGE"
run mkdir -p "$STAGE"
run cp "$DIST/Lippy.dmg" "$STAGE/Lippy.dmg"
run cp "$DIST/release-notes.md" "$STAGE/Lippy.md"     # same basename as the archive = its notes
run "$SPARKLE_DIR/bin/generate_appcast" "${KEYARGS[@]}" \
  --download-url-prefix "$DOWNLOAD_PREFIX" --embed-release-notes --maximum-deltas 0 \
  --link "https://github.com/$SLUG" "$STAGE"
run cp "$STAGE/appcast.xml" "$DIST/appcast.xml"
if [ "$MODE" != dry ]; then
  if ! grep -q 'sparkle:edSignature=' "$DIST/appcast.xml"; then
    echo "appcast.xml has no EdDSA signature: is the Sparkle private key available? (tools/sparkle_keys.sh)" >&2
    if [ "$MODE" = local ] && [ "${LIPPY_ALLOW_NO_UPDATES:-}" = 1 ]; then
      echo "    continuing: LIPPY_ALLOW_NO_UPDATES=1 test build; this appcast can't be published" >&2
    else
      exit 1
    fi
  fi
  grep -q "<sparkle:shortVersionString>$VERSION<" "$DIST/appcast.xml" \
    || { echo "appcast.xml doesn't describe version $VERSION" >&2; exit 1; }
  # Sparkle copies LSMinimumSystemVersion into the item, so older Macs aren't offered an update
  # they can't run. Check it (and add it if this generate_appcast didn't).
  MINOS="$(plutil -extract LSMinimumSystemVersion raw -o - "$DIST/Lippy.app/Contents/Info.plist")"
  [ -n "$MINOS" ] || { echo "built Info.plist has no LSMinimumSystemVersion" >&2; exit 1; }
  if ! grep -q "<sparkle:minimumSystemVersion>$MINOS<" "$DIST/appcast.xml"; then
    if grep -q "<sparkle:minimumSystemVersion>" "$DIST/appcast.xml"; then
      echo "appcast.xml's sparkle:minimumSystemVersion isn't $MINOS (the app's LSMinimumSystemVersion)" >&2
      exit 1
    fi
    echo "    adding <sparkle:minimumSystemVersion>$MINOS</sparkle:minimumSystemVersion> to the appcast"
    sed -i '' -E "s#(<sparkle:shortVersionString>[^<]*</sparkle:shortVersionString>)#\\1<sparkle:minimumSystemVersion>$MINOS</sparkle:minimumSystemVersion>#" \
      "$DIST/appcast.xml"
    grep -q "<sparkle:minimumSystemVersion>$MINOS<" "$DIST/appcast.xml" \
      || { echo "could not add sparkle:minimumSystemVersion to appcast.xml" >&2; exit 1; }
  fi
  echo "    minimum macOS: $MINOS"
  echo "    $DIST/appcast.xml: $(grep -c '<item>' "$DIST/appcast.xml") item(s)"
fi

# ----------------------------------------------------------------------------- publish
say "GitHub release"
GH=(gh release create "$TAG" "$DIST/Lippy.dmg" "$DIST/appcast.xml" --repo "$SLUG"
    --title "Lippy $VERSION" --notes-file "$DIST/release-notes.md" --target "$(git -C "$HERE" rev-parse HEAD)")
if [ "$MODE" = publish ]; then
  run "${GH[@]}"
  echo "==> published $TAG: https://github.com/$SLUG/releases/tag/$TAG"
else
  printf '(not run; pass --publish)\n+'; printf ' %q' "${GH[@]}"; printf '\n'
  if [ "$MODE" = dry ]; then
    printf '\ndry run: nothing was built or uploaded (--local builds, --publish uploads)\n'
  fi
fi
