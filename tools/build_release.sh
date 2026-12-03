#!/bin/bash
# Build a self-contained, signed dist/Lippy.app and dist/Lippy.dmg that run on an Apple Silicon Mac
# with nothing installed: Python, packages, Lippy and the Auto-AVSR code are inside the bundle; the
# 1 GB lip-reading model downloads on first launch into ~/Library/Application Support/Lippy/models.
#
#   tools/build_release.sh            build dist/Lippy.app + dist/Lippy.dmg
#   tools/build_release.sh --no-dmg   app only
#   tools/build_app.sh --release      same as tools/build_release.sh
#
# Needs (build machine only): the repo's .venv, python.org Python 3.12 at /Library/Frameworks,
# third_party/auto_avsr, Xcode command line tools. Then notarise with tools/notarize.sh.
#
# Env:
#   LIPPY_SIGN_IDENTITY   codesign identity. Default: first "Developer ID Application", else
#                         "Apple Development", else ad-hoc ("-"). Only Developer ID can be notarised.
#   LIPPY_VERSION         CFBundleShortVersionString (default: lippy/__init__.__version__)
#   LIPPY_TIMESTAMP=1     secure timestamp when signing (needed for notarisation; default: on for
#                         Developer ID identities, off otherwise; needs network)
#   LIPPY_RELEASE_REPO    GitHub owner/name of the public repo (default farajgrow/lippy): written
#                         to Info.plist LippyRepo (Help > Report a Problem) and the default feed URL
#   LIPPY_APPCAST_URL     Sparkle feed URL (SUFeedURL). Default:
#                         https://github.com/$LIPPY_RELEASE_REPO/releases/latest/download/appcast.xml
#   LIPPY_SPARKLE_PUBLIC_KEY  Sparkle EdDSA public key (SUPublicEDKey; tools/sparkle_keys.sh prints it)
#   LIPPY_ALLOW_NO_UPDATES=1  build even without a public key / with the placeholder feed URL
#                         (test builds; without a key, lippy.updater stays off)
set -euo pipefail

DMG=1
for a in "$@"; do
  case "$a" in
    --no-dmg) DMG=0 ;;
    --release) ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "$0")/.." && pwd)"
PY="$HERE/.venv/bin/python"
[ -x "$PY" ] || PY="${LIPPY_BUILD_PYTHON:-}"
VENV="$(cd "$(dirname "$PY")/.." 2>/dev/null && pwd || true)"
PYFW="/Library/Frameworks/Python.framework/Versions/3.12"
VERSION="${LIPPY_VERSION:-$("${PY:-python3}" "$HERE/packaging/bundle.py" --print-version 2>/dev/null || true)}"
BUILD_NUM="$(date +%Y%m%d%H%M)"
COMMIT="$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
RELEASE_REPO="${LIPPY_RELEASE_REPO:-farajgrow/lippy}"
APPCAST="${LIPPY_APPCAST_URL:-https://github.com/$RELEASE_REPO/releases/latest/download/appcast.xml}"
SPARKLE_KEY="${LIPPY_SPARKLE_PUBLIC_KEY:-}"

[ -n "$VERSION" ] || { echo "could not read __version__ from lippy/__init__.py" >&2; exit 1; }
if ! [[ "$RELEASE_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || [[ "$RELEASE_REPO" == OWNER/* ]]; then
  echo "LIPPY_RELEASE_REPO must be the GitHub owner/name of the public repo, got: $RELEASE_REPO" >&2
  exit 1
fi
if [ -n "$SPARKLE_KEY" ] && ! [[ "$SPARKLE_KEY" =~ ^[A-Za-z0-9+/]{43}=$ ]]; then
  echo "LIPPY_SPARKLE_PUBLIC_KEY doesn't look like a Sparkle EdDSA public key (44 base64 chars)" >&2
  exit 1
fi
if [ "${LIPPY_ALLOW_NO_UPDATES:-}" != 1 ]; then
  if [ -z "$SPARKLE_KEY" ]; then
    echo "LIPPY_SPARKLE_PUBLIC_KEY is not set: a release needs Sparkle's EdDSA public key so updates" >&2
    echo "can be verified. Run tools/sparkle_keys.sh once and export the key it prints, or set" >&2
    echo "LIPPY_ALLOW_NO_UPDATES=1 for a test build without auto-updates." >&2
    exit 1
  fi
  if [[ "$APPCAST" == *OWNER/* ]]; then
    echo "LIPPY_APPCAST_URL is a placeholder ($APPCAST):" >&2
    echo "set it to https://github.com/<owner>/<repo>/releases/latest/download/appcast.xml" >&2
    echo "(or LIPPY_ALLOW_NO_UPDATES=1 for a test build)." >&2
    exit 1
  fi
fi
[ -x "$PY" ] || { echo "no venv python (repo .venv, or set LIPPY_BUILD_PYTHON)" >&2; exit 1; }
[ -f "$PYFW/Python" ] || { echo "python.org Python 3.12 framework not found at $PYFW" >&2; exit 1; }
[ -f "$HERE/third_party/auto_avsr/lightning.py" ] || { echo "third_party/auto_avsr missing (see README)" >&2; exit 1; }
command -v clang >/dev/null || { echo "clang not found: run xcode-select --install" >&2; exit 1; }
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
  || { echo "the venv must be Python 3.12 (same as $PYFW)" >&2; exit 1; }

BUILD="$HERE/build/release"
APP_TMP="$BUILD/Lippy.app"
DIST="$HERE/dist"
APP="$DIST/Lippy.app"
C="$APP_TMP/Contents"

SPARKLE_DIR="$("$HERE/tools/fetch_sparkle.sh")"

rm -rf "$BUILD"
mkdir -p "$C/MacOS" "$C/Resources" "$C/Frameworks" "$DIST"

echo "==> launcher"
INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
clang -O2 -Wall -mmacosx-version-min=14.6 -arch arm64 -I"$INC" \
  "$HERE/packaging/launcher.c" "$PYFW/Python" -o "$C/MacOS/Lippy"
install_name_tool -change "$PYFW/Python" "@executable_path/../Frameworks/libpython3.12.dylib" "$C/MacOS/Lippy"

"$PY" "$HERE/packaging/bundle.py" --app "$APP_TMP" --repo "$HERE" --venv "$VENV" --pyfw "$PYFW" \
  --version "$VERSION" --build "$BUILD_NUM" --commit "$COMMIT" --sparkle "$SPARKLE_DIR"

echo "==> Info.plist"
sed -e "s/@VERSION@/$VERSION/" -e "s/@BUILD@/$BUILD_NUM/" -e "s/@REPO@//" \
  "$HERE/packaging/Info.plist.in" > "$C/Info.plist"
# Public repo slug (lippy/diagnostics.py: Help > Report a Problem). Dev builds put a path here.
plutil -replace LippyRepo -string "$RELEASE_REPO" "$C/Info.plist"
# Sparkle (lippy/updater.py): feed, key, daily background checks. No key -> updater stays off.
plutil -replace SUFeedURL -string "$APPCAST" "$C/Info.plist"
plutil -replace SUEnableAutomaticChecks -bool true "$C/Info.plist"
plutil -replace SUScheduledCheckInterval -integer 86400 "$C/Info.plist"
if [ -n "$SPARKLE_KEY" ]; then
  plutil -replace SUPublicEDKey -string "$SPARKLE_KEY" "$C/Info.plist"
else
  echo "    warning: no LIPPY_SPARKLE_PUBLIC_KEY: this build won't check for updates"
fi
plutil -lint "$C/Info.plist" >/dev/null
printf 'APPL????' > "$C/PkgInfo"

echo "==> icon"
ICONSET="$BUILD/AppIcon.iconset"
# Every size drawn at its own resolution (tools/make_icon.py), then packed by iconutil.
"$PY" "$HERE/tools/make_icon.py" --iconset "$ICONSET"
iconutil -c icns "$ICONSET" -o "$C/Resources/AppIcon.icns"

echo "==> sign (hardened runtime)"
IDENTITY="${LIPPY_SIGN_IDENTITY:-}"
if [ -z "$IDENTITY" ]; then
  IDS="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  IDENTITY="$(echo "$IDS" | awk -F'"' '/Developer ID Application/ {print $2; exit}')"
  [ -n "$IDENTITY" ] || IDENTITY="$(echo "$IDS" | awk -F'"' '/Apple Development/ {print $2; exit}')"
fi
[ -n "$IDENTITY" ] || IDENTITY="-"
TS="--timestamp=none"
if [ "${LIPPY_TIMESTAMP:-}" = 1 ] || { [ -z "${LIPPY_TIMESTAMP:-}" ] && [[ "$IDENTITY" == Developer\ ID\ Application* ]]; }; then
  TS="--timestamp"
fi
ENT="$HERE/packaging/entitlements.plist"
# Inside-out: every loose Mach-O (.so, .dylib, helper executables), then Sparkle.framework (as
# bundles, in Sparkle's documented order), then the launcher, then the app.
"$PY" - "$APP_TMP" > "$BUILD/machos.txt" <<'PYEOF'
import sys
from pathlib import Path
MAGICS = {b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"}
root = Path(sys.argv[1]) / "Contents"
main = root / "MacOS" / "Lippy"
sparkle = root / "Frameworks" / "Sparkle.framework"
for p in sorted(root.rglob("*"), key=lambda p: -len(p.parts)):
    if sparkle in p.parents:
        continue
    if p.is_file() and not p.is_symlink() and p != main and p.stat().st_size >= 4096:
        with open(p, "rb") as f:
            if f.read(4) in MAGICS:
                print(p)
PYEOF
echo "    $(wc -l < "$BUILD/machos.txt" | tr -d ' ') Mach-O files"
tr '\n' '\0' < "$BUILD/machos.txt" | xargs -0 -n 64 -P 4 \
  codesign --force --options runtime $TS --sign "$IDENTITY" 2>"$BUILD/codesign.err" \
  || { cat "$BUILD/codesign.err" >&2; echo "signing nested code with '$IDENTITY' failed" >&2; exit 1; }
SPK="$C/Frameworks/Sparkle.framework"
for item in "$SPK/Versions/B/Autoupdate" "$SPK/Versions/B/Updater.app" "$SPK"; do
  codesign --force --options runtime $TS --sign "$IDENTITY" "$item" \
    || { echo "signing $item with '$IDENTITY' failed" >&2; exit 1; }
done
codesign --verify --deep --strict "$SPK"
codesign --force --options runtime $TS --entitlements "$ENT" --identifier dev.lippy.Lippy \
  --sign "$IDENTITY" "$C/MacOS/Lippy"
codesign --force --options runtime $TS --entitlements "$ENT" --identifier dev.lippy.Lippy \
  --sign "$IDENTITY" "$APP_TMP"
codesign --verify --deep --strict "$APP_TMP"
echo "    signed with: $IDENTITY ($TS)"

rm -rf "$APP"
mv "$APP_TMP" "$APP"
LSREG=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
[ -x "$LSREG" ] && "$LSREG" -f "$APP" >/dev/null 2>&1 || true
echo "==> built $APP ($(du -sh "$APP" | cut -f1))"

if [ "$DMG" = 1 ]; then
  "$HERE/tools/make_dmg.sh" "$APP" "$DIST/Lippy.dmg" "$IDENTITY"
fi
if [[ "$IDENTITY" != Developer\ ID\ Application* ]]; then
  echo "note: signed with '$IDENTITY', not a Developer ID: Gatekeeper on other Macs will block it"
  echo "      until it is re-signed with a Developer ID Application certificate and notarised"
  echo "      (tools/notarize.sh). Testers can right-click > Open, or: xattr -dr com.apple.quarantine Lippy.app"
fi
