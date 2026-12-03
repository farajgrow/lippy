#!/bin/bash
# Build dist/Lippy.app: a menu-bar app whose own signed binary embeds the venv's Python,
# so macOS privacy permissions (Camera, Accessibility, Input Monitoring) belong to "Lippy".
#
#   tools/build_app.sh             build dist/Lippy.app
#   tools/build_app.sh --install   ...and copy it to /Applications (or ~/Applications)
#   tools/build_app.sh --release   self-contained, signed app + DMG instead (tools/build_release.sh)
#
# This is the DEV build: the app runs this repo's code with its .venv, so it only works on this Mac.
# Env:
#   LIPPY_REPO            repo path baked into the launcher (default: this repo). The app can also
#                         be pointed elsewhere at run time with LIPPY_REPO.
#   LIPPY_SIGN_IDENTITY   codesign identity. Default: first valid "Apple Development" identity in
#                         the keychain (stable, so TCC grants survive rebuilds), else ad-hoc ("-").
#   LIPPY_VERSION         CFBundleShortVersionString (default: lippy.__version__)
set -euo pipefail

INSTALL=0
for a in "$@"; do
  case "$a" in
    --install) INSTALL=1 ;;
    --release) exec "$(dirname "$0")/build_release.sh" "$@" ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${LIPPY_REPO:-$HERE}"
PY="$REPO/.venv/bin/python"
PYFW="/Library/Frameworks/Python.framework/Versions/3.12"
VERSION="${LIPPY_VERSION:-$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$HERE/lippy/__init__.py")}"
BUILD_NUM="$(date +%Y%m%d%H%M)"

[ -x "$PY" ] || { echo "no venv at $REPO/.venv (see README setup)" >&2; exit 1; }
[ -f "$PYFW/Python" ] || { echo "python.org Python 3.12 framework not found at $PYFW" >&2; exit 1; }
command -v clang >/dev/null || { echo "clang not found: run xcode-select --install" >&2; exit 1; }

BUILD="$HERE/build/app"
APP_TMP="$BUILD/Lippy.app"
DIST="$HERE/dist"
APP="$DIST/Lippy.app"

rm -rf "$BUILD"
mkdir -p "$APP_TMP/Contents/MacOS" "$APP_TMP/Contents/Resources" "$DIST"

echo "==> launcher"
INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
# The repo path may contain spaces/quotes: pass it as a C string literal via a generated header.
"$PY" - "$REPO" > "$BUILD/repo_path.h" <<'PYEOF'
import json, sys
print("#define LIPPY_REPO_DEFAULT " + json.dumps(sys.argv[1]))
PYEOF
clang -O2 -Wall -mmacosx-version-min=14.6 -arch arm64 \
  -I"$INC" -include "$BUILD/repo_path.h" \
  "$HERE/packaging/launcher.c" "$PYFW/Python" \
  -o "$APP_TMP/Contents/MacOS/Lippy"

echo "==> Info.plist"
sed -e "s/@VERSION@/$VERSION/" -e "s/@BUILD@/$BUILD_NUM/" -e "s/@REPO@//" \
  "$HERE/packaging/Info.plist.in" > "$APP_TMP/Contents/Info.plist"
plutil -replace LippyRepo -string "$REPO" "$APP_TMP/Contents/Info.plist"
plutil -lint "$APP_TMP/Contents/Info.plist" >/dev/null
printf 'APPL????' > "$APP_TMP/Contents/PkgInfo"

echo "==> icon"
ICONSET="$BUILD/AppIcon.iconset"
# Every size drawn at its own resolution (tools/make_icon.py), then packed by iconutil.
"$PY" "$HERE/tools/make_icon.py" --iconset "$ICONSET"
iconutil -c icns "$ICONSET" -o "$APP_TMP/Contents/Resources/AppIcon.icns"

echo "==> sign"
IDENTITY="${LIPPY_SIGN_IDENTITY:-}"
if [ -z "$IDENTITY" ]; then
  IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null \
    | awk -F'"' '/Apple Development|Developer ID Application|Lippy/ {print $2; exit}')"
fi
[ -n "$IDENTITY" ] || IDENTITY="-"
# No hardened runtime: it would enforce library validation and refuse python.org's libpython
# (signed by a different team) and every pip-installed .so in the venv.
if ! codesign --force --deep --sign "$IDENTITY" --identifier dev.lippy.Lippy "$APP_TMP" 2>"$BUILD/codesign.err"; then
  cat "$BUILD/codesign.err" >&2
  echo "signing with '$IDENTITY' failed; falling back to ad-hoc" >&2
  IDENTITY="-"
  codesign --force --deep --sign - --identifier dev.lippy.Lippy "$APP_TMP"
fi
codesign --verify --strict "$APP_TMP"
echo "    signed with: $IDENTITY"

# Replace the previous build in one step (idempotent).
rm -rf "$APP"
mv "$APP_TMP" "$APP"
LSREG=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
[ -x "$LSREG" ] && "$LSREG" -f "$APP" >/dev/null 2>&1 || true
echo "==> built $APP"

if [ "$INSTALL" = 1 ]; then
  DEST=/Applications
  [ -w "$DEST" ] || { DEST="$HOME/Applications"; mkdir -p "$DEST"; }
  if pgrep -f "$DEST/Lippy.app/Contents/MacOS/Lippy" >/dev/null; then
    echo "    quitting running Lippy"; pkill -f "$DEST/Lippy.app/Contents/MacOS/Lippy" || true; sleep 1
  fi
  rm -rf "$DEST/Lippy.app"
  ditto "$APP" "$DEST/Lippy.app"
  [ -x "$LSREG" ] && "$LSREG" -f "$DEST/Lippy.app" >/dev/null 2>&1 || true
  echo "==> installed $DEST/Lippy.app  (open it with: open \"$DEST/Lippy.app\")"
fi
if [ "$IDENTITY" = "-" ]; then
  echo "note: ad-hoc signature changes every build; macOS may ask for permissions again (docs/APP.md)."
fi
