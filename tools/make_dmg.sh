#!/bin/bash
# Make a drag-to-Applications disk image from a built Lippy.app.
#
#   tools/make_dmg.sh [dist/Lippy.app] [dist/Lippy.dmg] [codesign identity]
#
# The image holds Lippy.app, an "Applications" symlink and a "Licenses" folder (LICENSE, NOTICE,
# MODEL_LICENSE.md, THIRD_PARTY_LICENSES.md; the same files are in Lippy.app/Contents/Resources), opens in icon view with the two side
# by side when LIPPY_DMG_LAYOUT=1 (arranged through Finder), is compressed (ULFO, macOS 10.11+), and is signed when an identity
# is given.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
APP="${1:-$HERE/dist/Lippy.app}"
OUT="${2:-$HERE/dist/Lippy.dmg}"
IDENTITY="${3:-${LIPPY_SIGN_IDENTITY:-}}"
VOL="Lippy"
[ -d "$APP" ] || { echo "no app at $APP (run tools/build_release.sh)" >&2; exit 1; }

echo "==> dmg"
STAGE="$(mktemp -d /tmp/lippy-dmg.XXXXXX)"
RW="$STAGE/rw.dmg"
trap 'hdiutil detach "$STAGE/mnt" -quiet -force >/dev/null 2>&1 || true; rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/root"
ditto "$APP" "$STAGE/root/Lippy.app"
ln -s /Applications "$STAGE/root/Applications"
mkdir -p "$STAGE/root/Licenses"
for f in LICENSE NOTICE MODEL_LICENSE.md THIRD_PARTY_LICENSES.md; do
  src="$APP/Contents/Resources/$f"
  [ -f "$src" ] || src="$HERE/$f"
  [ -f "$src" ] || { echo "licence file $f not found (app Resources or repo)" >&2; exit 1; }
  cp "$src" "$STAGE/root/Licenses/$f"
done
# The mounted volume shows Lippy's icon too (hidden .VolumeIcon.icns + the custom-icon flag).
if [ -f "$APP/Contents/Resources/AppIcon.icns" ]; then
  cp "$APP/Contents/Resources/AppIcon.icns" "$STAGE/root/.VolumeIcon.icns"
fi

rm -f "$OUT"
# Built read-write first: the volume's custom-icon flag can only be set on the mounted image
# (hdiutil -srcfolder drops it). Many small files: give HFS+ ~25 % headroom.
SIZE_MB=$(( $(du -sm "$STAGE/root" | cut -f1) * 5 / 4 + 200 ))
hdiutil create -quiet -volname "$VOL" -srcfolder "$STAGE/root" -fs HFS+ -format UDRW \
  -size "${SIZE_MB}m" "$RW"
mkdir -p "$STAGE/mnt"
hdiutil attach -quiet -readwrite -noverify -noautoopen -nobrowse -mountpoint "$STAGE/mnt" "$RW"
[ -f "$STAGE/mnt/.VolumeIcon.icns" ] && { SetFile -a C "$STAGE/mnt" 2>/dev/null || true; }
if [ "${LIPPY_DMG_LAYOUT:-0}" = 1 ]; then
  # Icon-view layout via Finder: opens a Finder window briefly and needs Automation permission
  # for the terminal. Finder needs the volume browsable, so remount it without -nobrowse.
  hdiutil detach -quiet "$STAGE/mnt"
  hdiutil attach -quiet -readwrite -noverify -noautoopen -mountpoint "$STAGE/mnt" "$RW"
  osascript >/dev/null <<OSA || echo "    (Finder layout failed; the image still works)"
tell application "Finder"
  set d to (POSIX file "$STAGE/mnt" as alias)
  open d
  set w to container window of d
  set current view of w to icon view
  set toolbar visible of w to false
  set statusbar visible of w to false
  set bounds of w to {200, 120, 740, 560}
  set o to icon view options of w
  set arrangement of o to not arranged
  set icon size of o to 112
  set position of item "Lippy.app" of d to {140, 160}
  set position of item "Applications" of d to {400, 160}
  set position of item "Licenses" of d to {270, 330}
  close w
end tell
OSA
fi
sync
hdiutil detach -quiet "$STAGE/mnt"
hdiutil convert -quiet "$RW" -format ULFO -o "$OUT"
if [ -n "$IDENTITY" ] && [ "$IDENTITY" != "-" ]; then
  codesign --force --sign "$IDENTITY" $([[ "$IDENTITY" == Developer\ ID\ Application* ]] && echo --timestamp) "$OUT"
fi
echo "==> built $OUT ($(du -h "$OUT" | cut -f1))"
