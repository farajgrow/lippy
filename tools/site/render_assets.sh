#!/bin/sh
# Re-render site/assets/og.png and poster.jpg from tools/site/og.html and poster.html.
# Needs a Python with PyObjC's WebKit bindings (the app's dev venv has it): PY=/path/to/python
set -e
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python3}"
PORT=8799
(cd "$ROOT" && exec python3 -m http.server $PORT --bind 127.0.0.1 >/dev/null 2>&1) &
SRV=$!
trap 'kill $SRV' EXIT
sleep 1
"$PY" "$ROOT/tools/site/snap.py" "http://127.0.0.1:$PORT/tools/site/og.html" "$ROOT/site/assets/og.png" --width 1200 --height 630 --scale 1 --wait 1
"$PY" "$ROOT/tools/site/snap.py" "http://127.0.0.1:$PORT/tools/site/poster.html" "$ROOT/site/assets/poster.jpg" --width 1280 --height 720 --scale 1.5 --wait 1
