#!/usr/bin/env bash
# Fetch USR 2.0 (Haliassos, Mira, Petridis, ICLR 2026) code and fine-tuned checkpoints for the
# optional "usr2" lip-reading backend (lippy/vsr_usr.py). Reproducible: pinned commit + SHA-256.
#
#   tools/get_usr.sh                 # code + Huge (high-resource) checkpoint (7.6 GB)
#   tools/get_usr.sh large huge      # code + the named checkpoints (baseplus | large | huge)
#
# Code:    https://github.com/ahaliassos/usr2  (MIT License, Copyright (c) 2026 Alexandros Haliassos)
# Weights: the authors' Google Drive links from the repo README. They were trained on research
#          datasets (LRS2 / LRS3 / VoxCeleb2 / AVSpeech), so they are for NON-COMMERCIAL use only,
#          like the Auto-AVSR checkpoint Lippy ships with. See MODEL_LICENSE.md.
#
# Lands in <repo>/third_party/usr2 and <repo>/models/usr2/ (both git-ignored).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"

USR2_REPO="https://github.com/ahaliassos/usr2"
USR2_COMMIT="e9e9c94e8d827efbb28e9a4b9d5d2d97a583b129"   # 2026-09-09, main
CODE_DIR="$ROOT/third_party/usr2"
MODEL_DIR="$ROOT/models/usr2"

# name | Google Drive file id | sha256 | size (bytes)
CKPTS=(
  "baseplus|18vmJjdem5XPOA8bmizybIW5sLJuHMdRR|-|-"
  "large|1XDNLfZMv_nn8ALiFmDh3asrJKGC2uHs1|539e955f67d3f2509c3b05f0fbe11cd4c1bf659e55801504d47ad1fec702bb04|4053942110"
  "huge|1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y|42aef587d507aa390873b2744ffb3a306b37267fa88c803e6cb950112794d318|7597175714"
)

sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

# --- code --------------------------------------------------------------------
if [ ! -d "$CODE_DIR/.git" ]; then
  echo "[usr2] cloning $USR2_REPO"
  git clone --quiet "$USR2_REPO" "$CODE_DIR"
fi
git -C "$CODE_DIR" fetch --quiet origin "$USR2_COMMIT" 2>/dev/null || true
git -C "$CODE_DIR" checkout --quiet "$USR2_COMMIT"
echo "[usr2] code at $(git -C "$CODE_DIR" rev-parse --short HEAD) in $CODE_DIR"

# --- weights -----------------------------------------------------------------
want=("$@")
[ ${#want[@]} -eq 0 ] && want=(huge)
mkdir -p "$MODEL_DIR"
if ! "$PY" -c "import gdown" 2>/dev/null; then
  echo "[usr2] gdown is needed for the Google Drive download: $PY -m pip install gdown" >&2
  exit 1
fi
for name in "${want[@]}"; do
  found=""
  for row in "${CKPTS[@]}"; do
    IFS='|' read -r n id sum size <<<"$row"
    [ "$n" = "$name" ] && found="$row"
  done
  [ -n "$found" ] || { echo "[usr2] unknown checkpoint '$name' (baseplus|large|huge)" >&2; exit 1; }
  IFS='|' read -r n id sum size <<<"$found"
  out="$MODEL_DIR/usr2_${n}_hr.pth"
  if [ -f "$out" ] && { [ "$sum" = "-" ] || [ "$(sha256 "$out")" = "$sum" ]; }; then
    echo "[usr2] $out already present"
    continue
  fi
  echo "[usr2] downloading $n -> $out"
  "$PY" -m gdown --quiet "https://drive.google.com/uc?id=$id" -O "$out.part"
  if [ "$sum" != "-" ] && [ "$(sha256 "$out.part")" != "$sum" ]; then
    echo "[usr2] checksum mismatch for $n (expected $sum)" >&2
    rm -f "$out.part"
    exit 1
  fi
  mv "$out.part" "$out"
  echo "[usr2] ok $out ($(du -h "$out" | awk '{print $1}'))"
done
