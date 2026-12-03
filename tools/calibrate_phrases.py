"""Build cleanup calibration examples from recordings with known truth.

For every recordings/<name>.mp4 with a sidecar .json, take the lip-reading guesses (from the
tools/eval.py cache, decoding on a miss) and append {"hyps": [...], "truth": "..."} to
config.CALIBRATION_FILE. lippy/cleanup.py puts the most recent ~10 lines into Claude's prompt
as examples of this speaker's error patterns.

    .venv/bin/python tools/calibrate_phrases.py                 # silent clips only
    .venv/bin/python tools/calibrate_phrases.py --all --dry-run
    .venv/bin/python tools/calibrate_phrases.py --clips 'me_*' --nbest 5

Record clips first with tools/record_clip.py (there is no live-capture mode here).
Note: clips used for calibration should not also be scored in tools/eval.py, or the eval
flatters cleanup (it would see the answers). Use a separate set (e.g. --clips 'calib_*').
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lippy import config  # noqa: E402
from tools.eval import _Reader, find_clips, get_hyps  # noqa: E402

DEFAULT_CONDITIONS = ["silent_exag", "silent_natural"]


def existing_keys(path: Path) -> set[tuple]:
    keys = set()
    if path.exists():
        for ln in path.read_text().splitlines():
            try:
                d = json.loads(ln)
                keys.add((tuple(d["hyps"]), d["truth"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return keys


def main(argv=None) -> int:
    from lippy import userdata
    userdata.ensure()   # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", default="*.mp4", help="glob inside recordings/")
    ap.add_argument("--all", action="store_true", help="include loud clips too (default: silent only)")
    ap.add_argument("--nbest", type=int, default=5, help="guesses to store per example")
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--device", default=config.VSR_DEVICE)
    ap.add_argument("--out", default=str(config.CALIBRATION_FILE))
    ap.add_argument("--dry-run", action="store_true", help="print lines instead of appending")
    args = ap.parse_args(argv)

    clips = find_clips(args.clips)
    if not args.all:
        clips = [(p, m) for p, m in clips if m.get("condition") in DEFAULT_CONDITIONS]
    if not clips:
        print("no matching clips with truth", file=sys.stderr)
        return 1

    out = Path(args.out)
    seen = existing_keys(out)
    reader = _Reader(args.beam, args.device)
    new_lines = []
    for mp4, meta in clips:
        hyps, _, _ = get_hyps(mp4, reader)
        texts = [h.text for h in hyps[: args.nbest] if h.text.strip()]
        if not texts:
            print(f"skip {mp4.name}: no guesses", file=sys.stderr)
            continue
        key = (tuple(texts), meta["truth"])
        if key in seen:
            continue
        seen.add(key)
        new_lines.append(json.dumps({"hyps": texts, "truth": meta["truth"]}))
        print(f"{mp4.name}: {texts[0]!r} -> {meta['truth']!r}")

    if args.dry_run:
        print("\n".join(new_lines))
    elif new_lines:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as f:
            f.write("\n".join(new_lines) + "\n")
        print(f"appended {len(new_lines)} examples to {out}")
    else:
        print("nothing new to append")
    return 0


if __name__ == "__main__":
    sys.exit(main())
