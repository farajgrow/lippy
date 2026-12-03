#!/usr/bin/env python3
"""Replay saved wake recordings through FaceEvents (idle mode) and report hit rate / false triggers.

  python tools/eval_wake.py                    # data/wake/take_*.npz + neg_*.npz vs templates.npz
  python tools/eval_wake.py --threshold 0.5    # try another threshold
  python tools/eval_wake.py --videos           # also run FaceMesh over recordings/*.mp4
  python tools/eval_wake.py --gestures         # replay nod_/shake_/natural_ recordings in preview mode

Note: takes were used to build the templates, so the take hit rate here is optimistic;
tools/calibrate.py --rebuild prints the honest leave-one-out number.
A video counts as a positive if its .json truth (or file name) contains "hey lippy"/"lippy",
otherwise as a negative.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lippy import config  # noqa: E402
from lippy import wake  # noqa: E402


def video_to_rec(path: Path) -> dict:
    import cv2
    from lippy.capture import FaceTracker

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or config.FPS
    tracker = FaceTracker()
    ts, lms, aspect = [], [], config.FRAME_WIDTH / config.FRAME_HEIGHT
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        aspect = bgr.shape[1] / bgr.shape[0]
        ts.append(i / fps)
        lms.append(tracker(bgr))
        i += 1
    cap.release()
    tracker.close()
    arr = np.full((len(lms), 468, 3), np.nan, dtype=np.float32)
    for k, lm in enumerate(lms):
        if lm is not None:
            arr[k] = lm
    return {"t": np.array(ts), "landmarks": arr, "aspect": aspect, "kind": "video", "path": str(path)}


def is_positive_video(path: Path) -> bool:
    meta = path.with_suffix(".json")
    text = path.stem.lower()
    if meta.exists():
        try:
            text += " " + str(json.loads(meta.read_text()).get("truth", "")).lower()
        except Exception:
            pass
    return "lippy" in text


def run_one(rec: dict, tpl: dict, thr) -> tuple[list[float], float]:
    fe = wake.FaceEvents(templates=tpl, threshold=thr)
    evs = wake.replay(rec, fe, "idle")
    elig = [s for _, s, ok in wake.score_trace(rec, tpl) if ok]
    return [t for t, e in evs if e == "wake"], (min(elig) if elig else float("inf"))


def main() -> int:
    from lippy import userdata
    userdata.ensure()   # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", default=str(config.WAKE_TEMPLATES_FILE))
    ap.add_argument("--dir", default=str(config.WAKE_DIR))
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--videos", action="store_true", help="also replay recordings/*.mp4 through FaceMesh")
    ap.add_argument("--gestures", action="store_true", help="replay nod/shake/natural recordings in preview mode")
    args = ap.parse_args()

    d = Path(args.dir)
    if args.gestures:
        for p in sorted(d.glob("nod_*.npz")) + sorted(d.glob("shake_*.npz")) + sorted(d.glob("natural_*.npz")):
            rec = wake.load_recording(p)
            evs = wake.replay(rec, wake.FaceEvents(templates={}), "preview")
            print(f"{p.name:18s} -> {[e for _, e in evs]}")

    tpl = wake.load_templates(args.templates)
    if tpl is None:
        print(f"no templates at {args.templates}; run tools/calibrate.py --wake")
        return 1
    thr = args.threshold if args.threshold is not None else float(tpl["threshold"])
    print(f"{len(tpl['templates'])} templates, threshold {thr:.3f}")

    takes = sorted(d.glob("take_*.npz"))
    negs = sorted(d.glob("neg_*.npz"))
    pos_items = [(p.name, wake.load_recording(p)) for p in takes]
    neg_items = [(p.name, wake.load_recording(p)) for p in negs]
    if args.videos:
        for v in sorted(config.RECORDINGS_DIR.glob("*.mp4")):
            print(f"FaceMesh on {v.name} ...", flush=True)
            item = (v.name, video_to_rec(v))
            (pos_items if is_positive_video(v) else neg_items).append(item)

    t0 = time.perf_counter()
    n_frames = 0
    hits = 0
    for name, rec in pos_items:
        fired, best = run_one(rec, tpl, thr)
        hits += bool(fired)
        n_frames += len(rec["t"])
        print(f"  take {name:24s} {'HIT ' if fired else 'MISS'}  best score {best:.3f}  wakes at {np.round(fired, 2).tolist()}")
    ft = 0
    minutes = 0.0
    for name, rec in neg_items:
        fired, best = run_one(rec, tpl, thr)
        ft += len(fired)
        minutes += wake.rec_minutes(rec)
        n_frames += len(rec["t"])
        print(f"  neg  {name:24s} false triggers {len(fired)}  closest score {best:.3f}  at {np.round(fired, 1).tolist()}")
    dt = time.perf_counter() - t0
    if pos_items:
        print(f"hit rate: {hits}/{len(pos_items)} = {100 * hits / len(pos_items):.0f}%  (takes are in the templates: optimistic)")
    if minutes > 0:
        print(f"false triggers: {ft} in {minutes:.1f} min = {ft / minutes:.2f}/min")
    if n_frames:
        print(f"replay cost: {1000 * dt / n_frames:.2f} ms/frame over {n_frames} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
