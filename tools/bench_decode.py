"""Benchmark the Auto-AVSR decode path on recorded clips (no camera).

    nice -n 10 .venv/bin/python tools/bench_decode.py                       # all clips, app defaults
    nice -n 10 .venv/bin/python tools/bench_decode.py --json /tmp/after.json --compare /tmp/before.json
    nice -n 10 .venv/bin/python tools/bench_decode.py --encoder-device cpu --repeat 3

Per clip: read video -> MediaPipe tracking + mouth crop ("crop", once, not repeated) ->
LipReader.transcribe_mouths (the app's lip stage: "encode" = transform + encoder, "beam" = beam
search incl. CTC prefix scoring, "lip" = the whole call). One warm-up decode (first clip) is done
and discarded before timing. With --repeat N each clip is decoded N times and its median kept.
Reports median / p90 over clips.

--compare checks that every clip's n-best (texts, in order) matches a previous --json run, and
reports the largest score difference.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

# Never the user's real data dir (~/Library/Application Support/Lippy): weights come from the
# checkout's models/ (the app's dev fallback), nothing personal is read.
os.environ.setdefault("LIPPY_DATA_DIR", tempfile.mkdtemp(prefix="lippy-bench-"))

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from lippy import config  # noqa: E402

DEFAULT_CLIPS = ROOT / "recordings"


def p90(xs: list[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = 0.9 * (len(xs) - 1)
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def crop_clip(mp4: Path) -> tuple[np.ndarray | None, float]:
    from lippy.capture import FaceTracker, crop_sequence
    from lippy.vsr import read_video

    t0 = time.perf_counter()
    frames = read_video(mp4)
    tracker = FaceTracker()
    try:
        lms = [tracker(f) for f in frames]
    finally:
        tracker.close()
    mouths = crop_sequence(frames, lms)
    return mouths, time.perf_counter() - t0


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, default=DEFAULT_CLIPS, help="dir of *.mp4 (read-only)")
    ap.add_argument("--pattern", default="*.mp4")
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--nbest", type=int, default=config.VSR_NBEST)
    ap.add_argument("--device", default=config.VSR_DEVICE, help="LipReader device argument")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--crops", type=Path, help="cache crops here (.npz per clip) and reuse them")
    ap.add_argument("--threads", type=int, help="torch.set_num_threads before loading")
    ap.add_argument("--json", type=Path, help="write per-clip n-best + timings here")
    ap.add_argument("--compare", type=Path, help="previous --json run to check n-best equality against")
    args = ap.parse_args(argv)

    if args.threads:
        import torch
        torch.set_num_threads(args.threads)
    from lippy.vsr import LipReader

    clips = sorted(args.clips.glob(args.pattern))
    if not clips:
        sys.exit(f"no clips in {args.clips}")

    crops: dict[str, np.ndarray] = {}
    crop_s: dict[str, float] = {}
    for mp4 in clips:
        cache = args.crops / f"{mp4.stem}.npz" if args.crops else None
        if cache is not None and cache.exists():
            crops[mp4.stem] = np.load(cache)["mouths"]
            continue
        m, dt = crop_clip(mp4)
        if m is None:
            print(f"  {mp4.stem}: no face, skipped", file=sys.stderr)
            continue
        crops[mp4.stem], crop_s[mp4.stem] = m, dt
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, mouths=m)

    t0 = time.perf_counter()
    reader = LipReader(device=args.device, beam_size=args.beam)
    load_s = time.perf_counter() - t0
    print(f"model {reader.ckpt} loaded in {load_s:.1f}s; encoder on {reader.device}; beam {args.beam}; "
          f"{len(crops)} clips", file=sys.stderr)

    first = next(iter(crops))
    t0 = time.perf_counter()
    reader.transcribe_mouths(crops[first], args.nbest)          # warm-up, discarded
    warm_s = time.perf_counter() - t0

    rows = []
    for name, m in crops.items():
        runs = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            hyps = reader.transcribe_mouths(m, args.nbest)
            lip = time.perf_counter() - t0
            tm = dict(reader.last_timing)
            runs.append((lip, tm.get("encode_s", 0.0), tm.get("beam_s", 0.0), hyps))
        lip, enc, beam = (statistics.median(r[i] for r in runs) for i in range(3))
        hyps = runs[-1][3]
        rows.append(dict(clip=name, frames=len(m), crop_s=crop_s.get(name), encode_s=enc, beam_s=beam,
                         lip_s=lip, nbest=[[h.text, h.score] for h in hyps]))
        print(f"  {name:40s} {len(m):4d}f  enc {enc:.3f}  beam {beam:.3f}  lip {lip:.3f}  "
              f"{hyps[0].text if hyps else ''!r}", file=sys.stderr)

    print(f"\nwarm-up {warm_s:.2f}s (excluded); {len(rows)} clips; encoder {reader.device}")
    print(f"{'stage':10s} {'median':>8s} {'p90':>8s} {'mean':>8s}")
    for key in ("crop_s", "encode_s", "beam_s", "lip_s"):
        xs = [r[key] for r in rows if r[key] is not None]
        if xs:
            print(f"{key[:-2]:10s} {statistics.median(xs):8.3f} {p90(xs):8.3f} {statistics.mean(xs):8.3f}")

    if args.json:
        args.json.write_text(json.dumps(dict(device=str(reader.device), beam=args.beam, rows=rows), indent=1))
    if args.compare:
        sys.exit(0 if compare(rows, json.loads(args.compare.read_text())["rows"]) else 1)


def compare(rows: list[dict], base_rows: list[dict]) -> bool:
    base = {r["clip"]: r for r in base_rows}
    same = 0
    max_d = 0.0
    diffs = []
    for r in rows:
        b = base.get(r["clip"])
        if b is None:
            continue
        ta, tb = [t for t, _ in r["nbest"]], [t for t, _ in b["nbest"]]
        if ta == tb:
            same += 1
            max_d = max([max_d] + [abs(x - y) for (_, x), (_, y) in zip(r["nbest"], b["nbest"])])
        else:
            diffs.append(r["clip"])
    print(f"\nn-best identical on {same}/{len(rows)} clips; max |score diff| {max_d:.2e}")
    for c in diffs:
        print(f"  DIFF {c}:\n    now  {[ (t, round(s, 4)) for t, s in next(r for r in rows if r['clip'] == c)['nbest']]}"
              f"\n    base {[ (t, round(s, 4)) for t, s in base[c]['nbest']]}")
    return not diffs


if __name__ == "__main__":
    main()
