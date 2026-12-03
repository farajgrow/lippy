"""A/B the lip-reading backends on the labelled clips: Auto-AVSR vs USR 2.0 (Large / Huge).

    .venv/bin/python tools/compare_backends.py                          # auto_avsr, usr2-large, usr2-huge
    .venv/bin/python tools/compare_backends.py --backends auto_avsr usr2-large --beam 15
    .venv/bin/python tools/compare_backends.py --upstream-crop          # + USR with its own exact crop
    .venv/bin/python tools/compare_backends.py --claude claude-opus-5-5 --backends usr2-large
    .venv/bin/python tools/compare_backends.py --json out.json

Every backend reads the SAME mouth crops (lippy/capture.py, what the app feeds it live), cached in
.eval_cache/crops/. Latency = encode + beam search for one clip (the "lip stage"; face tracking and
cropping are shared and happen while the user is still mouthing in the app). The first clip is
decoded twice and the warm-up discarded (MPS kernel compilation).

Metrics per condition: corpus WER of the top-1, exact sentence matches, n-best oracle WER (best
hypothesis in the n-best per clip: what Claude repair could reach), mean / max lip-stage latency.
With 10 clips per condition, one clip is 10 points of exact match: read differences accordingly.

Results 2026-11-27, 30 clips (one speaker), M3 16 GB, beam 15, MPS encoder + CPU beam
(WER top-1 / exact / n-best oracle WER / mean lip-stage s; "+Claude" = claude-opus-5-5 repair):
                    loud            silent_exag     silent_natural  ALL                   +Claude ALL
  auto_avsr         .30 4/10 .18    .42 2/10 .27    .54 1/10 .45    .42 7/30 .30  0.86 s  .14 21/30
  usr2-large        .64 0/10 .45    .55 0/10 .46    .70 0/10 .57    .63 0/30 .49  2.31 s  -
  usr2-huge         .24 3/10 .15    .33 1/10 .15    .57 2/10 .46    .38 6/30 .25  2.44 s  .17 19/30
  (usr2-huge beam 8: same text, 2.20 s; USR's own exact crop changed little: large .64 vs .63)
Verdict: keep auto_avsr as the default. Huge's lip-only gain does not survive Claude repair, and its
lip stage is ~3x slower (+~4 GB RAM, 7.6 GB download). Large is worse than Auto-AVSR on this speaker.
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from lippy import config  # noqa: E402

CACHE = ROOT / ".eval_cache"
CONDITIONS = ["loud", "silent_exag", "silent_natural"]
DEFAULT_BACKENDS = ["auto_avsr", "usr2-large", "usr2-huge"]


def _wer_pairs(pairs):
    from tools.eval import word_errors
    e = n = 0
    for ref, hyp in pairs:
        a, b = word_errors(ref, hyp)
        e += a; n += b
    return e / n if n else 0.0


def load_clips(rec_dir: Path, pattern: str) -> list[tuple[Path, dict]]:
    out = []
    for mp4 in sorted(rec_dir.glob(pattern)):
        side = mp4.with_suffix(".json")
        if mp4.suffix == ".mp4" and side.exists():
            meta = json.loads(side.read_text())
            if meta.get("truth"):
                out.append((mp4, meta))
    return out


def lippy_crops(mp4: Path) -> np.ndarray | None:
    from lippy.adapter import crop_video
    return crop_video(mp4, cache_dir=CACHE / "crops")


def upstream_crops(mp4: Path) -> np.ndarray | None:
    cache = CACHE / "crops_usr2" / f"{mp4.stem}.{int(mp4.stat().st_mtime)}.npy"
    if cache.exists():
        return np.load(cache)
    from lippy.vsr import read_video
    from lippy.vsr_usr import upstream_crop
    crops = upstream_crop(read_video(mp4))
    if crops is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, crops)
    return crops


def make(backend: str, device: str, beam: int, maxlenratio: float | None = None):
    if backend == "auto_avsr":
        from lippy.vsr import LipReader
        return LipReader(device=device, beam_size=beam)
    if backend.startswith("usr2"):
        from lippy.vsr_usr import UsrReader
        size = backend.split("-", 1)[1] if "-" in backend else "large"
        kw = {} if maxlenratio is None else {"maxlenratio": maxlenratio}
        return UsrReader(size=size, device=device, beam_size=beam, **kw)
    raise ValueError(backend)


def run_backend(name: str, reader, clips, crops: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    first = True
    for mp4, meta in clips:
        m = crops.get(mp4.stem)
        if m is None:
            rows.append({"clip": mp4.stem, "condition": meta.get("condition", ""), "truth": meta["truth"],
                         "nbest": [], "lip_s": 0.0, "error": "no face"})
            continue
        if first:
            reader.transcribe_mouths(m)       # warm-up (MPS graph build), not timed
            first = False
        t0 = time.perf_counter()
        hyps = reader.transcribe_mouths(m)
        dt = time.perf_counter() - t0
        tm = reader.last_timing
        rows.append({"clip": mp4.stem, "condition": meta.get("condition", ""), "truth": meta["truth"],
                     "nbest": [[h.text, round(h.score, 3)] for h in hyps], "lip_s": round(dt, 3),
                     "encode_s": round(tm.get("encode_s", 0), 3), "beam_s": round(tm.get("beam_s", 0), 3),
                     "frames": int(tm.get("frames", len(m)))})
        top = hyps[0].text if hyps else ""
        print(f"  {name:16s} {mp4.stem:34s} {dt:5.2f}s  {_wer_pairs([(meta['truth'], top)]):4.2f}  {top!r}",
              flush=True)
    return rows


def summarise(rows: list[dict], claude_col: str | None = None) -> dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["condition"] or "unknown"].append(r)
        by["ALL"].append(r)
    out = {}
    for cond, rs in by.items():
        top = [(r["truth"], r["nbest"][0][0] if r["nbest"] else "") for r in rs]
        oracle = []
        for r in rs:
            cands = [t for t, _ in r["nbest"]] or [""]
            oracle.append((r["truth"], min(cands, key=lambda c: _wer_pairs([(r["truth"], c)]))))
        lat = [r["lip_s"] for r in rs if r["nbest"]]
        d = {"n": len(rs), "wer": _wer_pairs(top), "exact": sum(_wer_pairs([p]) == 0 for p in top),
             "oracle_wer": _wer_pairs(oracle),
             "lat_mean": statistics.mean(lat) if lat else 0.0, "lat_max": max(lat) if lat else 0.0}
        if claude_col:
            cl = [(r["truth"], r.get(claude_col, "")) for r in rs]
            d["claude_wer"], d["claude_exact"] = _wer_pairs(cl), sum(_wer_pairs([p]) == 0 for p in cl)
        out[cond] = d
    return out


def print_table(results: dict[str, dict[str, dict]]) -> None:
    conds = [c for c in CONDITIONS + ["ALL"] if any(c in r for r in results.values())]
    print("\n=== lip-only, top-1 (WER / exact) | n-best oracle WER | lip-stage latency mean/max ===")
    print(f"{'backend':22s} " + " ".join(f"{c:>34s}" for c in conds))
    for name, summ in results.items():
        cells = []
        for c in conds:
            d = summ.get(c)
            if not d:
                cells.append(" " * 34); continue
            cell = (f"{d['wer']:.2f} {d['exact']:2d}/{d['n']:<2d} | {d['oracle_wer']:.2f} | "
                    f"{d['lat_mean']:.2f}/{d['lat_max']:.2f}s")
            if "claude_wer" in d:
                cell += f" | C {d['claude_wer']:.2f} {d['claude_exact']}/{d['n']}"
            cells.append(f"{cell:>34s}")
        print(f"{name:22s} " + " ".join(cells))


def run_claude(rows: list[dict], model: str) -> float:
    from lippy import keystore
    from lippy.cleanup import clean
    from lippy.types import Hypothesis
    keystore.load_into_environ()   # keys saved from the menu bar (<user data>/env)
    from tools.eval import EVAL_CTX
    t0 = time.perf_counter()
    for r in rows:
        hyps = [Hypothesis(t, s) for t, s in r["nbest"]]
        res = clean(hyps, EVAL_CTX, model=model)
        r["claude"] = res.text
        r["claude_s"] = round(res.latency_s, 2)
        print(f"  claude {r['clip']:34s} {_wer_pairs([(r['truth'], res.text)]):4.2f}  {res.text!r}", flush=True)
    return time.perf_counter() - t0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", nargs="+", default=DEFAULT_BACKENDS,
                    help="auto_avsr | usr2-baseplus | usr2-large | usr2-huge")
    ap.add_argument("--clips", default="*__*.mp4", help="glob in --recordings (default: the 30 A/B clips)")
    ap.add_argument("--recordings", default=str(ROOT / "recordings"))
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--device", default=config.VSR_DEVICE, choices=["mps", "cpu"])
    ap.add_argument("--upstream-crop", action="store_true",
                    help="also run each usr2 backend on USR's own exact preprocessing")
    ap.add_argument("--claude", metavar="MODEL", help="Claude repair pass over each backend's n-best")
    ap.add_argument("--usr-maxlenratio", type=float, default=None,
                    help="USR beam length bound (upstream 1.0; 0.0 = end-detect like Auto-AVSR)")
    ap.add_argument("--json", help="write per-clip rows + summaries here")
    args = ap.parse_args(argv)

    clips = load_clips(Path(args.recordings), args.clips)
    print(f"{len(clips)} clips, beam {args.beam}, device {args.device}")
    print("cropping (cached) ...", flush=True)
    crops = {mp4.stem: lippy_crops(mp4) for mp4, _ in clips}
    ucrops = {mp4.stem: upstream_crops(mp4) for mp4, _ in clips} if args.upstream_crop else {}

    results, all_rows = {}, {}
    for backend in args.backends:
        t0 = time.perf_counter()
        try:
            reader = make(backend, args.device, args.beam, args.usr_maxlenratio)
        except FileNotFoundError as e:
            print(f"skip {backend}: {e}")
            continue
        load_s = time.perf_counter() - t0
        print(f"\n[{backend}] loaded in {load_s:.1f}s", flush=True)
        variants = [(backend, crops)]
        if args.upstream_crop and backend.startswith("usr2"):
            variants.append((backend + "+usrcrop", ucrops))
        for name, cr in variants:
            rows = run_backend(name, reader, clips, cr)
            if args.claude:
                run_claude(rows, args.claude)
            all_rows[name] = rows
            results[name] = summarise(rows, "claude" if args.claude else None)
            results[name]["_load_s"] = load_s
        del reader
        gc.collect()
        try:
            import torch
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    print_table({k: {c: d for c, d in v.items() if not c.startswith("_")} for k, v in results.items()})
    for k, v in results.items():
        print(f"  {k}: model load {v['_load_s']:.1f}s")
    if args.json:
        Path(args.json).write_text(json.dumps({"args": vars(args), "summary": results, "rows": all_rows},
                                              indent=1))
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
