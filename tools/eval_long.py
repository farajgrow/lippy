"""Long-dictation eval: single pass vs chunked lip reading on long clips built from the dev clips.

    nice -n 10 .venv/bin/python tools/eval_long.py                    # WER table + latency
    nice -n 10 .venv/bin/python tools/eval_long.py --short-check      # + the 36 short clips through
                                                                      #   the app's routing (n-best identical?)
    nice -n 10 .venv/bin/python tools/eval_long.py --realtime 2       # + real-time replays (frame pacing
                                                                      #   under load, latency after release)
    nice -n 10 .venv/bin/python tools/eval_long.py --claude           # + Claude cleanup end to end
                                                                      #   (needs ANTHROPIC_API_KEY in the env)

Long clips: labelled recordings/<name>.mp4 + .json {"truth"} (read-only) are face-tracked and
cropped once (cached in --cache), then concatenated in a seeded random order with a still-mouth
gap between them (the previous clip's last frame repeated 0.3-0.6 s) until each reaches its
target length (20 / 30 / 45 / 60 s). Ground truth = the clips' truths joined.

Per long clip:
  single   LipReader.transcribe_mouths on the whole clip (what the app did before)
  chunked  lippy.longform.LongDictation (the app's code: pause segmentation, padding, still-chunk
           drop, per-chunk reads) -> longform.combine top-1
  oracle   chunks cut at the true clip boundaries (middle of each gap), same padding: an upper
           bound for the segmenter
Latency after release ("after"): the app reads chunks in the background while the user is
still mouthing, so on release only what is left is read. Simulated from the measured per-chunk
read times on the clip's own timeline (reading starts once the recording passes LONG_MIN_S);
--realtime replays it for real at 25 fps with a camera-like load (FaceMesh + crop per frame).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("LIPPY_DATA_DIR", tempfile.mkdtemp(prefix="lippy-evallong-"))

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from lippy import config, longform  # noqa: E402
from lippy.types import Frame, Hypothesis  # noqa: E402
from tools.eval import word_errors  # noqa: E402

FPS = config.FPS
TARGETS = (20.0, 30.0, 45.0, 60.0)


# --- clips -------------------------------------------------------------------------
def load_clips(rec_dir: Path, cache: Path) -> list[dict]:
    from lippy.capture import FaceTracker, crop_sequence
    from lippy.vsr import read_video

    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for mp4 in sorted(rec_dir.glob("*.mp4")):
        side = mp4.with_suffix(".json")
        if not side.exists():
            continue
        meta = json.loads(side.read_text())
        if not meta.get("truth"):
            continue
        npz = cache / f"{mp4.stem}.npz"
        if not npz.exists():
            frames = read_video(mp4)
            tr = FaceTracker()
            try:
                lms = [tr(f) for f in frames]
            finally:
                tr.close()
            mouths = crop_sequence(frames, lms)
            lm_arr = np.stack([np.full((468, 3), np.nan, np.float32) if lm is None else lm for lm in lms])
            h, w = frames[0].shape[:2]
            np.savez_compressed(npz, mouths=mouths, lms=lm_arr, aspect=np.float64(w / h))
        z = np.load(npz)
        out.append(dict(name=mp4.stem, truth=meta["truth"], condition=meta.get("condition", ""),
                        mouths=z["mouths"], lms=z["lms"], aspect=float(z["aspect"]), mp4=mp4))
    return out


def to_frames(mouths, lms, aspect, t0: float = 0.0) -> list[Frame]:
    from lippy.wake import _dummy_bgr
    bgr = _dummy_bgr(aspect)
    out = []
    for i, (m, lm) in enumerate(zip(mouths, lms)):
        ok = np.all(np.isfinite(lm))
        out.append(Frame(t=t0 + i / FPS, bgr=bgr, landmarks=lm if ok else None, mouth=m))
    return out


def build_long(clips: list[dict], target_s: float, rng: random.Random, gap=(0.3, 0.6)) -> dict:
    order = clips[:]
    rng.shuffle(order)
    mouths, lms, truths, bounds = [], [], [], []
    n = 0
    for c in order:
        if n and n / FPS >= target_s:
            break
        if n:
            g = int(round(rng.uniform(*gap) * FPS))
            bounds.append(n + g // 2)              # true boundary: the middle of the gap
            mouths.append(np.repeat(mouths[-1][-1:], g, axis=0))
            lms.append(np.repeat(lms[-1][-1:], g, axis=0))
            n += g
        mouths.append(c["mouths"])
        lms.append(c["lms"])
        truths.append(c["truth"])
        n += len(c["mouths"])
    return dict(mouths=np.concatenate(mouths), lms=np.concatenate(lms), truth=" ".join(truths),
                bounds=bounds, aspect=clips[0]["aspect"], parts=len(truths))


# --- decoding -----------------------------------------------------------------------
class Timed:
    def __init__(self, reader):
        self.reader, self.calls = reader, []

    def __call__(self, mouths):
        t0 = time.perf_counter()
        h = self.reader.transcribe_mouths(mouths)
        self.calls.append(time.perf_counter() - t0)
        return h


def simulate_after(results, t_end: float, start_after: float = longform.LONG_MIN_S) -> float:
    """Seconds of lip reading left after release, given each chunk's read time and when it
    became readable (its padded end), with one background reader starting at start_after."""
    free = start_after
    for r in results:
        if r.chunk.hi >= int(round(t_end * FPS)):     # the tail: closed only on release
            free = max(free, t_end)
        ready = r.chunk.hi / FPS
        free = max(free, ready) + (r.decode_s if r.hyps else 0.0)
    return max(0.0, free - t_end)


def wer_of(ref, hyp):
    e, n = word_errors(ref, hyp)
    return e, n


def run(args):
    from lippy.vsr import LipReader

    clips = load_clips(args.recordings, args.cache)
    print(f"{len(clips)} labelled clips, {sum(len(c['mouths']) for c in clips) / FPS:.0f} s in all", file=sys.stderr)
    reader = LipReader(device=args.device)
    reader.transcribe_mouths(clips[0]["mouths"])     # warm-up
    rng = random.Random(args.seed)
    rows = []
    for target in TARGETS:
        for k in range(args.per_bucket):
            L = build_long(clips, target, rng, (args.gap_min, args.gap_max))
            dur = len(L["mouths"]) / FPS
            frames = to_frames(L["mouths"], L["lms"], L["aspect"])
            t0 = time.perf_counter()
            single = reader.transcribe_mouths(L["mouths"])
            single_s = time.perf_counter() - t0
            timed = Timed(reader)
            ld = longform.LongDictation(list(frames), timed, compact=False)
            results = ld.finish()
            chunked = longform.combine(ld.chunk_hyps(results))
            after = simulate_after(results, dur)
            # oracle: cut at the true boundaries
            cuts = [0] + L["bounds"] + [len(frames)]
            pad = int(round(longform.PAD_S * FPS))
            orc = []
            for a, b in zip(cuts, cuts[1:]):
                m = longform.chunk_mouths(frames[max(0, a - pad):min(len(frames), b + pad)])
                orc.append(reader.transcribe_mouths(m))
            oracle = longform.combine(orc)
            row = dict(target=target, dur=dur, parts=L["parts"], truth=L["truth"],
                       single=single[0].text if single else "", single_s=single_s,
                       chunked=chunked[0].text if chunked else "", n_chunks=len(results),
                       forced=sum(r.chunk.forced for r in results),
                       skipped=sum(1 for r in results if r.skipped),
                       chunk_s=[round((r.chunk.end - r.chunk.start) / FPS, 1) for r in results],
                       read_total_s=sum(r.decode_s for r in results), after_s=after,
                       last_read_s=results[-1].decode_s if results else 0.0,
                       oracle=oracle[0].text if oracle else "",
                       chunks=[[h.text for h in (r.hyps or [])[:5]] for r in results],
                       single_hyps=single, chunked_hyps=chunked)
            for key in ("single", "chunked", "oracle"):
                row[key + "_err"], row["ref_n"] = wer_of(L["truth"], row[key])
            rows.append(row)
            print(f"{target:4.0f}s #{k}: {dur:5.1f}s {L['parts']:2d} parts {len(results):2d} chunks "
                  f"(forced {row['forced']}, skipped {row['skipped']}) WER single "
                  f"{row['single_err'] / row['ref_n']:.2f} chunked {row['chunked_err'] / row['ref_n']:.2f} "
                  f"oracle {row['oracle_err'] / row['ref_n']:.2f} | single {single_s:.2f}s, "
                  f"after-release {after:.2f}s", file=sys.stderr)
    return reader, clips, rows


def table(rows):
    print("\nRaw lip-model WER (top-1, no Claude), pooled over clips in each bucket")
    print(f"{'target':>6s} {'n':>3s} {'dur':>6s} {'words':>6s} {'single':>7s} {'chunked':>8s} {'oracle':>7s} "
          f"{'chunks':>7s} {'single_s':>9s} {'after_s':>8s} {'after_p90':>9s}")
    for target in TARGETS + (None,):
        rs = [r for r in rows if target is None or r["target"] == target]
        if not rs:
            continue
        n = sum(r["ref_n"] for r in rs)
        f = lambda k: sum(r[k + "_err"] for r in rs) / n  # noqa: E731
        after = [r["after_s"] for r in rs]
        print(f"{'all' if target is None else f'{target:.0f}s':>6s} {len(rs):3d} "
              f"{statistics.mean(r['dur'] for r in rs):6.1f} {n:6d} {f('single'):7.3f} {f('chunked'):8.3f} "
              f"{f('oracle'):7.3f} {statistics.mean(r['n_chunks'] for r in rs):7.1f} "
              f"{statistics.median(r['single_s'] for r in rs):9.2f} {statistics.median(after):8.2f} "
              f"{sorted(after)[int(0.9 * (len(after) - 1))]:9.2f}")


# --- short clips through the app's routing --------------------------------------------
def short_check(reader, clips) -> bool:
    """Every dev clip through SilentApp._read_lips (what _process calls) vs the old direct call."""
    import argparse as ap
    import types
    from lippy.types import Utterance

    class FakePill:
        def __getattr__(self, name):
            return lambda *a, **k: None

    sys.modules["lippy.pill"] = types.SimpleNamespace(Pill=FakePill)
    from lippy import app as app_mod
    a = app_mod.SilentApp(ap.Namespace(level="light", no_wake=True, auto_paste=False, save=False,
                                       device="cpu", beam=10, stage_port=0))
    a._log = lambda m: None
    a.reader = reader
    same = 0
    for c in clips:
        frames = to_frames(c["mouths"], c["lms"], c["aspect"], t0=1000.0)
        base = reader.transcribe_frames(frames)
        utt = Utterance(frames=list(frames), started_at=1000.0, trigger="key")
        a._start_long(utt)            # as _begin does; a.utt is not utt, so it stops at once
        dur = frames[-1].t - frames[0].t
        got = a._read_lips(utt, utt.frames, dur)
        ok = [(h.text, h.score) for h in got] == [(h.text, h.score) for h in base] and a.last_chunks == 0
        same += ok
        if not ok:
            print(f"  DIFF {c['name']} ({dur:.1f}s)", file=sys.stderr)
    print(f"\nshort clips through the app's routing: n-best identical (texts and scores) on {same}/{len(clips)}; "
          f"longest clip {max(len(c['mouths']) for c in clips) / FPS:.1f} s")
    return same == len(clips)


# --- real-time replay: capture pacing under load + latency after release ------------------
def realtime(reader, clips, n: int, seed: int) -> None:
    """Feed a long clip at 25 fps from a 'camera' thread that also runs FaceMesh + the mouth crop
    on real video frames (the live per-frame cost), with LongDictation reading in the background.
    Reports how many frames the camera thread would have dropped (processing ran past its 40 ms
    slot) with and without the background reader, and the lip reading left after release."""
    from lippy.capture import FaceTracker, MouthCropper
    from lippy.vsr import read_video

    bgrs = read_video(clips[0]["mp4"])
    rng = random.Random(seed + 1)
    for k in range(n):
        L = build_long(clips, 45.0 if k % 2 == 0 else 60.0, rng)
        frames = to_frames(L["mouths"], L["lms"], L["aspect"])
        for background in (False, True):
            tracker, cropper = FaceTracker(), MouthCropper()
            lst: list[Frame] = []
            timed = Timed(reader)
            alive = [True]
            ld = longform.LongDictation(lst, timed, alive=lambda: alive[0]) if background else None
            if ld:
                ld.start()
            late, period, t_start = 0, 1.0 / FPS, time.perf_counter()
            work = []
            for i, f in enumerate(frames):
                slot = t_start + i * period
                now = time.perf_counter()
                if now < slot:
                    time.sleep(slot - now)
                w0 = time.perf_counter()
                b = bgrs[i % len(bgrs)]
                cropper(b, tracker(b))                      # the camera thread's own work
                lst.append(Frame(t=f.t, bgr=f.bgr, landmarks=f.landmarks, mouth=f.mouth))
                done = time.perf_counter()
                work.append(done - w0)
                if done > slot + period:                    # missed its slot: a dropped frame live
                    late += 1
            tracker.close()
            after = None
            if ld:
                alive[0] = False
                t0 = time.perf_counter()
                res = ld.finish()
                after = time.perf_counter() - t0
                bg = sum(r.background for r in res)
            print(f"realtime {len(frames) / FPS:5.1f}s {'with' if background else 'without'} background reader: "
                  f"{late} of {len(frames)} frames over their 40 ms slot, per-frame work median "
                  f"{statistics.median(work) * 1000:.1f} ms p99 {np.percentile(work, 99) * 1000:.1f} ms"
                  + (f"; {len(res)} chunks, {bg} read while mouthing, after release {after:.2f}s; "
                     f"read times {[round(r.decode_s, 2) for r in res if r.hyps]}" if background else ""))


# --- Claude end to end ---------------------------------------------------------------------
def claude(rows) -> None:
    from lippy import cleanup
    from lippy.types import AppContext, Style
    ctx = AppContext(app_name="Notes", bundle_id="com.apple.Notes", style=Style.DOC)
    print("\nClaude cleanup end to end (style doc, light)")
    tot = {"single": [0, 0], "chunked": [0, 0]}
    for r in rows:
        for mode in ("single", "chunked"):
            hyps = r.get(mode + "_hyps")
            res = cleanup.clean(hyps, ctx)
            e, n = word_errors(r["truth"], res.text)
            tot[mode][0] += e
            tot[mode][1] += n
            r[mode + "_claude"] = res.text
            print(f"  {r['dur']:5.1f}s {mode:8s} WER {e / n:.2f} in {res.usage.get('input_tokens')} "
                  f"cache_read {res.usage.get('cache_read_input_tokens')} {res.timing.get('claude_s')}s "
                  f"{res.notes!r}")
    for mode, (e, n) in tot.items():
        print(f"  {mode:8s} pooled WER after Claude {e / n:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", type=Path, default=ROOT / "recordings")
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "lippy-long-crops")
    ap.add_argument("--device", default=config.VSR_DEVICE)
    ap.add_argument("--per-bucket", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gap-min", type=float, default=0.3, help="still gap between clips, seconds")
    ap.add_argument("--gap-max", type=float, default=0.6)
    ap.add_argument("--short-check", action="store_true")
    ap.add_argument("--realtime", type=int, default=0, help="real-time replays to run")
    ap.add_argument("--claude", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    reader, clips, rows = run(args)
    table(rows)
    if args.short_check:
        short_check(reader, clips)
    if args.realtime:
        realtime(reader, clips, args.realtime, args.seed)
    if args.claude:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            print("\nClaude part skipped: ANTHROPIC_API_KEY is not set in the environment")
        else:
            claude(rows)
    if args.json:
        args.json.write_text(json.dumps([{k: v for k, v in r.items() if not k.endswith("_hyps")} for r in rows],
                                        indent=1))


if __name__ == "__main__":
    main()
