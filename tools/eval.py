"""Measure word error rate: raw lip-reading top-1 vs phrase snap vs Claude cleanup, per model.

    .venv/bin/python tools/eval.py                       # all clips, all config.EVAL_MODELS
    .venv/bin/python tools/eval.py --models claude-opus-5-5 --clips 'run_*'
    .venv/bin/python tools/eval.py --no-claude           # lip model + snap only (free)
    .venv/bin/python tools/eval.py --timing --beam 15 --device mps   # decode speed only
    .venv/bin/python tools/eval.py --csv results.csv
    .venv/bin/python tools/eval.py --models claude-opus-5-5 route   # "route" = Opus with smart routing
    .venv/bin/python tools/eval.py --judge               # Jev fast judge vs Claude vs cascade + threshold sweeps
                                                         # (turns Jev on; needs requirements-extras.txt)
    .venv/bin/python tools/eval.py --org tanda --airpods # the hackathon setup: Tanda profile + 5 subvox phrases

The phrase set, persona and dictionary are the app's: data/phrases.yaml + the org profile
(LIPPY_ORG / --org), + the 5 subvox phrases with --airpods / LIPPY_AIRPODS=1, + data/demo_phrases.yaml
with --demo / LIPPY_DEMO=1.

Clips: recordings/<name>.mp4 + recordings/<name>.json {"truth", "condition", "phrase_id"[, "speaker"]}.
Lip-model output is cached in .eval_cache/<name>.json keyed by file mtime + beam size, so
re-runs only cost Claude calls. --judge also caches Jev and Claude results in .eval_cache/judge/
keyed by a hash of the inputs (clip, model, guesses, candidates), so its re-runs are free.

Mouth-crop test set (the "Help improve Lippy" clips, lippy/contrib.py):

    .venv/bin/python tools/eval.py --dataset ~/lippy-testset --no-claude    # dir of speakers (tools/import_clips.py)
    .venv/bin/python tools/eval.py --contrib --no-claude                    # your own clips on this Mac
    .venv/bin/python tools/eval.py --dataset ~/lippy-testset --speakers spk-3f9a1c2e --conditions silent_natural

Reports corpus WER and exact match per condition, per speaker and per speaker x condition, pooled
over everyone and as the mean of per-speaker WERs, for raw (top guess), snap, oracle (the best of
the n-best list: what a perfect re-ranker could reach) and each Claude model.

Calibration leakage. cleanup.py shows Claude "calibration examples" (guesses -> what was really
said) from config.CALIBRATION_FILE, plus learned corrections from memory.json. If a scored
sentence's truth is among them, Claude is handed the answer. --calibration picks the source:
  app    the app's own files (the default for recordings/; what you get in daily use, but only
         honest if calibrate_phrases.py was run on *other* clips)
  none   no calibration examples and no learned corrections (the default for --dataset / --contrib)
  split  per speaker: a fixed share (--calib-frac) of that speaker's *sentences*, all three
         conditions together, becomes their calibration examples and is not scored; only the other
         sentences are scored. Splitting by sentence id means a scored sentence's text never
         appears in its speaker's calibration block (asserted). Learned corrections are off.
The split is deterministic (hash of speaker id + sentence id), so runs are comparable.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lippy import config  # noqa: E402
from lippy import contrib  # noqa: E402
from lippy.snap import normalize, snap  # noqa: E402
from lippy.types import AppContext, Hypothesis, Style  # noqa: E402

CACHE_DIR = ROOT / ".eval_cache"
CONDITIONS = ["loud", "silent_exag", "silent_natural"]
EVAL_CTX = AppContext(app_name="Terminal", bundle_id="com.apple.Terminal", style=Style.PROMPT)


# --- WER ------------------------------------------------------------------------
def word_errors(ref: str, hyp: str) -> tuple[int, int]:
    """(edit distance in words, number of reference words), after normalising both."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1], len(r)


def wer(ref: str, hyp: str) -> float:
    e, n = word_errors(ref, hyp)
    return e / n if n else float(e > 0)


# --- lip-reading with cache -----------------------------------------------------
class _Reader:
    """Creates the LipReader lazily (heavy import, model load) only on a cache miss."""

    def __init__(self, beam: int, device: str):
        self.beam, self.device, self._r = beam, device, None

    def get(self):
        if self._r is None:
            from lippy.vsr import LipReader  # written by builder A; imported lazily
            print(f"loading lip-reading model (device={self.device}, beam={self.beam}) ...", file=sys.stderr)
            self._r = LipReader(device=self.device, beam_size=self.beam)
        return self._r


def _cache_name(clip: Path) -> str:
    """recordings/<name>.mp4 -> <name> (unchanged); <speaker>/clips/<stem>.npz -> crops__<speaker>__<stem>."""
    if clip.suffix == ".npz":
        return f"crops__{clip.parent.parent.name}__{clip.stem}"
    return clip.stem


def _decode(clip: Path, reader: _Reader) -> list[Hypothesis]:
    if clip.suffix == ".npz":
        mouths, _ = contrib.load_clip(clip)
        return reader.get().transcribe_mouths(mouths, nbest=config.VSR_NBEST)
    return reader.get().transcribe_file(clip, nbest=config.VSR_NBEST)


LAST_TIMING: dict[str, float] = {}   # LipReader.last_timing of the latest get_hyps (encode_s, beam_s, ...)


def get_hyps(clip: Path, reader: _Reader, use_cache: bool = True) -> tuple[list[Hypothesis], float, bool]:
    """(hypotheses, decode seconds, from_cache). clip: an .mp4 recording or a .npz of mouth crops."""
    CACHE_DIR.mkdir(exist_ok=True)
    cache = CACHE_DIR / f"{_cache_name(clip)}.b{reader.beam}.json"   # one file per beam (beam sweeps)
    legacy = CACHE_DIR / f"{_cache_name(clip)}.json"                  # older single-file cache
    mtime = clip.stat().st_mtime
    for path in (cache, legacy):
        if not (use_cache and path.exists()):
            continue
        try:
            d = json.loads(path.read_text())
            if d.get("mtime") == mtime and d.get("beam") == reader.beam:
                LAST_TIMING.clear()
                LAST_TIMING.update(d.get("timing") or {})
                return [Hypothesis(t, s) for t, s in d["hyps"]], float(d.get("decode_s", 0.0)), True
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
    t0 = time.monotonic()
    r = reader.get()
    hyps = _decode(clip, reader)
    dt = time.monotonic() - t0
    timing = {k: round(float(v), 4) for k, v in (getattr(r, "last_timing", None) or {}).items()}
    LAST_TIMING.clear()
    LAST_TIMING.update(timing)
    cache.write_text(json.dumps({"mtime": mtime, "beam": reader.beam, "device": reader.device,
                                 "decode_s": dt, "timing": timing,
                                 "hyps": [[h.text, h.score] for h in hyps]}, indent=1))
    return hyps, dt, False


def find_clips(pattern: str) -> list[tuple[Path, dict]]:
    out = []
    pat = pattern if pattern.endswith((".mp4", "*")) else pattern + ".mp4"
    for mp4 in sorted(config.RECORDINGS_DIR.glob(pat)):
        if mp4.suffix != ".mp4":
            continue
        side = mp4.with_suffix(".json")
        if not side.exists():
            print(f"skip {mp4.name}: no sidecar .json", file=sys.stderr)
            continue
        try:
            meta = json.loads(side.read_text())
        except json.JSONDecodeError as e:
            print(f"skip {mp4.name}: bad sidecar ({e})", file=sys.stderr)
            continue
        if not meta.get("truth"):
            print(f"skip {mp4.name}: sidecar has no truth", file=sys.stderr)
            continue
        out.append((mp4, meta))
    return out


def find_crop_clips(root: Path, pattern: str = "*", speakers=None, conditions=None) -> list[tuple[Path, dict]]:
    """Mouth-crop clips under a dataset dir (dir of speakers), one speaker dir, or a clips dir.
    meta matches the recordings sidecar ("truth", "condition", "phrase_id") plus "speaker", "sentence_id"."""
    import fnmatch
    pat = pattern[:-4] if pattern.endswith((".mp4", ".npz")) else pattern
    out = []
    for npz, label in contrib.iter_clips(Path(root)):
        if speakers and label["speaker_id"] not in speakers:
            continue
        if conditions and label["condition"] not in conditions:
            continue
        if not fnmatch.fnmatch(npz.stem, pat or "*"):
            continue
        out.append((npz, {"truth": contrib.normalize_text(label["text"]), "condition": label["condition"],
                          "phrase_id": None, "speaker": label["speaker_id"], "sentence_id": label["sentence_id"],
                          "frames": label["frames"], "fps": label.get("fps", config.FPS)}))
    return out


def speaker_of(meta: dict) -> str:
    return str(meta.get("speaker") or "local")


def sentence_of(clip: Path, meta: dict) -> str:
    """Sentence identity for the calibration split: the label's sentence id, else the phrase id, else
    the truth text (recordings/ clips of the same sentence in different conditions share it)."""
    return str(meta.get("sentence_id") or meta.get("phrase_id") or normalize(meta.get("truth", "")))


def in_calib_split(speaker: str, sentence: str, frac: float) -> bool:
    import hashlib
    h = int(hashlib.sha256(f"{speaker}\0{sentence}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def split_calibration(clips, frac: float):
    """(scored clips, {speaker: [calibration clips]}). Split by (speaker, sentence) so every
    condition of a sentence lands on the same side; a speaker's own calibration sentences are never
    scored, and other speakers' clips never become their calibration."""
    scored, calib = [], defaultdict(list)
    for clip, meta in clips:
        spk = speaker_of(meta)
        if in_calib_split(spk, sentence_of(clip, meta), frac):
            calib[spk].append((clip, meta))
        else:
            scored.append((clip, meta))
    for spk, cs in calib.items():
        leaked = {normalize(m["truth"]) for _, m in cs} & {normalize(m["truth"]) for _, m in scored if speaker_of(m) == spk}
        assert not leaked, f"calibration leak for {spk}: {sorted(leaked)}"
    return scored, dict(calib)


class CalibrationScope:
    """Points cleanup's calibration examples (config.CALIBRATION_FILE) and learned corrections
    (LIPPY_MEMORY_FILE) at the right source for the speaker being scored. mode: app | none | split."""

    def __init__(self, mode: str, calib_clips: dict | None = None, reader: "_Reader | None" = None, nbest: int = 5):
        import tempfile
        self.mode, self.calib_clips, self.reader, self.nbest = mode, calib_clips or {}, reader, nbest
        self._tmp = Path(tempfile.mkdtemp(prefix="lippy-eval-calib-"))
        self._orig = (config.CALIBRATION_FILE, os.environ.get("LIPPY_MEMORY_FILE"))
        self.current: str | None = None
        if mode != "app":
            os.environ["LIPPY_MEMORY_FILE"] = str(self._tmp / "no-memory.json")   # learned corrections off
            config.CALIBRATION_FILE = self._tmp / "none.jsonl"                     # does not exist: no examples

    def examples(self, speaker: str) -> list[dict]:
        out = []
        for clip, meta in self.calib_clips.get(speaker, []):
            hyps, _, _ = get_hyps(clip, self.reader)
            texts = [h.text for h in hyps[: self.nbest] if h.text.strip()]
            if texts:
                out.append({"hyps": texts, "truth": meta["truth"]})
        return out

    def use(self, speaker: str) -> None:
        if self.mode != "split" or speaker == self.current:
            return
        self.current = speaker
        f = self._tmp / f"{speaker}.jsonl"
        if not f.exists():
            f.write_text("".join(json.dumps(e) + "\n" for e in self.examples(speaker)))
        config.CALIBRATION_FILE = f

    def signature(self) -> str:
        """For judge-mode cache keys ("" in app mode, so existing caches stay valid)."""
        if self.mode == "app":
            return ""
        if self.mode == "none":
            return "none"
        p = Path(config.CALIBRATION_FILE)
        return "split:" + (p.read_text() if p.exists() else "")

    def close(self) -> None:
        import shutil
        config.CALIBRATION_FILE = self._orig[0]
        if self._orig[1] is None:
            os.environ.pop("LIPPY_MEMORY_FILE", None)
        else:
            os.environ["LIPPY_MEMORY_FILE"] = self._orig[1]
        shutil.rmtree(self._tmp, ignore_errors=True)


# --- modes -----------------------------------------------------------------------
def run_timing(clips, reader: _Reader) -> None:
    print(f"decode timing: beam={reader.beam} device={reader.device}")
    reader.get()  # load outside the timed region
    times, enc, beam = [], [], []
    for mp4, _ in clips:
        _, dt, _ = get_hyps(mp4, reader, use_cache=False)
        dur = _video_seconds(mp4)
        times.append(dt)
        enc.append(LAST_TIMING.get("encode_s", 0.0))
        beam.append(LAST_TIMING.get("beam_s", 0.0))
        extra = f"  video {dur:.1f}s  rtf {dt / dur:.2f}" if dur else ""
        print(f"  {mp4.name:40s} {dt:6.2f}s  (encode {enc[-1]:.2f}s, beam {beam[-1]:.2f}s){extra}")
    if times:
        n = len(times)
        print(f"mean {sum(times) / n:.2f}s  max {max(times):.2f}s  over {n} clips "
              f"(lip model only: encode {sum(enc) / n:.2f}s + beam {sum(beam) / n:.2f}s; "
              f"the rest is face tracking, which the app does live)")


def _video_seconds(mp4: Path) -> float | None:
    if mp4.suffix == ".npz":
        try:
            mouths, fps = contrib.load_clip(mp4)
            return len(mouths) / fps if fps else None
        except Exception:
            return None
    try:
        import cv2
        cap = cv2.VideoCapture(str(mp4))
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return n / fps if fps else None
    except Exception:
        return None


def run_eval(clips, reader: _Reader, models: list[str], use_claude: bool, csv_path: str | None,
             calib: "CalibrationScope | None" = None) -> dict:
    """Score every clip; print per-clip lines and the summary tables. Returns the aggregate (see aggregate())."""
    clean = None
    if use_claude:
        from lippy.cleanup import clean

    columns = ["raw", "snap", "oracle"] + (models if use_claude else [])
    rows = []
    calls: dict[str, list[dict]] = defaultdict(list)   # column -> per-call {ttft, total, usage, model}
    exact: dict[str, int] = defaultdict(int)            # column -> clips with WER 0

    for mp4, meta in clips:
        truth, cond, spk = meta["truth"], meta.get("condition", "unknown"), speaker_of(meta)
        hyps, dt, cached = get_hyps(mp4, reader)
        raw = hyps[0].text if hyps else ""
        m = snap(hyps)
        orc = oracle_text(truth, [h.text for h in hyps])
        outputs: dict[str, tuple[str, float, str]] = {
            "raw": (raw, dt, ""),
            "snap": (m.text if m else raw, 0.0, m.phrase_id if m else ""),
            "oracle": (orc, 0.0, f"best of {len(hyps)}"),
        }
        who = f"  {spk}" if spk != "local" else ""
        print(f"\n{mp4.name}{who}  [{cond}]  truth: {truth}")
        print(f"  {'raw':18s} {wer(truth, raw):5.2f}  {raw!r}  (decode {dt:.1f}s{', cached' if cached else ''})")
        print(f"  {'snap':18s} {wer(truth, outputs['snap'][0]):5.2f}  {outputs['snap'][0]!r}"
              + (f"  [{m.phrase_id} {m.score:.0f}]" if m else "  [no snap]"))
        print(f"  {'oracle':18s} {wer(truth, orc):5.2f}  {orc!r}  (best of {len(hyps)} guesses)")
        if use_claude:
            if calib is not None:
                calib.use(spk)
            for model in models:
                if model == "route":   # the app's default model with smart routing forced on
                    r = clean(hyps, EVAL_CTX, model=config.CLAUDE_MODEL, route=True)
                else:
                    r = clean(hyps, EVAL_CTX, model=model, route=False)
                outputs[model] = (r.text, r.latency_s, f"conf={r.confidence:.2f} model={r.model} {r.notes}")
                calls[model].append({"ttft": r.timing.get("ttft_s"), "total": r.timing.get("claude_s"),
                                     "usage": r.usage, "model": r.model})
                u = r.usage
                print(f"  {model:18s} {wer(truth, r.text):5.2f}  {r.text!r}  ({r.latency_s:.1f}s, "
                      f"ttft {r.timing.get('ttft_s', 0):.2f}s, cache r/w {u.get('cache_read_input_tokens', 0)}/"
                      f"{u.get('cache_creation_input_tokens', 0)}, conf {r.confidence:.2f}"
                      f"{', ' + r.matched_phrase if r.matched_phrase else ''}"
                      f"{', ' + r.model if model == 'route' else ''})"
                      + (f"  notes: {r.notes}" if r.notes and not r.text else ""))

        for col in columns:
            text, secs, extra = outputs[col]
            e, n = word_errors(truth, text)
            exact[col] += int(e == 0)
            rows.append({"clip": mp4.name, "speaker": spk, "condition": cond, "truth": truth, "column": col,
                         "output": text, "wer": round(e / n, 4) if n else "", "exact": int(e == 0),
                         "seconds": round(secs, 3), "extra": extra})

    agg = aggregate(rows)
    _print_summary(agg, columns)
    print(f"\n=== exact match (WER 0), out of {len(clips)} clips ===")
    for col in columns:
        print(f"  {col:20s} {exact[col]}")
    if calls:
        print("\n=== Claude calls: mean TTFT / total, prompt-cache tokens ===")
        for col, cs in calls.items():
            tt = [c["ttft"] for c in cs if c["ttft"] is not None]
            tot = [c["total"] for c in cs if c["total"] is not None]
            reads = [c["usage"].get("cache_read_input_tokens", 0) for c in cs]
            writes = [c["usage"].get("cache_creation_input_tokens", 0) for c in cs]
            hits = sum(1 for x in reads if x > 0)
            models_used = defaultdict(int)
            for c in cs:
                models_used[c["model"]] += 1
            print(f"  {col:20s} ttft {(sum(tt) / len(tt)) if tt else 0:.2f}s  total {(sum(tot) / len(tot)) if tot else 0:.2f}s  "
                  f"cache hits {hits}/{len(cs)}  read {sum(reads)}  write {sum(writes)}  models {dict(models_used)}")
    if csv_path:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["clip"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {csv_path}")
    return agg


# --- aggregation (pure; tested with fake hypotheses) -----------------------------
ALL = "ALL"


def aggregate(rows: list[dict]) -> dict:
    """rows: {"speaker", "condition", "column", "truth", "output"[, "seconds"]} ->
    {(speaker, condition, column): [word errors, ref words, clips, exact matches, seconds]}
    with ALL standing for "every speaker" / "every condition" (corpus-level, i.e. pooled)."""
    acc: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0, 0, 0, 0, 0.0])
    for r in rows:
        e, n = word_errors(r["truth"], r["output"])
        spk, cond, col = r.get("speaker") or "local", r.get("condition") or "unknown", r["column"]
        for key in ((spk, cond, col), (spk, ALL, col), (ALL, cond, col), (ALL, ALL, col)):
            a = acc[key]
            a[0] += e; a[1] += n; a[2] += 1; a[3] += int(e == 0); a[4] += float(r.get("seconds") or 0.0)
    return dict(acc)


def agg_wer(agg: dict, speaker: str, condition: str, column: str) -> float | None:
    a = agg.get((speaker, condition, column))
    return a[0] / a[1] if a and a[1] else None


def agg_exact(agg: dict, speaker: str, condition: str, column: str) -> float | None:
    a = agg.get((speaker, condition, column))
    return a[3] / a[2] if a and a[2] else None


def speakers_in(agg: dict) -> list[str]:
    return sorted({k[0] for k in agg} - {ALL})


def conditions_in(agg: dict) -> list[str]:
    present = {k[1] for k in agg} - {ALL}
    return [c for c in CONDITIONS if c in present] + sorted(present - set(CONDITIONS))


def macro_wer(agg: dict, condition: str, column: str) -> float | None:
    """Mean of per-speaker WERs (each speaker counts once, however many clips they gave)."""
    return _mean(agg_wer(agg, s, condition, column) for s in speakers_in(agg))


def _print_summary(agg, columns) -> None:
    if not agg:
        return
    conds = conditions_in(agg) + [ALL]
    spks = speakers_in(agg)
    width = max(12, *(len(c) for c in columns))
    head = " ".join(f"{c:>{width}s}" for c in columns)

    def table(title, keys, cell):
        print(f"\n=== {title} ===")
        print(f"{'':16s} {'n':>4s} " + head)
        for label, spk, cond in keys:
            a = agg.get((spk, cond, columns[0]))
            if not a or not a[2]:
                continue
            print(f"{label:16s} {int(a[2]):>4d} " + " ".join(f"{_f(cell(spk, cond, col)):>{width}s}" for col in columns))

    table("WER by condition (corpus-level: word edits / reference words, all speakers pooled)",
          [(c, ALL, c) for c in conds], lambda s, c, col: agg_wer(agg, s, c, col))
    table("exact match by condition (share of clips with no word errors)",
          [(c, ALL, c) for c in conds], lambda s, c, col: agg_exact(agg, s, c, col))
    if len(spks) > 1 or spks != ["local"]:
        table("WER by speaker (all conditions)", [(s, s, ALL) for s in spks] + [("ALL (pooled)", ALL, ALL)],
              lambda s, c, col: agg_wer(agg, s, c, col))
        print(f"{'mean of speakers':16s} {len(spks):>4d} "
              + " ".join(f"{_f(macro_wer(agg, ALL, col)):>{width}s}" for col in columns))
        table("exact match by speaker (all conditions)", [(s, s, ALL) for s in spks] + [("ALL (pooled)", ALL, ALL)],
              lambda s, c, col: agg_exact(agg, s, c, col))
        for col in columns:
            if col == "snap":
                continue
            cw = max(10, *(len(c) for c in conds))
            print(f"\n=== {col}: WER by speaker x condition ===")
            print(f"{'':16s} " + " ".join(f"{c:>{cw}s}" for c in conds))
            for s in spks + [ALL]:
                print(f"{('ALL (pooled)' if s == ALL else s):16s} "
                      + " ".join(f"{_f(agg_wer(agg, s, c, col)):>{cw}s}" for c in conds))
            print(f"{'mean of speakers':16s} " + " ".join(f"{_f(macro_wer(agg, c, col)):>{cw}s}" for c in conds))
    print("  (oracle = the best of the n-best guesses: the ceiling for any re-ranker or cleanup that only picks)")
    print("\n=== seconds per call (mean, all clips) ===")
    for col in columns:
        a = agg.get((ALL, ALL, col))
        if a and a[2] and col != "oracle":
            label = "lip decode" if col == "raw" else col
            print(f"  {label:20s} {a[4] / a[2]:6.2f}s")


# --- --judge: Jev fast judge vs Claude vs the fusion cascade ---------------------
JUDGE_CACHE_DIR = CACHE_DIR / "judge"
SWEEP_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]   # 0.50 ... 0.95
VERIFY_PRECISION = 0.95   # "all / nearly all" Claude outputs above the threshold are right
JUDGE_COLUMNS = ["raw", "oracle", "jev", "claude", "cascade"]


def oracle_text(truth: str, candidates: list[str]) -> str:
    """The candidate with the lowest WER against truth (first one wins ties); "" if none."""
    best, best_w = "", None
    for c in candidates:
        w = wer(truth, c)
        if best_w is None or w < best_w:
            best, best_w = c, w
    return best


def jev_text(rec: dict) -> str:
    """What Jev's pick means as output: its candidate, or the top guess on none / failure."""
    if rec.get("jev_ok") and rec.get("jev_choice") != "none" and rec.get("jev_text"):
        return rec["jev_text"]
    return rec.get("raw", "")


def jev_fast(rec: dict, threshold: float) -> bool:
    """Would fusion paste Jev's pick and skip Claude?"""
    return bool(rec.get("jev_ok") and rec.get("jev_choice") != "none" and rec.get("jev_text")
                and (rec.get("jev_conf") or 0.0) >= threshold)


def cascade(rec: dict, threshold: float) -> tuple[str, float, bool]:
    """(text, latency, took fast path) for what fusion would output at this JEV_ACCEPT.
    Jev and Claude run in parallel, so a Claude answer costs max(jev, claude)."""
    jl = rec.get("jev_lat") or 0.0
    if jev_fast(rec, threshold):
        return rec["jev_text"], jl, True
    text = rec.get("claude_text") or ""
    if not text and rec.get("jev_ok") and rec.get("jev_choice") != "none" and rec.get("jev_text"):
        text = rec["jev_text"]   # fusion: Claude failed -> offer Jev's less confident pick
    return text, max(jl, rec.get("claude_lat") or 0.0), False


def corpus_wer(pairs) -> float | None:
    """Corpus-level WER over (truth, hyp) pairs: total word edits / total reference words."""
    e = n = 0
    for truth, hyp in pairs:
        de, dn = word_errors(truth, hyp)
        e += de; n += dn
    return e / n if n else None


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def judge_summary(records: list[dict], threshold: float) -> dict[str, dict]:
    """condition (and "ALL") -> n, WER per column, mean latencies, Jev none / fast-path rates."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[r.get("condition", "unknown")].append(r)
        groups["ALL"].append(r)
    out = {}
    for cond, rs in groups.items():
        cas = [cascade(r, threshold) for r in rs]
        out[cond] = {
            "n": len(rs),
            "wer": {
                "raw": corpus_wer((r["truth"], r.get("raw", "")) for r in rs),
                "oracle": corpus_wer((r["truth"], r.get("oracle", "")) for r in rs),
                "jev": corpus_wer((r["truth"], jev_text(r)) for r in rs),
                "claude": corpus_wer((r["truth"], r.get("claude_text") or "") for r in rs),
                "cascade": corpus_wer((r["truth"], c[0]) for r, c in zip(rs, cas)),
            },
            "lat": {
                "jev": _mean(r.get("jev_lat") for r in rs),
                "claude": _mean(r.get("claude_lat") for r in rs),
                "cascade": _mean(c[1] for c in cas),
            },
            "jev_none_rate": sum(1 for r in rs if not r.get("jev_ok") or r.get("jev_choice") == "none") / len(rs),
            "jev_conf": _mean(r.get("jev_conf") for r in rs if r.get("jev_ok")),
            "fast_rate": sum(1 for c in cas if c[2]) / len(rs),
        }
    return out


def accept_sweep(records: list[dict], thresholds=SWEEP_THRESHOLDS) -> list[dict]:
    """Per JEV_ACCEPT: fast-path share, WER of Jev vs Claude on the fast-path clips, cascade WER/latency."""
    rows = []
    for t in thresholds:
        fast = [r for r in records if jev_fast(r, t)]
        cas = [cascade(r, t) for r in records]
        rows.append({
            "threshold": t,
            "n_fast": len(fast),
            "fast_rate": len(fast) / len(records) if records else 0.0,
            "fast_wer": corpus_wer((r["truth"], r["jev_text"]) for r in fast),
            "fast_claude_wer": corpus_wer((r["truth"], r.get("claude_text") or "") for r in fast),
            "cascade_wer": corpus_wer((r["truth"], c[0]) for r, c in zip(records, cas)),
            "cascade_lat": _mean(c[1] for c in cas),
        })
    return rows


def recommend_accept(rows: list[dict]) -> float | None:
    """Lowest threshold whose fast-path clips are no worse with Jev than with Claude."""
    for row in sorted(rows, key=lambda r: r["threshold"]):
        if row["n_fast"] and row["fast_wer"] is not None and row["fast_claude_wer"] is not None \
                and row["fast_wer"] <= row["fast_claude_wer"] + 1e-9:
            return row["threshold"]
    return None


def _verified(records: list[dict]) -> list[tuple[float, bool]]:
    """(Jev verify probability, Claude exactly right) for clips where Claude answered and Jev scored it."""
    return [(r["verify_p"], wer(r["truth"], r["claude_text"]) == 0)
            for r in records if r.get("claude_text") and r.get("verify_p") is not None]


def verify_separation(records: list[dict]) -> dict:
    """Does Jev's verify probability separate right (WER 0) from wrong Claude outputs?
    auc = P(p_right > p_wrong) over all right/wrong pairs (ties count half); None if one side is empty."""
    pts = _verified(records)
    right = [p for p, ok in pts if ok]
    wrong = [p for p, ok in pts if not ok]
    auc = None
    if right and wrong:
        auc = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in right for b in wrong) / (len(right) * len(wrong))
    return {"n": len(pts), "n_right": len(right), "n_wrong": len(wrong),
            "mean_right": _mean(right), "mean_wrong": _mean(wrong), "auc": auc}


def verify_sweep(records: list[dict], thresholds=SWEEP_THRESHOLDS) -> list[dict]:
    """Per JEV_VERIFY_AUTO: how many Claude outputs would auto-paste and how many of those are right."""
    pts = _verified(records)
    rows = []
    for t in thresholds:
        above = [ok for p, ok in pts if p >= t]
        rows.append({"threshold": t, "n_auto": len(above),
                     "auto_rate": len(above) / len(pts) if pts else 0.0,
                     "n_wrong_auto": sum(1 for ok in above if not ok),
                     "precision": (sum(above) / len(above)) if above else None})
    return rows


def recommend_verify(rows: list[dict], min_precision: float = VERIFY_PRECISION) -> float | None:
    """Lowest threshold where (nearly) all auto-pasted Claude outputs are right."""
    for row in sorted(rows, key=lambda r: r["threshold"]):
        if row["n_auto"] and row["precision"] is not None and row["precision"] >= min_precision - 1e-9:
            return row["threshold"]
    return None


# judge-mode cache: .eval_cache/judge/<sha256 of the inputs>.json
def _cache_key(kind: str, **inputs) -> str:
    import hashlib
    blob = json.dumps({"kind": kind, **inputs}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:32]


def _cache_get(key: str) -> dict | None:
    p = JUDGE_CACHE_DIR / f"{key}.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def _cache_put(key: str, value: dict) -> None:
    JUDGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (JUDGE_CACHE_DIR / f"{key}.json").write_text(json.dumps(value, indent=1))


def _claude_failed(notes: str) -> bool:
    """Transient/setup failures are not cached, so a re-run retries them."""
    return notes.startswith(("setup error", "API error", "error:", "could not parse", "response truncated"))


def _judge_clip(clip_name: str, hyps: list[Hypothesis], phrases: dict[str, str], model: str,
                calib_sig: str = "") -> dict:
    """Run (or load from cache) Jev pick, Claude cleanup, and Jev verify for one clip."""
    from concurrent.futures import ThreadPoolExecutor
    from lippy import judge
    from lippy.cleanup import clean

    cands, phrase_of = judge.build_candidates(hyps, phrases)
    hyp_list = [[h.text, round(h.score, 4)] for h in hyps]
    from lippy.org import load_org
    persona = load_org().persona     # the speaker description both prompts use
    k_pick = _cache_key("jev_pick", clip=clip_name, jev=config.JEV_MODEL, hyps=hyp_list, cands=cands,
                        persona=persona)
    extra = {"calibration": calib_sig} if calib_sig else {}   # "" (app mode) keeps existing cache keys
    k_claude = _cache_key("claude", clip=clip_name, model=model, hyps=hyp_list, phrases=phrases,
                          persona=persona, **extra)

    pick, cl = _cache_get(k_pick), _cache_get(k_claude)
    cached = {"pick": pick is not None, "claude": cl is not None}
    with ThreadPoolExecutor(max_workers=2) as pool:   # in parallel, as fusion runs them
        f_pick = pool.submit(judge.pick, hyps, EVAL_CTX, phrases) if pick is None else None
        f_cl = pool.submit(clean, hyps, EVAL_CTX, model=model) if cl is None else None
        if f_pick is not None:
            jr = f_pick.result()
            pick = {"ok": jr.ok, "choice": jr.choice, "text": jr.text, "confidence": jr.confidence,
                    "latency_s": jr.latency_s, "error": jr.error, "probabilities": jr.probabilities}
            if jr.ok:
                _cache_put(k_pick, pick)
        if f_cl is not None:
            r = f_cl.result()
            cl = {"text": r.text, "confidence": r.confidence, "latency_s": r.latency_s, "notes": r.notes}
            if r.text or not _claude_failed(r.notes):
                _cache_put(k_claude, cl)

    ver = None
    if cl["text"]:
        k_ver = _cache_key("jev_verify", clip=clip_name, jev=config.JEV_MODEL, hyps=hyp_list, text=cl["text"])
        ver = _cache_get(k_ver)
        cached["verify"] = ver is not None
        if ver is None:
            p, lat, err = judge.verify(hyps, EVAL_CTX, cl["text"])
            ver = {"p": p, "latency_s": lat, "error": err}
            if p is not None:
                _cache_put(k_ver, ver)
    return {"candidates": cands, "phrase_of": phrase_of, "pick": pick, "claude": cl,
            "verify": ver, "cached": cached}


def _f(x, fmt="{:.3f}", none="-") -> str:
    return none if x is None else fmt.format(x)


def run_judge(clips, reader: _Reader, model: str, csv_path: str | None,
              calib: "CalibrationScope | None" = None) -> int:
    from lippy import judge, keystore
    keystore.load_into_environ()
    if not os.environ.get("TYPESAFE_API_KEY", "").strip():
        print("--judge needs TYPESAFE_API_KEY (Jev). Set it from the menu bar ('Set TypeSafe API key...'),\n"
              "add TYPESAFE_API_KEY=... to ~/Library/Application Support/Lippy/env, or export it in this shell.", file=sys.stderr)
        return 2
    config.JEV_ENABLED = True   # --judge is an explicit opt-in to the optional Jev extra
    if not judge.available():
        print("Jev is unavailable: install the optional extra "
              "(.venv/bin/pip install -r requirements-extras.txt).", file=sys.stderr)
        return 2
    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        print("warning: ANTHROPIC_API_KEY is not set; Claude calls will fail (cached results still used)",
              file=sys.stderr)
    from lippy.snap import load_phrases
    phrases = load_phrases()
    thr = config.JEV_ACCEPT
    print(f"judge eval: Jev {config.JEV_MODEL} vs Claude {model}; cascade at JEV_ACCEPT={thr:.2f}")

    records = []
    for mp4, meta in clips:
        truth, cond = meta["truth"], meta.get("condition", "unknown")
        hyps, dt, _ = get_hyps(mp4, reader)
        if calib is not None:
            calib.use(speaker_of(meta))
        res = _judge_clip(_cache_name(mp4) if mp4.suffix == ".npz" else mp4.name, hyps, phrases, model,
                          calib.signature() if calib is not None else "")
        pick, cl, ver = res["pick"], res["claude"], res["verify"]
        rec = {
            "clip": mp4.name, "condition": cond, "truth": truth,
            "raw": hyps[0].text if hyps else "",
            "oracle": oracle_text(truth, list(res["candidates"].values())),
            "n_candidates": len(res["candidates"]),
            "jev_ok": pick["ok"], "jev_choice": pick["choice"], "jev_text": pick["text"],
            "jev_conf": pick["confidence"] if pick["ok"] else None, "jev_lat": pick["latency_s"],
            "jev_error": pick.get("error", ""),
            "claude_text": cl["text"], "claude_conf": cl["confidence"], "claude_lat": cl["latency_s"],
            "claude_notes": cl.get("notes", ""),
            "verify_p": ver["p"] if ver else None,
        }
        records.append(rec)
        ctext, clat, fast = cascade(rec, thr)
        tag = lambda k: " (cached)" if res["cached"].get(k) else ""  # noqa: E731
        print(f"\n{mp4.name}  [{cond}]  truth: {truth}")
        print(f"  {'raw':8s} {wer(truth, rec['raw']):5.2f}  {rec['raw']!r}")
        print(f"  {'oracle':8s} {wer(truth, rec['oracle']):5.2f}  {rec['oracle']!r}  (best of {rec['n_candidates']} candidates)")
        jdesc = (f"choice {rec['jev_choice']} conf {rec['jev_conf']:.2f}" if rec["jev_ok"]
                 else f"FAILED: {rec['jev_error']}")
        print(f"  {'jev':8s} {wer(truth, jev_text(rec)):5.2f}  {jev_text(rec)!r}  ({jdesc}, {rec['jev_lat']:.2f}s{tag('pick')})")
        vdesc = f", verify {_f(rec['verify_p'], '{:.2f}')}{tag('verify')}" if cl["text"] else f", notes: {cl.get('notes', '')}"
        print(f"  {'claude':8s} {wer(truth, cl['text']):5.2f}  {cl['text']!r}  ({cl['latency_s']:.2f}s{tag('claude')}{vdesc})")
        print(f"  {'cascade':8s} {wer(truth, ctext):5.2f}  {ctext!r}  ({'Jev fast path' if fast else 'Claude'}, {clat:.2f}s)")

    _print_judge_report(records, thr)
    if csv_path and records:
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0].keys()) + ["cascade_text", "cascade_fast"])
            w.writeheader()
            for r in records:
                ct, _, fast = cascade(r, thr)
                w.writerow({**r, "cascade_text": ct, "cascade_fast": fast})
        print(f"\nwrote {csv_path}")
    return 0


def _print_judge_report(records: list[dict], thr: float) -> None:
    if not records:
        return
    summ = judge_summary(records, thr)
    conds = [c for c in CONDITIONS if c in summ] + sorted(set(summ) - set(CONDITIONS) - {"ALL"}) + ["ALL"]
    print(f"\n=== WER (corpus-level) and mean latency; cascade at JEV_ACCEPT={thr:.2f} ===")
    print(f"{'condition':16s} {'n':>3s} " + " ".join(f"{c:>8s}" for c in JUDGE_COLUMNS)
          + f" {'jev s':>7s} {'claude s':>8s} {'casc s':>7s} {'fast%':>6s} {'none%':>6s} {'jevconf':>7s}")
    for c in conds:
        s = summ[c]
        print(f"{c:16s} {s['n']:>3d} " + " ".join(f"{_f(s['wer'][k]):>8s}" for k in JUDGE_COLUMNS)
              + f" {_f(s['lat']['jev'], '{:.2f}'):>7s} {_f(s['lat']['claude'], '{:.2f}'):>8s}"
              f" {_f(s['lat']['cascade'], '{:.2f}'):>7s} {s['fast_rate'] * 100:>5.0f}% {s['jev_none_rate'] * 100:>5.0f}%"
              f" {_f(s['jev_conf'], '{:.2f}'):>7s}")
    print("  (oracle = best candidate Jev could pick; jev = pick, top guess on none/failure)")

    rows = accept_sweep(records)
    print("\n=== JEV_ACCEPT sweep ===")
    print(f"{'thresh':>6s} {'fast%':>6s} {'n':>4s} {'fast WER':>9s} {'Claude WER same clips':>22s} {'cascade WER':>12s} {'mean s':>7s}")
    for r in rows:
        print(f"{r['threshold']:>6.2f} {r['fast_rate'] * 100:>5.0f}% {r['n_fast']:>4d} {_f(r['fast_wer']):>9s}"
              f" {_f(r['fast_claude_wer']):>22s} {_f(r['cascade_wer']):>12s} {_f(r['cascade_lat'], '{:.2f}'):>7s}")
    rec_a = recommend_accept(rows)
    print(f"recommended JEV_ACCEPT = {_f(rec_a, '{:.2f}', 'none (Jev is never as good as Claude on its fast-path clips)')}"
          f"   (current {config.JEV_ACCEPT:.2f})")

    sep = verify_separation(records)
    print(f"\n=== Jev verify on Claude's text ({sep['n']} scored: {sep['n_right']} right, {sep['n_wrong']} wrong) ===")
    print(f"mean p right {_f(sep['mean_right'], '{:.2f}')}   mean p wrong {_f(sep['mean_wrong'], '{:.2f}')}"
          f"   AUC {_f(sep['auc'], '{:.2f}')}  (1.0 = perfect separation, 0.5 = chance)")
    vrows = verify_sweep(records)
    print(f"{'thresh':>6s} {'auto%':>6s} {'n':>4s} {'wrong':>6s} {'precision':>10s}")
    for r in vrows:
        print(f"{r['threshold']:>6.2f} {r['auto_rate'] * 100:>5.0f}% {r['n_auto']:>4d} {r['n_wrong_auto']:>6d} {_f(r['precision'], '{:.2f}'):>10s}")
    rec_v = recommend_verify(vrows)
    print(f"recommended JEV_VERIFY_AUTO = {_f(rec_v, '{:.2f}', 'none (no threshold keeps auto-pastes >= 95% right)')}"
          f"   (current {config.JEV_VERIFY_AUTO:.2f})")


def main(argv=None) -> int:
    from lippy import userdata
    userdata.ensure()   # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    from lippy import keystore
    keystore.load_into_environ()   # keys saved from the menu bar (<user data>/env)
    config.apply_env()             # LIPPY_ORG / LIPPY_AIRPODS / LIPPY_DEMO, like the app
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=None,
                    help="Claude models to compare (space or comma separated; default config.EVAL_MODELS). "
                         "--judge uses the first one (default config.CLAUDE_MODEL)")
    ap.add_argument("--beam", type=int, default=config.VSR_BEAM_SIZE)
    ap.add_argument("--device", default=config.VSR_DEVICE)
    ap.add_argument("--no-claude", action="store_true", help="skip Claude; raw + snap only")
    ap.add_argument("--timing", action="store_true", help="only time the lip-model decode (no cache, no Claude)")
    ap.add_argument("--clips", default="*.mp4", help="glob inside recordings/ (default *.mp4)")
    ap.add_argument("--csv", help="write per-clip results to this CSV file")
    ap.add_argument("--judge", action="store_true",
                    help="Jev fast judge: oracle / Jev / Claude / cascade WER + JEV_ACCEPT and JEV_VERIFY_AUTO sweeps")
    ap.add_argument("--org", default=None, help="org profile name in data/orgs/ or .yaml path (default LIPPY_ORG)")
    ap.add_argument("--airpods", action="store_true",
                    help="include the 5 subvox phrases in the phrase set (as in the hackathon numbers)")
    ap.add_argument("--demo", action="store_true", help="include data/demo_phrases.yaml in the phrase set")
    ap.add_argument("--wake", action="store_true", help="reserved for builder C (wake-phrase eval)")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="score mouth-crop clips: a dir of speakers (tools/import_clips.py) or one speaker dir")
    ap.add_argument("--contrib", action="store_true",
                    help="score this Mac's own 'Help improve Lippy' clips (<user data>/contrib)")
    ap.add_argument("--speakers", nargs="+", default=None, help="only these speaker ids (crop datasets)")
    ap.add_argument("--conditions", nargs="+", default=None, choices=CONDITIONS, help="only these conditions")
    ap.add_argument("--calibration", choices=["app", "none", "split"], default=None,
                    help="calibration examples for Claude (see the module docstring); default: app for "
                         "recordings/, none for --dataset / --contrib")
    ap.add_argument("--calib-frac", type=float, default=0.25,
                    help="--calibration split: share of each speaker's sentences used as calibration (not scored)")
    args = ap.parse_args(argv)
    if args.org is not None:
        config.ORG = args.org
    if args.airpods:
        config.AIRPODS_ENABLED = True
    if args.demo:
        config.DEMO_MODE = True

    if args.wake:
        # --wake: see tools/calibrate.py (wake-phrase hit rate / false triggers; owned by builder C)
        print("--wake is not implemented in eval.py yet; see tools/calibrate.py", file=sys.stderr)
        return 2

    models = [m for item in (args.models or config.EVAL_MODELS) for m in item.split(",") if m]
    if args.judge and args.no_claude:
        print("--judge compares Jev against Claude; it cannot be combined with --no-claude", file=sys.stderr)
        return 2
    crop_root = contrib.contrib_root() if args.contrib else args.dataset
    if crop_root is not None:
        if not Path(crop_root).is_dir():
            print(f"no such dataset dir: {crop_root}", file=sys.stderr)
            return 1
        clips = find_crop_clips(Path(crop_root).expanduser(), args.clips, args.speakers, args.conditions)
        where = str(crop_root)
    else:
        clips = find_clips(args.clips)
        if args.speakers:
            clips = [(p, m) for p, m in clips if speaker_of(m) in args.speakers]
        if args.conditions:
            clips = [(p, m) for p, m in clips if m.get("condition") in args.conditions]
        where = f"{config.RECORDINGS_DIR} (with a sidecar .json)"
    if not clips:
        print(f"no clips matching {args.clips!r} in {where}", file=sys.stderr)
        return 1
    reader = _Reader(args.beam, args.device)
    if args.timing:
        run_timing(clips, reader)
        return 0
    mode = args.calibration or ("none" if crop_root is not None else "app")
    calib_clips = {}
    if mode == "split":
        clips, calib_clips = split_calibration(clips, args.calib_frac)
        n_cal = sum(len(v) for v in calib_clips.values())
        print(f"calibration split: {n_cal} clips used as calibration examples (not scored), {len(clips)} scored")
        if not clips:
            print("nothing left to score; lower --calib-frac", file=sys.stderr)
            return 1
    calib = CalibrationScope(mode, calib_clips, reader)
    try:
        if args.judge:
            model = models[0] if args.models else config.CLAUDE_MODEL
            return run_judge(clips, reader, model, args.csv, calib)
        run_eval(clips, reader, models, not args.no_claude, args.csv, calib)
    finally:
        calib.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
