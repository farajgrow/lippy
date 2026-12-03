"""Long dictations (paragraphs, 25 s to config.MAX_UTTERANCE_S): split at pauses, decode as you go.

Auto-AVSR was trained on short utterances (LRS3: a few seconds). One encoder pass + one beam
search over 30 s+ of video drops, loops or truncates words, so a long recording is cut into
chunks of CHUNK_MIN_S..CHUNK_MAX_S at the stillest moments (short closed-mouth pauses between
phrases), each chunk is lip-read on its own with PAD_S of still frames on both sides, and Claude
gets the per-chunk guesses in order (lippy/cleanup.py, "multi-piece" prompt) to stitch them.

Short clips are untouched: a clip under LONG_MIN_S takes exactly the old single pass
(LipReader.transcribe_frames on the whole clip). `use_long_path` is the one rule.

Pieces:
  * frame_speed / SpeedTracker: per-frame mouth speed and stillness from the FaceMesh landmarks
    (lippy/wake.py's measure() + MouthTracker, the same signal "Hey Lippy" ends an utterance on).
  * Segmenter: online, frame by frame. A chunk closes at a pause (mouth still for PAUSE_S) once it
    is CHUNK_MIN_S long, cut in the middle of the pause; at CHUNK_MAX_S without a pause it is cut
    at the stillest point between CHUNK_MIN_S and now. A long pause (LEAD_STILL_S+) becomes a
    chunk of its own, which is never read. `segment()` runs it over a whole clip.
  * chunk_mouths: a chunk's live 96x96 mouth crops, face-lost gaps held from the previous crop.
  * LongDictation: one per utterance. A background thread follows utt.frames as the camera adds
    them, segments, and once the recording passes LONG_MIN_S lip-reads every closed chunk (under
    the app's reader lock), so on release only the last chunk is left. It also drops the full
    camera frames (Frame.bgr) of old frames once the recording is long, so memory stays bounded
    (~15 KB per frame kept: landmarks + mouth crop, instead of ~0.9 MB).
  * combine: per-chunk n-best lists -> ChunkedHyps, a plain list of whole-message guesses (k-th =
    every chunk's k-th guess joined) that also carries `.chunks` for the cleanup prompt.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from typing import Callable, Optional

import numpy as np

from lippy import config
from lippy.types import Frame, Hypothesis

# --- Constants owned by this module -----------------------------------------
LONG_MIN_S = 25.0        # clips shorter than this take the single pass, exactly as before.
                         # tools/eval_long.py --claude (2026-12-03): around 20 s chunked+Claude was
                         # worse than single+Claude (0.49 vs 0.32 WER); from ~30 s chunked wins big
                         # (0.25 vs 0.48 at 30 s, 0.19 vs 0.87 at 60 s).
CHUNK_MIN_S = 3.0        # a chunk is at least this long before a pause may close it
CHUNK_MAX_S = 10.0       # ...and is cut at its stillest point when no pause came by then
PAUSE_S = 0.3            # mouth still this long (after CHUNK_MIN_S) = a phrase boundary
PAD_S = 0.2              # frames decoded on each side of a chunk (the model needs a little rest)
LEAD_STILL_S = 1.0       # a chunk that is still from its start this long ends when speech resumes
                         # (a long pause becomes its own chunk, which is then not read at all)
MIN_CHUNK_ACTIVE_S = 0.25  # a chunk with less mouth movement than this...
MIN_LIP_MOTION = 0.015   # ...and a lip-motion std under this (app.py's whole-clip rule) is dropped
KEEP_BGR_S = 3.0         # long recordings keep full camera frames only for the newest few seconds
POLL_S = 0.1             # background thread: look for new frames this often
NO_FACE_SPEED = 1e3      # a frame without a face is never a good place to cut


def use_long_path(dur_s: float, compacted: bool = False) -> bool:
    """The single routing rule: chunked decoding for long clips (or once full frames were dropped,
    which only happens past LONG_MIN_S); every shorter clip takes the old single pass."""
    return bool(compacted) or dur_s >= LONG_MIN_S


def lip_motion(frames: list[Frame]) -> float:
    """How much the mouth opened and closed during the clip, scale-free (std of the inner-lip
    gap / eye distance; a still mouth is ~0.005)."""
    vals = []
    for f in frames:
        lm = f.landmarks
        if lm is None:
            continue
        eye = np.linalg.norm(lm[33, :2] - lm[263, :2])
        if eye > 1e-6:
            vals.append(np.linalg.norm(lm[13, :2] - lm[14, :2]) / eye)
    return float(np.std(vals)) if len(vals) > 2 else 0.0


# --- per-frame mouth speed ---------------------------------------------------------------
class SpeedTracker:
    """Mouth speed + stillness per frame (wake.MouthTracker on wake.measure features)."""

    def __init__(self, still_speed: Optional[float] = None):
        from lippy import wake
        self._wake = wake
        self.tracker = wake.MouthTracker(wake.STILL_SPEED if still_speed is None else still_speed)
        self.aspect: Optional[float] = None

    def __call__(self, frame: Frame) -> tuple[float, bool]:
        """(speed, still). No face: (NO_FACE_SPEED, False) and the smoothing decays."""
        lm = frame.landmarks
        if lm is None or not np.all(np.isfinite(lm[:300])):
            self.tracker.decay(frame.t)
            return NO_FACE_SPEED, False
        if self.aspect is None:
            bgr = frame.bgr
            try:
                h, w = bgr.shape[0], bgr.shape[1]
                self.aspect = w / h if h > 0 and w > 0 else None
            except Exception:  # noqa: BLE001  (bgr dropped / not an image)
                self.aspect = None
            if self.aspect is None:
                self.aspect = config.FRAME_WIDTH / config.FRAME_HEIGHT
        feats, _ = self._wake.measure(lm, self.aspect)
        still = self.tracker.update(frame.t, feats)
        return float(self.tracker.speed), bool(still)


# --- segmentation -------------------------------------------------------------------------
@dataclasses.dataclass
class Chunk:
    """Frame indices: the chunk owns [start, end); the model reads [lo, hi) (PAD_S each side)."""
    start: int
    end: int
    lo: int
    hi: int
    forced: bool = False      # cut at CHUNK_MAX_S (no pause), not at a pause


class Segmenter:
    """Online pause-based chunking. push() one frame at a time; it returns the chunks closed by
    that frame (usually none). finish() closes the last one. Chunk.hi may lie a few frames past
    the frames seen so far (the padding after a pause cut): wait for them before decoding."""

    def __init__(self, fps: float = config.FPS, min_s: float = CHUNK_MIN_S, max_s: float = CHUNK_MAX_S,
                 pause_s: float = PAUSE_S, pad_s: float = PAD_S):
        self.min_s, self.max_s, self.pause_s = min_s, max_s, pause_s
        self.pad = max(0, int(round(pad_s * fps)))
        self.t: list[float] = []
        self.speed: list[float] = []
        self.still: list[bool] = []
        self.start = 0                      # first frame of the open chunk
        self._run: Optional[int] = None     # first frame of the current still run
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.t)

    def _close(self, cut: int, forced: bool) -> Chunk:
        c = Chunk(self.start, cut, max(0, self.start - self.pad), cut + self.pad, forced)
        self.chunks.append(c)
        self.start = cut
        # the still run (if any) restarts at the cut, so a long pause can't close a tiny chunk
        self._run = cut if self._run is not None and self._run < cut else self._run
        return c

    def push(self, t: float, speed: float, still: bool) -> list[Chunk]:
        i = len(self.t)
        self.t.append(float(t))
        self.speed.append(float(speed))
        self.still.append(bool(still))
        t0 = self.t[self.start]
        if still:
            if self._run is None:
                self._run = i
        else:
            if (self._run is not None and self._run <= self.start and t - t0 >= LEAD_STILL_S
                    and i - self.pad > self.start):
                self._run = None
                return [self._close(i - self.pad, False)]    # the pause alone; speech starts a new one
            self._run = None
        if self._run is not None and t - self.t[self._run] >= self.pause_s:
            mid = (self._run + i) // 2
            if self.t[mid] - t0 >= self.min_s:
                return [self._close(mid, False)]
        if t - t0 >= self.max_s:
            cut = self._stillest(i)
            if cut is not None:
                return [self._close(cut, True)]
        return []

    def _stillest(self, i: int) -> Optional[int]:
        """Stillest frame in [start + min_s, i - pad] (speed smoothed over +-2 frames)."""
        t0 = self.t[self.start]
        lo = next((k for k in range(self.start, i + 1) if self.t[k] - t0 >= self.min_s), None)
        hi = i - self.pad
        if lo is None or hi <= lo:
            return None
        sp = np.asarray(self.speed[max(0, lo - 2):hi + 3], dtype=np.float64)
        sm = np.convolve(sp, np.ones(5) / 5.0, mode="same")
        off = lo - max(0, lo - 2)
        return lo + int(np.argmin(sm[off:off + hi - lo]))

    def finish(self) -> Optional[Chunk]:
        """Close the open chunk at the last frame (None if nothing is left)."""
        n = len(self.t)
        if n - self.start <= 0:
            return None
        c = Chunk(self.start, n, max(0, self.start - self.pad), n, False)
        self.chunks.append(c)
        self.start = n
        return c


def segment(ts, speeds, stills, fps: float = config.FPS, **kw) -> list[Chunk]:
    """Whole-clip segmentation (the same online rules, run over every frame). Chunk.hi is clipped
    to the clip length."""
    seg = Segmenter(fps=fps, **kw)
    for t, s, st in zip(ts, speeds, stills):
        seg.push(t, s, st)
    seg.finish()
    n = len(seg)
    for c in seg.chunks:
        c.hi = min(c.hi, n)
    return seg.chunks


def chunk_mouths(frames: list[Frame]) -> Optional[np.ndarray]:
    """(T,96,96) live mouth crops of a chunk: leading / trailing frames without a crop are trimmed,
    gaps inside are filled with the previous crop. None if there is no crop at all."""
    idx = [i for i, f in enumerate(frames) if f.mouth is not None]
    if not idx:
        return None
    out, last = [], None
    for f in frames[idx[0]:idx[-1] + 1]:
        if f.mouth is not None:
            last = f.mouth
        out.append(last)
    return np.stack(out)


def chunk_has_speech(frames: list[Frame], still: list[bool], fps: float = config.FPS) -> bool:
    """False for a chunk that is (almost) only a still mouth: the lip model invents fluent text
    from a still mouth, so such a chunk is not read at all."""
    active_s = sum(1 for s in still if not s) / float(fps)
    return active_s >= MIN_CHUNK_ACTIVE_S or lip_motion(frames) >= MIN_LIP_MOTION


# --- combining per-chunk guesses -----------------------------------------------------------------
class ChunkedHyps(list):
    """Whole-message guesses (a normal list of Hypothesis, best first) that also carries the
    per-chunk n-best lists in `.chunks` (in order) for the multi-piece cleanup prompt."""

    def __init__(self, items=(), chunks=None):
        super().__init__(items)
        self.chunks: list[list[Hypothesis]] = list(chunks or [])


def combine(chunks: list[list[Hypothesis]], nbest: int = config.VSR_NBEST) -> list[Hypothesis]:
    """Per-chunk n-best -> whole-message n-best. One non-empty chunk: its own list unchanged (a
    plain list: the single-piece prompt). Several: ChunkedHyps; guess k joins every chunk's k-th
    guess (its last one when it has fewer), score = sum."""
    chunks = [list(c) for c in chunks if c]
    if not chunks:
        return []
    if len(chunks) == 1:
        return chunks[0]
    out, seen = [], set()
    for k in range(max(len(c) for c in chunks)):
        parts = [c[min(k, len(c) - 1)] for c in chunks]
        text = " ".join(p.text for p in parts if p.text)
        if text in seen:
            continue
        seen.add(text)
        out.append(Hypothesis(text=text, score=float(sum(p.score for p in parts))))
        if len(out) >= nbest:
            break
    return ChunkedHyps(out, chunks)


def is_multi(hyps) -> bool:
    return len(getattr(hyps, "chunks", None) or ()) >= 2


# --- the live, incremental decoder ------------------------------------------------------------
@dataclasses.dataclass
class ChunkResult:
    chunk: Chunk
    hyps: Optional[list[Hypothesis]] = None   # None = not read yet
    skipped: str = ""                          # why it was not read ("still", "no face")
    decode_s: float = 0.0
    background: bool = False                   # read while the user was still mouthing


class LongDictation:
    """Follows one utterance's frame list while it is recorded (see the module docstring).

        ld = LongDictation(utt.frames, read_fn, lock=reader_lock, alive=lambda: app.utt is utt)
        ld.start()                       # background thread
        ...                              # camera thread appends to utt.frames
        results = ld.finish()            # on release: reads what is left, returns per-chunk results

    read_fn(mouths) -> list[Hypothesis] runs under `lock`. `frames` is only appended to by the
    camera thread; this class only reads it, and replaces old entries with bgr-less copies
    (compact=True) once the recording is past LONG_MIN_S (list item assignment is atomic).
    """

    def __init__(self, frames: list[Frame], read_fn: Callable[[np.ndarray], list[Hypothesis]],
                 lock: Optional[threading.Lock] = None, alive: Callable[[], bool] = lambda: True,
                 compact: bool = True, still_speed: Optional[float] = None, fps: float = config.FPS,
                 log: Callable[[str], None] = lambda m: None, start_after_s: Optional[float] = None,
                 speed_fn: Optional[Callable[[Frame], tuple[float, bool]]] = None):
        self.frames = frames
        self.read_fn = read_fn
        self.lock = lock or threading.Lock()
        self.alive = alive
        self.compact = compact
        self.fps = fps
        self.log = log
        self.start_after_s = LONG_MIN_S if start_after_s is None else start_after_s
        self.speed = speed_fn or SpeedTracker(still_speed)   # frame -> (speed, still)
        self.seg = Segmenter(fps=fps)
        self.results: list[ChunkResult] = []
        self.engaged = False          # recording passed start_after_s: read chunks as they close
        self.compacted = 0            # frames [0, compacted) had their bgr dropped
        self._next_read = 0           # index into results of the next chunk to read
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state = threading.Lock()   # step() runs on one thread at a time

    # -- lifecycle --
    def start(self) -> "LongDictation":
        self._thread = threading.Thread(target=self._run, name="long-dictation", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the background thread (waits for a chunk being read to finish)."""
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join()

    def _run(self) -> None:
        try:
            while not self._stop.is_set() and self.alive():
                self.step()
                self._stop.wait(POLL_S)
        except Exception as e:  # noqa: BLE001  (finish() redoes whatever is left)
            self.log(f"long dictation: background reading failed ({e!r}); finishing on release")

    def finish(self) -> list[ChunkResult]:
        """Stop following, close the last chunk, read every chunk not read yet. In order."""
        self.stop()
        with self._state:
            self._ingest()
            last = self.seg.finish()
            if last is not None:
                self.results.append(ChunkResult(last))
            n = len(self.seg)
            for r in self.results:
                r.chunk.hi = min(r.chunk.hi, n)
            self._read_ready(n, final=True)
        return self.results

    # -- work --
    def step(self) -> None:
        with self._state:
            self._ingest()
            n = len(self.seg)
            if not self.engaged and n and self.seg.t[-1] - self.seg.t[0] >= self.start_after_s:
                self.engaged = True
                self.log(f"long dictation: {self.seg.t[-1] - self.seg.t[0]:.0f} s, reading chunks "
                         "while you mouth")
            if self.engaged:
                self._compact(n)
                self._read_ready(n, final=False, one=True)

    def _ingest(self) -> None:
        n = len(self.frames)
        for i in range(len(self.seg), n):
            f = self.frames[i]
            sp, still = self.speed(f)
            for c in self.seg.push(f.t, sp, still):
                self.results.append(ChunkResult(c))

    def _compact(self, n: int) -> None:
        if not self.compact or not self.seg.t:
            return
        keep_from = n
        t_last = self.seg.t[n - 1]
        while keep_from > 0 and t_last - self.seg.t[keep_from - 1] < KEEP_BGR_S:
            keep_from -= 1
        for i in range(self.compacted, keep_from):
            f = self.frames[i]
            if f.bgr is not None:
                self.frames[i] = dataclasses.replace(f, bgr=None)
        self.compacted = max(self.compacted, keep_from)

    def _read_ready(self, n: int, final: bool, one: bool = False) -> None:
        while self._next_read < len(self.results):
            r = self.results[self._next_read]
            if r.chunk.hi > n and not final:
                return                         # its padding after the cut hasn't arrived yet
            self._read(r, background=not final)
            self._next_read += 1
            if one:
                return                         # one chunk per step: stay responsive to stop()

    def _read(self, r: ChunkResult, background: bool) -> None:
        c = r.chunk
        frames = self.frames[c.lo:c.hi]
        if not chunk_has_speech(self.frames[c.start:c.end], self.seg.still[c.start:c.end], self.fps):
            r.hyps, r.skipped = [], "still"
            return
        mouths = chunk_mouths(frames)
        if mouths is None:
            r.hyps, r.skipped = [], "no face"
            return
        t0 = time.perf_counter()
        with self.lock:
            r.hyps = list(self.read_fn(mouths) or [])
        r.decode_s = time.perf_counter() - t0
        r.background = background

    # -- results --
    @staticmethod
    def chunk_hyps(results: list[ChunkResult]) -> list[list[Hypothesis]]:
        return [r.hyps for r in results if r.hyps]
