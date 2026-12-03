"""Face events from FaceMesh landmarks: "Hey Lippy" wake, end-of-utterance, nod / shake.

Contract (docs/INTERFACES.md):

    fe = FaceEvents()            # loads config.WAKE_TEMPLATES_FILE if present
    fe.set_mode("idle")          # "idle" | "listening" | "preview" | "off"
    events = fe.feed(frame)      # ["wake"] / ["end"] / ["nod"] / ["shake"] / []
    fe.mouth_activity()          # 0..1

How it works
------------
Per frame (landmarks only, ~50 us):
  * mouth features, all divided by the 3-D inter-ocular distance (so face size and head turn
    don't matter): inner-lip opening, mouth width, visible lip thickness (outer minus inner
    height: drops when the lips are pressed, the "pp" in Lippy).
  * light EMA smoothing; "speed" = |d features / dt| smoothed -> mouth activity / stillness.
  * per-user baseline = running median of the features while the mouth is still (resting mouth).

Idle / wake (every WAKE_EVAL_INTERVAL_S, ~1 ms):
  * the last few seconds of (features - baseline) / scale are resampled at several candidate
    durations ending "now" to WAKE_TEMPLATE_LEN points and compared to every template with a
    batched, Sakoe-Chiba banded DTW (rows are vectorised with a cumulative-min trick, so the
    only Python loop is over the 32 template rows).
  * score = mean of the best WAKE_TOPK template distances. "wake" fires when the score is under
    the calibrated threshold AND the mouth was still for config.WAKE_PRE_STILL_S before the
    aligned phrase onset; then a refractory period.

Listening: "end" after config.END_STILL_S of stillness following some activity, after
config.MAX_UTTERANCE_S, after LISTEN_NO_SPEECH_S with no activity, or when the face is lost
for more than FACE_LOST_S.

Preview: head pitch / yaw proxies (nose tip relative to the eye midpoint, / inter-ocular
distance). Zig-zag swing counting with an amplitude hysteresis; "nod" / "shake" need
GESTURE_MIN_SWINGS swings inside GESTURE_WINDOW_S and the axis must dominate the other one.
A single quick nod (one leg down and back, NOD_QUICK_AMP..NOD_QUICK_MAX_AMP, all inside
NOD_QUICK_MAX_S) also counts, so one natural nod pastes without a second dip; a slow look down
at the keyboard and back is too long / too big for it.

Offline helpers used by tools/calibrate.py, tools/eval_wake.py and the tests are at the bottom
(recordings, template building, score traces, threshold choice).
"""
from __future__ import annotations

import math
import threading
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np

from lippy import config
from lippy.types import Frame

# --- Constants (C owns these; tune here) -----------------------------------
# FaceMesh indices (468-point mesh, refine_landmarks=False)
EYE_OUTER = (33, 263)
NOSE_TIP = 1
MOUTH_CORNERS = (61, 291)
INNER_UP = (82, 13, 312)
INNER_LO = (87, 14, 317)
OUTER_UP = (37, 0, 267)
OUTER_LO = (84, 17, 314)
N_FEATURES = 3                    # open, width, lip thickness

FEAT_TAU_S = 0.04                 # EMA time constant on mouth features used for matching
SPEED_TAU_S = 0.06                # EMA time constant on the features used for speed
SPEED_LAG_S = 0.12                # speed = feature change over this lag
ACT_TAU_S = 0.10                  # EMA time constant on mouth speed
STILL_SPEED = 0.20                # default speed (feature units / s) below which the mouth is "still"
STILL_NOISE_MULT = 2.0            # calibrated still threshold = this x p90 of resting-mouth speed
STILL_SPEED_RANGE = (0.12, 0.6)   # ...clipped to this range
ACTIVE_FULL_SPEED = 0.8           # speed that maps to mouth_activity() == 1
HISTORY_S = 5.0                   # feature / stillness history kept in idle
TRACK_GAP_S = 0.5                 # a gap in face frames longer than this resets smoothing
BASELINE_SAMPLE_S = 0.1           # take a resting-mouth sample at most this often
BASELINE_SAMPLES = 300            # ~30 s of resting samples for the running median
BASELINE_MIN_SAMPLES = 5

WAKE_TEMPLATE_LEN = 32            # every template / query is resampled to this many points
WAKE_BAND_FRAC = 0.25             # Sakoe-Chiba band radius as a fraction of the length
WAKE_PAD_S = 0.15                 # rest kept before and after the phrase in each template
WAKE_N_SCALES = 7                 # candidate query durations evaluated each step
WAKE_SCALE_RANGE = (0.8, 1.25)    # candidate durations span [lo * min_dur, hi * max_dur]
WAKE_MAX_DUR_RATIO = 1.35         # query/template duration ratio allowed for a pair
WAKE_TOPK = 3                     # score = mean of the best k template distances
WAKE_EVAL_INTERVAL_S = 0.08       # run the matcher at most this often (~every 2 frames)
WAKE_REFRACTORY_S = 2.0           # no second wake within this time
WAKE_PRE_STILL_FRAC = 0.8         # fraction of the pre-phrase window that must be still
WAKE_MAX_GAP_S = 0.25             # a face gap longer than this inside the window blocks a match
WAKE_DEFAULT_THRESHOLD = 0.6      # used when the templates file has no threshold
WAKE_DEFAULT_SCALE = (0.12, 0.06, 0.05)  # per-feature scale when the file has none
WAKE_THR_MARGIN = 0.10            # calibration: keep this relative margin from the negatives
DTW_BIG = 1e3                     # out-of-band cost

LISTEN_MIN_ACTIVE_S = 0.25        # need this much mouth activity before stillness can end it
LISTEN_NO_SPEECH_S = 6.0          # end if the mouth never moved for this long after wake
FACE_LOST_S = 1.0                 # end listening when the face is gone this long

GESTURE_WINDOW_S = 1.4            # swings must happen inside this window
GESTURE_MIN_SWINGS = 3            # 3 legs = 2 reversals (down-up-down / left-right-left)
NOD_AMP = 0.035                   # pitch proxy swing (/ inter-ocular distance), ~5 degrees
SHAKE_AMP = 0.04                  # yaw proxy swing, ~7 degrees
GESTURE_DOMINANCE = 1.5           # main axis peak-to-peak must beat the other axis by this
GESTURE_TAU_S = 0.05              # EMA on the head proxies
GESTURE_REFRACTORY_S = 1.0
PREVIEW_GRACE_S = 0.5             # no nod/shake in the first moments of a preview: the head is still
                                  # settling after the key release / glancing at the pill
# single quick nod: one leg out and one leg back (either order), the whole thing this fast
NOD_QUICK_AMP = 0.02              # ~3.5 degrees each way
NOD_QUICK_MAX_AMP = 0.06          # bigger than ~12 degrees is looking somewhere, not nodding
NOD_QUICK_MAX_S = 0.9             # from leaving rest to being on the way back
NOD_QUICK_RETURN = 0.6            # ...and be on the way back by this fraction of the out leg
NOD_QUICK_RETURN_MIN = 0.014      # ...and by at least this much (~2.5 degrees)

# Nod sensitivity presets (setting "nod_sensitivity"). "normal" is the constants above.
# amp / max_s / ret / ret_min feed quick_nod(); double = the swing size for the down-up-down nod.
# Retuned 2026-12-03 after live use: the first Normal (~2.5 deg) fired on ordinary head movement.
# In the synthetic tests: High fires from ~4 deg, Normal from ~6 deg, Low from ~8 deg; none fire
# on 30 seeds of talking with a still head. A deliberate nod is typically 10-20 deg.
NOD_PRESETS: dict[str, Optional[dict]] = {
    "high":   dict(amp=0.026, max_amp=0.07, max_s=0.9, ret=0.65, ret_min=0.018, double=0.04),
    "normal": dict(amp=0.028, max_amp=0.07, max_s=0.9, ret=0.65, ret_min=0.019, double=0.042),
    "low":    dict(amp=0.04, max_amp=0.085, max_s=0.85, ret=0.7, ret_min=0.027, double=0.055),
    "off":    None,                # nods ignored: paste with the key, a click or Enter
}
NOD_SENSITIVITY_CHOICES = (
    ("high", "High: a small nod"),
    ("normal", "Normal: a clear nod"),
    ("low", "Low: a big, deliberate nod"),
    ("off", "Off: don't paste on a nod"),
)
_nod_preset = "normal"


def normalize_nod_sensitivity(value) -> str:
    v = str(value or "").strip().lower()
    return v if v in NOD_PRESETS else "normal"


def set_nod_sensitivity(value) -> str:
    """Pick the nod preset every FaceEvents uses from now on; returns the normalised name."""
    global _nod_preset
    _nod_preset = normalize_nod_sensitivity(value)
    return _nod_preset


def nod_sensitivity() -> str:
    return _nod_preset

MODES = ("idle", "listening", "preview", "off")
_DEFAULT_ASPECT = config.FRAME_WIDTH / config.FRAME_HEIGHT


# --- Per-frame measurement --------------------------------------------------
def measure(lm: np.ndarray, aspect: float = _DEFAULT_ASPECT) -> tuple[np.ndarray, np.ndarray]:
    """(mouth features [open, width, thickness], head [pitch, yaw]) from one (468, 3) mesh.

    Landmarks are normalised by image width (x, z) and height (y); we rescale x and z by the
    aspect ratio so distances are isotropic (units of image height).
    """
    p = np.asarray(lm, dtype=np.float64)
    s = np.array([aspect, 1.0, aspect])

    def pts(idx):
        return p[list(idx)] * s

    eo = pts(EYE_OUTER)
    iod = float(np.linalg.norm(eo[0] - eo[1]))  # 3-D: unchanged by head rotation
    if not iod > 1e-6:
        iod = 1e-6
    iu, il = pts(INNER_UP)[:, :2], pts(INNER_LO)[:, :2]
    ou, ol = pts(OUTER_UP)[:, :2], pts(OUTER_LO)[:, :2]
    inner = float(np.mean(np.linalg.norm(iu - il, axis=1)))
    outer = float(np.mean(np.linalg.norm(ou - ol, axis=1)))
    mc = pts(MOUTH_CORNERS)
    width = float(np.linalg.norm(mc[0, :2] - mc[1, :2]))
    feats = np.array([inner, width, outer - inner]) / iod
    mid = eo.mean(axis=0)
    nose = p[NOSE_TIP] * s
    head = np.array([nose[1] - mid[1], nose[0] - mid[0]]) / iod  # pitch, yaw proxies
    return feats, head


def _frame_aspect(frame: Frame) -> float:
    b = frame.bgr
    try:
        h, w = b.shape[0], b.shape[1]
        if h > 0 and w > 0:
            return w / h
    except Exception:
        pass
    return _DEFAULT_ASPECT


class MouthTracker:
    """Smoothed mouth features, speed (activity) and stillness."""

    def __init__(self, still_speed: float = STILL_SPEED):
        self.still_speed = still_speed
        self.reset()

    def reset(self) -> None:
        self.ema: Optional[np.ndarray] = None   # lightly smoothed features (for matching)
        self.slow: Optional[np.ndarray] = None  # more smoothed features (for speed)
        self._lagbuf: deque = deque()            # (t, slow) for the lagged difference
        self.speed = 0.0
        self.last_t: Optional[float] = None

    def update(self, t: float, f: np.ndarray) -> bool:
        """Feed raw features; returns True when the mouth is currently still.

        Speed = |slow(t) - slow(t - SPEED_LAG_S)| / SPEED_LAG_S, then EMA-smoothed. A lagged
        difference of smoothed features keeps landmark jitter low relative to real movement."""
        if self.ema is None or self.last_t is None or not (0.0 <= t - self.last_t <= TRACK_GAP_S):
            self.ema = f.copy()
            self.slow = f.copy()
            self._lagbuf.clear()
            self._lagbuf.append((t, self.slow))
            self.speed = 0.0
            self.last_t = t
            return True
        if t <= self.last_t:
            return self.speed < self.still_speed
        dt = t - self.last_t
        self.ema = self.ema + (1.0 - math.exp(-dt / FEAT_TAU_S)) * (f - self.ema)
        self.slow = self.slow + (1.0 - math.exp(-dt / SPEED_TAU_S)) * (f - self.slow)
        self._lagbuf.append((t, self.slow))
        while len(self._lagbuf) > 2 and self._lagbuf[1][0] <= t - SPEED_LAG_S:
            self._lagbuf.popleft()
        t0, s0 = self._lagbuf[0]
        span = max(t - t0, dt)
        inst = float(np.linalg.norm(self.slow - s0)) / span
        b = 1.0 - math.exp(-dt / ACT_TAU_S)
        self.speed += b * (inst - self.speed)
        self.last_t = t
        return self.speed < self.still_speed

    def decay(self, t: float) -> None:
        if self.last_t is not None and t > self.last_t:
            self.speed *= math.exp(-(t - self.last_t) / ACT_TAU_S)


# --- DTW ---------------------------------------------------------------------
def smooth_seq(x: np.ndarray) -> np.ndarray:
    """[1, 2, 1] / 4 smoothing along the time axis (-2) of resampled sequences (edges kept)."""
    y = x.copy()
    y[..., 1:-1, :] = 0.25 * x[..., :-2, :] + 0.5 * x[..., 1:-1, :] + 0.25 * x[..., 2:, :]
    return y


def dtw_batch(T: np.ndarray, Q: np.ndarray, band: int) -> np.ndarray:
    """Banded DTW between every template and every query.

    T: (K, M, F) templates, Q: (S, M, F) queries (same length M). Returns (S, K) distances,
    normalised by M. Steps (1,1), (1,0), (0,1), unweighted, both ends anchored.
    Each row is computed at once: D[i, j] = min(tmp[j], D[i, j-1] + c[i, j]) with
    tmp[j] = c[i, j] + min(D[i-1, j], D[i-1, j-1]) is a prefix minimum over cumsums.
    """
    M = T.shape[1]
    C = np.linalg.norm(T[None, :, :, None, :] - Q[:, None, None, :, :], axis=-1)  # (S,K,M,M)
    ii, jj = np.indices((M, M))
    C[..., np.abs(ii - jj) > band] = DTW_BIG
    D = np.cumsum(C[..., 0, :], axis=-1)
    inf = np.full(D.shape[:-1] + (1,), np.inf)
    for i in range(1, M):
        c = C[..., i, :]
        prev_diag = np.concatenate([inf, D[..., :-1]], axis=-1)
        tmp = c + np.minimum(D, prev_diag)
        cs = np.cumsum(c, axis=-1)
        D = cs + np.minimum.accumulate(tmp - cs, axis=-1)
    return D[..., -1] / M


# --- Templates file -----------------------------------------------------------
def load_templates(path=config.WAKE_TEMPLATES_FILE) -> Optional[dict]:
    path = Path(path)
    if not path.exists():
        return None
    try:
        z = np.load(path, allow_pickle=False)
        tpl = {k: z[k] for k in z.files}
    except Exception as e:
        print(f"[wake] cannot read {path}: {e!r}")
        return None
    if "templates" not in tpl or len(tpl["templates"]) == 0:
        return None
    return tpl


def save_templates(tpl: dict, path=config.WAKE_TEMPLATES_FILE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in tpl.items()})


# --- FaceEvents -----------------------------------------------------------------
class FaceEvents:
    def __init__(self, templates_path=config.WAKE_TEMPLATES_FILE, templates: Optional[dict] = None,
                 threshold: Optional[float] = None, record_scores: bool = False):
        """templates / threshold override the file (used by calibration and tests).
        record_scores=True keeps (t, score, eligible) for every matcher run in self.scores."""
        tpl = templates if templates is not None else load_templates(templates_path)
        self._tpl_arr: Optional[np.ndarray] = None
        self.threshold = WAKE_DEFAULT_THRESHOLD
        self._scale = np.array(WAKE_DEFAULT_SCALE)
        self._pad_s = WAKE_PAD_S
        still = STILL_SPEED
        if tpl is not None and len(tpl.get("templates", ())) > 0:
            self._tpl_arr = np.asarray(tpl["templates"], dtype=np.float64)
            self._durs = np.asarray(tpl.get("durations", np.full(len(self._tpl_arr), 1.2)), dtype=np.float64)
            if "threshold" in tpl and np.isfinite(float(tpl["threshold"])):
                self.threshold = float(tpl["threshold"])
            if "scale" in tpl:
                self._scale = np.asarray(tpl["scale"], dtype=np.float64)
            if "pad_s" in tpl:
                self._pad_s = float(tpl["pad_s"])
            if "still_speed" in tpl:
                still = float(tpl["still_speed"])
            lo = WAKE_SCALE_RANGE[0] * self._durs.min()
            hi = WAKE_SCALE_RANGE[1] * self._durs.max()
            self._qdurs = np.geomspace(lo, hi, WAKE_N_SCALES)
            ratio = self._qdurs[:, None] / self._durs[None, :]
            self._pair_ok = np.abs(np.log(ratio)) <= math.log(WAKE_MAX_DUR_RATIO)
            self._band = max(1, int(round(WAKE_BAND_FRAC * WAKE_TEMPLATE_LEN)))
            self._pad_frac = self._pad_s / float(self._durs.mean())
        if threshold is not None:
            self.threshold = float(threshold)
        self.has_templates = self._tpl_arr is not None
        self.record_scores = record_scores
        # Run the wake matcher? None = follow config.WAKE_ENABLED ("Hey Lippy" is off by default,
        # so the app skips the matching cost); explicit templates / score recording (calibration,
        # tools/eval_wake.py) always match.
        self.match_wake: Optional[bool] = True if (templates is not None or record_scores) else None
        self.scores: list[tuple[float, float, bool]] = []
        self.last_score = float("inf")
        self._mouth = MouthTracker(still)
        self._rest: deque = deque(maxlen=BASELINE_SAMPLES)
        self._last_rest_t = -1e9
        self._baseline: Optional[np.ndarray] = None
        self._baseline_t = -1e9
        self._last_face_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._last_wake_t = -1e9
        self._last_gesture_t = -1e9
        self.mode = "off"
        self._lock = threading.RLock()  # feed() runs on the camera thread, set_mode() anywhere
        self.set_mode("idle")

    # -- public API --
    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        with self._lock:
            self._set_mode(mode)

    def _set_mode(self, mode: str) -> None:
        self.mode = mode
        # idle
        self._hist_t: deque = deque()
        self._hist_f: deque = deque()
        self._hist_still: deque = deque()
        self._last_eval_t = -1e9
        # listening
        self._listen_start: Optional[float] = None
        self._active_time = 0.0
        self._still_since: Optional[float] = None
        self._ended = False
        # preview
        self._head: deque = deque()
        self._head_ema: Optional[np.ndarray] = None
        self._head_last_t = -1e9
        self._preview_start: Optional[float] = None

    def mouth_activity(self) -> float:
        floor = 0.6 * self._mouth.still_speed  # landmark jitter on a resting mouth reads as ~0
        x = (self._mouth.speed - floor) / max(ACTIVE_FULL_SPEED - floor, 1e-6)
        return float(min(1.0, max(0.0, x)))

    def feed(self, frame: Frame) -> list[str]:
        with self._lock:
            return self._feed(frame)

    def _feed(self, frame: Frame) -> list[str]:
        if self.mode == "off":
            return []
        t = float(frame.t)
        prev_t, self._last_t = self._last_t, t
        if prev_t is not None and t < prev_t:  # clock jumped back (e.g. a new replay): start over
            self._set_mode(self.mode)
            self._mouth.reset()
            self._last_face_t = None
            self._last_wake_t = self._last_gesture_t = -1e9
            self._baseline_t = -1e9
            prev_t = None
        lm = frame.landmarks
        if lm is None or not np.all(np.isfinite(lm[:300])):
            return self._no_face(t)
        feats, head = measure(lm, _frame_aspect(frame))
        self._last_face_t = t
        still = self._mouth.update(t, feats)
        sm = self._mouth.ema
        if still and t - self._last_rest_t >= BASELINE_SAMPLE_S:
            self._rest.append(sm.copy())
            self._last_rest_t = t
        if self.mode == "idle":
            return self._idle(t, sm, still)
        if self.mode == "listening":
            return self._listening(t, prev_t, still)
        if self.mode == "preview":
            return self._preview(t, head)
        return []

    # -- internals --
    def _no_face(self, t: float) -> list[str]:
        self._mouth.decay(t)
        if self.mode == "idle":
            # unknown -> not still; blocks a wake right after the face comes back
            self._hist_still.append((t, False))
            while self._hist_still and self._hist_still[0][0] < t - HISTORY_S:
                self._hist_still.popleft()
        if self.mode == "listening" and not self._ended:
            if self._listen_start is None:
                self._listen_start = t
            last = max(self._last_face_t or -1e9, self._listen_start)
            if t - last > FACE_LOST_S or t - self._listen_start >= config.MAX_UTTERANCE_S:
                self._ended = True
                self.end_reason = ("face lost" if t - last > FACE_LOST_S
                                   else f"time limit ({config.MAX_UTTERANCE_S:.0f} s)")
                return ["end"]
        return []

    def baseline(self, fallback: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        if len(self._rest) >= BASELINE_MIN_SAMPLES:
            if self._baseline is None or self._last_t is None or self._last_t - self._baseline_t > 0.5:
                self._baseline = np.median(np.asarray(self._rest), axis=0)
                self._baseline_t = self._last_t or 0.0
            return self._baseline
        return fallback

    def _idle(self, t: float, f: np.ndarray, still: bool) -> list[str]:
        self._hist_t.append(t)
        self._hist_f.append(f.copy())
        self._hist_still.append((t, still))
        while self._hist_t and self._hist_t[0] < t - HISTORY_S:
            self._hist_t.popleft()
            self._hist_f.popleft()
        while self._hist_still and self._hist_still[0][0] < t - HISTORY_S:
            self._hist_still.popleft()
        if not self.has_templates or t - self._last_eval_t < WAKE_EVAL_INTERVAL_S:
            return []
        if not (self.match_wake if self.match_wake is not None else config.WAKE_ENABLED):
            return []
        self._last_eval_t = t
        if t - self._last_wake_t < WAKE_REFRACTORY_S:
            return []
        score, eligible = self._match(t)
        if score is None:
            return []
        self.last_score = score
        if self.record_scores:
            self.scores.append((t, score, eligible))
        if eligible and score < self.threshold:
            self._last_wake_t = t
            return ["wake"]
        return []

    def _match(self, t: float) -> tuple[Optional[float], bool]:
        ts = np.fromiter(self._hist_t, dtype=np.float64, count=len(self._hist_t))
        if len(ts) < 8:
            return None, False
        qd = self._qdurs
        valid = ts[0] <= t - qd + 1e-6
        if not valid.any():
            return None, False
        # skip the DTW when the mouth was still over the whole longest window
        st_t = np.array([x[0] for x in self._hist_still])
        st_v = np.array([x[1] for x in self._hist_still])
        recent = st_t >= t - qd[valid].max()
        if recent.any() and st_v[recent].all():
            return None, False
        F = np.asarray(self._hist_f)
        win = ts >= t - qd[valid].max()
        if np.diff(ts[win]).max(initial=0.0) > WAKE_MAX_GAP_S:
            return None, False
        base = self.baseline(np.median(F, axis=0))
        Fn = (F - base) / self._scale
        M = WAKE_TEMPLATE_LEN
        grid = t - qd[:, None] + qd[:, None] * np.linspace(0.0, 1.0, M)[None, :]
        Q = np.stack([np.interp(grid.ravel(), ts, Fn[:, d]).reshape(grid.shape)
                      for d in range(Fn.shape[1])], axis=-1)
        Q = smooth_seq(Q)
        dist = dtw_batch(self._tpl_arr, Q, self._band)  # (S, K)
        dist = np.where(self._pair_ok, dist, np.inf)
        k = min(WAKE_TOPK, dist.shape[1])
        per_scale = np.sort(dist, axis=1)[:, :k].mean(axis=1)
        per_scale[~valid] = np.inf
        # eligibility: mouth still for WAKE_PRE_STILL_S before the aligned onset
        elig = np.zeros(len(qd), dtype=bool)
        for s in range(len(qd)):
            if not np.isfinite(per_scale[s]):
                continue
            onset = t - qd[s] + self._pad_frac * qd[s]
            lo = onset - config.WAKE_PRE_STILL_S
            if st_t.size == 0 or st_t[0] > lo + 0.1:
                continue
            m = (st_t >= lo) & (st_t <= onset)
            elig[s] = m.sum() >= 3 and st_v[m].mean() >= WAKE_PRE_STILL_FRAC
        best_all = float(per_scale.min())
        if elig.any():
            return float(per_scale[elig].min()), True
        return best_all if np.isfinite(best_all) else None, False

    def _listening(self, t: float, prev_t: Optional[float], still: bool) -> list[str]:
        if self._listen_start is None:
            self._listen_start = t
            prev_t = t
        dt = max(0.0, t - (prev_t if prev_t is not None else t))
        if still:
            if self._still_since is None:
                self._still_since = t
        else:
            self._active_time += dt
            self._still_since = None
        if self._ended:
            return []
        elapsed = t - self._listen_start
        done = (
            (self._active_time >= LISTEN_MIN_ACTIVE_S and self._still_since is not None
             and t - self._still_since >= config.END_STILL_S)
            or elapsed >= config.MAX_UTTERANCE_S
            or (self._active_time < LISTEN_MIN_ACTIVE_S and elapsed >= LISTEN_NO_SPEECH_S)
        )
        if done:
            self._ended = True
            if elapsed >= config.MAX_UTTERANCE_S:
                self.end_reason = f"time limit ({config.MAX_UTTERANCE_S:.0f} s)"
            elif self._active_time < LISTEN_MIN_ACTIVE_S:
                self.end_reason = "mouth never moved"
            else:
                self.end_reason = f"pause ({config.END_STILL_S:.1f} s still)"
            return ["end"]
        return []

    def _preview(self, t: float, head: np.ndarray) -> list[str]:
        if self._head_ema is None or t - self._head_last_t > TRACK_GAP_S:
            self._head.clear()
            self._head_ema = head.copy()
        else:
            dt = max(1e-3, t - self._head_last_t)
            a = 1.0 - math.exp(-dt / GESTURE_TAU_S)
            self._head_ema = self._head_ema + a * (head - self._head_ema)
        self._head_last_t = t
        self._head.append((t, float(self._head_ema[0]), float(self._head_ema[1])))
        while self._head and self._head[0][0] < t - GESTURE_WINDOW_S:
            self._head.popleft()
        if self._preview_start is None:
            self._preview_start = t
        if t - self._preview_start < PREVIEW_GRACE_S:
            self._head.clear()            # movement that starts while settling never counts
            return []
        if t - self._last_gesture_t < GESTURE_REFRACTORY_S or len(self._head) < 5:
            return []
        pitch = [h[1] for h in self._head]
        yaw = [h[2] for h in self._head]
        p2p_p = max(pitch) - min(pitch)
        p2p_y = max(yaw) - min(yaw)
        ev = None
        pr = NOD_PRESETS.get(_nod_preset)
        nod = pr is not None and (
            count_swings(pitch, pr["double"]) >= GESTURE_MIN_SWINGS
            or quick_nod([h[0] for h in self._head], pitch, t, amp=pr["amp"], max_amp=pr["max_amp"],
                         max_s=pr["max_s"], ret=pr["ret"], ret_min=pr["ret_min"]))
        if nod and p2p_p >= GESTURE_DOMINANCE * p2p_y:
            ev = "nod"
        elif count_swings(yaw, SHAKE_AMP) >= GESTURE_MIN_SWINGS and p2p_y >= GESTURE_DOMINANCE * p2p_p:
            ev = "shake"
        if ev:
            self._last_gesture_t = t
            self._head.clear()
            return [ev]
        return []


def zigzag(x, amp: float) -> tuple[list[tuple[int, float]], int]:
    """Zig-zag with hysteresis: (pivots, direction).

    pivots are (index, value) of the confirmed turning points, starting with the extreme the
    first leg left from; every pair of consecutive pivots is one monotonic leg of at least
    `amp`. The last pivot is followed by the leg in progress (direction +1 / -1, 0 = no leg yet),
    which is itself at least `amp` long; its running extreme is not a pivot yet.
    """
    if not x:
        return [], 0
    lo = hi = x[0]
    lo_i = hi_i = 0
    direction = 0
    ext, ext_i = x[0], 0
    piv: list[tuple[int, float]] = []
    for i, v in enumerate(x):
        if direction == 0:
            if v < lo:
                lo, lo_i = v, i
            if v > hi:
                hi, hi_i = v, i
            if v - lo >= amp:
                direction, ext, ext_i = 1, v, i
                piv.append((lo_i, lo))
            elif hi - v >= amp:
                direction, ext, ext_i = -1, v, i
                piv.append((hi_i, hi))
        elif direction == 1:
            if v > ext:
                ext, ext_i = v, i
            elif ext - v >= amp:
                piv.append((ext_i, ext))
                direction, ext, ext_i = -1, v, i
        else:
            if v < ext:
                ext, ext_i = v, i
            elif v - ext >= amp:
                piv.append((ext_i, ext))
                direction, ext, ext_i = 1, v, i
    return piv, direction


def count_swings(x, amp: float) -> int:
    """Number of monotonic legs of at least `amp` (zig-zag with hysteresis)."""
    piv, _ = zigzag(x, amp)
    return len(piv)


def quick_nod(ts, x, t: float, amp: float = NOD_QUICK_AMP, max_amp: float = NOD_QUICK_MAX_AMP,
              max_s: float = NOD_QUICK_MAX_S, ret: float = NOD_QUICK_RETURN,
              ret_min: float = NOD_QUICK_RETURN_MIN) -> bool:
    """One leg out (`amp`..`max_amp`) and on its way back (at least `ret` of it and `ret_min`),
    within `max_s` of the head leaving its rest position.

    The out leg is the latest one: either the leg in progress (so the nod is caught as the head
    comes back up, without waiting for a full `amp` of return) or, failing that, the last
    confirmed leg."""
    piv, direction = zigzag(x, amp)
    if not piv:
        return False
    legs = []
    if direction:  # leg in progress: from the last pivot to its running extreme
        i0, v0 = piv[-1]
        seg = x[i0:]
        k = max(range(len(seg)), key=seg.__getitem__) if direction > 0 else min(range(len(seg)), key=seg.__getitem__)
        legs.append((i0, v0, i0 + k, seg[k]))
    if len(piv) >= 2:
        legs.append((*piv[-2], *piv[-1]))
    for i0, v0, i1, v1 in legs:
        out = abs(v1 - v0)
        if out < amp or out > max_amp:
            continue
        # the leg starts when the head leaves the rest level (the pivot can be an old noise dip)
        dep = i0
        for i in range(i1, i0 - 1, -1):
            if abs(x[i] - v0) <= 0.25 * out:
                dep = i
                break
        if t - ts[dep] > max_s:
            continue
        back = (v1 - x[-1]) if v1 > v0 else (x[-1] - v1)
        if back >= max(ret_min, ret * out):
            return True
    return False


# =============================================================================
# Offline helpers: recordings, templates, calibration, evaluation
# =============================================================================
_REPLAY_BGR = {}


def _dummy_bgr(aspect: float) -> np.ndarray:
    """Zero-byte array with the right (h, w) so FaceEvents sees the aspect ratio."""
    key = round(float(aspect), 4)
    if key not in _REPLAY_BGR:
        _REPLAY_BGR[key] = np.zeros((480, int(round(480 * aspect)), 0), dtype=np.uint8)
    return _REPLAY_BGR[key]


def save_recording(path, ts, landmarks: list, aspect: float, kind: str) -> None:
    """landmarks: list of (468,3) arrays or None. Stored as float32 with NaN for no face."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((len(landmarks), 468, 3), np.nan, dtype=np.float32)
    for i, lm in enumerate(landmarks):
        if lm is not None:
            arr[i] = lm
    np.savez_compressed(path, t=np.asarray(ts, dtype=np.float64), landmarks=arr,
                        aspect=np.float64(aspect), kind=np.str_(kind))


def load_recording(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {"t": z["t"], "landmarks": z["landmarks"], "aspect": float(z["aspect"]),
            "kind": str(z["kind"]) if "kind" in z.files else "", "path": str(path)}


def recording_frames(rec: dict):
    bgr = _dummy_bgr(rec.get("aspect", _DEFAULT_ASPECT))
    for t, lm in zip(rec["t"], rec["landmarks"]):
        yield Frame(t=float(t), bgr=bgr, landmarks=None if not np.isfinite(lm[0, 0]) else lm)


def replay(rec: dict, fe: FaceEvents, mode: str = "idle") -> list[tuple[float, str]]:
    fe.set_mode(mode)
    out = []
    for fr in recording_frames(rec):
        for ev in fe.feed(fr):
            out.append((fr.t, ev))
    return out


def track_features(rec: dict, still_speed: float = STILL_SPEED):
    """(t, smoothed features, speed, still) for the face frames of a recording."""
    tr = MouthTracker(still_speed)
    ts, fs, sp, st = [], [], [], []
    for fr in recording_frames(rec):
        if fr.landmarks is None:
            continue
        f, _ = measure(fr.landmarks, rec.get("aspect", _DEFAULT_ASPECT))
        still = tr.update(fr.t, f)
        ts.append(fr.t)
        fs.append(tr.ema.copy())
        sp.append(tr.speed)
        st.append(still)
    return np.array(ts), np.array(fs).reshape(-1, N_FEATURES), np.array(sp), np.array(st, dtype=bool)


def segment_active(ts: np.ndarray, still: np.ndarray, speed: np.ndarray, merge_gap_s: float = 0.35):
    """(onset, offset) of the main burst of mouth movement, or None."""
    act = ~still
    if not act.any():
        return None
    runs = []
    i = 0
    n = len(act)
    while i < n:
        if act[i]:
            j = i
            while j + 1 < n and act[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = [runs[0]]
    for a, b in runs[1:]:
        if ts[a] - ts[merged[-1][1]] <= merge_gap_s:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    best = max(merged, key=lambda r: speed[r[0]:r[1] + 1].sum())
    return float(ts[best[0]]), float(ts[best[1]])


def rest_noise_speeds(rec: dict, skip_s: float = 0.2, until_s: float = 0.9) -> np.ndarray:
    """Mouth speeds during the forced-still lead-in of a take (calibrate.py makes the user
    keep still for the first second): the landmark-jitter floor for this camera / light."""
    ts, _, sp, _ = track_features(rec)
    if len(ts) == 0:
        return np.array([])
    m = (ts >= ts[0] + skip_s) & (ts <= ts[0] + until_s)
    return sp[m]


def take_template(rec: dict, still_speed: float = STILL_SPEED, pad_s: float = WAKE_PAD_S):
    """(raw segment resampled to M points minus baseline, duration, rest speeds) or None."""
    ts, fs, sp, st = track_features(rec, still_speed)
    if len(ts) < 10:
        return None
    seg = segment_active(ts, st, sp)
    if seg is None:
        return None
    on, off = seg
    start, end = on - pad_s, off + pad_s
    rest = st & ((ts < on) | (ts > off))
    base = np.median(fs[rest], axis=0) if rest.sum() >= 3 else np.median(fs, axis=0)
    grid = np.linspace(start, end, WAKE_TEMPLATE_LEN)
    seq = smooth_seq(np.stack([np.interp(grid, ts, fs[:, d]) for d in range(N_FEATURES)], axis=-1) - base)
    return seq, end - start, sp[rest]


def build_templates(takes: list[dict], threshold: Optional[float] = None) -> Optional[dict]:
    """Feature templates from recorded takes (threshold optional; calibrate() sets it)."""
    noise = np.concatenate([rest_noise_speeds(r) for r in takes]) if takes else np.array([])
    if noise.size >= 10:
        still_speed = float(np.clip(STILL_NOISE_MULT * np.percentile(noise, 90), *STILL_SPEED_RANGE))
    else:
        still_speed = STILL_SPEED
    segs, durs = [], []
    for rec in takes:
        r = take_template(rec, still_speed)
        if r is None:
            print(f"[wake] no mouth movement found in {rec.get('path', 'take')}, skipped")
            continue
        segs.append(r[0])
        durs.append(r[1])
    if not segs:
        return None
    raw = np.stack(segs)  # (K, M, F), baseline-subtracted
    inner = raw[:, WAKE_TEMPLATE_LEN // 6: -WAKE_TEMPLATE_LEN // 6]
    scale = np.maximum(inner.reshape(-1, N_FEATURES).std(axis=0), 0.01)
    tpl = {
        "templates": (raw / scale).astype(np.float32),
        "durations": np.array(durs, dtype=np.float64),
        "scale": scale,
        "pad_s": np.float64(WAKE_PAD_S),
        "still_speed": np.float64(still_speed),
        "threshold": np.float64(threshold if threshold is not None else WAKE_DEFAULT_THRESHOLD),
    }
    return tpl


def score_trace(rec: dict, tpl: dict) -> list[tuple[float, float, bool]]:
    fe = FaceEvents(templates=tpl, threshold=-np.inf, record_scores=True)
    replay(rec, fe, "idle")
    return fe.scores


def triggers(trace, thr: float, refractory: float = WAKE_REFRACTORY_S) -> list[float]:
    """Times a FaceEvents with threshold thr would fire on this trace."""
    out, last = [], -1e9
    for t, s, ok in trace:
        if t - last < refractory:
            continue
        if ok and s < thr:
            out.append(t)
            last = t
    return out


def rec_minutes(rec: dict) -> float:
    t = rec["t"]
    return float(t[-1] - t[0]) / 60.0 if len(t) > 1 else 0.0


def calibrate(takes: list[dict], negatives: list[dict], log=print) -> Optional[dict]:
    """Templates from all takes + a threshold that catches every take in leave-one-out
    while giving zero false triggers on the negatives, with a margin."""
    if not takes:
        log("no takes")
        return None
    # leave-one-out best (eligible) score per take
    pos = []
    for i, rec in enumerate(takes):
        others = takes[:i] + takes[i + 1:]
        tpl_i = build_templates(others) if others else None
        if tpl_i is None:
            pos.append(np.inf)
            continue
        sc = [s for _, s, ok in score_trace(rec, tpl_i) if ok]
        pos.append(min(sc) if sc else np.inf)
    pos = np.array(pos)
    tpl = build_templates(takes)
    if tpl is None:
        log("no usable takes (no mouth movement found)")
        return None
    neg_traces = [score_trace(r, tpl) for r in negatives]
    neg_scores = [s for tr in neg_traces for _, s, ok in tr if ok]
    neg_min = min(neg_scores) if neg_scores else np.inf
    neg_minutes = sum(rec_minutes(r) for r in negatives)
    finite = pos[np.isfinite(pos)]
    pos_max = float(finite.max()) if finite.size else WAKE_DEFAULT_THRESHOLD
    if not np.isfinite(neg_min):
        thr = pos_max * (1 + 2 * WAKE_THR_MARGIN)
        note = "no negatives: threshold = worst take x1.2"
    elif pos_max * (1 + WAKE_THR_MARGIN) < neg_min * (1 - WAKE_THR_MARGIN):
        thr = 0.5 * (pos_max + neg_min)
        note = "separable: threshold midway between worst take and closest negative"
    else:
        thr = neg_min * (1 - WAKE_THR_MARGIN)
        note = "NOT separable: threshold set for zero false triggers; some takes will be missed"
    tpl["threshold"] = np.float64(thr)
    tpl["loo_scores"] = pos
    tpl["neg_min"] = np.float64(neg_min)
    hits = int((pos < thr).sum())
    ft = sum(len(triggers(tr, thr)) for tr in neg_traces)
    log(f"LOO take scores: {np.round(pos, 3).tolist()}")
    log(f"closest negative score: {neg_min:.3f}   worst take: {pos_max:.3f}")
    log(f"threshold {thr:.3f} ({note})")
    log(f"hit rate (leave-one-out): {hits}/{len(pos)}")
    if neg_minutes > 0:
        log(f"false triggers on negatives: {ft} in {neg_minutes:.1f} min = {ft / neg_minutes:.2f}/min")
    return tpl
