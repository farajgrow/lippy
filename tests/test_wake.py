"""Synthetic tests for lippy/wake.py (no camera).

A tiny 3-D face model (eyes, nose tip, lips) is posed (pitch/yaw), projected to a 640x480
image and written into the FaceMesh indices wake.py reads; the mouth is animated with a
"hey lippy"-shaped pattern (open -> spread -> pressed "pp" -> spread), random chatter or rest.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from lippy import config
from lippy import wake
from lippy.types import Frame

W, H = 640, 480
K_PX = 12.0  # pixels per cm
BGR = np.zeros((H, W, 3), dtype=np.uint8)
REST = (0.05, 5.0, 1.0)  # open, width, lip thickness (cm)


def face(open_=0.05, width=5.0, thick=1.0, pitch=0.0, yaw=0.0, cx=320.0, cy=200.0, rng=None, jitter_px=0.4):
    pts = {}
    pts[33] = (-4.5, 0, 0)
    pts[263] = (4.5, 0, 0)
    pts[133] = (-1.5, 0, 0.3)
    pts[362] = (1.5, 0, 0.3)
    pts[1] = (0, 4.5, 3.0)
    pts[152] = (0, 11.0, 0.5)
    pts[10] = (0, -5.0, 0.5)
    pts[234] = (-7.0, 3.0, -3.0)
    pts[454] = (7.0, 3.0, -3.0)
    my = 7.5
    pts[61] = (-width / 2, my, 0.3)
    pts[291] = (width / 2, my, 0.3)
    for x, iu, il, ou, ol in zip((-0.8, 0, 0.8), wake.INNER_UP, wake.INNER_LO, wake.OUTER_UP, wake.OUTER_LO):
        pts[iu] = (x, my - open_ / 2, 1.0)
        pts[il] = (x, my + open_ / 2, 1.0)
        pts[ou] = (x, my - open_ / 2 - 0.45 * thick, 1.0)
        pts[ol] = (x, my + open_ / 2 + 0.55 * thick, 1.0)
    P = np.zeros((468, 3))
    P[:, 0] = np.linspace(-6, 6, 468)
    P[:, 1] = np.linspace(-4, 10, 468)
    for i, v in pts.items():
        P[i] = v
    cp, sp = math.cos(pitch), math.sin(pitch)
    y = P[:, 1] * cp + P[:, 2] * sp
    z = -P[:, 1] * sp + P[:, 2] * cp
    cyw, syw = math.cos(yaw), math.sin(yaw)
    x = P[:, 0] * cyw + z * syw
    z = -P[:, 0] * syw + z * cyw
    px = cx + x * K_PX
    py = cy + y * K_PX
    pz = -z * K_PX
    if rng is not None and jitter_px > 0:
        px = px + rng.normal(0, jitter_px, 468)
        py = py + rng.normal(0, jitter_px, 468)
    return np.stack([px / W, py / H, pz / W], axis=1).astype(np.float32)


# --- mouth animations: functions of time returning (open, width, thick) arrays ----------
HEY_LIPPY = [  # (fraction of duration, open, width, thick)
    (0.00, *REST),
    (0.20, 1.40, 5.6, 1.0),   # "hey"
    (0.40, 0.60, 5.4, 1.0),   # "l"
    (0.50, 0.40, 5.9, 1.0),   # "i"
    (0.68, 0.00, 5.2, 0.45),  # "pp": lips pressed
    (0.85, 0.35, 6.0, 1.0),   # "y"
    (1.00, *REST),
]


def _smooth_interp(tq, tk, vk):
    """Cosine interpolation between keyframes (mouth moves smoothly)."""
    tq = np.asarray(tq, dtype=float)
    idx = np.clip(np.searchsorted(tk, tq) - 1, 0, len(tk) - 2)
    t0, t1 = tk[idx], tk[idx + 1]
    u = np.clip((tq - t0) / np.maximum(t1 - t0, 1e-9), 0, 1)
    u = 0.5 - 0.5 * np.cos(np.pi * u)
    return vk[idx] + (vk[idx + 1] - vk[idx]) * u[:, None]


def hey_lippy_keys(rng, dur=None):
    dur = dur if dur is not None else rng.uniform(0.85, 1.2)
    amp = rng.uniform(0.85, 1.15)
    tk = np.array([k[0] for k in HEY_LIPPY])
    inner = tk[1:-1] + rng.normal(0, 0.03, len(tk) - 2)
    tk = np.concatenate([[0], np.sort(np.clip(inner, 0.05, 0.95)), [1]]) * dur
    vk = np.array([k[1:] for k in HEY_LIPPY], dtype=float)
    rest = np.array(REST)
    vk = rest + (vk - rest) * amp
    vk[:, 0] = np.maximum(vk[:, 0], 0)
    return tk, vk


def chatter_keys(rng, dur, pauses=True):
    tk, vk, t = [0.0], [REST], 0.0
    while t < dur:
        if pauses and rng.random() < 0.15:
            t += rng.uniform(0.2, 0.9)
            tk.append(t)
            vk.append(REST)
            continue
        t += rng.uniform(0.12, 0.3)
        if rng.random() < 0.25:
            v = (0.0, rng.uniform(4.8, 5.4), rng.uniform(0.4, 0.6))
        else:
            v = (rng.uniform(0.1, 1.5), rng.uniform(4.6, 6.2), 1.0)
        tk.append(t)
        vk.append(v)
    tk.append(t + 0.25)
    vk.append(REST)
    return np.array(tk), np.array(vk, dtype=float)


class Stream:
    """Builds a timeline of segments and yields Frames."""

    def __init__(self, fps=25.0, seed=0):
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.segments = []  # (start, end, fn(t_local)->(N,3) mouth)  ; head fn separate
        self.t = 0.0
        self.marks = {}

    def rest(self, dur):
        self.segments.append((self.t, self.t + dur, None, None))
        self.t += dur
        return self

    def keys(self, tk, vk, name=None):
        if name:
            self.marks[name] = (self.t, self.t + tk[-1])
        self.segments.append((self.t, self.t + tk[-1], tk, vk))
        self.t += tk[-1]
        return self

    def mouth_at(self, t):
        for a, b, tk, vk in self.segments:
            if a <= t < b:
                if tk is None:
                    return np.array(REST)
                return _smooth_interp([t - a], tk, vk)[0]
        return np.array(REST)

    def frames(self, head=None, face_missing=None, t0=100.0):
        n = int(self.t * self.fps)
        for i in range(n):
            t = i / self.fps
            o, w, th = self.mouth_at(t)
            pitch, yaw = head(t) if head else (0.0, 0.0)
            lm = face(o, w, th, pitch, yaw, rng=self.rng)
            if face_missing and face_missing(t):
                lm = None
            yield Frame(t=t0 + t, bgr=BGR, landmarks=lm)


def run(fe, frames):
    out = []
    for fr in frames:
        for ev in fe.feed(fr):
            out.append((fr.t, ev))
    return out


def to_rec(stream, **kw):
    ts, lms = [], []
    for fr in stream.frames(**kw):
        ts.append(fr.t)
        lms.append(fr.landmarks)
    arr = np.full((len(lms), 468, 3), np.nan, dtype=np.float32)
    for i, lm in enumerate(lms):
        if lm is not None:
            arr[i] = lm
    return {"t": np.array(ts), "landmarks": arr, "aspect": W / H, "kind": "", "path": "synthetic"}


def take_rec(seed):
    rng = np.random.default_rng(1000 + seed)
    s = Stream(seed=seed).rest(1.0).keys(*hey_lippy_keys(rng)).rest(0.8)
    return to_rec(s)


def negative_rec(seed, dur=60.0):
    rng = np.random.default_rng(2000 + seed)
    s = Stream(seed=seed).rest(1.0).keys(*chatter_keys(rng, dur))
    return to_rec(s)


@pytest.fixture(scope="module")
def tpl():
    takes = [take_rec(i) for i in range(8)]
    negs = [negative_rec(0, 60.0)]
    t = wake.calibrate(takes, negs, log=lambda *a: print(*a))
    assert t is not None
    return t


# --- measurement ---------------------------------------------------------------
def test_features_scale_invariant_and_track_mouth():
    a, _ = wake.measure(face(1.0, 5.0, 1.0), W / H)
    lm_small = face(1.0, 5.0, 1.0)
    # same face half the size, elsewhere in the image
    c = lm_small.copy()
    c[:, 0] = (c[:, 0] - 0.5) * 0.5 + 0.3
    c[:, 1] = (c[:, 1] - 0.4) * 0.5 + 0.6
    c[:, 2] *= 0.5
    b, _ = wake.measure(c, W / H)
    assert np.allclose(a, b, atol=1e-5)
    o, _ = wake.measure(face(0.0, 5.0, 0.4), W / H)
    assert o[0] < a[0] and o[2] < a[2]
    # head turn barely changes mouth-size normalisation
    y, _ = wake.measure(face(1.0, 5.0, 1.0, yaw=0.3), W / H)
    assert abs(y[0] - a[0]) / a[0] < 0.05


def test_dtw_identity_and_band():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(3, 32, 3))
    Q = np.concatenate([T[:1], rng.normal(size=(1, 32, 3))])
    d = wake.dtw_batch(T, Q, 8)
    assert d.shape == (2, 3)
    assert d[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert d[1].min() > 0.5
    # matches a plain double-loop banded DTW
    A, B = rng.normal(size=(1, 32, 3)), rng.normal(size=(1, 32, 3))
    D = np.full((33, 33), np.inf)
    D[0, 0] = 0
    for i in range(1, 33):
        for j in range(1, 33):
            c = np.linalg.norm(A[0, i - 1] - B[0, j - 1]) if abs(i - j) <= 8 else wake.DTW_BIG
            D[i, j] = c + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    assert wake.dtw_batch(A, B, 8)[0, 0] == pytest.approx(D[32, 32] / 32)
    # a time-warped copy is much closer than an unrelated sequence
    x = np.sin(np.linspace(0, 6, 32))[:, None].repeat(3, 1)
    xw = np.sin(6 * np.linspace(0, 1, 32) ** 1.3)[:, None].repeat(3, 1)
    assert wake.dtw_batch(x[None], xw[None], 8)[0, 0] < 0.1


def test_no_templates_never_wakes(tmp_path):
    fe = wake.FaceEvents(templates_path=tmp_path / "missing.npz")
    assert not fe.has_templates
    s = Stream(seed=5).rest(1.0).keys(*hey_lippy_keys(np.random.default_rng(5))).rest(1.0)
    assert run(fe, s.frames()) == []


# --- wake ------------------------------------------------------------------------
def test_wake_fires_on_pattern_after_stillness(tpl):
    hits = 0
    for seed in range(50, 60):
        rng = np.random.default_rng(seed)
        s = Stream(seed=seed).rest(2.0).keys(*hey_lippy_keys(rng), name="w").rest(1.5)
        fe = wake.FaceEvents(templates=tpl)
        evs = run(fe, s.frames(t0=0.0))
        a, b = s.marks["w"]
        ok = [t for t, e in evs if e == "wake" and a < t < b + 0.8]
        assert all(e == "wake" for _, e in evs)
        assert len(evs) <= 1
        hits += bool(ok)
    assert hits >= 9, hits


def test_wake_variable_fps(tpl):
    hits = 0
    for seed in range(60, 65):
        rng = np.random.default_rng(seed)
        s = Stream(fps=30.0, seed=seed).rest(2.0).keys(*hey_lippy_keys(rng)).rest(1.5)
        hits += bool(run(wake.FaceEvents(templates=tpl), s.frames()))
    assert hits >= 4


def test_no_wake_on_chatter(tpl):
    rec = negative_rec(7, 120.0)
    fe = wake.FaceEvents(templates=tpl)
    evs = wake.replay(rec, fe, "idle")
    assert evs == []


def test_no_wake_when_still(tpl):
    s = Stream(seed=3).rest(20.0)
    assert run(wake.FaceEvents(templates=tpl), s.frames()) == []


def test_no_wake_without_pre_stillness(tpl):
    fired = 0
    for seed in range(70, 75):
        rng = np.random.default_rng(seed)
        s = Stream(seed=seed).rest(1.0).keys(*chatter_keys(rng, 3.0, pauses=False))
        s.segments[-1] = (s.segments[-1][0], s.segments[-1][1] - 0.25, s.segments[-1][2][:-1], s.segments[-1][3][:-1])
        s.t -= 0.25
        s.keys(*hey_lippy_keys(rng)).rest(1.0)
        fired += bool(run(wake.FaceEvents(templates=tpl), s.frames()))
    assert fired == 0


def test_refractory_and_save_load(tpl, tmp_path, monkeypatch):
    monkeypatch.setattr(wake.config, "WAKE_ENABLED", True)
    p = tmp_path / "t.npz"
    wake.save_templates(tpl, p)
    fe = wake.FaceEvents(templates_path=p)
    assert fe.has_templates and fe.threshold == pytest.approx(float(tpl["threshold"]))
    rng = np.random.default_rng(80)
    s = (Stream(seed=80).rest(2.0).keys(*hey_lippy_keys(rng, 0.85)).rest(0.6)
         .keys(*hey_lippy_keys(rng, 0.85)).rest(1.0))
    evs = run(fe, s.frames())
    # the second phrase starts inside the refractory period: no wake before it expires
    assert evs and evs[0][0] < 103.5
    assert all(b[0] - a[0] >= wake.WAKE_REFRACTORY_S for a, b in zip(evs, evs[1:]))
    # after the refractory period a new phrase wakes again
    s2 = Stream(seed=81).rest(2.0).keys(*hey_lippy_keys(rng)).rest(1.0)
    assert len(run(fe, s2.frames(t0=200.0))) == 1


def test_wake_matching_skipped_while_hey_lippy_is_off(tpl, tmp_path, monkeypatch):
    p = tmp_path / "t.npz"
    wake.save_templates(tpl, p)
    fe = wake.FaceEvents(templates_path=p)          # the app's FaceEvents: follows the setting
    calls = []
    real = fe._match
    monkeypatch.setattr(fe, "_match", lambda t: calls.append(t) or real(t))
    rng = np.random.default_rng(80)
    s = Stream(seed=80).rest(2.0).keys(*hey_lippy_keys(rng, 0.85)).rest(1.0)
    monkeypatch.setattr(wake.config, "WAKE_ENABLED", False)
    assert not any(e[1] == "wake" for e in run(fe, s.frames())) and not calls
    monkeypatch.setattr(wake.config, "WAKE_ENABLED", True)
    s2 = Stream(seed=81).rest(2.0).keys(*hey_lippy_keys(rng)).rest(1.0)
    assert len(run(fe, s2.frames(t0=200.0))) == 1 and calls


def test_recording_roundtrip(tmp_path):
    s = Stream(seed=9).rest(0.5)
    frs = list(s.frames(face_missing=lambda t: 0.2 < t < 0.3))
    p = tmp_path / "take_00.npz"
    wake.save_recording(p, [f.t for f in frs], [f.landmarks for f in frs], W / H, "take")
    rec = wake.load_recording(p)
    assert rec["kind"] == "take" and len(rec["t"]) == len(frs)
    got = [f.landmarks is None for f in wake.recording_frames(rec)]
    assert got == [f.landmarks is None for f in frs]


# --- endpointing -------------------------------------------------------------------
def test_end_after_stillness():
    rng = np.random.default_rng(11)
    s = Stream(seed=11).keys(*chatter_keys(rng, 2.0, pauses=False), name="talk").rest(3.0)
    fe = wake.FaceEvents(templates={})  # no templates needed
    fe.set_mode("listening")
    evs = run(fe, s.frames(t0=0.0))
    assert [e for _, e in evs] == ["end"]
    talk_end = s.marks["talk"][1]
    assert config.END_STILL_S <= evs[0][0] - talk_end + 0.25 <= config.END_STILL_S + 0.7, evs


def test_end_not_during_short_pause():
    rng = np.random.default_rng(12)
    s = (Stream(seed=12).keys(*chatter_keys(rng, 1.5, pauses=False)).rest(0.6)
         .keys(*chatter_keys(rng, 1.5, pauses=False), name="b").rest(2.5))
    fe = wake.FaceEvents(templates={})
    fe.set_mode("listening")
    evs = run(fe, s.frames(t0=0.0))
    assert len(evs) == 1 and evs[0][0] > s.marks["b"][1]


def test_end_max_utterance_and_no_speech_and_face_lost():
    rng = np.random.default_rng(13)
    fe = wake.FaceEvents(templates={})
    fe.set_mode("listening")
    s = Stream(seed=13).keys(*chatter_keys(rng, config.MAX_UTTERANCE_S + 3, pauses=False))
    evs = run(fe, s.frames(t0=0.0))
    assert len(evs) == 1 and abs(evs[0][0] - config.MAX_UTTERANCE_S) < 0.1

    fe.set_mode("listening")
    evs = run(fe, Stream(seed=14).rest(10.0).frames(t0=50.0))
    assert len(evs) == 1 and abs(evs[0][0] - 50.0 - wake.LISTEN_NO_SPEECH_S) < 0.1

    fe.set_mode("listening")
    s = Stream(seed=15).keys(*chatter_keys(rng, 4.0, pauses=False))
    evs = run(fe, s.frames(t0=100.0, face_missing=lambda t: t > 1.0))
    assert len(evs) == 1 and 2.0 <= evs[0][0] - 100.0 <= 2.2


def test_mouth_activity_range():
    rng = np.random.default_rng(16)
    fe = wake.FaceEvents(templates={})
    run(fe, Stream(seed=16).rest(1.0).frames())
    assert fe.mouth_activity() < 0.15
    peak = 0.0
    for fr in Stream(seed=17).keys(*chatter_keys(rng, 1.0, pauses=False)).frames(t0=110.0):
        fe.feed(fr)
        peak = max(peak, fe.mouth_activity())
    assert 0.3 < peak <= 1.0


# --- head gestures -------------------------------------------------------------------
def _gesture(head, dur=2.0, seed=20, mouth=False):
    s = Stream(seed=seed)
    if mouth:
        s.keys(*chatter_keys(np.random.default_rng(seed), dur, pauses=False))
    else:
        s.rest(dur)
    fe = wake.FaceEvents(templates={})
    fe.set_mode("preview")
    return [e for _, e in run(fe, s.frames(head=head))]


def test_nod_detected():
    deg = math.radians
    evs = _gesture(lambda t: (deg(12) * max(0.0, math.sin(2 * math.pi * 2.0 * t)) if t > 0.3 else 0.0, 0.0))
    assert evs and evs[0] == "nod" and "shake" not in evs
    evs = _gesture(lambda t: (deg(10) * math.sin(2 * math.pi * 1.8 * t), deg(1) * math.sin(5 * t)), mouth=True)
    assert evs and evs[0] == "nod" and "shake" not in evs


def test_shake_detected():
    deg = math.radians
    evs = _gesture(lambda t: (deg(1.5) * math.sin(3 * t), deg(15) * math.sin(2 * math.pi * 2.0 * t)))
    assert evs and evs[0] == "shake" and "nod" not in evs


def test_small_motion_and_single_glance_ignored():
    deg = math.radians
    rng = np.random.default_rng(21)
    ph = rng.uniform(0, 6.28, 4)
    jitter = lambda t: (deg(2) * math.sin(2 * math.pi * 2.0 * t + ph[0]) + deg(1) * math.sin(7 * t + ph[1]),
                        deg(2) * math.sin(2 * math.pi * 2.3 * t + ph[2]) + deg(1) * math.sin(9 * t + ph[3]))
    assert _gesture(jitter, dur=10.0) == []
    # look to the side and back once; look down at the keyboard and back once
    glance = lambda t: (0.0, deg(30) * math.sin(math.pi * min(t, 1.5) / 1.5))
    assert _gesture(glance, dur=3.0) == []
    down = lambda t: (deg(20) * math.sin(math.pi * min(t, 1.0) / 1.0), 0.0)
    assert _gesture(down, dur=3.0) == []


def test_off_mode_ignores_everything(tpl):
    fe = wake.FaceEvents(templates=tpl)
    fe.set_mode("off")
    rng = np.random.default_rng(30)
    s = Stream(seed=30).rest(2.0).keys(*hey_lippy_keys(rng)).rest(1.0)
    assert run(fe, s.frames()) == []
    with pytest.raises(ValueError):
        fe.set_mode("bogus")


# --- cost ------------------------------------------------------------------------------
def test_feed_cost(tpl):
    rng = np.random.default_rng(40)
    s = Stream(seed=40).rest(1.0).keys(*chatter_keys(rng, 20.0, pauses=True))
    frames = list(s.frames())
    fe = wake.FaceEvents(templates=tpl)
    times = []
    for fr in frames:
        t0 = time.perf_counter()
        fe.feed(fr)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000
    print(f"\nfeed() idle: mean {times.mean():.3f} ms, p95 {np.percentile(times, 95):.3f} ms, "
          f"max {times.max():.3f} ms over {len(times)} frames ({len(tpl['templates'])} templates)")
    assert np.percentile(times, 95) < 10.0
    assert times.mean() < 5.0


# --- single quick nod ------------------------------------------------------------------
def _bump(deg_amp, start, dur, sign=1.0):
    """Raised-cosine excursion: out and back once, `dur` seconds long, starting at `start`."""
    a = math.radians(deg_amp)

    def f(t):
        u = (t - start) / dur
        return sign * a * 0.5 * (1 - math.cos(2 * math.pi * u)) if 0.0 <= u <= 1.0 else 0.0
    return f


def _gesture_times(head, dur=3.0, seed=40, mouth=False):
    s = Stream(seed=seed)
    if mouth:
        s.keys(*chatter_keys(np.random.default_rng(seed), dur, pauses=False))
    else:
        s.rest(dur)
    fe = wake.FaceEvents(templates={})
    fe.set_mode("preview")
    return [(t - 100.0, e) for t, e in run(fe, s.frames(head=head))]


@pytest.mark.parametrize("deg_amp,dur", [(6.0, 0.4), (7.0, 0.5), (8.0, 0.6), (12.0, 0.5)])
def test_single_quick_nod_fires_promptly(deg_amp, dur):
    nod = _bump(deg_amp, 1.0, dur)
    evs = _gesture_times(lambda t: (nod(t), 0.0))
    assert [e for _, e in evs] == ["nod"]
    assert evs[0][0] - 1.0 <= 0.6  # from the start of the nod


def test_single_quick_nod_while_mouth_moves_and_small_yaw():
    nod = _bump(8.0, 1.2, 0.5)
    evs = _gesture_times(lambda t: (nod(t), math.radians(0.8) * math.sin(3 * t)), mouth=True)
    assert [e for _, e in evs] == ["nod"]


def test_quick_nod_rejects_drift_shake_mouth_and_tiny_dips():
    deg = math.radians
    # slow drift down ~6 degrees over 2 s and back
    assert _gesture_times(_lambda_pitch(_bump(6.0, 0.3, 4.0)), dur=5.0) == []
    # slowish look down and back (1.4 s), nod-sized
    assert _gesture_times(_lambda_pitch(_bump(5.0, 0.5, 1.4))) == []
    # a single quick dip too small to be a nod (~2 degrees)
    assert _gesture_times(_lambda_pitch(_bump(2.0, 1.0, 0.5))) == []
    # a big quick look down at the keyboard and back (~20 degrees)
    assert _gesture_times(_lambda_pitch(_bump(20.0, 1.0, 0.8))) == []
    # mouth-only motion: talking with the head still
    assert _gesture_times(None, dur=6.0, mouth=True) == []
    # a single quick glance sideways and back with a little pitch wobble
    side = _bump(10.0, 1.0, 0.6)
    assert _gesture_times(lambda t: (deg(1.5) * math.sin(4 * t), side(t))) == []


def test_shake_with_some_pitch_is_not_a_nod():
    deg = math.radians
    evs = _gesture_times(lambda t: (deg(3.0) * math.sin(2 * math.pi * 2.0 * t + 0.7),
                                    deg(15) * math.sin(2 * math.pi * 2.0 * t)))
    assert evs and evs[0][1] == "shake" and "nod" not in [e for _, e in evs]
    # a single sideways turn-and-back is not a shake either (shake still needs 3 legs)
    side = _bump(12.0, 1.0, 0.5)
    assert _gesture_times(lambda t: (0.0, side(t))) == []


def _lambda_pitch(f):
    return lambda t: (f(t), 0.0)


# --- nod sensitivity presets --------------------------------------------------------------
@pytest.fixture
def nod_preset():
    yield wake.set_nod_sensitivity
    wake.set_nod_sensitivity("normal")


def _nods(deg_amp, dur=0.5):
    b = _bump(deg_amp, 1.0, dur)
    return [e for _, e in _gesture_times(lambda t: (b(t), 0.0))]


def test_nod_presets_order_small_nod(nod_preset):
    # a ~5 degree nod is enough only for High; a ~7 degree one for High and Normal, not Low
    nod_preset("high")
    assert _nods(5.0) == ["nod"]
    nod_preset("normal")
    assert _nods(5.0) == []
    assert _nods(7.0) == ["nod"]
    nod_preset("low")
    assert _nods(7.0) == []
    assert _nods(10.0) == ["nod"]


def test_nod_presets_all_take_a_clear_nod_except_off(nod_preset):
    for p in ("high", "normal", "low"):
        nod_preset(p)
        assert _nods(12.0) == ["nod"], p
    nod_preset("off")
    assert _nods(8.0) == []


def test_high_preset_still_rejects_drift_and_keyboard_glance(nod_preset):
    nod_preset("high")
    assert _gesture_times(_lambda_pitch(_bump(6.0, 0.3, 4.0)), dur=5.0) == []
    assert _gesture_times(_lambda_pitch(_bump(20.0, 1.0, 0.8))) == []
    assert _gesture_times(None, dur=6.0, mouth=True) == []


def test_off_preset_keeps_shake(nod_preset):
    nod_preset("off")
    deg = math.radians
    evs = _gesture_times(lambda t: (0.0, deg(15) * math.sin(2 * math.pi * 2.0 * t)))
    assert "shake" in [e for _, e in evs]


def test_normalize_nod_sensitivity():
    assert wake.normalize_nod_sensitivity("HIGH") == "high"
    assert wake.normalize_nod_sensitivity(None) == "normal"
    assert wake.normalize_nod_sensitivity("bogus") == "normal"


def test_no_nod_in_the_first_moment_of_a_preview():
    # a nod-shaped head movement right as the preview appears (head settling) is ignored
    early = _bump(10.0, 0.05, 0.4)
    assert _gesture_times(lambda t: (early(t), 0.0)) == []
