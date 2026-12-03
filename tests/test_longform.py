"""Long dictations (lippy/longform.py): segmenter, chunk crops, incremental reading, combining,
the app's short-clip passthrough and the multi-piece cleanup prompt. No model, no camera."""
import argparse
import sys
import threading
import types

import numpy as np
import pytest

from lippy import config, longform
from lippy.longform import Chunk, LongDictation, Segmenter, combine, segment
from lippy.types import AppContext, Frame, Hypothesis, Style, Utterance


@pytest.fixture(autouse=True)
def _long_min_10s(monkeypatch):
    # These tests' synthetic clips were sized for a 10 s cut-over; the shipped value is 25 s
    # (see longform.LONG_MIN_S). The routing logic is the same at any threshold.
    monkeypatch.setattr(longform, "LONG_MIN_S", 10.0)

FPS = config.FPS


def speech(pattern):
    """[(seconds, moving?), ...] -> per-frame (t, speed, still) at 25 fps."""
    ts, sp, st = [], [], []
    for secs, moving in pattern:
        for _ in range(int(round(secs * FPS))):
            ts.append(len(ts) / FPS)
            sp.append(0.6 if moving else 0.05)
            st.append(not moving)
    return ts, sp, st


# --- segmenter ---------------------------------------------------------------------------
def test_cuts_land_in_pauses_after_min_length():
    # 2 s talk, short pause (too early to cut), 2 s talk, pause, 4 s talk, pause, 1 s talk
    ts, sp, st = speech([(2, True), (0.4, False), (2, True), (0.5, False), (4, True), (0.5, False), (1, True)])
    chunks = segment(ts, sp, st)
    assert len(chunks) == 3
    first, second, tail = chunks
    # first cut: inside the second pause (4.4..4.9 s), not the first one (before CHUNK_MIN_S)
    assert 4.4 <= ts[first.end] <= 4.9 and not first.forced
    assert 8.9 <= ts[second.end] <= 9.4
    assert [c.start for c in chunks[1:]] == [c.end for c in chunks[:-1]]      # contiguous, no gaps
    assert tail.end == len(ts) and tail.hi == len(ts)
    for c in chunks[:-1]:
        assert longform.CHUNK_MIN_S <= (c.end - c.start) / FPS <= longform.CHUNK_MAX_S


def test_padding_on_both_sides():
    ts, sp, st = speech([(3.5, True), (0.6, False), (3.5, True)])
    a, b = segment(ts, sp, st)
    pad = int(round(longform.PAD_S * FPS))
    assert a.lo == 0 and a.hi == a.end + pad
    assert b.lo == b.start - pad and b.hi == len(ts)
    # the cut is in the pause, and the frames read after it (the padding) are still mouth
    assert st[a.end] and all(st[i] for i in range(a.end, a.hi))


def test_no_pause_forces_cut_at_stillest_point_within_bounds():
    ts, sp, st = speech([(25, True)])
    sp[int(6.0 * FPS)] = 0.25          # a near-pause at 6 s (still not "still")
    chunks = segment(ts, sp, st)
    assert chunks[0].forced and abs(ts[chunks[0].end] - 6.0) <= 0.1
    for c in chunks[:-1]:
        assert c.forced
        assert longform.CHUNK_MIN_S <= (c.end - c.start) / FPS <= longform.CHUNK_MAX_S + 0.05
    assert chunks[-1].end == len(ts)


def test_long_pause_closes_once():
    ts, sp, st = speech([(4, True), (3, False), (4, True)])
    chunks = segment(ts, sp, st)
    # one cut early in the pause, and the rest of the pause as a chunk of its own (never read),
    # not a cut every PAUSE_S
    assert len(chunks) == 3
    talk1, pause, talk2 = chunks
    assert all(st[i] for i in range(pause.start, pause.end))
    resume = int(7 * FPS)                                   # speech starts again at 7 s
    assert talk2.start == resume - int(round(longform.PAD_S * FPS))


def test_online_push_returns_closed_chunks_as_they_happen():
    ts, sp, st = speech([(3.5, True), (0.6, False), (3.5, True)])
    seg = Segmenter()
    closed_at = []
    for i, (t, s, still) in enumerate(zip(ts, sp, st)):
        if seg.push(t, s, still):
            closed_at.append(t)
    assert len(closed_at) == 1
    assert 3.5 + longform.PAUSE_S - 0.05 <= closed_at[0] <= 3.5 + longform.PAUSE_S + 0.1   # no look-ahead
    assert seg.finish().end == len(ts)
    assert seg.finish() is None


# --- crops / speech check / combine ---------------------------------------------------------
def _frame(t, mouth_val=None, lm=True, bgr=True):
    m = None if mouth_val is None else np.full((96, 96), mouth_val, np.uint8)
    return Frame(t=t, bgr=np.zeros((4, 4, 3), np.uint8) if bgr else None,
                 landmarks=np.zeros((468, 3), np.float32) if lm else None, mouth=m)


def test_chunk_mouths_trims_and_holds():
    fr = [_frame(0, None), _frame(1, 5), _frame(2, None), _frame(3, 7), _frame(4, None)]
    m = longform.chunk_mouths(fr)
    assert m.shape == (3, 96, 96) and [int(x[0, 0]) for x in m] == [5, 5, 7]
    assert longform.chunk_mouths([_frame(0, None)]) is None


def test_chunk_has_speech():
    fr = [_frame(i / FPS, 1) for i in range(50)]
    assert not longform.chunk_has_speech(fr, [True] * 50)
    assert longform.chunk_has_speech(fr, [True] * 40 + [False] * 10)


def test_use_long_path_rule():
    assert not longform.use_long_path(9.99)
    assert longform.use_long_path(longform.LONG_MIN_S)
    assert longform.use_long_path(4.0, compacted=True)


def test_combine():
    a = [Hypothesis("open the", -1.0), Hypothesis("open a", -2.0)]
    b = [Hypothesis("pull request", -1.5)]
    assert combine([]) == [] and combine([[], []]) == []
    single = combine([a, []])
    assert single == a and not hasattr(single, "chunks")        # one piece: a plain list, unchanged
    multi = combine([a, b])
    assert [h.text for h in multi] == ["open the pull request", "open a pull request"]
    assert multi[0].score == pytest.approx(-2.5)
    assert multi.chunks == [a, b] and longform.is_multi(multi)
    dup = combine([[Hypothesis("x", 0), Hypothesis("x", -1)], [Hypothesis("y", 0)]])
    assert [h.text for h in dup] == ["x y"]


# --- LongDictation bookkeeping -----------------------------------------------------------------
class Reads:
    def __init__(self, lock):
        self.lock, self.calls = lock, []

    def __call__(self, mouths):
        assert self.lock.locked()                # always under the app's reader lock
        self.calls.append(len(mouths))
        return [Hypothesis(f"chunk {len(self.calls)}", -1.0)]


def _session(pattern, **kw):
    ts, sp, st = speech(pattern)
    by_t = {round(t, 4): (s, still) for t, s, still in zip(ts, sp, st)}
    lock = threading.Lock()
    reads = Reads(lock)
    frames = []
    ld = LongDictation(frames, reads, lock=lock, speed_fn=lambda f: by_t[round(f.t, 4)], **kw)
    return ts, frames, ld, reads


def _feed(frames, ts, upto_s):
    while len(frames) < len(ts) and ts[len(frames)] <= upto_s:
        frames.append(_frame(ts[len(frames)], 9))


def test_no_reading_before_long_min_then_one_chunk_per_step():
    ts, frames, ld, reads = _session([(3.5, True), (0.6, False), (3.5, True), (0.6, False),
                                      (3.5, True), (0.6, False), (3, True)])
    _feed(frames, ts, 9.0)
    ld.step()
    assert len(ld.results) == 2 and reads.calls == [] and not ld.engaged     # closed, not read yet
    assert ld.compacted == 0 and all(f.bgr is not None for f in frames)
    _feed(frames, ts, 10.5)
    ld.step()
    assert ld.engaged and len(reads.calls) == 1 and ld.results[0].background
    ld.step()
    assert len(reads.calls) == 2
    ld.step()
    assert len(reads.calls) == 2            # chunk 3 isn't closed yet
    _feed(frames, ts, ts[-1])
    res = ld.finish()
    assert [r.hyps[0].text for r in res] == ["chunk 1", "chunk 2", "chunk 3", "chunk 4"]
    assert [r.background for r in res] == [True, True, False, False]
    assert all(r.chunk.hi <= len(frames) for r in res)
    # each read covers the chunk plus its padding
    assert reads.calls[0] == res[0].chunk.hi - res[0].chunk.lo


def test_compaction_drops_old_full_frames_only_when_long():
    ts, frames, ld, _ = _session([(14, True)])
    _feed(frames, ts, 9.9)
    ld.step()
    assert ld.compacted == 0
    _feed(frames, ts, 13.9)
    ld.step()
    assert ld.compacted > 0
    assert all(f.bgr is None for f in frames[:ld.compacted])
    assert all(f.bgr is not None for f in frames[ld.compacted:])
    assert (frames[-1].t - frames[ld.compacted].t) < longform.KEEP_BGR_S + 0.05
    assert all(f.mouth is not None and f.landmarks is not None for f in frames)   # crops kept


def test_compaction_off_keeps_frames():
    ts, frames, ld, _ = _session([(14, True)], compact=False)
    _feed(frames, ts, 13.9)
    ld.step()
    assert ld.compacted == 0 and all(f.bgr is not None for f in frames)


def test_still_chunk_is_not_read():
    ts, frames, ld, reads = _session([(4, True), (0.5, False), (5, False), (0.1, True), (3, True)])
    for f_t in ts:
        frames.append(_frame(f_t, 9, lm=False))   # no landmarks: lip_motion 0, only `still` counts
    res = ld.finish()
    assert [bool(r.skipped) for r in res] == [False, True, False]     # the long pause alone, not read
    assert res[1].skipped == "still"
    assert len(reads.calls) == 2


def test_background_thread_follows_and_stops():
    ts, frames, ld, reads = _session([(4, True), (0.5, False), (4, True), (0.5, False), (4, True)])
    alive = [True]
    ld.alive = lambda: alive[0]
    monkey_poll = longform.POLL_S
    longform.POLL_S = 0.005
    try:
        ld.start()
        _feed(frames, ts, ts[-1])
        import time
        deadline = time.time() + 5
        while len(reads.calls) < 2 and time.time() < deadline:
            time.sleep(0.01)
        alive[0] = False
        res = ld.finish()
    finally:
        longform.POLL_S = monkey_poll
    assert len(reads.calls) == len(res) == 3
    assert sum(r.background for r in res) == 2
    assert not ld._thread.is_alive()


# --- app: short clips take the old single pass ---------------------------------------------------
class FakePill:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def rec(*a, **k):
            self.calls.append((name, a))
        return rec


class FakeReader:
    def __init__(self):
        self.frames_calls, self.mouth_calls = [], []
        self.single = [Hypothesis("whole clip", -1.0)]

    def transcribe_frames(self, frames):
        self.frames_calls.append(frames)
        return self.single

    def transcribe_mouths(self, mouths):
        self.mouth_calls.append(len(mouths))
        return [Hypothesis(f"piece {len(self.mouth_calls)}", -1.0)]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setitem(sys.modules, "lippy.pill", types.SimpleNamespace(Pill=FakePill))
    from lippy import app as app_mod
    a = app_mod.SilentApp(argparse.Namespace(level="light", no_wake=True, auto_paste=False, save=False,
                                             device="cpu", beam=5, stage_port=0))
    a._log = lambda m: None
    a.reader = FakeReader()
    return a


def _talking_frames(seconds, t0=100.0):
    """Frames with real-looking landmarks whose lips open and close (pauses every ~4 s)."""
    out = []
    base = np.zeros((468, 3), np.float32)
    base[33, :2], base[263, :2] = (0.4, 0.4), (0.6, 0.4)          # eyes
    base[61, :2], base[291, :2] = (0.45, 0.7), (0.55, 0.7)        # mouth corners
    for i in range(int(seconds * FPS)):
        t = i / FPS
        lm = base.copy()
        talking = (t % 4.5) < 4.0
        gap = 0.02 + (0.03 * (1 + np.sin(t * 12)) if talking else 0.0)
        for up, lo in ((82, 87), (13, 14), (312, 317)):
            lm[up, :2], lm[lo, :2] = (0.5, 0.7 - gap / 2), (0.5, 0.7 + gap / 2)
        for up, lo in ((37, 84), (0, 17), (267, 314)):
            lm[up, :2], lm[lo, :2] = (0.5, 0.69 - gap / 2), (0.5, 0.71 + gap / 2)
        out.append(Frame(t=t0 + t, bgr=np.zeros((48, 64, 3), np.uint8), landmarks=lm,
                         mouth=np.full((96, 96), i % 255, np.uint8)))
    return out


def test_short_clip_takes_the_single_pass_unchanged(app):
    frames = _talking_frames(8.0)
    utt = Utterance(frames=list(frames), started_at=100.0)
    app._start_long(utt)
    assert utt.long is not None
    hyps = app._read_lips(utt, utt.frames, frames[-1].t - frames[0].t)
    assert hyps is app.reader.single                       # the very same call and result
    assert app.reader.frames_calls == [utt.frames] and app.reader.mouth_calls == []
    assert app.last_chunks == 0


def test_long_clip_is_read_in_chunks(app):
    frames = _talking_frames(22.0)
    utt = Utterance(frames=list(frames), started_at=100.0)
    app._start_long(utt)                                   # app.utt is not utt: no background thread work
    hyps = app._read_lips(utt, utt.frames, frames[-1].t - frames[0].t)
    assert app.reader.frames_calls == []
    assert len(app.reader.mouth_calls) >= 3 and app.last_chunks == len(app.reader.mouth_calls)
    assert longform.is_multi(hyps)
    assert hyps[0].text == " ".join(f"piece {i + 1}" for i in range(len(app.reader.mouth_calls)))
    assert all(FPS * longform.CHUNK_MIN_S <= n <= FPS * (longform.CHUNK_MAX_S + 2 * longform.PAD_S) + 1
               for n in app.reader.mouth_calls[:-1])


def test_listen_note():
    from lippy.app import listen_note
    assert listen_note(5.0, 120.0) == ""
    assert listen_note(42.3, 120.0) == "still listening · 0:42"
    assert listen_note(75.0, 120.0) == "still listening · 1:15"
    assert listen_note(112.2, 120.0) == "stops in 8 s"
    assert config.MAX_UTTERANCE_S >= 120 and config.HANDSFREE_MAX_S >= 120


# --- cleanup: the multi-piece prompt ------------------------------------------------------------
CTX = AppContext(app_name="Notes", bundle_id="com.apple.Notes", style=Style.DOC)


def _pieces(n, per=10):
    return [[Hypothesis(f"p{k} guess {i}", -float(i)) for i in range(per)] for k in range(1, n + 1)]


def test_multi_piece_prompt_shape(monkeypatch, tmp_path):
    from lippy import cleanup
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "none.jsonl")
    chunks = _pieces(3)
    hyps = combine(chunks)
    req = cleanup.build_request(hyps, CTX, "light", None, "claude-opus-5-5")
    msg = req["messages"][0]["content"]
    assert "ONE long message" in msg and "3 consecutive pieces" in msg
    assert msg.index("Piece 1 of 3") < msg.index("Piece 2 of 3") < msg.index("Piece 3 of 3")
    assert "Lip-reading guesses (best first" not in msg and "Closest known phrase" not in msg
    for i in range(cleanup.LONG_HYPS_FIRST):
        assert f"p1 guess {i}" in msg
    assert "p2 guess 4" in msg and "p2 guess 5" not in msg            # later pieces capped at 5
    assert "p3 guess 4" in msg and "p3 guess 5" not in msg
    assert msg.startswith("Frontmost app: Notes (com.apple.Notes)") and msg.endswith("Return the JSON result.")
    assert req["max_tokens"] >= cleanup.LONG_MAX_TOKENS
    # the cached system blocks are the same as for a normal dictation (prompt cache still hits)
    single = cleanup.build_request(chunks[0], CTX, "light", None, "claude-opus-5-5")
    assert req["system"] == single["system"]
    assert single["max_tokens"] == config.CLAUDE_MAX_TOKENS


def test_single_piece_prompt_is_unchanged(monkeypatch, tmp_path):
    from lippy import cleanup
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "none.jsonl")
    hyps = [Hypothesis("run the tests", -1.0), Hypothesis("run the test", -1.5)]
    plain = cleanup.build_user_message(hyps, CTX, "light", None, None)
    assert plain == "\n".join([
        "Frontmost app: Notes (com.apple.Notes)",
        f"Style: {cleanup._STYLE_GUIDE[Style.DOC]}",
        f"Level: {cleanup._LEVEL_GUIDE[cleanup.CleanupLevel.LIGHT]}",
        "",
        "Lip-reading guesses (best first, log-prob score):",
        "1. run the tests  (-1.00)",
        "2. run the test  (-1.50)",
        "",
        "Return the JSON result."])
    assert cleanup.build_user_message(combine([hyps]), CTX, "light", None, None) == plain


def test_multi_piece_result_has_no_picker_or_phrase(monkeypatch):
    import json
    from lippy import cleanup
    msg = types.SimpleNamespace(stop_reason="end_turn", content=[types.SimpleNamespace(
        type="text", text=json.dumps({"text": "First part. Second part.", "confidence": 0.3,
                                      "matched_phrase": "run_tests", "notes": "",
                                      "alternatives": ["Something else entirely."]}))])
    res = cleanup._finish(msg, combine(_pieces(2, 3)), "x", 0.0, None)
    assert res.text == "First part. Second part."
    assert res.matched_phrase is None and res.alternatives == []
    from lippy.app import _options_for
    assert _options_for(res, []) == ["First part. Second part."]      # one option: a normal preview
