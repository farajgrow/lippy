"""tools/eval.py --judge: metrics, sweeps and recommendations on synthetic records (no network)."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("lippy_eval_tool", ROOT / "tools" / "eval.py")
ev = importlib.util.module_from_spec(_spec)
sys.modules["lippy_eval_tool"] = ev
_spec.loader.exec_module(ev)

from lippy.types import CleanResult, Hypothesis as H  # noqa: E402


def rec(truth, *, cond="silent_exag", raw=None, oracle=None, choice="c1", jtext=None, conf=0.9,
        jlat=0.2, ok=True, claude=None, clat=2.0, vp=None):
    return {"clip": f"{truth}.mp4", "condition": cond, "truth": truth,
            "raw": raw if raw is not None else truth, "oracle": oracle if oracle is not None else truth,
            "jev_ok": ok, "jev_choice": choice, "jev_text": jtext if jtext is not None else truth,
            "jev_conf": conf if ok else None, "jev_lat": jlat,
            "claude_text": claude if claude is not None else truth, "claude_lat": clat, "verify_p": vp}


# --- primitives ----------------------------------------------------------------------
def test_oracle_picks_lowest_wer_candidate():
    assert ev.oracle_text("fix the bug", ["Six the bug.", "Fix the bug.", "fix a bug"]) == "Fix the bug."
    assert ev.oracle_text("fix the bug", []) == ""


def test_jev_text_falls_back_to_top_guess_on_none_and_failure():
    assert ev.jev_text(rec("a b", jtext="a b")) == "a b"
    assert ev.jev_text(rec("a b", raw="a c", choice="none", jtext="")) == "a c"
    assert ev.jev_text(rec("a b", raw="a c", ok=False, jtext="")) == "a c"


def test_cascade_fast_path_and_latency():
    r = rec("run the tests", jtext="run the tests", conf=0.9, jlat=0.3, claude="run the test", clat=2.5)
    assert ev.cascade(r, 0.85) == ("run the tests", 0.3, True)
    text, lat, fast = ev.cascade(r, 0.95)          # below threshold -> Claude, latency max(jev, claude)
    assert (text, lat, fast) == ("run the test", 2.5, False)
    slow_jev = rec("x y", conf=0.5, jlat=3.0, clat=1.0)
    assert ev.cascade(slow_jev, 0.85)[1] == 3.0
    none = rec("x y", choice="none", jtext="", conf=0.99, claude="x z")
    assert ev.cascade(none, 0.5) == ("x z", 2.0, False)   # "none" never takes the fast path


def test_cascade_uses_jev_pick_when_claude_fails():
    r = rec("a b c", jtext="a b c", conf=0.4, claude="")
    assert ev.cascade(r, 0.85)[0] == "a b c"


def test_corpus_wer_is_total_edits_over_total_words():
    pairs = [("a b c d", "a b c d"), ("e f", "e x")]     # 1 edit / 6 words
    assert ev.corpus_wer(pairs) == pytest.approx(1 / 6)
    assert ev.corpus_wer([]) is None


# --- summary --------------------------------------------------------------------------
def test_judge_summary_per_condition():
    rs = [
        rec("one two", cond="loud", raw="one too", jtext="one two", conf=0.95, claude="one two", jlat=0.2, clat=2.0),
        rec("three four", cond="silent_natural", raw="free for", oracle="three for", jtext="free for",
            conf=0.6, claude="three four", jlat=0.4, clat=3.0),
        rec("five six", cond="silent_natural", raw="five sex", choice="none", jtext="", conf=0.7,
            claude="five sex", jlat=0.1, clat=1.0),
    ]
    s = ev.judge_summary(rs, 0.85)
    assert set(s) == {"loud", "silent_natural", "ALL"}
    a = s["ALL"]
    assert a["n"] == 3
    assert a["wer"]["raw"] == pytest.approx(4 / 6)
    assert a["wer"]["oracle"] == pytest.approx(1 / 6)
    assert a["wer"]["jev"] == pytest.approx(3 / 6)     # 0 + 2 + 1 (none -> raw "five sex")
    assert a["wer"]["claude"] == pytest.approx(1 / 6)
    assert a["wer"]["cascade"] == pytest.approx(1 / 6)  # loud via Jev, others via Claude
    assert a["lat"]["cascade"] == pytest.approx((0.2 + 3.0 + 1.0) / 3)
    assert a["fast_rate"] == pytest.approx(1 / 3)
    assert a["jev_none_rate"] == pytest.approx(1 / 3)
    assert s["loud"]["wer"]["cascade"] == 0.0
    assert s["silent_natural"]["n"] == 2


# --- JEV_ACCEPT sweep -------------------------------------------------------------------
def _sweep_records():
    return [
        rec("a b", jtext="a b", conf=0.95, claude="a b", jlat=0.2, clat=2.0),        # Jev right, confident
        rec("c d", jtext="c x", conf=0.75, claude="c d", jlat=0.2, clat=2.0),        # Jev wrong, mid conf
        rec("e f", jtext="e f", conf=0.55, claude="e x", jlat=0.2, clat=2.0),        # Jev right, low conf
    ]


def test_accept_sweep_rows():
    rows = {r["threshold"]: r for r in ev.accept_sweep(_sweep_records())}
    assert list(rows) == ev.SWEEP_THRESHOLDS
    assert ev.SWEEP_THRESHOLDS[0] == 0.5 and ev.SWEEP_THRESHOLDS[-1] == 0.95 and len(ev.SWEEP_THRESHOLDS) == 10
    r50 = rows[0.5]
    assert r50["n_fast"] == 3 and r50["fast_rate"] == 1.0
    assert r50["fast_wer"] == pytest.approx(1 / 6) and r50["fast_claude_wer"] == pytest.approx(1 / 6)
    r70 = rows[0.7]
    assert r70["n_fast"] == 2
    assert r70["fast_wer"] == pytest.approx(1 / 4) and r70["fast_claude_wer"] == 0.0
    assert r70["cascade_wer"] == pytest.approx(2 / 6)   # c x via Jev, e x via Claude
    r90 = rows[0.9]
    assert r90["n_fast"] == 1 and r90["fast_wer"] == 0.0
    assert r90["cascade_lat"] == pytest.approx((0.2 + 2.0 + 2.0) / 3)
    assert rows[0.95]["n_fast"] == 1


def test_recommend_accept_lowest_qualifying_threshold():
    rows = ev.accept_sweep(_sweep_records())
    assert ev.recommend_accept(rows) == 0.5      # at 0.5, Jev ties Claude on the fast-path clips
    rows2 = ev.accept_sweep([rec("c d", jtext="c x", conf=0.75, claude="c d"),
                             rec("a b", jtext="a b", conf=0.95, claude="a b")])
    assert ev.recommend_accept(rows2) == 0.8     # 0.5-0.75 include the wrong pick; 0.80 is clean


def test_recommend_accept_none_when_jev_always_worse():
    rows = ev.accept_sweep([rec("a b", jtext="a x", conf=0.99, claude="a b")])
    assert ev.recommend_accept(rows) is None
    rows = ev.accept_sweep([rec("a b", conf=0.3)])   # never on the fast path
    assert ev.recommend_accept(rows) is None


# --- verify ---------------------------------------------------------------------------
def _verify_records():
    return [
        rec("a b", claude="a b", vp=0.97), rec("c d", claude="c d", vp=0.92),
        rec("e f", claude="e x", vp=0.80), rec("g h", claude="g h", vp=0.70),
        rec("i j", claude="i x", vp=0.40), rec("k l", claude="", vp=None),   # Claude gave up: unscored
    ]


def test_verify_separation():
    s = ev.verify_separation(_verify_records())
    assert (s["n"], s["n_right"], s["n_wrong"]) == (5, 3, 2)
    assert s["mean_right"] == pytest.approx((0.97 + 0.92 + 0.70) / 3)
    assert s["mean_wrong"] == pytest.approx(0.6)
    assert s["auc"] == pytest.approx(5 / 6)   # 0.70 < 0.80 is the only misordered pair
    assert ev.verify_separation([rec("a", claude="a", vp=0.9)])["auc"] is None


def test_verify_sweep_and_recommendation():
    rows = {r["threshold"]: r for r in ev.verify_sweep(_verify_records())}
    assert rows[0.5]["n_auto"] == 4 and rows[0.5]["n_wrong_auto"] == 1
    assert rows[0.5]["precision"] == pytest.approx(0.75)
    assert rows[0.85]["n_auto"] == 2 and rows[0.85]["precision"] == 1.0
    assert ev.recommend_verify(list(rows.values())) == 0.85
    assert ev.recommend_verify(list(rows.values()), min_precision=0.7) == 0.5
    bad = ev.verify_sweep([rec("a b", claude="a x", vp=0.99)])
    assert ev.recommend_verify(bad) is None


# --- caching and key handling (fakes only) -------------------------------------------
def test_judge_clip_caches_results(tmp_path, monkeypatch):
    from lippy import cleanup, judge
    monkeypatch.setattr(ev, "JUDGE_CACHE_DIR", tmp_path)
    calls = {"pick": 0, "verify": 0, "clean": 0}

    def pick(hyps, ctx, phrases, airpods=None):
        calls["pick"] += 1
        cands, _ = judge.build_candidates(hyps, phrases)
        return judge.JudgeResult(ok=True, choice="c1", text=cands["c1"], confidence=0.9,
                                 latency_s=0.25, candidates=cands)

    def verify(hyps, ctx, text):
        calls["verify"] += 1
        return 0.93, 0.1, ""

    def clean(hyps, ctx, level=None, model=None, **kw):
        calls["clean"] += 1
        return CleanResult(text="Fix the bug.", confidence=0.8, matched_phrase=None, source="claude",
                           latency_s=1.7)

    monkeypatch.setattr(judge, "pick", pick)
    monkeypatch.setattr(judge, "verify", verify)
    monkeypatch.setattr(cleanup, "clean", clean)
    hyps = [H("fix the bug", -1.0), H("six the bug", -2.0)]
    a = ev._judge_clip("x.mp4", hyps, {}, "claude-test")
    b = ev._judge_clip("x.mp4", hyps, {}, "claude-test")
    assert calls == {"pick": 1, "verify": 1, "clean": 1}
    assert a["pick"] == b["pick"] and b["claude"]["latency_s"] == 1.7 and b["verify"]["p"] == 0.93
    assert b["cached"] == {"pick": True, "claude": True, "verify": True}
    ev._judge_clip("x.mp4", hyps, {}, "other-model")        # new model -> new Claude call only
    assert calls["clean"] == 2 and calls["pick"] == 1


def test_judge_clip_does_not_cache_failures(tmp_path, monkeypatch):
    from lippy import cleanup, judge
    monkeypatch.setattr(ev, "JUDGE_CACHE_DIR", tmp_path)
    monkeypatch.setattr(judge, "pick", lambda *a, **k: judge.JudgeResult(ok=False, error="timeout"))
    monkeypatch.setattr(cleanup, "clean", lambda *a, **k: CleanResult(
        text="", confidence=0.0, matched_phrase=None, source="claude", notes="API error 500: x"))
    ev._judge_clip("y.mp4", [H("hello", -1.0)], {}, "m")
    assert list(tmp_path.glob("*.json")) == []


def test_judge_requires_typesafe_key(monkeypatch, capsys):
    from lippy import keystore
    monkeypatch.setattr(keystore, "load_into_environ", lambda: None)
    rc = ev.run_judge([], types.SimpleNamespace(), "m", None)
    assert rc == 2
    assert "TYPESAFE_API_KEY" in capsys.readouterr().err


def test_judge_rejects_no_claude(capsys, monkeypatch):
    monkeypatch.setattr(ev, "find_clips", lambda pattern: [])
    assert ev.main(["--judge", "--no-claude"]) == 2
