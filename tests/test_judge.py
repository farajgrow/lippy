"""Jev integration: candidate building, the Jev/Claude race in fusion, and failure safety."""
import time
import types

import pytest

from lippy import config, judge
from lippy.fusion import decide
from lippy.types import AppContext, CleanResult, Hypothesis as H, Style

CTX = AppContext("Terminal", "com.apple.Terminal", Style.PROMPT)
PHRASES = dict(config.AIRPODS_PHRASES)


@pytest.fixture(autouse=True)
def _fixed_thresholds(monkeypatch):
    """Tests pin their own thresholds; config values get re-tuned from eval results."""
    monkeypatch.setattr(config, "JEV_ACCEPT", 0.85)
    monkeypatch.setattr(config, "JEV_VERIFY_AUTO", 0.90)


def fake_judge(pick_result=None, verify_p=0.95, pick_delay=0.0, raise_pick=False):
    calls = {"pick": 0, "verify": 0}

    def pick(hyps, ctx, phrases, airpods=None):
        calls["pick"] += 1
        time.sleep(pick_delay)
        if raise_pick:
            raise RuntimeError("boom")
        return pick_result

    def verify(hyps, ctx, text):
        calls["verify"] += 1
        return verify_p, 0.05, ""

    mod = types.SimpleNamespace(available=lambda: True, pick=pick, verify=verify,
                                NONE_KEY=judge.NONE_KEY)
    return mod, calls


def fake_claude(text="Fix the bug in the parser.", conf=0.8, delay=0.2):
    calls = {"n": 0}

    def clean(hyps, ctx, level, airpods_hint=None, on_text=None):
        calls["n"] += 1
        time.sleep(delay)
        if on_text:
            on_text(text)
        return CleanResult(text=text, confidence=conf, matched_phrase=None, source="claude")
    return clean, calls


def no_snap(hyps, phrases):
    return None


HYPS = [H("fix the bug in the bar sir", -3.0), H("fix the bug in the parser", -3.2),
        H("six the bug in the parser", -3.9)]


def test_candidates_dedup_and_phrases():
    hyps = [H("run the tests", -1), H("run the tests", -1.1), H("bun the desks", -2)]
    cands, phrase_of = judge.build_candidates(hyps, PHRASES)
    texts = list(cands.values())
    assert texts.count("Run the tests.") == 1          # guess and known phrase merged
    assert any(phrase_of.get(k) == "run_tests" for k in cands)
    assert "Bun the desks." in texts


def test_candidates_airpods_first():
    cands, phrase_of = judge.build_candidates([H("open a bull request", -1)], PHRASES, "open_pr")
    assert cands["c1"] == "Open a pull request." and phrase_of["c1"] == "open_pr"


def test_confident_jev_skips_claude_and_auto_pastes():
    jr = judge.JudgeResult(ok=True, choice="c2", text="Fix the bug in the parser.", confidence=0.93,
                           candidates={"c2": "Fix the bug in the parser."})
    jv, jcalls = fake_judge(jr)
    clean, ccalls = fake_claude(delay=1.0)
    shown = []
    t0 = time.monotonic()
    res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES,
                 on_text=shown.append, judge=jv)
    assert res.source == "jev" and res.auto and res.text == "Fix the bug in the parser."
    assert time.monotonic() - t0 < 0.5                   # did not wait for Claude
    assert shown[-1] == "Fix the bug in the parser."


def test_jev_pick_of_known_phrase_uses_exact_text():
    jr = judge.JudgeResult(ok=True, choice="c1", text="Run the tests.", confidence=0.9,
                           phrase_id="run_tests")
    jv, _ = fake_judge(jr)
    clean, _ = fake_claude()
    res = decide([H("bun the desks", -1)], None, CTX, snap_fn=no_snap, clean_fn=clean,
                 phrases=PHRASES, judge=jv)
    assert res.text == PHRASES["run_tests"] and res.matched_phrase == "run_tests"


def test_unsure_jev_falls_back_to_claude_then_verifies():
    jr = judge.JudgeResult(ok=True, choice="c1", text="Fix the bug in the bar sir.", confidence=0.5)
    jv, jcalls = fake_judge(jr, verify_p=0.95)
    clean, ccalls = fake_claude()
    res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES, judge=jv)
    assert res.source == "claude" and ccalls["n"] == 1 and jcalls["verify"] == 1
    assert res.auto                                       # verify 0.95 >= JEV_VERIFY_AUTO


def test_low_verify_keeps_preview_but_not_rejected():
    jr = judge.JudgeResult(ok=True, choice="none", text="", confidence=0.9)
    jv, _ = fake_judge(jr, verify_p=0.1)
    clean, _ = fake_claude(conf=0.8)
    res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES, judge=jv)
    assert res.text and not res.auto and res.confidence == 0.8


def test_jev_error_or_timeout_is_harmless(monkeypatch):
    monkeypatch.setattr(config, "JEV_WAIT_S", 0.1)
    for jv, _ in (fake_judge(raise_pick=True), fake_judge(judge.JudgeResult(ok=True), pick_delay=0.5)):
        clean, ccalls = fake_claude(delay=0.0)
        res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES, judge=jv)
        assert res.source == "claude" and res.text and ccalls["n"] == 1


def test_claude_fails_jev_pick_offered():
    jr = judge.JudgeResult(ok=True, choice="c2", text="Fix the bug in the parser.", confidence=0.6)
    jv, _ = fake_judge(jr)
    clean, _ = fake_claude(text="", conf=0.0)
    res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES, judge=jv)
    assert res.source == "jev" and res.text == "Fix the bug in the parser." and not res.auto


def test_no_key_means_no_jev():
    assert judge.available() is False                     # conftest removes TYPESAFE_API_KEY
    clean, ccalls = fake_claude(delay=0.0)
    res = decide(HYPS, None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES)
    assert res.source == "claude" and ccalls["n"] == 1


def test_pick_never_raises_without_network(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test-invalid")
    monkeypatch.setenv("TYPESAFE_BASE_URL", "http://127.0.0.1:9")   # nothing listens here
    judge.reset_client()
    try:
        r = judge.pick(HYPS, CTX, PHRASES)
        assert r.ok is False and r.error
    finally:
        judge.reset_client()


def test_fast_path_rejects_fragments():
    jr = judge.JudgeResult(ok=True, choice="c1", text="Not.", confidence=0.95)
    jv, _ = fake_judge(jr)
    clean, ccalls = fake_claude(delay=0.0)
    res = decide([H("not", -1)], None, CTX, snap_fn=no_snap, clean_fn=clean, phrases=PHRASES, judge=jv)
    assert res.source == "claude" and ccalls["n"] == 1


def test_near_miss_pick_snaps_to_known_phrase():
    jr = judge.JudgeResult(ok=True, choice="c1", text="Run their tests.", confidence=0.93)
    jv, _ = fake_judge(jr)
    clean, ccalls = fake_claude(delay=1.0)
    res = decide([H("run their tests", -1)], None, CTX, snap_fn=no_snap, clean_fn=clean,
                 phrases=PHRASES, judge=jv)
    assert res.source == "jev" and res.text == "Run the tests." and res.matched_phrase == "run_tests"
