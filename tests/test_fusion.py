import pytest

from lippy import config
from lippy.fusion import decide
from lippy.types import (AirpodsEvent, AppContext, CleanResult, Hypothesis,
                          PhraseMatch, Style)

PH = dict(config.AIRPODS_PHRASES)
CTX = AppContext("Terminal", "com.apple.Terminal", Style.PROMPT)
HYPS = [Hypothesis("run the test", -1.0), Hypothesis("one the tests", -2.0)]


@pytest.fixture(autouse=True)
def _airpods_on(monkeypatch):
    """These tests cover the optional AirPods (subvox) path, so turn it on."""
    monkeypatch.setattr(config, "AIRPODS_ENABLED", True)


def ev(label="run_tests", distance=0.4, margin=0.3):
    return AirpodsEvent(label, distance, margin, 0.0, 0.0)


class Clean:
    def __init__(self):
        self.calls = []

    def __call__(self, hyps, ctx, level=None, airpods_hint=None, on_text=None):
        self.calls.append(airpods_hint)
        return CleanResult("cleaned", 0.7, None, "whatever")


def snap_to(pid, score=95.0):
    return lambda hyps, phrases=None: PhraseMatch(pid, PH[pid], score)


def no_snap(hyps, phrases=None):
    return None


def run(airpods, snap, face=True, hyps=HYPS):
    c = Clean()
    r = decide(hyps, airpods, CTX, face_present=face, clean_fn=c, snap_fn=snap, phrases=PH)
    return r, c


def test_airpods_and_camera_agree():
    r, c = run(ev(), snap_to("run_tests", 85))
    assert r.text == "Run the tests." and r.source == "airpods"
    assert r.matched_phrase == "run_tests" and r.confidence >= 0.9
    assert r.raw_best == "run the test" and not c.calls


def test_airpods_no_face():
    r, c = run(ev(), no_snap, face=False)
    assert r.source == "airpods" and r.text == "Run the tests." and not c.calls


def test_airpods_no_hyps():
    r, c = run(ev(), no_snap, hyps=[])
    assert r.source == "airpods" and r.raw_best == "" and not c.calls


def test_airpods_camera_disagrees_calls_claude_with_hint():
    r, c = run(ev(), snap_to("open_pr"))
    assert r.source == "fusion" and len(c.calls) == 1
    assert c.calls[0].phrase_id == "run_tests" and c.calls[0].text == "Run the tests."
    assert r.raw_best == "run the test"


def test_airpods_confident_camera_no_match_calls_claude():
    r, c = run(ev(), no_snap)
    assert r.source == "fusion" and len(c.calls) == 1


def test_snap_alone_strong():
    r, c = run(None, snap_to("open_pr", 95))
    assert r.source == "snap" and r.text == PH["open_pr"] and not c.calls


def test_snap_strong_airpods_unsure_but_same_label():
    r, c = run(ev("open_pr", margin=0.01), snap_to("open_pr", 95))
    assert r.source == "snap" and not c.calls


def test_snap_weak_goes_to_claude():
    r, c = run(None, snap_to("open_pr", 85))
    assert r.source == "claude" and len(c.calls) == 1 and c.calls[0] is None


def test_airpods_unsure_goes_to_claude():
    for e in (ev(margin=0.01), ev(distance=5.0), ev("bogus")):
        r, c = run(e, no_snap)
        assert r.source == "claude" and len(c.calls) == 1 and r.text == "cleaned"


def test_unsure_airpods_disagrees_with_strong_snap_goes_to_claude():
    r, c = run(ev("run_tests", margin=0.01), snap_to("open_pr", 95))
    assert r.source == "claude" and len(c.calls) == 1


def test_default_phrases_fallback():
    c = Clean()
    r = decide(HYPS, ev(), CTX, face_present=False, clean_fn=c, snap_fn=no_snap)
    assert r.text == config.AIRPODS_PHRASES["run_tests"]


def test_airpods_event_ignored_when_disabled(monkeypatch):
    monkeypatch.setattr(config, "AIRPODS_ENABLED", False)
    r, c = run(ev(), no_snap)
    assert r.source == "claude" and c.calls == [None]       # no AirPods hint either
    r, c = run(ev(), no_snap, face=False)
    assert r.source == "claude"
