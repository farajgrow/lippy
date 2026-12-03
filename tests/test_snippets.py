import json

import pytest

from lippy import bus, cleanup, config, snap, snippets
from lippy.fusion import SNAP_STRONG_SCORE, decide
from lippy.types import AppContext, CleanupLevel, CleanResult, Hypothesis, PhraseMatch, Style
from tests.test_cleanup import _message_events, _ok, fake_api  # noqa: F401  (fixture)

CTX = AppContext("Slack", "com.tinyspeck.slackmacapp", Style.CHAT)
BODY = "Yesterday: shipped the login fix.\nToday: snippets.\nBlockers: none."


@pytest.fixture(autouse=True)
def _data_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "USER_PHRASES_FILE", tmp_path / "phrases.yaml")
    cleanup.clear_file_cache()
    yield
    cleanup.clear_file_cache()


# --- store --------------------------------------------------------------------

def test_crud_roundtrip():
    assert snippets.list_snippets() == []
    s = snippets.save(None, "  my   standup ", BODY)
    assert s["trigger"] == "my standup" and s["text"] == BODY
    assert len(s["id"]) == 8
    assert snippets.list_snippets() == [s]

    s2 = snippets.save(s["id"], "daily standup", "short")
    assert s2["id"] == s["id"]
    assert snippets.list_snippets() == [{"id": s["id"], "trigger": "daily standup", "text": "short"}]

    other = snippets.save(None, "sign off", "Thanks,\nSam")
    assert [x["id"] for x in snippets.list_snippets()] == [s["id"], other["id"]]
    assert snippets.delete(s["id"]) is True
    assert snippets.delete(s["id"]) is False
    assert snippets.list_snippets() == [other]
    assert snippets.path().exists()
    assert not list(snippets.path().parent.glob(".snippets-*"))   # no temp files left behind


@pytest.mark.parametrize("trigger,text", [
    ("", "x"), ("   ", "x"), ("one two three four five six seven eight nine", "x"), ("!!", "x"),
    ("ok", ""), ("ok", "   \n"), ("ok", "x" * 5001),
])
def test_validation(trigger, text):
    with pytest.raises(ValueError):
        snippets.save(None, trigger, text)
    assert snippets.list_snippets() == []


def test_limits_accepted():
    snippets.save(None, "one two three four five six seven eight", "x" * 5000)
    assert len(snippets.list_snippets()) == 1


def test_duplicate_trigger_rejected():
    a = snippets.save(None, "Sign off", "A")
    with pytest.raises(ValueError):
        snippets.save(None, "sign-off", "B")
    snippets.save(a["id"], "sign off!", "A2")   # same snippet may keep its own trigger


@pytest.mark.parametrize("content", ["{{{ not yaml", "just a string", "- 1\n- [2]\n- {id: x}\n", "{a: 1}"])
def test_corrupt_file_never_raises(content):
    snippets.path().write_text(content)
    assert snippets.list_snippets() == []
    assert snippets.as_phrases() == {}
    assert snippets.expand("snippet:x") is None
    snippets.save(None, "sign off", "Thanks")   # and saving repairs it
    assert len(snippets.list_snippets()) == 1


def test_bad_entries_skipped():
    snippets.path().write_text("- {id: a, trigger: sign off, text: Thanks}\n- {id: b, trigger: '', text: x}\n"
                               "- {id: a, trigger: dup, text: y}\n- nope\n")
    assert snippets.list_snippets() == [{"id": "a", "trigger": "sign off", "text": "Thanks"}]


def test_as_phrases_and_expand():
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    assert snippets.as_phrases() == {pid: "my standup"}
    assert snippets.expand(pid) == BODY
    assert snippets.trigger_for(pid) == "my standup"
    assert snippets.expand("snippet:nope") is None
    assert snippets.expand("run_tests") is None
    assert snippets.expand(None) is None


def test_publishes_bus_event():
    seen = []
    bus.subscribe(seen.append)
    try:
        s = snippets.save(None, "sign off", "Thanks")
        snippets.delete(s["id"])
    finally:
        bus.unsubscribe(seen.append)
    evs = [e for e in seen if e["kind"] == "snippets"]
    assert len(evs) == 2 and evs[0]["items"][0]["trigger"] == "sign off" and evs[1]["items"] == []


def test_external_edit_picked_up_by_mtime():
    snippets.save(None, "sign off", "Thanks")
    snippets.path().write_text("- {id: zz, trigger: bug template, text: Steps to reproduce}\n")
    assert snippets.as_phrases() == {"snippet:zz": "bug template"}


# --- matching -----------------------------------------------------------------

def test_load_phrases_includes_snippets_after_user_phrases():
    config.USER_PHRASES_FILE.write_text("my_thing: Do my thing.\n")
    s = snippets.save(None, "my standup", BODY)
    ph = snap.load_phrases()
    keys = list(ph)
    assert ph[f"snippet:{s['id']}"] == "my standup"
    assert keys.index("my_thing") < keys.index(f"snippet:{s['id']}")
    assert BODY not in ph.values()


def test_trigger_snaps_from_noisy_guesses():
    s = snippets.save(None, "bug template", "## Steps\n## Expected\n## Actual")
    hyps = [Hypothesis("bud temblate", -1.0), Hypothesis("but tem plate", -1.5),
            Hypothesis("muck template", -2.0)]
    m = snap.snap(hyps, snap.load_phrases())
    assert m is not None and m.phrase_id == f"snippet:{s['id']}" and m.text == "bug template"


def test_cached_phrases_invalidated_when_snippets_change():
    assert not any(k.startswith("snippet:") for k in cleanup.cached_phrases())
    s = snippets.save(None, "sign off", "Thanks")
    assert cleanup.cached_phrases()[f"snippet:{s['id']}"] == "sign off"
    snippets.delete(s["id"])
    assert f"snippet:{s['id']}" not in cleanup.cached_phrases()


# --- decide() expansion -------------------------------------------------------

class FakeClean:
    def __init__(self, pid, text="my standup", conf=0.9):
        self.pid, self.text, self.conf, self.calls = pid, text, conf, 0

    def __call__(self, hyps, ctx, level=None, airpods_hint=None, on_text=None):
        self.calls += 1
        return CleanResult(self.text, self.conf, self.pid, "claude", alternatives=["my stand up"])


HYPS = [Hypothesis("my stand up", -1.0), Hypothesis("by standup", -1.4)]


def test_decide_expands_claude_snippet_match_as_preview():
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    shown = []
    r = decide(HYPS, None, CTX, clean_fn=FakeClean(pid), snap_fn=lambda h, p=None: None,
               on_text=shown.append, judge=False)
    assert r.text == BODY and r.matched_phrase == pid
    assert r.auto is False                       # not a strong camera snap: preview first
    assert r.notes.startswith("Snippet: my standup")
    assert r.raw_best == "my stand up"           # lip guess kept for history
    assert r.alternatives == [] and r.confidence >= config.CONFIRM_BELOW
    assert shown[-1] == BODY


def test_decide_strong_snap_snippet_is_sure():
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    c = FakeClean(pid)
    strong = lambda h, p=None: PhraseMatch(pid, "my standup", SNAP_STRONG_SCORE + 1)  # noqa: E731
    r = decide(HYPS, None, CTX, clean_fn=c, snap_fn=strong, judge=False)
    assert r.text == BODY and r.auto is True and r.source == "snap" and c.calls == 0


def test_decide_weak_snap_snippet_goes_to_claude_and_previews():
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    weak = lambda h, p=None: PhraseMatch(pid, "my standup", SNAP_STRONG_SCORE - 5)  # noqa: E731
    r = decide(HYPS, None, CTX, clean_fn=FakeClean(pid), snap_fn=weak, judge=False)
    assert r.text == BODY and r.auto is False


def test_decide_deleted_snippet_left_as_trigger():
    r = decide(HYPS, None, CTX, clean_fn=FakeClean("snippet:gone"), snap_fn=lambda h, p=None: None,
               judge=False)
    assert r.text == "my standup" and r.auto is False


def test_decide_non_snippet_untouched():
    r = decide(HYPS, None, CTX, clean_fn=FakeClean(None, "Hello there."), snap_fn=lambda h, p=None: None,
               judge=False)
    assert r.text == "Hello there." and r.alternatives == ["my stand up"] and not r.notes


# --- Claude prompt --------------------------------------------------------------

def test_prompt_has_trigger_not_body_and_system_is_stable():
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    req1 = cleanup.build_request(HYPS, CTX, CleanupLevel.LIGHT, None, config.CLAUDE_MODEL)
    sys1 = json.dumps(req1["system"])
    assert f"- {pid}: my standup" in req1["system"][0]["text"]
    assert "shipped the login fix" not in sys1
    assert pid in req1["output_config"]["format"]["schema"]["properties"]["matched_phrase"]["enum"]
    req2 = cleanup.build_request([Hypothesis("sign of", -1.0)], CTX, CleanupLevel.LIGHT, None,
                                 config.CLAUDE_MODEL)
    assert json.dumps(req2["system"]) == sys1   # byte-identical while snippets don't change


def test_real_clean_with_snippet_match_expands_in_decide(fake_api):  # noqa: F811
    s = snippets.save(None, "my standup", BODY)
    pid = f"snippet:{s['id']}"
    out = {"text": "My standup.", "confidence": 0.88, "matched_phrase": pid, "notes": "", "alternatives": []}
    rec = fake_api(_ok(_message_events(json.dumps(out))))
    r = decide(HYPS, None, CTX, snap_fn=lambda h, p=None: None, judge=False)
    assert r.text == BODY and r.matched_phrase == pid and r.auto is False
    assert BODY not in json.dumps(rec.body)       # the body never goes to Claude
