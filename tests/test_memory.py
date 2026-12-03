"""Learning from corrections, and what the pill offers when Lippy is unsure."""
import json

from lippy import config, memory
from lippy.app import _options_for
from lippy.types import CleanResult, Hypothesis as H


def test_word_corrections_finds_the_changed_word():
    assert memory.word_corrections("Push this to arm.", "Push this to GitHub.") == [("arm", "GitHub")]
    assert memory.word_corrections("open the bull request", "open the pull request") == [("bull", "pull")]
    # a full rewrite is a rephrase, not a word fix
    assert memory.word_corrections("the cat sat on the mat today", "please deploy staging now") == []


def test_learn_stores_correction_term_and_example(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.jsonl")
    pairs = memory.learn("Push this to arm.", "Push this to GitHub.", [H("push this to arm", -1)])
    assert pairs == [("arm", "GitHub")]
    memory.learn("Open arm.", "Open GitHub.")
    d = memory.load()
    assert d["corrections"]["arm"] == {**d["corrections"]["arm"], "to": "GitHub", "count": 2}
    assert "GitHub" in memory.terms()
    block = memory.prompt_block()
    assert '"arm" -> "GitHub" (corrected 2 times)' in block
    ex = [json.loads(l) for l in (tmp_path / "calibration.jsonl").read_text().splitlines()]
    assert ex[0]["truth"] == "Push this to GitHub." and ex[0]["hyps"] == ["push this to arm"]


def test_newest_meaning_wins_and_forget():
    memory.learn("send it to arm", "send it to GitHub")
    memory.learn("send it to arm", "send it to Graham")
    assert memory.load()["corrections"]["arm"]["to"] == "Graham"
    memory.forget()
    assert memory.stats() == {"corrections": 0, "terms": 0} and memory.prompt_block() == ""


def test_unchanged_text_learns_nothing():
    assert memory.learn("Run the tests.", "Run the tests.") == []
    assert memory.stats()["corrections"] == 0


def test_memory_reaches_claude_prompt(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CALIBRATION_FILE", tmp_path / "calibration.jsonl")
    from lippy import cleanup
    from lippy.types import AppContext, CleanupLevel, Style
    memory.learn("Push this to arm.", "Push this to GitHub.")
    req = cleanup.build_request([H("push this to arm", -1)], AppContext("T", "t", Style.PROMPT),
                                CleanupLevel.LIGHT, None, config.CLAUDE_MODEL)
    sys_text = json.dumps(req["system"])
    assert '\\"arm\\" -> \\"GitHub\\"' in sys_text and "GitHub" in sys_text


def test_options_best_then_alternatives_deduped():
    r = CleanResult(text="Push to GitHub.", confidence=0.4, matched_phrase=None, source="claude",
                    alternatives=["Push to arm.", "push to github."])
    assert _options_for(r, []) == ["Push to GitHub.", "Push to arm."]


def test_options_fall_back_to_lip_reading_when_claude_gives_up():
    r = CleanResult(text="", confidence=0.1, matched_phrase=None, source="claude")
    opts = _options_for(r, [H("i went to the shops", -1), H("i want to the shop", -2)])
    assert opts == ["I went to the shops.", "I want to the shop."]
    assert _options_for(r, []) == []
