import pytest

from lippy import config
from lippy.snap import load_phrases, normalize, snap, viseme_fold
from lippy.types import Hypothesis


@pytest.fixture
def airpods_on(monkeypatch):
    monkeypatch.setattr(config, "AIRPODS_ENABLED", True)


def H(*texts):
    return [Hypothesis(text=t, score=-float(i)) for i, t in enumerate(texts)]


def test_default_phrase_set_is_general_prompts_only():
    phrases = load_phrases()
    assert len(phrases) >= 25
    assert phrases["run_tests"] == "Run the tests." and phrases["commit_changes"] == "Commit these changes."
    for pid in ("explain_file", "fix_failing", "summarize_changes"):   # subvox-only phrases
        assert pid not in phrases


def test_airpods_adds_subvox_phrases(airpods_on):
    phrases = load_phrases()
    for pid, text in config.AIRPODS_PHRASES.items():
        assert phrases[pid] == text
    assert len(phrases) == len(set(phrases))


def test_demo_phrases_only_in_demo_mode(tmp_path, monkeypatch):
    f = tmp_path / "demo_phrases.yaml"
    f.write_text('judge_hello: "Hello judges, this is Lippy."\n')
    monkeypatch.setattr(config, "DEMO_PHRASES_FILE", f)
    assert "judge_hello" not in load_phrases()
    monkeypatch.setattr(config, "DEMO_MODE", True)
    assert load_phrases()["judge_hello"] == "Hello judges, this is Lippy."
    assert snap(H("hello judges this is lippy")).phrase_id == "judge_hello"


def test_demo_mode_without_file_is_harmless(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DEMO_PHRASES_FILE", tmp_path / "missing.yaml")
    monkeypatch.setattr(config, "DEMO_MODE", True)
    assert load_phrases() == load_phrases(config.PHRASES_FILE)


def test_explicit_path_loads_only_that_file(tmp_path, airpods_on):
    f = tmp_path / "p.yaml"
    f.write_text('a: "Alpha."\n')
    assert load_phrases(f) == {"a": "Alpha."}
    assert load_phrases(tmp_path / "none.yaml") == {}


def test_normalize():
    assert normalize("Write a summary of Today's changes, for the team!") == \
        "write a summary of todays changes for the team"


def test_exact_match():
    m = snap(H("run the tests"))
    assert m is not None
    assert m.phrase_id == "run_tests"
    assert m.text == "Run the tests."
    assert m.score > 95


def test_exact_match_in_lower_rank():
    m = snap(H("one of the best", "bun the vests", "open a pull request"))
    assert m is not None and m.phrase_id == "open_pr"


def test_garbled_match(airpods_on):
    m = snap(H("fix the failing text and show me the dif"))
    assert m is not None and m.phrase_id == "fix_failing"


def test_viseme_confused_match(airpods_on):
    # p/b/m, f/v, t/d/n/s confusions: plain fuzzy ratio is low, viseme folding recovers it
    hyp = "vix the vailing dest and show be the tiff"
    assert viseme_fold(hyp) == viseme_fold("fix the failing test and show me the diff")
    m = snap(H(hyp))
    assert m is not None and m.phrase_id == "fix_failing"


def test_viseme_helps_over_plain():
    from rapidfuzz import fuzz
    hyp = "obem a bull reguezt"
    assert fuzz.ratio(normalize(hyp), "open a pull request") < config.SNAP_THRESHOLD
    m = snap(H(hyp))
    assert m is not None and m.phrase_id == "open_pr"


def test_below_threshold_returns_none():
    assert snap(H("what time is the meeting tomorrow", "the weather is nice")) is None


def test_short_phrase_needs_higher_score():
    # "top" vs "stop" is 86 by plain ratio: above SNAP_THRESHOLD but too risky for a 4-letter phrase
    assert snap(H("top")) is None
    assert snap(H("stop")).phrase_id == "stop"


def test_better_rank_wins_tie():
    phrases = {"a": "run the tests", "b": "run the tests now"}
    m = snap(H("run the tests", "run the tests now"), phrases=phrases)
    assert m.phrase_id == "a"


def test_empty_inputs():
    assert snap([]) is None
    assert snap(H("run the tests"), phrases={}) is None


def test_custom_threshold():
    assert snap(H("fix the failing text and show me the dif"), threshold=99.5) is None
