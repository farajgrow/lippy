"""Offline repair step (lippy/local_llm.py) and its chooser (lippy/local_setup.py), with a fake
model runner: no MLX, no download."""
import json

import pytest

from lippy import config, local_llm, local_setup
from lippy.types import AppContext, CleanupLevel, Hypothesis, Style

CTX = AppContext(app_name="Terminal", bundle_id="com.apple.Terminal", style=Style.PROMPT)
HYPS = [Hypothesis("bun the vests", -1.0), Hypothesis("one the tests", -1.4), Hypothesis("run that desk", -2.0)]


@pytest.fixture
def prefs(monkeypatch):
    values = {"cleanup_engine": "auto", "local_model": "standard"}
    monkeypatch.setattr(local_llm, "_setting", lambda k, d=None: values.get(k, d))
    return values


@pytest.fixture
def installed(monkeypatch, tmp_path, prefs):
    monkeypatch.setattr(local_llm, "LOCAL_DIR", tmp_path / "local")
    d = local_llm.model_dir()
    d.mkdir(parents=True)
    (d / local_llm.COMPLETE_MARKER).write_text("{}")
    return d


class FakeRunner:
    """Stands in for _Runner: runs jobs inline and replies with a canned string."""

    def __init__(self, reply="", error=None):
        self.reply, self.error = reply, error
        self.prompts = []

    def submit(self, fn):
        from concurrent.futures import Future
        f = Future()
        try:
            f.set_result(fn())
        except Exception as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def ensure(self, m):
        pass

    def prompt_tokens(self, system, user):
        self.prompts.append((system, user))
        return [1, 2, 3]

    def generate(self, tokens, max_tokens, on_piece=None):
        if self.error:
            raise self.error
        if on_piece:
            on_piece(self.reply[: len(self.reply) // 2])
            on_piece(self.reply)
        return self.reply


def _reply(**kw):
    d = {"text": "", "confidence": 0.0, "matched_phrase": "", "notes": "", "alternatives": []}
    d.update(kw)
    return json.dumps(d)


# ------------------------------------------------------------------ engine choice
@pytest.mark.parametrize("pref,has_claude,local,expected", [
    ("auto", True, True, "claude"),
    ("auto", True, False, "claude"),
    ("auto", False, True, "local"),
    ("auto", False, False, None),
    ("local", True, True, "local"),
    ("local", True, False, None),
    ("claude", False, True, None),
    ("claude", True, True, "claude"),
])
def test_engine(prefs, pref, has_claude, local, expected):
    prefs["cleanup_engine"] = pref
    assert local_llm.engine(has_claude=has_claude, local_ready=local) == expected


def test_installed_needs_the_complete_marker(prefs, monkeypatch, tmp_path):
    monkeypatch.setattr(local_llm, "LOCAL_DIR", tmp_path / "local")
    local_llm.model_dir().mkdir(parents=True)          # a half-finished download
    assert not local_llm.installed()
    (local_llm.model_dir() / local_llm.COMPLETE_MARKER).write_text("{}")
    assert local_llm.installed()


def test_models_are_pinned():
    for m in local_llm.MODELS.values():
        assert len(m.revision) == 40 and m.repo.startswith("mlx-community/")


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("reply", [
    '{"text": "Run the tests.", "confidence": 0.9}',
    '```json\n{"text": "Run the tests.", "confidence": 0.9}\n```',
    'Sure! {"text": "Run the tests.", "confidence": 0.9} Hope that helps.',
])
def test_parse_reply_tolerates_wrapping(reply):
    assert local_llm.parse_reply(reply)["text"] == "Run the tests."


def test_parse_reply_rejects_no_json():
    with pytest.raises(ValueError):
        local_llm.parse_reply("Run the tests.")


# ------------------------------------------------------------------ clean
def test_clean_returns_local_result(installed):
    r = FakeRunner(_reply(text="Run the tests now.", confidence=0.8, notes="b->r"))
    seen = []
    res = local_llm.clean(HYPS, CTX, CleanupLevel.LIGHT, on_text=seen.append, runner=r)
    assert res.source == "local" and res.text == "Run the tests now." and res.confidence == 0.8
    assert res.raw_best == "bun the vests" and not res.auto
    assert seen[-1] == "Run the tests now."
    system, user = r.prompts[0]
    assert "homophenes" in system and "Answer format" in system   # same guide as Claude, plus format
    assert "bun the vests" in user and "Terminal" in user


def test_clean_known_phrase_is_pasted_exactly(installed, monkeypatch):
    from lippy import cleanup
    monkeypatch.setattr(cleanup, "cached_phrases", lambda: {"run_tests": "Run the tests."})
    r = FakeRunner(_reply(text="run tests", confidence=0.9, matched_phrase="run_tests"))
    res = local_llm.clean(HYPS, CTX, runner=r)
    assert res.text == "Run the tests." and res.matched_phrase == "run_tests"


def test_clean_unknown_phrase_id_is_dropped(installed):
    r = FakeRunner(_reply(text="Run it.", confidence=0.9, matched_phrase="made_up"))
    res = local_llm.clean(HYPS, CTX, runner=r)
    assert res.matched_phrase is None and res.text == "Run it."


def test_clean_bad_reply_falls_back_to_lip_reading(installed):
    res = local_llm.clean(HYPS, CTX, runner=FakeRunner("I think they said run the tests"))
    assert res.text == "Bun the vests." or res.text.lower().startswith("bun the vests")
    assert res.confidence >= config.MIN_CONFIDENCE_TO_PASTE and not res.auto
    assert "unreadable" in res.notes


def test_clean_model_error_is_a_note(installed):
    from lippy import messages
    res = local_llm.clean(HYPS, CTX, runner=FakeRunner(error=RuntimeError("metal oom")))
    assert res.text == "" and res.notes.startswith("local model error")
    assert messages.classify(res.notes) == "local_error"


def test_clean_not_installed(prefs, monkeypatch, tmp_path):
    from lippy import messages
    monkeypatch.setattr(local_llm, "LOCAL_DIR", tmp_path / "none")
    res = local_llm.clean(HYPS, CTX, runner=FakeRunner(_reply(text="x")))
    assert res.text == "" and messages.classify(res.notes) == "local_missing"


def test_clean_no_guesses(installed):
    assert local_llm.clean([], CTX, runner=FakeRunner()).notes == "no lip-reading guesses"


# ------------------------------------------------------------------ prompt cache reuse
def test_common_prefix():
    assert local_llm._common_prefix([1, 2, 3, 4], [1, 2, 9]) == 2
    assert local_llm._common_prefix([], [1]) == 0


# ------------------------------------------------------------------ fusion picks the engine
def test_fusion_uses_local_when_engine_is_local(monkeypatch):
    from lippy import fusion
    monkeypatch.setattr(local_llm, "engine", lambda *a, **k: "local")
    assert fusion._default_clean() is local_llm.clean
    monkeypatch.setattr(local_llm, "engine", lambda *a, **k: "claude")
    from lippy import cleanup
    assert fusion._default_clean() is cleanup.clean


# ------------------------------------------------------------------ chooser
def _st(**kw):
    st = {"engine": "auto", "has_claude": False, "installed": False, "downloading": False,
          "runtime": True, "model": local_llm.MODELS["standard"]}
    st.update(kw)
    return st


def _actions(st):
    return [a for _, a in local_setup.options(st)]


def test_options_first_run_offers_download_and_key():
    assert _actions(_st()) == ["download", "add_key", "cancel"]
    assert "2.3 GB" in local_setup.options(_st())[0][0]


def test_options_with_claude_and_model():
    assert _actions(_st(has_claude=True, installed=True)) == ["use_local", "remove", "cancel"]
    assert _actions(_st(has_claude=True, installed=True, engine="local")) == ["use_claude", "remove", "cancel"]


def test_options_while_downloading_or_without_mlx():
    assert _actions(_st(downloading=True)) == ["cancel"]
    assert _actions(_st(runtime=False)) == ["add_key", "cancel"]


def test_options_never_more_than_four_buttons():
    for st in (_st(), _st(installed=True), _st(has_claude=True), _st(installed=True, engine="local")):
        assert 2 <= len(local_setup.options(st)) <= 4
