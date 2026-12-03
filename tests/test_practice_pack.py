"""Practice packs (lippy/practice_pack.py): offline generation, dedupe, length limits, profile mix."""
import json
import types

import pytest

from lippy import config, practice_pack as pp, settings


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    settings._reset_for_tests()
    yield tmp_path
    settings._reset_for_tests()


HIST = [
    {"t": 1, "text": "Push the Kubernetes config to staging.", "raw": "push the cuban eighties config to staging",
     "status": "pasted", "edited": True},
    {"t": 2, "text": "Ask Priya about the Kubernetes rollout.", "raw": "ask maria about the rollout",
     "status": "pasted", "edited": False},
    {"t": 3, "text": "rename user_id in schema.py", "raw": "", "status": "pasted"},
    {"t": 4, "text": "Thanks!", "raw": "thanks", "status": "pasted"},
    {"t": 5, "text": "Can you check the staging rollout again", "raw": "can you check the rollout", "status": "pasted"},
]
CORR = [("cuban eighties", "Kubernetes", 3), ("maria", "Priya", 2)]


def build(n=30, **kw):
    args = dict(history_items=HIST, corrections=CORR, dictionary=["Grafana", "k8s"],
                phrases=["Ship it to Zendesk"], exclude=())
    args.update(kw)
    return pp.build(n, **args)


def test_target_words_rank_corrections_first():
    words = pp.target_words(history_items=HIST, corrections=CORR, dictionary=["Grafana", "k8s"],
                            phrases=[])
    assert words[:2] == ["kubernetes", "priya"]
    assert "grafana" in words and "k8s" not in words           # not mouthable
    assert "the" not in words


def test_build_offline_limits_and_dedupe(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    (prompts / "tune_engineering.yaml").write_text(
        "version: 1\nsentences:\n" + "".join(
            f"  - {{id: te_{i}, text: \"run the linter on file {w}\", group: engineer}}\n"
            for i, w in enumerate("abcdefghijklmnop")))
    pack = build(prof="code", prompts_dir=prompts)
    texts = [s.text for s in pack]
    assert 0 < len(pack) <= 30 and len(set(texts)) == len(texts)
    assert len({s.id for s in pack}) == len(pack) and all(s.id.startswith("pp_") for s in pack)
    for t in texts:
        assert pp.MIN_WORDS <= len(t.split()) <= pp.MAX_WORDS
        assert not any(ch.isdigit() for ch in t) and "_" not in t
    joined = " ".join(texts)
    assert "kubernetes" in joined and "priya" in joined and "grafana" in joined
    assert "can you check the staging rollout again" in texts     # their own clean sentence
    assert not any("user" in t and "id" in t for t in texts)      # code-like history skipped
    assert any(t.startswith("run the linter") for t in texts)     # profile base set mixed in


def test_build_excludes_already_practised():
    first = build()
    again = build(exclude={s.text for s in first})
    assert not ({s.text for s in first} & {s.text for s in again})


def test_profile_base_set_falls_back_to_sentences_yaml(tmp_path):
    prompts = tmp_path / "p"
    prompts.mkdir()
    (prompts / "sentences.yaml").write_text(
        "version: 1\nsentences:\n"
        "  - {id: a1, text: run the tests again, group: engineer}\n"
        "  - {id: b1, text: the birch canoe slid on the smooth planks, group: general}\n")
    assert pp.base_sentences("code", prompts) == ["run the tests again"]
    assert pp.base_sentences("general", prompts) == ["the birch canoe slid on the smooth planks"]
    assert len(pp.base_sentences("both", prompts)) == 2
    assert pp.base_sentences("both", tmp_path / "missing") == []


def test_shipped_profiles_load():
    for prof in ("code", "general", "both"):
        assert len(pp.base_sentences(prof)) >= 10


def test_profile_setting(monkeypatch):
    assert pp.profile() == "both"
    settings.set("writing_profile", "code")
    assert pp.profile() == "code"
    settings.set("writing_profile", "nonsense")
    assert pp.profile() == "both"


def test_claude_path_is_one_cheap_call_and_filtered():
    calls = []

    class Msgs:
        def create(self, **kw):
            calls.append(kw)
            arr = ["Kubernetes is down again today.", "deploy v2 to prod", "ok",
                   "Priya fixed the Grafana alerts"]
            return types.SimpleNamespace(content=[types.SimpleNamespace(text=json.dumps(arr))])
    client = types.SimpleNamespace(messages=Msgs())
    pack = build(use_claude=True, client=client)
    assert len(calls) == 1 and calls[0]["model"] == pp.CLAUDE_MODEL
    texts = {s.text for s in pack}
    assert "kubernetes is down again today" in texts and "deploy v2 to prod" not in texts


def test_claude_failure_falls_back_offline():
    class Broken:
        def create(self, **kw):
            raise RuntimeError("no network")
    pack = build(use_claude=True, client=types.SimpleNamespace(messages=Broken()))
    assert len(pack) > 5


def test_make_session_plans_one_silent_take_each(data_dir):
    pack = build(n=6)
    s = pp.make_session(pack)
    assert s.local and len(s.plan) == len(pack)
    assert {i.condition for i in s.plan} == {pp.CONDITION}
    assert s.root == data_dir / "learn" / "practice" and s.title == "Practice my words"
    assert settings.get("contrib_speaker_id") == ""             # its own speaker, not the tune-up's
