"""Screen context in the prompt, prompt-cache layout, smart routing, cached file reads, usage/timing.

Uses the mocked-transport client from test_cleanup (real SDK, no network)."""
import json
import os
import time

import pytest

from lippy import cleanup, config, settings
from lippy.types import AppContext, Hypothesis, ScreenContext, Style
from tests.test_cleanup import HYPS, _message_events, _ok, fake_api  # noqa: F401  (fixture)

OUT = json.dumps({"text": "Push the arm.", "confidence": 0.6, "matched_phrase": "", "notes": "",
                  "alternatives": []})
SCREEN = ScreenContext(title="lippy — GitHub", selected="", before_cursor="git push origin ",
                       tab_title="Pull requests · octocat/lippy", hint="")
AGREE = [Hypothesis("push the arm", -1.0), Hypothesis("push the arm", -1.1), Hypothesis("push the arm", -1.2)]


def _ctx(screen=None):
    return AppContext(app_name="Google Chrome", bundle_id="com.google.Chrome", style=Style.PROMPT, screen=screen)


def test_screen_context_only_in_user_message(fake_api):
    rec = fake_api(_ok(_message_events(OUT)))
    cleanup.clean(HYPS, _ctx(SCREEN), route=False)
    body = rec.body
    user = body["messages"][0]["content"]
    assert cleanup.SCREEN_HEADER in user
    assert '"lippy — GitHub"' in user and '"Pull requests · octocat/lippy"' in user
    assert '"git push origin "' not in user and '"git push origin"' in user   # stripped, quoted
    assert user.index("Lip-reading guesses") < user.index(cleanup.SCREEN_HEADER)
    system = json.dumps(body["system"], ensure_ascii=False)
    assert "lippy — GitHub" not in system and "octocat/lippy" not in system and "git push origin" not in system
    assert "On-screen context" in body["system"][0]["text"]   # static instructions explain it


def test_system_block_byte_stable_across_contexts(fake_api):
    rec = fake_api(_ok(_message_events(OUT)))
    cleanup.clean(HYPS, _ctx(None), route=False)
    first = rec.body["system"]
    cleanup.clean(HYPS, _ctx(SCREEN), route=False)
    cleanup.clean(AGREE, _ctx(ScreenContext(title="other")), route=False)
    assert rec.body["system"] == first
    assert json.dumps(json.loads(rec.requests[0].content)["system"]) == json.dumps(rec.body["system"])


def test_no_screen_block_when_empty():
    assert cleanup.screen_lines(None) == []
    assert cleanup.screen_lines(ScreenContext()) == []
    long = cleanup.screen_lines(ScreenContext(before_cursor="x" * 2000 + "END"))
    assert long[-1].endswith('END"') and len(long[-1]) < cleanup.MAX_SCREEN_IN_PROMPT + 60


def test_routing_flag(fake_api):
    rec = fake_api(_ok(_message_events(OUT)))
    assert cleanup.route_model(AGREE, "claude-opus-5-5", enabled=True) == cleanup.ROUTE_MODEL
    assert cleanup.route_model(HYPS, "claude-opus-5-5", enabled=True) == "claude-opus-5-5"   # disagree
    assert cleanup.route_model(AGREE, "claude-opus-5-5", enabled=False) == "claude-opus-5-5"
    assert cleanup.route_model(AGREE, "claude-haiku-5-5", enabled=True) == "claude-haiku-5-5"

    cleanup.clean(AGREE, _ctx())                       # setting default: off
    assert rec.body["model"] == config.CLAUDE_MODEL
    settings.set("smart_routing", True)
    cleanup.clean(AGREE, _ctx())
    assert rec.body["model"] == cleanup.ROUTE_MODEL
    assert "speed" not in rec.body                     # fast mode is Opus-only
    assert rec.body["fallbacks"] == "default"
    cleanup.clean(HYPS, _ctx())                        # hard case stays on Opus
    assert rec.body["model"] == config.CLAUDE_MODEL


def test_usage_and_timing_on_result(fake_api):
    fake_api(_ok(_message_events(OUT)))
    r = cleanup.clean(HYPS, _ctx(), route=False)
    assert set(r.usage) >= {"input_tokens", "output_tokens", "cache_read_input_tokens",
                            "cache_creation_input_tokens"}
    assert r.timing["claude_s"] >= r.timing["ttft_s"] >= 0
    assert r.model == "claude-opus-5-5"


def test_file_reads_cached_until_mtime_changes(monkeypatch, tmp_path):
    cleanup.clear_file_cache()
    calib = tmp_path / "calibration.jsonl"
    user_dict = tmp_path / "dictionary.txt"
    monkeypatch.setattr(config, "CALIBRATION_FILE", calib)
    monkeypatch.setattr(config, "USER_DICTIONARY_FILE", user_dict)
    calib.write_text(json.dumps({"hyps": ["a"], "truth": "first"}) + "\n")
    user_dict.write_text("zebrafish\n")

    reads = {"calib": 0, "dict": 0}
    real_calib, real_dict = cleanup.load_calibration, cleanup._load_dictionary
    monkeypatch.setattr(cleanup, "load_calibration", lambda *a, **k: (reads.__setitem__("calib", reads["calib"] + 1), real_calib(*a, **k))[1])
    monkeypatch.setattr(cleanup, "_load_dictionary", lambda *a, **k: (reads.__setitem__("dict", reads["dict"] + 1), real_dict(*a, **k))[1])

    for _ in range(3):
        req = cleanup.build_request(HYPS, _ctx(), "light", None, "claude-opus-5-5")
    assert reads == {"calib": 1, "dict": 1}
    assert "zebrafish" in req["system"][0]["text"] and "first" in req["system"][1]["text"]

    calib.write_text(calib.read_text() + json.dumps({"hyps": ["b"], "truth": "second one"}) + "\n")
    user_dict.write_text("zebrafish\nokapi\n")
    req = cleanup.build_request(HYPS, _ctx(), "light", None, "claude-opus-5-5")
    assert reads == {"calib": 2, "dict": 2}
    assert "okapi" in req["system"][0]["text"] and "second one" in req["system"][1]["text"]


def test_memory_block_cached_and_invalidated(monkeypatch, tmp_path):
    cleanup.clear_file_cache()
    from lippy import memory
    calls = []
    real = cleanup.build_memory_block
    monkeypatch.setattr(cleanup, "build_memory_block", lambda: (calls.append(1), real())[1])
    cleanup.cached_memory_block()
    cleanup.cached_memory_block()
    assert len(calls) == 1
    memory.learn("push the arm", "push the repo")
    p = memory._path()
    st = p.stat()
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert "\"arm\" -> \"repo\"" in cleanup.cached_memory_block()
    assert len(calls) == 2
