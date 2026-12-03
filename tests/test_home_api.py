"""Home window bridge methods (lippy/home_api.py) with a fake app and a fake window side."""
import sys
import threading
import types

import pytest

import lippy
from lippy import bus, config, history, memory, settings
from lippy.home_api import ApiError, HomeAPI
from lippy.types import AppState


class FakeApp:
    def __init__(self):
        self.state = AppState.LISTENING
        self.reader_ready = threading.Event()
        self.reader_ready.set()
        self.model_progress = None
        self._cam_problem = None
        self.key = True
        self.toggled = 0
        self.logs = []

    def settings(self):
        return {"enabled": False}

    def _has_claude_access(self):
        return self.key

    def toggle_handsfree(self):
        self.toggled += 1

    def _log(self, msg):
        self.logs.append(msg)


class FakeUI:
    def __init__(self):
        self.calls = []

    def on_main(self, fn):
        self.calls.append("main")
        fn()

    def copy_text(self, text):
        self.calls.append(("copy", text))

    def repaste(self, text):
        if text == "boom":
            raise ApiError("no_accessibility", "nope")
        self.calls.append(("repaste", text))

    def app_name(self, bundle):
        return {"com.tinyspeck.slackmacgap": "Slack"}.get(bundle, bundle)

    def appearance(self):
        return "dark"


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_DICTIONARY_FILE", tmp_path / "dictionary.txt")
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    ui = FakeUI()
    a = HomeAPI(FakeApp(), ui)
    a.fake_ui = ui
    return a


def ok(api, method, params=None):
    result, error = api.call(method, params or {})
    assert error is None, error
    return result


def err(api, method, params=None):
    result, error = api.call(method, params or {})
    assert result is None and set(error) == {"code", "message"}
    return error["code"]


def test_dispatch_and_unknown_method(api):
    r = api.dispatch({"id": "7", "method": "nope.nothing", "params": {}})
    assert r == {"id": "7", "result": None,
                 "error": {"code": "unknown_method", "message": "unknown method 'nope.nothing'"}}
    assert api.dispatch("junk")["error"]["code"] == "bad_request"
    assert api.dispatch({"id": "1", "method": "history.list", "params": []})["error"]["code"] == "bad_params"
    r = api.dispatch({"id": "2", "method": "stats.summary"})
    assert r["id"] == "2" and r["error"] is None and "total_words" in r["result"]


def test_internal_errors_become_codes(api, monkeypatch):
    monkeypatch.setattr(history, "all_items", lambda: 1 / 0)
    assert err(api, "stats.summary") == "internal"
    assert any("stats.summary failed" in m for m in api.app.logs)


def test_every_contract_method_is_registered(api):
    import re
    from pathlib import Path
    doc = (Path(__file__).resolve().parents[1] / "docs" / "HOME_API.md").read_text()
    table = doc.split("## Methods", 1)[1].split("## Events", 1)[0]
    names = set()
    for cell in re.findall(r"^\| ([^|]+) \|", table, re.M):
        names |= set(re.findall(r"`([a-z]+\.[a-z_]+)`", cell))
    assert names and names <= set(api.methods), names - set(api.methods)


def test_app_info(api, monkeypatch):
    settings.set("onboarding_done", True)
    api.app.model_progress = 0.5
    info = ok(api, "app.info")
    assert info["version"] == lippy.__version__ and info["state"] == "listening"
    assert info["enabled"] is False and info["model_ready"] is True and info["model_progress"] == 0.5
    assert info["onboarding_done"] is True and info["appearance"] == "dark"
    assert info["hotkey_label"] and info["hotkey_symbol"]
    assert info["appearance_setting"] == "system" and info["contrib_enabled"] is False
    # the pill glow, resolved for the window's appearance (dark here): "auto" draws metallic
    assert info["glow"] is True and info["glow_setting"] == "auto" and info["glow_style"] == "metallic"


def test_app_info_glow_style(api, monkeypatch):
    from lippy import home_api
    settings.update(pill_glow=False, pill_glow_style="chromatic")
    info = ok(api, "app.info")
    assert info["glow"] is False and info["glow_style"] == "chromatic"
    settings.update(pill_glow=True, pill_glow_style="soft")
    assert ok(api, "app.info")["glow_style"] == "soft"
    settings.set("pill_glow_style", "auto")
    monkeypatch.setattr(api.ui, "appearance", lambda: "light")
    assert ok(api, "app.info")["glow_style"] == "chromatic"
    assert home_api.glow_info("dark")["glow_style"] == "metallic"
    settings.set("pill_glow_style", "nonsense")             # unknown saved value -> auto
    assert home_api.glow_info("light") == {"glow": True, "glow_setting": "auto", "glow_style": "chromatic"}


def test_stats_summary(api):
    history.add("one two three", "pasted", duration_s=1.5)
    history.add("four", "discarded")
    s = ok(api, "stats.summary")
    assert s["total_words"] == 3 and s["total_dictations"] == 1 and s["streak_days"] == 1
    assert len(s["last_7_days"]) == 7


def test_history_list_copy_repaste_delete_clear(api):
    a = history.add("hello world", "pasted", app="Slack", duration_s=2.0)
    b = history.add("second take", "discarded", app="Mail", edited=False)
    r = ok(api, "history.list")
    assert [i["text"] for i in r["items"]] == ["second take", "hello world"] and r["more"] is False
    item = r["items"][1]
    assert set(item) == {"id", "t", "text", "raw", "status", "app", "words", "duration_s", "edited"}
    assert item["words"] == 2 and item["duration_s"] == 2.0 and item["edited"] is False
    r = ok(api, "history.list", {"limit": 1})
    assert len(r["items"]) == 1 and r["more"] is True
    r = ok(api, "history.list", {"limit": 5, "before": r["items"][0]["t"]})
    assert [i["id"] for i in r["items"]] == [a["id"]]
    assert [i["id"] for i in ok(api, "history.list", {"app": "Mail"})["items"]] == [b["id"]]
    assert [i["id"] for i in ok(api, "history.list", {"status": "pasted", "query": "HELLO"})["items"]] == [a["id"]]
    assert err(api, "history.list", {"limit": "many"}) == "bad_params"

    assert ok(api, "history.copy", {"id": a["id"]}) == {"ok": True}
    assert ok(api, "history.repaste", {"id": a["id"]}) == {"ok": True}
    assert api.fake_ui.calls == [("copy", "hello world"), ("repaste", "hello world")]
    assert err(api, "history.copy", {"id": "missing"}) == "not_found"
    assert err(api, "history.copy", {}) == "bad_params"
    boom = history.add("boom", "pasted")
    assert err(api, "history.repaste", {"id": boom["id"]}) == "no_accessibility"

    events = []
    bus.subscribe(events.append)
    try:
        assert ok(api, "history.delete", {"id": a["id"]}) == {"ok": True}
        assert err(api, "history.delete", {"id": a["id"]}) == "not_found"
        assert ok(api, "history.clear") == {"ok": True}
    finally:
        bus.unsubscribe(events.append)
    assert [e["kind"] for e in events] == ["stats", "stats"]
    assert ok(api, "history.list")["items"] == []


def test_dictionary_and_learned(api):
    assert ok(api, "dictionary.list") == {"words": [], "learned": []}
    ok(api, "dictionary.add", {"word": "  Kubernetes "})
    ok(api, "dictionary.add", {"word": "kubernetes"})     # case-insensitive duplicate
    ok(api, "dictionary.add", {"word": "GitHub"})
    assert ok(api, "dictionary.list")["words"] == ["Kubernetes", "GitHub"]
    ok(api, "dictionary.remove", {"word": "Kubernetes"})
    assert ok(api, "dictionary.list")["words"] == ["GitHub"]
    assert err(api, "dictionary.add", {"word": " "}) == "bad_params"

    memory.learn("open the arm repo", "open the GitHub repo")
    learned = ok(api, "dictionary.list")["learned"]
    assert learned == [{"from": "arm", "to": "GitHub", "count": 1}]
    ok(api, "learned.forget", {"from": "arm"})
    assert ok(api, "dictionary.list")["learned"] == []


def test_snippets_with_module(api, monkeypatch):
    store = {}

    def save(sid, trigger, text):
        sid = sid or f"s{len(store) + 1}"
        if not trigger.strip():
            raise ValueError("empty trigger")
        store[sid] = {"id": sid, "trigger": trigger, "text": text}
        return store[sid]

    mod = types.SimpleNamespace(list_snippets=lambda: list(store.values()), save=save,
                                delete=lambda sid: store.pop(sid, None))
    monkeypatch.setitem(sys.modules, "lippy.snippets", mod)
    s = ok(api, "snippets.save", {"trigger": "my email", "text": "me@example.com"})
    assert s == {"id": "s1", "trigger": "my email", "text": "me@example.com"}
    ok(api, "snippets.save", {"id": "s1", "trigger": "my email", "text": "new@example.com"})
    assert ok(api, "snippets.list") == {"items": [{"id": "s1", "trigger": "my email",
                                                    "text": "new@example.com"}]}
    assert err(api, "snippets.save", {"trigger": "x"}) == "bad_params"
    assert ok(api, "snippets.delete", {"id": "s1"}) == {"ok": True}
    assert ok(api, "snippets.list") == {"items": []}


def test_snippets_without_module(api, monkeypatch):
    monkeypatch.setitem(sys.modules, "lippy.snippets", None)     # import fails
    assert ok(api, "snippets.list") == {"items": []}
    assert err(api, "snippets.save", {"trigger": "a", "text": "b"}) == "unavailable"
    assert err(api, "snippets.delete", {"id": "x"}) == "unavailable"


def test_styles(api):
    r = ok(api, "styles.list")
    assert r["default"] == config.DEFAULT_STYLE
    assert [o["value"] for o in r["options"]] == list(config.STYLE_CHOICES)
    slack = next(a for a in r["apps"] if a["bundle"] == "com.tinyspeck.slackmacgap")
    assert slack == {"bundle": "com.tinyspeck.slackmacgap", "name": "Slack", "style": "chat"}
    ok(api, "styles.set", {"bundle": "com.tinyspeck.slackmacgap", "style": "email"})
    ok(api, "styles.set", {"bundle": "com.example.new", "style": "doc"})
    assert settings.get("app_styles") == {"com.tinyspeck.slackmacgap": "email", "com.example.new": "doc"}
    styles = {a["bundle"]: a["style"] for a in ok(api, "styles.list")["apps"]}
    assert styles["com.tinyspeck.slackmacgap"] == "email" and styles["com.example.new"] == "doc"
    ok(api, "styles.set", {"bundle": "com.tinyspeck.slackmacgap", "style": "default"})
    ok(api, "styles.set", {"bundle": "com.example.new", "style": "default"})
    assert settings.get("app_styles") == {}
    styles = {a["bundle"]: a["style"] for a in ok(api, "styles.list")["apps"]}
    assert styles["com.tinyspeck.slackmacgap"] == "chat" and "com.example.new" not in styles
    assert err(api, "styles.set", {"bundle": "x", "style": "shouty"}) == "bad_params"


def test_setup_checklist(api, monkeypatch):
    from lippy import permissions
    monkeypatch.delenv("LIPPY_CONTRIB", raising=False)
    monkeypatch.setattr(permissions, "status", lambda: {"camera": True, "accessibility": True,
                                                        "input_monitoring": None})
    items = ok(api, "setup.checklist")["items"]
    # "Help improve Lippy" is hidden unless contributions are enabled
    assert [i["id"] for i in items] == ["key", "permissions", "camera", "practice", "tune"]
    settings.set("contrib_enabled", True)
    items = ok(api, "setup.checklist")["items"]
    assert [i["id"] for i in items] == ["key", "permissions", "camera", "practice", "tune", "contribute"]
    assert ok(api, "app.info")["contrib_enabled"] is True
    settings.set("contrib_enabled", False)
    monkeypatch.setenv("LIPPY_CONTRIB", "1")
    assert ok(api, "setup.checklist")["items"][-1]["action"] == "open_recorder"
    done = {i["id"]: i["done"] for i in items}
    assert done == {"key": True, "permissions": True, "camera": True, "practice": False,
                    "tune": False, "contribute": False}
    assert all(i["label"] and i["action"] for i in items)
    history.add("first dictation", "pasted")
    api.app.key = False
    api.app._cam_problem = "Camera stopped"
    done = {i["id"]: i["done"] for i in ok(api, "setup.checklist")["items"]}
    assert done["practice"] is True and done["key"] is False and done["camera"] is False


def test_actions_run(api, monkeypatch):
    from lippy import diagnostics, menubar, onboarding, recorder, settings_window, updater
    calls = []
    monkeypatch.setattr(settings_window, "show", lambda app, tab=None, menubar=None: calls.append(("settings", tab)))
    monkeypatch.setattr(onboarding, "show", lambda app, step=None: calls.append(("setup", step)))
    monkeypatch.setattr(recorder, "show", lambda app=None: calls.append("recorder"))
    monkeypatch.setattr(menubar, "_open_log", lambda: calls.append("log"))
    monkeypatch.setattr(diagnostics, "report_problem", lambda app=None: calls.append("report"))
    copied = threading.Event()
    monkeypatch.setattr(diagnostics, "copy_diagnostics", lambda app=None: copied.set())
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "check_for_updates", lambda: calls.append("updates"))
    for action in ("open_settings", "open_settings:vocabulary", "open_settings:general", "open_setup",
                   "open_setup:camera", "open_recorder", "open_log", "report_problem",
                   "check_updates", "toggle_dictation", "copy_diagnostics"):
        assert ok(api, "actions.run", {"action": action}) == {"ok": True}, action
    assert calls == [("settings", None), ("settings", "vocab"), ("settings", "general"),
                     ("setup", None), ("setup", "camera"), "recorder", "log", "report", "updates"]
    assert api.app.toggled == 1 and copied.wait(2)
    for bad in ("open_settings:nowhere", "open_setup:nowhere", "explode", "tune_now:x"):
        assert err(api, "actions.run", {"action": bad}) == "bad_params", bad
    assert err(api, "actions.run", {}) == "bad_params"
    monkeypatch.setattr(updater, "available", lambda: False)
    assert err(api, "actions.run", {"action": "check_updates"}) == "unavailable"


def _fake_adapter(monkeypatch, busy=False):
    started = []

    def tune(app=None, on_progress=None, on_done=None):
        if busy:
            raise RuntimeError("a tune-up is already running")
        started.append(app)
        on_progress(0.5, "Training…")
        on_done(types.SimpleNamespace(message="Better by 12%", improved=True))

    fake = types.SimpleNamespace(tune=tune, status=lambda: {"exists": False, "enabled": False,
                                                            "training": False, "progress": 0.0,
                                                            "message": "", "meta": None})
    monkeypatch.setitem(sys.modules, "lippy.adapter", fake)
    monkeypatch.setattr(lippy, "adapter", fake, raising=False)
    return started


def test_tune_now_and_status(api, monkeypatch):
    started = _fake_adapter(monkeypatch)
    events = []
    bus.subscribe(events.append)
    try:
        assert ok(api, "actions.run", {"action": "tune_now"}) == {"ok": True}
    finally:
        bus.unsubscribe(events.append)
    assert started == [api.app]
    tune = [{k: v for k, v in e.items() if k not in ("kind", "t")} for e in events if e["kind"] == "tune"]
    assert tune == [{"progress": 0.5, "message": "Training…"},
                    {"progress": 1.0, "message": "Better by 12%", "done": True, "improved": True}]
    assert ok(api, "tune.status")["exists"] is False
    _fake_adapter(monkeypatch, busy=True)
    assert err(api, "actions.run", {"action": "tune_now"}) == "busy"


def test_settings_get_set(api):
    s = ok(api, "settings.get")
    assert s["hotkey"] == settings.DEFAULTS["hotkey"] and "auto_paste" in s
    seen = []
    unsub = settings.subscribe(seen.append)
    try:
        assert ok(api, "settings.set", {"key": "auto_paste", "value": False}) == {"ok": True}
        ok(api, "settings.set", {"key": "preview_timeout_s", "value": 20})
    finally:
        unsub()
    assert settings.get("auto_paste") is False and settings.get("preview_timeout_s") == 20.0
    assert seen == [{"auto_paste": False}, {"preview_timeout_s": 20.0}]
    assert err(api, "settings.set", {"key": "not_a_setting", "value": 1}) == "bad_params"
    assert err(api, "settings.set", {"key": "auto_paste"}) == "bad_params"
    assert err(api, "settings.set", {"key": "auto_paste", "value": "yes"}) == "bad_params"
    assert err(api, "settings.set", {"key": "hotkey", "value": 3}) == "bad_params"
