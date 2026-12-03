"""Settings plumbing (config.apply_settings), hotkey options / toggle mode, camera resolution
choice, and the Settings window helpers + build."""
import threading

import pytest

from lippy import config, settings

ENV_VARS = [v for _, v, _ in config.SETTINGS_MAP.values() if v] + ["LIPPY_CAMERA_INDEX"]


@pytest.fixture
def clean_config(monkeypatch):
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)
    for name in list(config.SETTINGS_MAP) + ["APP_STYLES", "CAMERA_INDEX"]:
        monkeypatch.setattr(config, name, getattr(config, name))
    config.apply_settings()
    yield


# ------------------------------------------------------------------ apply_settings
def test_defaults_when_nothing_set(clean_config):
    assert config.HOTKEY == "alt_r" and config.HOTKEY_MODE == "hold"
    assert config.CLAUDE_MODEL == "claude-opus-5-5" and config.CLAUDE_SPEED == "fast"
    assert config.WAKE_ENABLED is False            # 'Hey Lippy' is beta: off by default
    assert config.CAMERA_RESOLUTION == "auto" and config.CAMERA_UNIQUE_ID == ""
    assert config.APP_STYLES == config.DEFAULT_APP_STYLES


def test_settings_json_over_default(clean_config):
    settings.update(hotkey="cmd_r", hotkey_mode="toggle", claude_model="claude-sonnet-5-5",
                    claude_fast=False, org="tanda", auto_paste=False, preview_timeout_s=20,
                    cleanup_level="full", wake_enabled=True, camera_resolution="640x480")
    config.apply_settings()
    assert (config.HOTKEY, config.HOTKEY_MODE) == ("cmd_r", "toggle")
    assert config.CLAUDE_MODEL == "claude-sonnet-5-5" and config.CLAUDE_SPEED == ""
    assert config.ORG == "tanda" and config.AUTO_PASTE is False
    assert config.PREVIEW_TIMEOUT_S == 20.0 and config.CLEANUP_LEVEL == "full"
    assert config.WAKE_ENABLED is True and config.CAMERA_RESOLUTION == "640x480"


def test_env_over_settings_json(clean_config, monkeypatch):
    settings.update(hotkey="cmd_r", org="tanda", stage_enabled=False)
    monkeypatch.setenv("LIPPY_HOTKEY", "f13")
    monkeypatch.setenv("LIPPY_ORG", "acme")
    monkeypatch.setenv("LIPPY_STAGE", "1")
    config.apply_settings()
    assert config.HOTKEY == "f13" and config.ORG == "acme" and config.STAGE_ENABLED is True
    assert config.env_override("HOTKEY") == "LIPPY_HOTKEY"
    assert config.env_override("CAMERA_RESOLUTION") is None


def test_cli_over_env(clean_config, monkeypatch):
    import argparse
    from lippy.app import apply_args
    monkeypatch.setenv("LIPPY_ORG", "acme")
    monkeypatch.setenv("LIPPY_LEVEL", "full")
    settings.update(wake_enabled=True)
    config.apply_settings()
    apply_args(argparse.Namespace(org="tanda", level="light", no_wake=True, demo=False,
                                  airpods=False, no_airpods=False, stage=False, no_stage=False))
    assert config.ORG == "tanda" and config.CLEANUP_LEVEL == "light" and config.WAKE_ENABLED is False


def test_bad_values_are_ignored(clean_config, monkeypatch):
    settings.update(hotkey="caps_lock", preview_timeout_s="soon", cleanup_level="medium")
    config.apply_settings()
    assert config.HOTKEY == "alt_r" and config.PREVIEW_TIMEOUT_S == 10.0
    assert config.CLEANUP_LEVEL == "light"
    monkeypatch.setenv("LIPPY_HOTKEY", "nonsense")
    settings.update(hotkey="cmd_r")
    config.apply_settings()
    assert config.HOTKEY == "cmd_r"        # a broken env value doesn't beat a good setting


def test_app_styles_merge(clean_config):
    settings.set("app_styles", {"com.example.Notes": "doc", "com.apple.mail": "chat",
                                "com.tinyspeck.slackmacgap": "default", "com.bad": "shouty"})
    config.apply_settings()
    assert config.APP_STYLES["com.example.Notes"] == "doc"
    assert config.APP_STYLES["com.apple.mail"] == "chat"
    assert "com.tinyspeck.slackmacgap" not in config.APP_STYLES
    assert "com.bad" not in config.APP_STYLES
    from lippy.context import style_for_bundle
    assert style_for_bundle("com.example.Notes").value == "doc"


def test_style_overrides_round_trip(clean_config):
    from lippy.settings_window import style_overrides
    table = dict(config.DEFAULT_APP_STYLES)
    table["com.apple.mail"] = "chat"
    table.pop("notion.id")
    table["com.example.X"] = "email"
    ov = style_overrides(table)
    assert ov == {"com.apple.mail": "chat", "notion.id": "default", "com.example.X": "email"}
    settings.set("app_styles", ov)
    config.apply_settings()
    assert config.APP_STYLES == table


# ------------------------------------------------------------------ hotkey
from lippy.hotkey import FLAGS, KEY_DOWN, KEY_UP  # noqa: E402

_ROPT, _RCMD, _F13, _L = 61, 54, 105, 37
_FLAG = {61: 0x80000 | 0x40, 54: 0x100000 | 0x10}   # device-dependent bit: right side


class _Keys:
    """Feeds what the event tap would see for presets: modifiers as flagsChanged, others as keys."""

    def __init__(self, hk):
        self.hk = hk

    def press(self, kc):
        if kc in _FLAG:
            return self.hk.feed(FLAGS, kc, _FLAG[kc])
        return self.hk.feed(KEY_DOWN, kc)

    def release(self, kc):
        if kc in _FLAG:
            return self.hk.feed(FLAGS, kc, 0)
        return self.hk.feed(KEY_UP, kc)


def _hotkey(monkeypatch, key="alt_r", mode="hold", threshold=0.05):
    from lippy.hotkey import Hotkey
    monkeypatch.setattr(config, "HOTKEY", key)
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {})
    monkeypatch.setattr(config, "HOTKEY_MODE", mode)
    monkeypatch.setattr(config, "HOLD_THRESHOLD_S", threshold)
    ev = []
    hk = Hotkey(lambda: ev.append("start"), lambda: ev.append("end"), lambda: ev.append("tap"),
                on_hold_cancel=lambda: ev.append("cancel"))
    return _Keys(hk), ev


def test_hotkey_options_cover_settings_choices():
    from lippy import hotkey
    assert set(hotkey.HOTKEY_OPTIONS) == set(config._HOTKEYS)
    assert hotkey.label("cmd_r") == "Right Command" and hotkey.symbol("alt_r") == "⌥"
    assert hotkey.label("f15") == "F15"


def test_hold_tap_and_chord(monkeypatch):
    import time
    k, ev = _hotkey(monkeypatch)
    k.press(_ROPT)
    k.release(_ROPT)
    assert ev == ["tap"]
    k.press(_ROPT)
    time.sleep(0.12)
    k.release(_ROPT)
    assert ev == ["tap", "start", "end"]
    # Option+L ("@" on German layouts): neither a tap nor dictation
    ev.clear()
    k.press(_ROPT)
    k.press(_L)
    k.release(_ROPT)
    time.sleep(0.08)
    assert ev == []
    # chord after the hold started: the recording is cancelled
    k.press(_ROPT)
    time.sleep(0.12)
    k.press(_L)
    k.release(_ROPT)
    assert ev == ["start", "cancel"]


def test_toggle_mode_taps_only(monkeypatch):
    import time
    k, ev = _hotkey(monkeypatch, key="f13", mode="toggle")
    k.press(_F13)
    time.sleep(0.12)          # a long press is still one tap in toggle mode
    k.release(_F13)
    k.press(_ROPT)            # other keys are ignored
    k.release(_ROPT)
    assert ev == ["tap"]


def test_hotkey_follows_config_change(monkeypatch):
    k, ev = _hotkey(monkeypatch)
    monkeypatch.setattr(config, "HOTKEY", "cmd_r")
    k.hk.restart()
    k.press(_ROPT)
    k.release(_ROPT)
    k.press(_RCMD)
    k.release(_RCMD)
    assert ev == ["tap"]


def test_altgr_layout_detection():
    from lippy import hotkey
    assert hotkey.option_types_characters("com.apple.keylayout.German")
    assert hotkey.option_types_characters("com.apple.keylayout.PolishPro")
    assert not hotkey.option_types_characters("com.apple.keylayout.US")
    assert not hotkey.option_types_characters("com.apple.keylayout.British")
    assert not hotkey.option_types_characters("com.apple.inputmethod.Kotoeri")   # unknown: no alarm
    assert isinstance(hotkey.keyboard_layout_id(), str)


# ------------------------------------------------------------------ app toggle mode
class _MiniApp:
    """Just enough of SilentApp for _on_tap / _stop_handsfree."""

    def __init__(self, state):
        from lippy.app import SilentApp
        from lippy.types import Utterance
        self.lock = threading.RLock()
        self.state = state
        self.utt = Utterance(started_at=0.0, trigger="toggle") if state.value == "listening" else None
        self.calls = []
        self._on_tap = SilentApp._on_tap.__get__(self)
        self._stop_handsfree = SilentApp._stop_handsfree.__get__(self)

    def _editing(self): return False
    def _confirm(self): self.calls.append("confirm")
    def _begin(self, trigger): self.calls.append(("begin", trigger))
    def _finish_locked(self): self.calls.append("finish")
    def pill_handsfree(self, on): self.calls.append(("handsfree", on))
    def _log(self, msg): pass


def test_toggle_mode_tap_starts_and_stops(monkeypatch):
    from lippy.types import AppState
    monkeypatch.setattr(config, "HOTKEY_MODE", "toggle")
    a = _MiniApp(AppState.IDLE)
    a._on_tap()
    assert a.calls == [("begin", "toggle")]
    b = _MiniApp(AppState.LISTENING)
    b._on_tap()
    assert b.calls == ["finish"]
    c = _MiniApp(AppState.PREVIEW)
    c._on_tap()
    assert c.calls == ["confirm"]
    monkeypatch.setattr(config, "HOTKEY_MODE", "hold")
    d = _MiniApp(AppState.IDLE)
    d._on_tap()
    assert d.calls == []                   # hold mode: a tap at rest does nothing


# ------------------------------------------------------------------ camera
def test_choose_resolution():
    from lippy.capture import choose_resolution
    mac = [(1920, 1080, 30.0), (1280, 720, 30.0), (640, 480, 30.0)]
    assert choose_resolution("auto", mac) == (1280, 720)
    assert choose_resolution("auto", [(640, 480, 30.0), (1280, 720, 15.0)]) == (640, 480)  # 720p too slow
    assert choose_resolution("auto", []) == (640, 480)                                    # unknown camera
    assert choose_resolution("640x480", mac) == (640, 480)
    assert choose_resolution("1280x720", [(640, 480, 30.0)]) == (1280, 720)               # user asked


def test_resolve_camera():
    from lippy.capture import resolve_camera
    cams = [{"index": 0, "unique_id": "builtin", "name": "FaceTime HD Camera"},
            {"index": 1, "unique_id": "iphone", "name": "iPhone Camera"}]
    assert resolve_camera("iphone", cams) == (1, "iphone")
    assert resolve_camera("", cams) == (0, "builtin")
    assert resolve_camera("gone", cams) == (0, "builtin")     # not connected: default camera
    assert resolve_camera("x", []) == (config.CAMERA_INDEX, "")


# ------------------------------------------------------------------ vocabulary files
def test_dictionary_and_phrases_round_trip(tmp_path):
    from lippy import settings_window as sw
    d = tmp_path / "dictionary.txt"
    sw.write_dictionary(d, ["Kubernetes", "  ", "Tanda", "Kubernetes"])
    assert sw.read_dictionary(d) == ["Kubernetes", "Tanda"]
    p = tmp_path / "phrases.yaml"
    sw.write_phrases(p, {"ship_it": "Ship it."})
    got = sw.phrases_from_lines(["Ship it.", "Run the linter!", "", "Run the linter!"], sw.read_phrases(p))
    assert got == {"ship_it": "Ship it.", "run_the_linter": "Run the linter!"}
    sw.write_phrases(p, got)
    from lippy.snap import load_phrases
    assert load_phrases(p) == got


def test_memory_forget_one(monkeypatch, tmp_path):
    from lippy import memory
    memory.learn("open the arm repo", "open the GitHub repo")
    memory.learn("deploy to stagging", "deploy to staging")
    heard = [c[0] for c in memory.corrections()]
    assert len(heard) == 2
    memory.forget_correction(heard[0])
    assert [c[0] for c in memory.corrections()] == heard[1:]


def test_keystore_remove(tmp_path, monkeypatch):
    import os
    from lippy import keystore
    monkeypatch.setattr(keystore, "KEY_FILE", tmp_path / "env")
    keystore.save_api_key("sk-ant-x")
    keystore.save_api_key("t", var="OTHER_KEY")
    monkeypatch.setenv(keystore.VAR, "sk-ant-x")
    keystore.remove_api_key()
    assert "ANTHROPIC" not in (tmp_path / "env").read_text() and not os.environ.get(keystore.VAR)
    assert "OTHER_KEY=t" in (tmp_path / "env").read_text()
    monkeypatch.delenv("OTHER_KEY", raising=False)


def test_cost_hint():
    from lippy.settings_window import cost_hint
    assert "2×" in cost_hint("claude-opus-5-5", True)
    assert "$4" in cost_hint("claude-opus-5-5", False)
    assert "$2" in cost_hint("claude-sonnet-5-5", True)      # no fast mode on Sonnet


# ------------------------------------------------------------------ window (needs a window server)
def test_settings_window_builds(clean_config, monkeypatch):
    from types import SimpleNamespace
    try:
        from AppKit import NSApplication
        NSApplication.sharedApplication()
        from lippy import settings_window as sw
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")

    class App:
        stage = camera = airpods = None
        auto_paste_on = True
        level = SimpleNamespace(value="light")
        calls = []

        def settings(self): return {"wake": False, "wake_available": False, "enabled": True}
        def set_level(self, v): self.calls.append(("level", v))

    monkeypatch.setattr(sw, "show", sw.show)
    ctl = sw.SettingsController(App())
    try:
        ctl._build_window()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create a window here: {e!r}")
    try:
        for ident, _ in sw.TABS:
            ctl.select(ident)
            v = ctl.tabview.selectedTabViewItem().view()
            assert v is not None and len(v.subviews()) > 0, ident
        settings.set("hotkey", "cmd_r")
        config.apply_settings()
        ctl.refresh(all_tabs=True)
        # writing tab: choosing a style for the selected app persists an override
        ctl.select("writing")
        row = next(i for i, r in enumerate(ctl._style_rows) if r[1] == "com.apple.mail")
        ctl._style_table.selectRowIndexes_byExtendingSelection_(
            __import__("Foundation").NSIndexSet.indexSetWithIndex_(row), False)
        ctl._style_changed("chat")
        assert settings.get("app_styles") == {"com.apple.mail": "chat"}
        # general tab: appearance + pill glow
        ctl.select("general")
        assert ctl._glow_style_popup.isEnabled()
        assert list(ctl._glow_style_popup.itemTitles()) == ["Automatic", "Chromatic", "Metallic", "Soft"]
        assert ctl._glow_style_popup.titleOfSelectedItem() == "Automatic"     # the new default
        ctl._set_glow_style("metallic")
        assert settings.get("pill_glow_style") == "metallic"
        ctl._set_glow(False)
        assert settings.get("pill_glow") is False and not ctl._glow_style_popup.isEnabled()
        ctl._set_glow_style("soft")
        ctl._set_appearance("dark")
        assert settings.get("pill_glow_style") == "soft" and settings.get("appearance") == "dark"
        ctl._set_appearance("system")
    finally:
        ctl.window.close()


def test_settings_hotkey_recording(clean_config, monkeypatch):
    """Change… (recording a shortcut): NSEvents handed straight to the recorder (never posted to the system)."""
    from types import SimpleNamespace
    try:
        from AppKit import NSApplication, NSEvent
        NSApplication.sharedApplication()
        from lippy import settings_window as sw
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")
    from lippy import hotkey

    suspended = []
    app = SimpleNamespace(hotkey=SimpleNamespace(set_suspended=suspended.append, tap_ok=True,
                                                 tap_active=True),
                          settings=lambda: {}, auto_paste_on=True)
    ctl = sw.SettingsController(app)
    try:
        ctl._build_window()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create a window here: {e!r}")
    monkeypatch.setattr(sw.SettingsController, "_refresh_soon", lambda self, all_tabs=False: self.refresh())
    try:
        ctl._hotkey_record_toggle("k1")          # Change… on the one shortcut
        assert ctl._hk_rec is not None and suspended == [True] and ctl._hk_prompt is not None

        def key(code, flags=0, chars=""):
            return NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_(
                10, (0, 0), flags, 0, 0, None, chars, chars, False, code)
        # Caps Lock is refused, the prompt says so and recording goes on
        assert ctl._hotkey_event(key(57)) is None
        assert "Caps Lock" in ctl._hk_prompt.stringValue() and ctl._hk_rec is not None
        # Esc cancels
        ctl._hotkey_event(key(53, 0, "\x1b"))
        assert ctl._hk_rec is None and suspended[-1] is False
        assert not settings.is_set("hotkey_trigger")
        # F5 (not risky): saved without asking
        ctl._hotkey_record_toggle("k1")
        assert ctl._hk_rec is not None
        ctl._hotkey_event(key(96, 0x800000))
        assert ctl._hk_rec is None
        ctl._hotkey_confirm(hotkey.Trigger("key", keycode=96), "k1")
        assert settings.get("hotkey_trigger") == {"type": "key", "keycode": 96}
        assert settings.get("hotkey_triggers") == [{"type": "key", "keycode": 96, "enabled": True,
                                                    "id": "k1"}]
        config.apply_settings()
        assert hotkey.label() == "F5"
        ctl.refresh()
        # a recorded preset key maps to the same structure (and the old preset name)
        ctl._hotkey_confirm(hotkey.Trigger("modifier", keycode=54), "k1")
        assert settings.get("hotkey") == "cmd_r"
        assert settings.get("hotkey_trigger") == {"type": "modifier", "keycode": 54, "side": "right"}
        # a recorded mouse button
        ctl._hotkey_confirm(hotkey.Trigger("mouse", button=3), "k1")
        config.apply_settings()
        ctl.refresh()
        assert hotkey.label() == "Mouse button 4"
    finally:
        ctl._hotkey_record_stop()
        ctl.window.close()


# ------------------------------------------------------------------ pill text
def test_pill_hints_follow_hotkey(monkeypatch):
    try:
        from lippy import pill
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")
    monkeypatch.setattr(config, "HOTKEY", "cmd_r")
    assert pill.preview_hint() == "⌘ paste  ·  ✕ discard  ·  click to edit"
    assert "⌘ paste the first" in pill.confirm_hint()
    monkeypatch.setattr(config, "HOTKEY_MODE", "toggle")
    assert pill.eye_stop_hint() == "⌘ or click to stop"
    monkeypatch.setattr(config, "HOTKEY_MODE", "hold")
    assert pill.eye_stop_hint() == pill.EYE_STOP_HINT


def test_pill_progress_label():
    try:
        from lippy import pill
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")
    assert pill.progress_label(0.434, "Downloading lip-reading model… 43% (430 of 1002 MB)") == \
        "Downloading model 43%  ·  430 of 1002 MB"
    assert pill.progress_label(0.9, "Checking lip-reading model… 90%") == "Checking model 90%"
    assert pill.progress_label(None, "x") == pill.MINI_LABEL


def test_stored_frames_are_downscaled():
    import numpy as np
    from lippy.capture import STORE_MAX_WIDTH, _downscale
    big = np.zeros((720, 1280, 3), np.uint8)
    assert _downscale(big).shape == (360, STORE_MAX_WIDTH, 3)
    small = np.zeros((480, 640, 3), np.uint8)
    assert _downscale(small) is small
