"""Several dictation shortcuts at once (settings "hotkey_triggers"): migration from the single
trigger, matching any enabled one, ownership when two are held, editing helpers, labels and the
Settings rows. Events are fed to Hotkey.feed() in-process; nothing is posted to the system and no
event tap is installed."""
import json
import time

import pytest

from lippy import config, hotkey, settings
from lippy.hotkey import (COMMAND, CONTROL, FLAGS, KEY_DOWN, KEY_UP, MOUSE_DOWN, MOUSE_UP, OPTION,
                          Shortcut, Trigger)

ROPT, RCMD, F5, F13, L, SPACE = 61, 54, 96, 105, 37, 49
ROPT_DOWN, RCMD_DOWN = OPTION | 0x40, COMMAND | 0x10
T_ROPT = Trigger("modifier", keycode=ROPT)
T_RCMD = Trigger("modifier", keycode=RCMD)
T_F5 = Trigger("key", keycode=F5)
T_M4 = Trigger("mouse", button=3)


def _entries(*items):
    """(trigger, enabled) pairs -> settings 'hotkey_triggers' list."""
    return [Shortcut(t, on, f"k{i + 1}").to_dict() for i, (t, on) in enumerate(items)]


def _use(monkeypatch, *items, mode="hold", threshold=0.05):
    for var in ("LIPPY_HOTKEY", "LIPPY_HOTKEY_TRIGGER", "LIPPY_HOTKEY_TRIGGERS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(config, "HOTKEY", "alt_r")
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {})
    monkeypatch.setattr(config, "HOTKEY_TRIGGERS", _entries(*items))
    monkeypatch.setattr(config, "HOTKEY_MODE", mode)
    monkeypatch.setattr(config, "HOLD_THRESHOLD_S", threshold)
    ev = []
    hk = hotkey.Hotkey(lambda: ev.append("start"), lambda: ev.append("end"),
                       lambda: ev.append("tap"), on_hold_cancel=lambda: ev.append("cancel"))
    return hk, ev


# ---------------------------------------------------------------- storage / migration
@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    for var in ("LIPPY_HOTKEY", "LIPPY_HOTKEY_TRIGGER", "LIPPY_HOTKEY_TRIGGERS"):
        monkeypatch.delenv(var, raising=False)
    settings._reset_for_tests()
    for name in ("HOTKEY", "HOTKEY_TRIGGER", "HOTKEY_TRIGGERS"):
        monkeypatch.setattr(config, name, getattr(config, name))
    yield tmp_path
    settings._reset_for_tests()


def test_old_single_settings_become_one_shortcut(store):
    (store / "settings.json").write_text(json.dumps({"hotkey": "cmd_r"}))
    settings._reset_for_tests()
    config.apply_settings()
    assert config.HOTKEY_TRIGGERS == []
    assert hotkey.shortcuts() == [Shortcut(T_RCMD, True, "k1")]
    settings.update(hotkey_trigger={"type": "key", "keycode": F5})
    config.apply_settings()
    assert hotkey.shortcuts() == [Shortcut(T_F5, True, "k1")]
    assert hotkey.active_triggers() == [T_F5] and hotkey.current_trigger() == T_F5
    # nothing was rewritten just by reading
    assert "hotkey_triggers" not in json.loads((store / "settings.json").read_text())


def test_stored_list_wins_and_mirrors_the_primary(store):
    sc = [Shortcut(T_ROPT, False, "a"), Shortcut(T_RCMD, True, "b")]
    settings.update(**hotkey.shortcut_settings(sc))
    data = json.loads((store / "settings.json").read_text())
    assert data["hotkey_triggers"] == [
        {"type": "modifier", "keycode": 61, "side": "right", "enabled": False, "id": "a"},
        {"type": "modifier", "keycode": 54, "side": "right", "enabled": True, "id": "b"}]
    # an older Lippy reading this file gets the first enabled shortcut
    assert data["hotkey_trigger"] == T_RCMD.to_dict() and data["hotkey"] == "cmd_r"
    config.apply_settings()
    assert hotkey.shortcuts() == sc
    assert hotkey.current_trigger() == T_RCMD and hotkey.label() == "Right Command"


def test_bad_and_duplicate_entries_are_dropped(store, capsys):
    settings.update(hotkey_triggers=[
        {"type": "mouse", "button": 0},                                   # unusable
        {"type": "modifier", "keycode": 61, "id": "x"},
        {"type": "key", "keycode": 61, "id": "x"},                         # same key, as "key"
        {"type": "key", "keycode": F5, "id": "x"},                         # repeated id
        {"type": "key", "keycode": F13}, {"type": "mouse", "button": 3},
        {"type": "mouse", "button": 4},                                    # a fifth: too many
    ])
    config.apply_settings()
    sc = hotkey.shortcuts()
    assert [s.trigger for s in sc] == [T_ROPT, T_F5, Trigger("key", keycode=F13), T_M4]
    assert len({s.id for s in sc}) == 4 and sc[0].id == "x"
    assert all(s.enabled for s in sc)
    # nothing usable at all: back to the single trigger
    settings.update(hotkey_triggers=[{"type": "nope"}], hotkey="cmd_r")
    config.apply_settings()
    assert hotkey.shortcuts() == [Shortcut(T_RCMD, True, "k1")]


def test_env_pins_one_trigger_over_the_list(store, monkeypatch):
    settings.update(hotkey_triggers=_entries((T_ROPT, True), (T_RCMD, True)))
    monkeypatch.setenv("LIPPY_HOTKEY", "f13")
    config.apply_settings()
    assert hotkey.active_triggers() == [Trigger("key", keycode=F13)]
    monkeypatch.delenv("LIPPY_HOTKEY")
    monkeypatch.setenv("LIPPY_HOTKEY_TRIGGERS", json.dumps(_entries((T_F5, True), (T_M4, True))))
    config.apply_settings()
    assert hotkey.active_triggers() == [T_F5, T_M4]


# ---------------------------------------------------------------- editing helpers
def test_add_rejects_duplicates_and_caps_the_list():
    sc = [Shortcut(T_ROPT, True, "k1")]
    sc, err = hotkey.add_shortcut(sc, T_RCMD)
    assert not err and [s.trigger for s in sc] == [T_ROPT, T_RCMD] and sc[1].id == "k2"
    same, err = hotkey.add_shortcut(sc, Trigger("modifier", keycode=ROPT))
    assert same == sc and "already one of your shortcuts" in err and "Right Option" in err
    # the remembered character doesn't make a different key
    sc, _ = hotkey.add_shortcut(sc, Trigger("key", keycode=10, name="§"))
    _, err = hotkey.add_shortcut(sc, Trigger("key", keycode=10, name="^"))
    assert "already" in err
    sc, _ = hotkey.add_shortcut(sc, T_M4)
    assert len(sc) == hotkey.MAX_SHORTCUTS
    _, err = hotkey.add_shortcut(sc, T_F5)
    assert "room for 4" in err


def test_replace_toggle_and_remove():
    sc = [Shortcut(T_ROPT, True, "k1"), Shortcut(T_RCMD, False, "k2")]
    new, err = hotkey.replace_shortcut(sc, "k2", T_ROPT)
    assert new == sc and "already" in err
    new, err = hotkey.replace_shortcut(sc, "k1", T_ROPT)          # same key again: fine
    assert not err and new == sc
    new, err = hotkey.replace_shortcut(sc, "k2", T_F5)            # re-recorded: switched on
    assert not err and new[1] == Shortcut(T_F5, True, "k2")
    assert hotkey.set_shortcut_enabled(sc, "k1", False)[0].enabled is False
    assert hotkey.remove_shortcut(sc, "k1") == [Shortcut(T_RCMD, False, "k2")]


def test_removing_the_last_one_switches_it_off():
    sc = hotkey.remove_shortcut([Shortcut(T_F5, True, "k1")], "k1")
    assert sc == [Shortcut(T_F5, False, "k1")]        # never empty: [] would mean "old setting"
    out = hotkey.shortcut_settings(sc)
    assert out["hotkey_triggers"][0]["enabled"] is False


def test_all_off_leaves_no_active_trigger(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, False), (T_F5, False))
    assert hotkey.active_triggers() == [] and not hotkey.any_enabled()
    assert hotkey.current_trigger() == T_ROPT                   # labels still name something
    assert hk._wanted_spec() == ((), False)                      # no event tap at all
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(FLAGS, ROPT, 0)
    assert hk.feed(KEY_DOWN, F5) is False and hk.feed(KEY_UP, F5) is False
    assert ev == []


def test_tap_spec_covers_every_enabled_trigger(monkeypatch):
    hk, _ = _use(monkeypatch, (T_ROPT, True), (T_M4, True))
    assert hk._wanted_spec() == (("keys", "mouse"), True)
    hk, _ = _use(monkeypatch, (T_ROPT, True), (T_M4, False))
    assert hk._wanted_spec() == (("keys",), False)
    hk, _ = _use(monkeypatch, (T_M4, True))
    assert hk._wanted_spec() == (("mouse",), True)
    Q = pytest.importorskip("Quartz")
    both = hk._mask(("keys", "mouse"))
    assert both == hk._mask("keys") | hk._mask("mouse")
    assert both & Q.CGEventMaskBit(Q.kCGEventOtherMouseDown) and both & Q.CGEventMaskBit(Q.kCGEventFlagsChanged)


# ---------------------------------------------------------------- matching
def test_either_key_dictates(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_RCMD, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    hk.feed(FLAGS, ROPT, 0)
    hk.feed(FLAGS, RCMD, RCMD_DOWN)
    time.sleep(0.12)
    hk.feed(FLAGS, RCMD, 0)
    hk.feed(FLAGS, RCMD, RCMD_DOWN)          # a short tap pastes, from either key
    hk.feed(FLAGS, RCMD, 0)
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["start", "end", "start", "end", "tap", "tap"]


def test_disabled_trigger_is_ignored(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_F5, False))
    assert hk.feed(KEY_DOWN, F5) is False                        # not swallowed: types as usual
    assert hk.feed(KEY_UP, F5) is False
    assert ev == []
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["tap"]


def test_mixed_kinds_each_keep_their_swallowing(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_F5, True), (T_M4, True))
    assert hk.feed(KEY_DOWN, F5) is True and hk.feed(KEY_UP, F5) is True
    assert hk.feed(MOUSE_DOWN, button=3) is True and hk.feed(MOUSE_UP, button=3) is True
    assert hk.feed(FLAGS, ROPT, ROPT_DOWN) is False and hk.feed(FLAGS, ROPT, 0) is False
    assert hk.feed(MOUSE_DOWN, button=2) is False                # not a shortcut
    assert ev == ["tap", "tap", "tap"]


def test_two_held_at_once_first_one_owns(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_RCMD, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    assert ev == ["start"]
    hk.feed(FLAGS, RCMD, ROPT_DOWN | RCMD_DOWN)    # second shortcut: ignored, not a chord
    time.sleep(0.12)
    hk.feed(FLAGS, RCMD, ROPT_DOWN)                # its release does nothing either
    assert ev == ["start"]
    hk.feed(FLAGS, ROPT, 0)                        # the owner's release ends the dictation
    assert ev == ["start", "end"]

    # released the other way round: the owner's release ends it, the other's later release is
    # ignored, and a fresh press of the other key then works normally
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    hk.feed(FLAGS, RCMD, ROPT_DOWN | RCMD_DOWN)
    hk.feed(FLAGS, ROPT, RCMD_DOWN)
    assert ev == ["start", "end", "start", "end"]
    hk.feed(FLAGS, RCMD, 0)
    time.sleep(0.12)
    assert ev == ["start", "end", "start", "end"]
    hk.feed(FLAGS, RCMD, RCMD_DOWN)
    hk.feed(FLAGS, RCMD, 0)
    assert ev[-1] == "tap"


def test_key_shortcut_during_a_modifier_hold_is_ignored_and_swallowed(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_F5, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    assert hk.feed(KEY_DOWN, F5, OPTION) is True       # F5 with Option held is still F5
    assert hk.feed(KEY_UP, F5, OPTION) is True
    assert ev == ["start"]                             # not a chord, not a second dictation
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["start", "end"]
    # and the other way round: Right Option during an F5 hold
    hk.feed(KEY_DOWN, F5)
    time.sleep(0.12)
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["start", "end", "start"]
    hk.feed(KEY_UP, F5)
    assert ev == ["start", "end", "start", "end"]


def test_typing_with_the_owning_modifier_is_still_a_chord(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_F5, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    assert hk.feed(KEY_DOWN, L, ROPT_DOWN) is False     # Option+L ("@" on some layouts)
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["start", "cancel"]


def test_combo_and_its_bare_key_are_different_shortcuts(monkeypatch):
    combo = Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION)
    hk, ev = _use(monkeypatch, (combo, True), (Trigger("key", keycode=F13), True))
    assert hk.feed(KEY_DOWN, SPACE, 0) is False          # plain Space types
    assert hk.feed(KEY_DOWN, SPACE, CONTROL | OPTION) is True
    assert hk.feed(KEY_UP, SPACE, CONTROL | OPTION) is True
    assert ev == ["tap"]


def test_toggle_mode_start_with_one_stop_with_the_other(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_F5, True), mode="toggle")
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(FLAGS, ROPT, 0)
    assert hk.feed(KEY_DOWN, F5) is True and hk.feed(KEY_UP, F5) is True
    assert ev == ["tap", "tap"]                    # the app starts on the first, stops on the second
    # two pressed together in toggle mode: one tap only (the owner's)
    hk.feed(KEY_DOWN, F5)
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.feed(KEY_UP, F5)
    hk.feed(FLAGS, ROPT, 0)
    assert ev == ["tap", "tap", "tap"]


def test_disabling_mid_press_releases_ownership(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_RCMD, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    time.sleep(0.12)
    monkeypatch.setattr(config, "HOTKEY_TRIGGERS", _entries((T_ROPT, False), (T_RCMD, True)))
    hk.restart()
    assert ev == ["start", "end"]
    hk.feed(FLAGS, ROPT, 0)                       # the old key's release: nothing
    hk.feed(FLAGS, RCMD, RCMD_DOWN)
    hk.feed(FLAGS, RCMD, 0)
    assert ev == ["start", "end", "tap"]


def test_suspend_drops_a_running_press(monkeypatch):
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_RCMD, True))
    hk.feed(FLAGS, ROPT, ROPT_DOWN)
    hk.set_suspended(True)                        # Settings starts recording a shortcut
    hk.set_suspended(False)
    hk.feed(FLAGS, RCMD, RCMD_DOWN)               # not blocked by a stale owner
    hk.feed(FLAGS, RCMD, 0)
    assert ev == ["tap"]


def test_real_cgevents_reach_both_triggers(monkeypatch):
    """CGEvents built in this process and handed to the tap callback (never posted)."""
    Q = pytest.importorskip("Quartz")
    hk, ev = _use(monkeypatch, (T_ROPT, True), (T_M4, True))
    hk.tap_active = True
    flags = Q.CGEventCreateKeyboardEvent(None, ROPT, True)
    Q.CGEventSetType(flags, Q.kCGEventFlagsChanged)
    Q.CGEventSetFlags(flags, ROPT_DOWN)
    assert hk._tap_cb(None, Q.kCGEventFlagsChanged, flags, None) is flags
    Q.CGEventSetFlags(flags, 0)
    hk._tap_cb(None, Q.kCGEventFlagsChanged, flags, None)
    m_down = Q.CGEventCreateMouseEvent(None, Q.kCGEventOtherMouseDown, (10, 10), 3)
    m_up = Q.CGEventCreateMouseEvent(None, Q.kCGEventOtherMouseUp, (10, 10), 3)
    assert hk._tap_cb(None, Q.kCGEventOtherMouseDown, m_down, None) is None
    assert hk._tap_cb(None, Q.kCGEventOtherMouseUp, m_up, None) is None
    assert ev == ["tap", "tap"]


# ---------------------------------------------------------------- labels
def test_labels_name_the_primary_or_both(monkeypatch):
    from lippy import menubar, onboarding, pill
    _use(monkeypatch, (T_ROPT, False), (T_RCMD, True), (T_F5, True))
    assert hotkey.label() == "Right Command" and hotkey.symbol() == "⌘"
    assert hotkey.labels_text() == "Right Command or F5"
    assert onboarding.hotkey_label() == "Right Command (⌘)"
    assert onboarding.hotkey_short() == "⌘ Right Command" and onboarding.hotkey_symbol() == "⌘"
    assert pill.preview_hint().startswith("⌘ paste")
    assert menubar._hotkey_hint() == "hold Right Command or F5"
    _use(monkeypatch, (T_ROPT, True), (T_RCMD, True), (T_F5, True))
    assert hotkey.labels_text() == "Right Option"                   # three: just the primary
    assert hotkey.labels_text(max_names=4) == "Right Option, Right Command or F5"
    _use(monkeypatch, (T_M4, True))
    assert hotkey.labels_text() == "Mouse button 4"


# ---------------------------------------------------------------- Settings rows (window server)
def test_settings_shortcut_rows(monkeypatch, tmp_path):
    from types import SimpleNamespace
    try:
        from AppKit import NSApplication, NSEvent
        NSApplication.sharedApplication()
        from lippy import settings_window as sw
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    for var in ("LIPPY_HOTKEY", "LIPPY_HOTKEY_TRIGGER", "LIPPY_HOTKEY_TRIGGERS"):
        monkeypatch.delenv(var, raising=False)
    for name in list(config.SETTINGS_MAP) + ["APP_STYLES", "CAMERA_INDEX"]:
        monkeypatch.setattr(config, name, getattr(config, name))
    settings._reset_for_tests()
    config.apply_settings()
    suspended = []
    app = SimpleNamespace(hotkey=SimpleNamespace(set_suspended=suspended.append, tap_ok=True,
                                                 tap_active=True),
                          settings=lambda: {}, auto_paste_on=True)
    ctl = sw.SettingsController(app)
    try:
        ctl._build_window()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create a window here: {e!r}")

    def refresh(self, all_tabs=False):
        config.apply_settings()
        self.refresh()
    monkeypatch.setattr(sw.SettingsController, "_refresh_soon", refresh)

    def key(code, flags=0, chars=""):
        return NSEvent.keyEventWithType_location_modifierFlags_timestamp_windowNumber_context_characters_charactersIgnoringModifiers_isARepeat_keyCode_(
            10, (0, 0), flags, 0, 0, None, chars, chars, False, code)
    try:
        ctl.select("general")
        rows = ctl._hk_row_views
        assert len(rows) == 1 and rows[0][1].title() == "Right Option (⌥)"
        assert not rows[0][3].isEnabled()                      # the only one can't be removed
        # Add Shortcut… -> record F5
        ctl._hotkey_record_toggle("__new__")
        assert ctl._hk_rec is not None and suspended == [True]
        assert ctl._hk_add_button.title() == "Cancel"
        ctl._hotkey_event(key(F5, 0x800000))
        assert ctl._hk_rec is None and suspended[-1] is False
        ctl._hotkey_confirm(T_F5, "__new__")
        config.apply_settings()
        assert [s.trigger for s in hotkey.shortcuts()] == [T_ROPT, T_F5]
        assert settings.get("hotkey_trigger") == T_ROPT.to_dict()       # mirrored primary
        ctl.refresh()
        assert [r[1].title() for r in ctl._hk_row_views] == ["Right Option (⌥)", "F5"]
        assert all(r[3].isEnabled() for r in ctl._hk_row_views)
        # a duplicate is refused with a message, nothing saved
        ctl._hotkey_confirm(Trigger("modifier", keycode=ROPT), "__new__")
        assert "already one of your shortcuts" in ctl._hk_msg
        assert len(hotkey.shortcuts()) == 2
        # Change… the second one to Right Command
        sid = ctl._hk_row_views[1][0]
        ctl._hotkey_record_toggle(sid)
        assert ctl._hk_target == sid and ctl._hk_row_views[1][2].title() == "Cancel"
        ctl._hotkey_record_toggle(sid)                                  # Cancel
        assert ctl._hk_rec is None
        ctl._hotkey_confirm(T_RCMD, sid)
        config.apply_settings()
        assert hotkey.active_triggers() == [T_ROPT, T_RCMD] and ctl._hk_msg == ""
        # switch the first off: the second becomes the primary
        ctl._hotkey_set_enabled(ctl._hk_row_views[0][0], False)
        config.apply_settings()
        assert hotkey.current_trigger() == T_RCMD and settings.get("hotkey") == "cmd_r"
        ctl.refresh()
        assert ctl._hk_row_views[0][1].state() == 0
        # remove both: the last one stays, switched off, and a warning shows
        ctl._hotkey_remove(ctl._hk_row_views[1][0])
        config.apply_settings()
        ctl._hotkey_remove(hotkey.shortcuts()[0].id)
        config.apply_settings()
        assert hotkey.shortcuts() == [Shortcut(T_ROPT, False, hotkey.shortcuts()[0].id)]
        assert hotkey.active_triggers() == []
        ctl.refresh()
        view = ctl.tabview.selectedTabViewItem().view()
        doc = view.documentView() if hasattr(view, "documentView") else view
        texts = [str(v.stringValue()) for v in doc.subviews() if hasattr(v, "stringValue")]
        assert any("Every shortcut is off" in t for t in texts)
    finally:
        ctl._hotkey_record_stop()
        ctl.window.close()
        settings._reset_for_tests()
