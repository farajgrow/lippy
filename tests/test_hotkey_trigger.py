"""lippy/hotkey.py custom triggers: storage, labels, migration, risk, recording, the hold / toggle
state machine for key, combo and mouse triggers, and what gets swallowed."""
import json
import time

import pytest

from lippy import config, hotkey, settings
from lippy.hotkey import (COMMAND, CONTROL, FLAGS, KEY_DOWN, KEY_UP, MOUSE_DOWN, MOUSE_UP, OPTION,
                          SHIFT, Recorder, Trigger)

SPACE, F5, D, Q, L, SECTION = 49, 96, 2, 12, 37, 10


def _use(monkeypatch, trig, mode="hold", threshold=0.05):
    monkeypatch.setattr(config, "HOTKEY", "alt_r")
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", trig.to_dict() if isinstance(trig, Trigger) else trig)
    monkeypatch.setattr(config, "HOTKEY_MODE", mode)
    monkeypatch.setattr(config, "HOLD_THRESHOLD_S", threshold)
    ev = []
    hk = hotkey.Hotkey(lambda: ev.append("start"), lambda: ev.append("end"),
                       lambda: ev.append("tap"), on_hold_cancel=lambda: ev.append("cancel"))
    return hk, ev


# ---------------------------------------------------------------- storage / labels
@pytest.mark.parametrize("d", [
    {"type": "modifier", "keycode": 58, "side": "left"},
    {"type": "modifier", "keycode": 63},
    {"type": "key", "keycode": F5},
    {"type": "key", "keycode": SECTION, "name": "§"},
    {"type": "combo", "keycode": SPACE, "mods": CONTROL | OPTION},
    {"type": "mouse", "button": 3},
    {"type": "mouse", "button": 2, "swallow": True},
])
def test_round_trip(d):
    t = Trigger.from_dict(d)
    assert t.to_dict() == d
    assert Trigger.from_dict(json.dumps(d)) == t
    assert Trigger.from_dict(json.loads(json.dumps(t.to_dict()))) == t


def test_normalising_and_rejects():
    assert Trigger.from_dict({"type": "key", "keycode": SPACE, "mods": CONTROL}).type == "combo"
    assert Trigger.from_dict({"type": "combo", "keycode": F5, "mods": 0}).type == "key"
    assert Trigger.from_dict({"type": "key", "keycode": 61}).type == "modifier"
    assert Trigger.from_dict({"type": "combo", "keycode": D, "mods": COMMAND | 0x800000}).mods == COMMAND
    for bad in ({"type": "mouse", "button": 0}, {"type": "mouse", "button": 1},
                {"type": "key", "keycode": 57}, {"type": "modifier", "keycode": 0},
                {"type": "nope", "keycode": 1}, {"type": "key"}, [], "x"):
        with pytest.raises(ValueError):
            Trigger.from_dict(bad)


def test_labels():
    d = hotkey.describe
    assert d(Trigger("modifier", keycode=61)) == "Right ⌥"
    assert d(Trigger("modifier", keycode=59)) == "Left ⌃"
    assert d(Trigger("modifier", keycode=63)) == "fn"
    assert d(Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION)) == "⌃⌥Space"
    assert d(Trigger("combo", keycode=D, mods=COMMAND | SHIFT)) == "⇧⌘D"
    assert d(Trigger("key", keycode=F5)) == "F5"
    assert d(Trigger("key", keycode=SECTION)) == "§"
    assert d(Trigger("key", keycode=50, name="<")) == "<"     # recorded on another layout
    assert d(Trigger("key", keycode=84)) == "Keypad 2"
    assert d(Trigger("mouse", button=3)) == "Mouse button 4"
    assert d(Trigger("mouse", button=2)) == "Middle mouse button"
    assert hotkey.trigger_label(Trigger("modifier", keycode=61)) == "Right Option"
    assert hotkey.trigger_symbol(Trigger("modifier", keycode=55)) == "⌘"
    assert hotkey.trigger_symbol(Trigger("mouse", button=4)) == "Mouse 5"
    assert hotkey.long_label(Trigger("modifier", keycode=54)) == "Right Command (⌘)"
    assert hotkey.long_label(Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION)) == "⌃⌥Space"


def test_current_label_follows_config(monkeypatch):
    from lippy import onboarding, pill
    monkeypatch.setattr(config, "HOTKEY", "f13")
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {})
    assert hotkey.label() == "F13" and onboarding.hotkey_label() == "F13"
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {"type": "mouse", "button": 3})
    assert hotkey.label() == "Mouse button 4" and onboarding.hotkey_label() == "Mouse button 4"
    assert pill.preview_hint().startswith("Mouse 4 paste")
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {"type": "modifier", "keycode": 61})
    assert onboarding.hotkey_label() == "Right Option (⌥)" and hotkey.symbol() == "⌥"


def test_presets_map_to_triggers():
    assert hotkey.preset_trigger("alt_r") == Trigger("modifier", keycode=61)
    assert hotkey.preset_trigger("f13") == Trigger("key", keycode=105)
    for key in hotkey.HOTKEY_OPTIONS:
        t = hotkey.preset_trigger(key)
        assert hotkey.preset_for(t) == key
        assert hotkey.trigger_label(t) == hotkey.label(key)
    assert hotkey.preset_for(Trigger("key", keycode=F5)) is None


# ---------------------------------------------------------------- migration (settings.json)
@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    for var in ("LIPPY_HOTKEY", "LIPPY_HOTKEY_TRIGGER"):
        monkeypatch.delenv(var, raising=False)
    settings._reset_for_tests()
    for name in ("HOTKEY", "HOTKEY_TRIGGER"):
        monkeypatch.setattr(config, name, getattr(config, name))
    yield tmp_path
    settings._reset_for_tests()


def test_old_preset_setting_still_works(store):
    (store / "settings.json").write_text(json.dumps({"hotkey": "cmd_r"}))
    settings._reset_for_tests()
    config.apply_settings()
    assert config.HOTKEY_TRIGGER == {}
    assert hotkey.current_trigger() == Trigger("modifier", keycode=54)
    assert hotkey.label() == "Right Command"


def test_stored_trigger_wins_and_bad_one_is_ignored(store, capsys):
    settings.update(hotkey="cmd_r", hotkey_trigger={"type": "combo", "keycode": SPACE,
                                                    "mods": CONTROL | OPTION})
    config.apply_settings()
    assert hotkey.current_trigger() == Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION)
    settings.update(hotkey_trigger={"type": "mouse", "button": 0})
    config.apply_settings()
    assert hotkey.current_trigger() == Trigger("modifier", keycode=54)   # back to the preset
    settings.update(hotkey_trigger={})
    config.apply_settings()
    assert hotkey.current_trigger() == Trigger("modifier", keycode=54)


def test_env_preset_pins_over_stored_trigger(store, monkeypatch):
    settings.update(hotkey_trigger={"type": "key", "keycode": F5})
    monkeypatch.setenv("LIPPY_HOTKEY", "f13")
    config.apply_settings()
    assert hotkey.current_trigger() == Trigger("key", keycode=105)
    monkeypatch.setenv("LIPPY_HOTKEY_TRIGGER", '{"type": "mouse", "button": 4}')
    config.apply_settings()
    assert hotkey.current_trigger() == Trigger("mouse", button=4)


# ---------------------------------------------------------------- risky choices
def test_risk():
    r = hotkey.risk
    us, de = "com.apple.keylayout.US", "com.apple.keylayout.German"
    assert r(Trigger("modifier", keycode=61), us) == ""
    assert r(Trigger("modifier", keycode=54), us) == ""
    assert "German" in r(Trigger("modifier", keycode=61), de)        # the AltGr warning is kept
    assert r(Trigger("modifier", keycode=55), us)                   # Left ⌘
    assert r(Trigger("modifier", keycode=60), us)                   # Shift
    assert r(Trigger("modifier", keycode=63), us)                   # Fn / Globe
    assert r(Trigger("key", keycode=F5), us) == ""
    assert r(Trigger("key", keycode=105), us) == ""
    for kc in (0, 18, SPACE, 36, 53, 48, SECTION, 84):              # A, 1, Space, Return, Esc...
        assert r(Trigger("key", keycode=kc), us), kc
    for kc in (Q, 13, 9, 8):                                        # ⌘Q ⌘W ⌘V ⌘C
        assert "common" in r(Trigger("combo", keycode=kc, mods=COMMAND), us)
    assert r(Trigger("combo", keycode=D, mods=COMMAND | SHIFT), us)
    assert r(Trigger("combo", keycode=0, mods=SHIFT), us)           # capital A
    assert r(Trigger("combo", keycode=0, mods=OPTION), us)          # å
    assert r(Trigger("combo", keycode=SPACE, mods=CONTROL), us)     # input source switch
    assert r(Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION | SHIFT), us) == ""
    assert r(Trigger("combo", keycode=F5, mods=CONTROL), us) == ""
    assert r(Trigger("mouse", button=3), us) == ""


# ---------------------------------------------------------------- recording
def test_recorder_single_modifier_left_right():
    rec = Recorder()
    assert rec.flags_changed(58, OPTION | 0x20) == (None, None)
    assert rec.flags_changed(58, 0) == ("trigger", Trigger("modifier", keycode=58))
    assert rec.flags_changed(61, OPTION | 0x40) == (None, None)
    assert rec.flags_changed(61, 0) == ("trigger", Trigger("modifier", keycode=61))
    assert rec.flags_changed(63, 0x800000) == (None, None)
    assert rec.flags_changed(63, 0) == ("trigger", Trigger("modifier", keycode=63))


def test_recorder_combo_key_mouse_and_refusals():
    rec = Recorder()
    rec.flags_changed(59, CONTROL | 0x01)
    rec.flags_changed(58, CONTROL | OPTION | 0x21)
    kind, t = rec.key_down(SPACE, CONTROL | OPTION | 0x21, " ")
    assert kind == "trigger" and t == Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION)
    rec.flags_changed(58, CONTROL | 0x01)
    assert rec.flags_changed(59, 0) == (None, None)        # releasing the combo's modifiers: nothing
    assert rec.key_down(F5, 0x800000) == ("trigger", Trigger("key", keycode=F5))
    assert rec.key_down(SECTION, 0, "§")[1].name == "§"
    assert rec.key_down(53, 0) == ("cancel", None)
    assert rec.key_down(53, CONTROL)[0] == "trigger"       # ⌃Esc is allowed
    assert rec.key_down(57, 0)[0] == "refuse"
    assert rec.flags_changed(57, 0x10000)[0] == "refuse"
    rec.flags_changed(59, CONTROL | 0x01)
    rec.flags_changed(58, CONTROL | OPTION | 0x21)
    rec.flags_changed(58, CONTROL | 0x01)
    assert rec.flags_changed(59, 0)[0] == "refuse"         # two modifiers, no key
    assert Recorder.mouse_down(0)[0] == "refuse" and Recorder.mouse_down(1)[0] == "refuse"
    assert Recorder.mouse_down(3) == ("trigger", Trigger("mouse", button=3))


# ---------------------------------------------------------------- state machine + swallowing
def test_key_trigger_hold_tap_and_swallow(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("key", keycode=F5))
    assert hk.feed(KEY_DOWN, F5, 0x800000) is True          # fn flag (laptop F-row) is ignored
    assert hk.feed(KEY_UP, F5) is True
    assert ev == ["tap"]
    assert hk.feed(KEY_DOWN, F5) is True
    time.sleep(0.12)
    assert hk.feed(KEY_DOWN, F5, autorepeat=True) is True   # repeats swallowed, no second start
    assert hk.feed(KEY_DOWN, L) is False                    # other keys pass, no chord for keys
    assert hk.feed(KEY_UP, F5) is True
    assert ev == ["tap", "start", "end"]
    assert hk.feed(KEY_DOWN, F5, COMMAND) is False          # ⌘F5 is not the trigger
    assert hk.feed(KEY_UP, F5, COMMAND) is False
    assert ev == ["tap", "start", "end"]


def test_combo_trigger(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION))
    assert hk.feed(KEY_DOWN, SPACE, 0) is False             # plain Space types
    assert hk.feed(KEY_UP, SPACE, 0) is False
    assert hk.feed(KEY_DOWN, SPACE, CONTROL) is False
    assert hk.feed(KEY_UP, SPACE, CONTROL) is False
    assert ev == []
    assert hk.feed(FLAGS, 59, CONTROL | 0x01) is False      # modifiers always pass
    assert hk.feed(KEY_DOWN, SPACE, CONTROL | OPTION | 0x21) is True
    time.sleep(0.12)
    assert hk.feed(FLAGS, 58, CONTROL | 0x01) is False      # let go of ⌥ first: still held
    assert hk.feed(KEY_DOWN, SPACE, CONTROL | 0x01, autorepeat=True) is True
    assert ev == ["start"]
    assert hk.feed(KEY_UP, SPACE, CONTROL | 0x01) is True   # its up is swallowed too
    assert ev == ["start", "end"]


def test_combo_toggle(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("combo", keycode=D, mods=COMMAND | SHIFT), mode="toggle")
    hk.feed(KEY_DOWN, D, COMMAND | SHIFT)
    time.sleep(0.12)
    hk.feed(KEY_UP, D, COMMAND | SHIFT)
    hk.feed(KEY_DOWN, D, COMMAND | SHIFT)
    hk.feed(KEY_UP, D, COMMAND | SHIFT)
    assert ev == ["tap", "tap"]


def test_mouse_trigger_hold_toggle_and_swallow(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("mouse", button=3))
    assert hk.feed(MOUSE_DOWN, button=2) is False           # another button: untouched
    assert hk.feed(MOUSE_UP, button=2) is False
    assert hk.feed(KEY_DOWN, L) is False
    assert hk.feed(MOUSE_DOWN, button=3) is True            # side button: swallowed (no "Back")
    time.sleep(0.12)
    assert hk.feed(MOUSE_UP, button=3) is True
    assert hk.feed(MOUSE_DOWN, button=3) is True
    assert hk.feed(MOUSE_UP, button=3) is True
    assert ev == ["start", "end", "tap"]
    monkeypatch.setattr(config, "HOTKEY_MODE", "toggle")
    ev.clear()
    hk.feed(MOUSE_DOWN, button=3)
    time.sleep(0.12)
    hk.feed(MOUSE_UP, button=3)
    assert ev == ["tap"]


def test_middle_button_passes_through_unless_asked(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("mouse", button=2))
    assert hk.feed(MOUSE_DOWN, button=2) is False and hk.feed(MOUSE_UP, button=2) is False
    assert ev == ["tap"]
    hk, ev = _use(monkeypatch, Trigger("mouse", button=2, swallow=True))
    assert hk.feed(MOUSE_DOWN, button=2) is True and hk.feed(MOUSE_UP, button=2) is True


def test_swallow_decisions():
    assert hotkey.swallows(Trigger("key", keycode=F5))
    assert hotkey.swallows(Trigger("combo", keycode=SPACE, mods=CONTROL))
    assert hotkey.swallows(Trigger("mouse", button=3)) and hotkey.swallows(Trigger("mouse", button=4))
    assert not hotkey.swallows(Trigger("mouse", button=2))
    assert not hotkey.swallows(Trigger("mouse", button=3, swallow=False))
    assert not hotkey.swallows(Trigger("modifier", keycode=61))


def test_left_modifier_trigger_and_chord(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("modifier", keycode=59))           # Left Control
    assert hk.feed(FLAGS, 62, CONTROL | 0x2000) is False                  # Right Control: not it
    hk.feed(FLAGS, 62, 0)
    assert ev == []
    hk.feed(FLAGS, 59, CONTROL | 0x01)
    hk.feed(FLAGS, 59, 0)
    assert ev == ["tap"]
    hk.feed(FLAGS, 59, CONTROL | 0x01)
    hk.feed(KEY_DOWN, 8, CONTROL | 0x01)                                  # ⌃C: a chord
    hk.feed(FLAGS, 59, 0)
    hk.feed(FLAGS, 59, CONTROL | 0x01)
    time.sleep(0.12)
    hk.feed(FLAGS, 56, CONTROL | SHIFT | 0x03)                            # Shift joins: chord
    hk.feed(FLAGS, 56, CONTROL | 0x01)
    hk.feed(FLAGS, 59, 0)
    assert ev == ["tap", "start", "cancel"]
    # with the right side held too, letting go of the left one is still seen
    hk.feed(FLAGS, 62, CONTROL | 0x2000)
    hk.feed(FLAGS, 59, CONTROL | 0x2001)
    hk.feed(FLAGS, 59, CONTROL | 0x2000)
    assert ev[-1] == "tap"


def test_modifier_without_device_bits(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("modifier", keycode=61))
    hk.feed(FLAGS, 61, OPTION)          # a keyboard that doesn't set the left / right bits
    hk.feed(FLAGS, 61, 0)
    assert ev == ["tap"]


def test_suspended_while_recording(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("key", keycode=F5))
    hk.set_suspended(True)
    assert hk.feed(KEY_DOWN, F5) is False and hk.feed(KEY_UP, F5) is False
    hk.set_suspended(False)
    assert ev == []


def test_restart_ends_a_running_hold(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("mouse", button=4))
    hk.feed(MOUSE_DOWN, button=4)
    time.sleep(0.12)
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {"type": "key", "keycode": F5})
    hk.restart()
    assert ev == ["start", "end"]
    assert hk.feed(MOUSE_UP, button=4) is False             # old trigger: no longer ours


# ---------------------------------------------------------------- real CGEvents, never posted
def test_tap_callback_with_real_cgevents(monkeypatch):
    """Builds CGEvents in this process and hands them straight to the tap callback (nothing is
    posted to the system): decoding, swallowing and the worker hand-off."""
    Q = pytest.importorskip("Quartz")
    hk, ev = _use(monkeypatch, Trigger("combo", keycode=SPACE, mods=CONTROL | OPTION))
    hk.tap_active = True
    down = Q.CGEventCreateKeyboardEvent(None, SPACE, True)
    Q.CGEventSetFlags(down, CONTROL | OPTION)
    up = Q.CGEventCreateKeyboardEvent(None, SPACE, False)
    plain = Q.CGEventCreateKeyboardEvent(None, SPACE, True)
    Q.CGEventSetFlags(plain, 0)
    assert hk._tap_cb(None, Q.kCGEventKeyDown, plain, None) is plain
    assert hk._tap_cb(None, Q.kCGEventKeyDown, down, None) is None        # swallowed
    assert hk._tap_cb(None, Q.kCGEventKeyUp, up, None) is None
    assert ev == ["tap"]
    hk.tap_active = False                                                 # listen-only: passes
    assert hk._tap_cb(None, Q.kCGEventKeyDown, down, None) is down
    hk._tap_cb(None, Q.kCGEventKeyUp, up, None)

    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {"type": "mouse", "button": 3})
    hk.tap_active = True
    m_down = Q.CGEventCreateMouseEvent(None, Q.kCGEventOtherMouseDown, (10, 10), 3)
    m_up = Q.CGEventCreateMouseEvent(None, Q.kCGEventOtherMouseUp, (10, 10), 3)
    other = Q.CGEventCreateMouseEvent(None, Q.kCGEventOtherMouseDown, (10, 10), 2)
    assert hk._tap_cb(None, Q.kCGEventOtherMouseDown, other, None) is other
    assert hk._tap_cb(None, Q.kCGEventOtherMouseDown, m_down, None) is None
    assert hk._tap_cb(None, Q.kCGEventOtherMouseUp, m_up, None) is None
    assert ev == ["tap", "tap", "tap"]

    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {"type": "modifier", "keycode": 61})
    flags = Q.CGEventCreateKeyboardEvent(None, 61, True)
    Q.CGEventSetType(flags, Q.kCGEventFlagsChanged)
    Q.CGEventSetFlags(flags, OPTION | 0x40)
    assert hk._tap_cb(None, Q.kCGEventFlagsChanged, flags, None) is flags   # modifiers pass
    Q.CGEventSetFlags(flags, 0)
    hk._tap_cb(None, Q.kCGEventFlagsChanged, flags, None)
    assert ev == ["tap"] * 4
    assert hk._tap_cb(None, Q.kCGEventTapDisabledByTimeout, flags, None) is flags


def test_tap_worker_runs_callbacks_off_the_tap_thread(monkeypatch):
    import queue
    import threading
    hk, ev = _use(monkeypatch, Trigger("key", keycode=F5))
    hk._work = queue.Queue()
    threading.Thread(target=hk._worker, daemon=True).start()
    assert hk.feed(KEY_DOWN, F5, run=hk._post) is True
    assert hk.feed(KEY_UP, F5, run=hk._post) is True
    for _ in range(50):
        if ev:
            break
        time.sleep(0.01)
    assert ev == ["tap"]


def test_paused_passes_everything_through(monkeypatch):
    hk, ev = _use(monkeypatch, Trigger("key", keycode=F5))
    hk.set_paused(True)
    assert hk.feed(KEY_DOWN, F5) is False and hk.feed(KEY_UP, F5) is False
    hk.set_paused(False)
    assert hk.feed(KEY_DOWN, F5) is True and hk.feed(KEY_UP, F5) is True
    assert ev == ["tap"]
