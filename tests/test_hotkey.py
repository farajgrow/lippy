"""lippy/hotkey.py hold detection: a release while on_hold_start is still running still ends it."""
import threading
import time

from lippy import config, hotkey
from lippy.hotkey import FLAGS, KEY_DOWN

ROPT_DOWN = 0x80000 | 0x40          # Option + the right-Option device bit


def _hk(monkeypatch, begin, end, cancel=None):
    monkeypatch.setattr(config, "HOTKEY", "alt_r")
    monkeypatch.setattr(config, "HOTKEY_TRIGGER", {})
    monkeypatch.setattr(config, "HOTKEY_MODE", "hold")
    monkeypatch.setattr(config, "HOLD_THRESHOLD_S", 0.02)
    return hotkey.Hotkey(begin, end, lambda: None, on_hold_cancel=cancel)


def test_release_during_slow_hold_start_still_ends(monkeypatch):
    state = {"s": "idle"}
    started = threading.Event()

    def begin():
        started.set()
        time.sleep(0.1)                  # slow SilentApp._begin
        state["s"] = "listening"

    def end():
        if state["s"] == "listening":
            state["s"] = "thinking"
    hk = _hk(monkeypatch, begin, end)
    hk.feed(FLAGS, 61, ROPT_DOWN)
    assert started.wait(1)
    hk.feed(FLAGS, 61, 0)                # while begin() is still running
    time.sleep(0.3)
    assert state["s"] == "thinking"


def test_chord_during_slow_hold_start_cancels(monkeypatch):
    state = {"s": "idle"}
    started = threading.Event()

    def begin():
        started.set()
        time.sleep(0.1)
        state["s"] = "listening"

    def cancel():
        if state["s"] == "listening":
            state["s"] = "dropped"
    hk = _hk(monkeypatch, begin, lambda: None, cancel)
    hk.feed(FLAGS, 61, ROPT_DOWN)
    assert started.wait(1)
    hk.feed(KEY_DOWN, 7, ROPT_DOWN)      # Option+x: typing, not dictation
    time.sleep(0.3)
    assert state["s"] == "dropped"


def test_normal_hold_ends_once(monkeypatch):
    calls = []
    hk = _hk(monkeypatch, lambda: calls.append("begin"), lambda: calls.append("end"))
    hk.feed(FLAGS, 61, ROPT_DOWN)
    time.sleep(0.1)
    hk.feed(FLAGS, 61, 0)
    time.sleep(0.05)
    assert calls == ["begin", "end"]
