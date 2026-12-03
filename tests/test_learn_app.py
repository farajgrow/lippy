"""SilentApp -> lippy.learn hooks: which pastes are offered for learning, and with what label quality."""
import argparse
import sys
import threading
import time
import types

import numpy as np
import pytest

from lippy import learn
from lippy.types import AppState, CleanResult


class FakePill:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a, **k: self.calls.append((name, a))


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setitem(sys.modules, "lippy.pill", types.SimpleNamespace(Pill=FakePill))
    helper = types.SimpleNamespace(callAfter=lambda fn, *a: fn(*a))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=helper))
    monkeypatch.setitem(sys.modules, "PyObjCTools.AppHelper", helper)
    from lippy import app as app_mod, output
    args = argparse.Namespace(level="light", no_wake=True, auto_paste=False, save=False, device="cpu",
                              beam=5, stage_port=0)
    a = app_mod.SilentApp(args)
    a._log = lambda m: None
    monkeypatch.setattr(output, "has_accessibility", lambda: True)
    monkeypatch.setattr(output, "paste", lambda t: None)
    monkeypatch.setattr(a, "_remember", lambda text, status, edited=False: {"id": "hist-1"})
    monkeypatch.setattr(a, "_learn", lambda *x, **k: None)
    a.recorded = []
    done = threading.Event()

    def rec(text, clip, source, **kw):
        a.recorded.append((text, source, kw.get("history_id"), clip))
        done.set()
    monkeypatch.setattr(learn, "record_paste", rec)
    a.recorded_event = done
    return a


def preview(a, state=AppState.PREVIEW, **res_kw):
    res = CleanResult(text="hello world", confidence=0.9, source="claude", matched_phrase=None, **res_kw)
    res.learn_clip = learn.Clip([np.zeros((96, 96), np.uint8)] * 30, 1.2)
    a.result, a.options, a.shown_text, a.state = res, ["hello world", "yellow world"], "hello world", state
    a.preview_deadline = time.monotonic() + 60
    return res


def wait(a):
    a.recorded_event.wait(2)
    return a.recorded


def test_nod_confirm_is_medium(app):
    preview(app)
    app._confirm()
    (text, source, hid, clip), = wait(app)
    assert text == "hello world" and source == "nod" and hid == "hist-1" and len(clip.mouths) == 30


def test_auto_paste_is_auto(app):
    preview(app)
    app._confirm(source="auto")
    assert wait(app)[0][1] == "auto"


def test_confirming_did_you_mean_is_a_pick(app):
    preview(app, state=AppState.CONFIRM)
    app._confirm()
    assert wait(app)[0][1] == "pick"


def test_pick_other_option_is_pick(app):
    preview(app)
    app._on_pick(1)
    assert wait(app)[0][:2] == ("yellow world", "pick")


def test_edit_is_edit_unchanged_edit_is_nod(app):
    preview(app)
    app._on_edit_submit("hello there world")
    assert wait(app)[0][:2] == ("hello there world", "edit")
    app.recorded.clear()
    app.recorded_event.clear()
    preview(app)
    app._on_edit_submit("hello world")
    assert wait(app)[0][1] == "nod"


def test_discard_and_timeout_offer_nothing(app):
    preview(app)
    app._discard("discarded")
    preview(app)
    app._discard("preview timed out")
    time.sleep(0.05)
    assert app.recorded == []


def test_failed_paste_offers_nothing(app, monkeypatch):
    from lippy import output
    monkeypatch.setattr(output, "paste", lambda t: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(output, "set_text", lambda t: None)
    preview(app)
    app._confirm()
    time.sleep(0.05)
    assert app.recorded == []


def test_result_without_clip_offers_nothing(app):
    res = preview(app)
    del res.learn_clip
    app._confirm()
    time.sleep(0.05)
    assert app.recorded == []
