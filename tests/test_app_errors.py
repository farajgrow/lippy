"""SilentApp error paths -> friendly pill messages (fake pill, no camera / model / AppKit loop)."""
import argparse
import sys
import types

import pytest

from lippy import bus, messages
from lippy.types import AppState, CleanResult, Hypothesis


class FakePill:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):          # set_mini_status, set_watching, set_activity, ...
        def rec(*a, **k):
            self.calls.append((name, a))
        return rec


@pytest.fixture
def app(monkeypatch):
    fake_pill_mod = types.SimpleNamespace(Pill=FakePill)
    monkeypatch.setitem(sys.modules, "lippy.pill", fake_pill_mod)
    # run practice callbacks inline instead of on the AppKit main thread
    helper = types.SimpleNamespace(callAfter=lambda fn, *a: fn(*a))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=helper))
    monkeypatch.setitem(sys.modules, "PyObjCTools.AppHelper", helper)
    from lippy import app as app_mod
    monkeypatch.setattr(app_mod, "ERROR_HOLD_S", 0.01)
    args = argparse.Namespace(level="light", no_wake=True, auto_paste=False, save=False, device="cpu",
                              beam=5, stage_port=0)
    a = app_mod.SilentApp(args)
    a._log = lambda m: None
    events = []
    bus.subscribe(events.append)
    a.events_seen = events
    yield a
    bus.unsubscribe(events.append)


def shown(a):
    return [c[1] for c in a.pill.calls if c[0] == "show_message"]


def test_fail_with_message_shows_title_detail_button(app):
    app._fail(messages.for_kind("no_key"))
    (title, detail, label, on_action), = shown(app)
    assert title == "Add a Claude key or use the free offline model" and label == "Choose…" and callable(on_action)
    assert "API key" in detail
    ev = [e for e in app.events_seen if e["kind"] == "state" and e["state"] == "error"][-1]
    assert ev["kind"] == "state" and ev["text"] == "Add a Claude key or use the free offline model"


def test_fail_with_raw_note_is_mapped(app):
    app._fail("API error 401: authentication_error invalid x-api-key")
    assert shown(app)[-1][0] == "Your Claude key didn't work"


def test_begin_without_key_asks_for_key(app, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app.reader_ready.set()
    app._begin("key")
    assert app.state == AppState.ERROR
    assert shown(app)[-1][0] == "Add a Claude key or use the free offline model"


def test_begin_while_downloading_shows_percent(app, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    app.model_notice.set()
    app.model_progress = 0.43
    app._begin("key")
    assert "43%" in shown(app)[-1][0]
    app.model_progress = None
    app.model_notice.clear()
    app._begin("key")
    assert shown(app)[-1][0] == "Finish setting up Lippy"


def test_claude_error_note_from_cleanup(app):
    app.state = AppState.THINKING
    res = CleanResult(text="", confidence=0.0, matched_phrase=None, source="claude", raw_best="x",
                      latency_s=0.1, notes='error: TypeError: "Could not resolve authentication method."')
    app._show_result(res, "x")
    assert shown(app)[-1][0] == "Add a Claude key or use the free offline model"


def _practice_res(text="Run the tests."):
    return CleanResult(text=text, confidence=0.9, matched_phrase=None, source="claude",
                       raw_best="run the tests", latency_s=0.1, notes="")


def test_practice_previews_then_nod_goes_to_sink_not_paste(app, monkeypatch):
    from lippy import output
    pasted = []
    monkeypatch.setattr(output, "paste", lambda t: pasted.append(t))
    got = []
    app.begin_practice(lambda ev, text, msg: got.append((ev, text, msg)))
    app.auto_paste_on = True
    app.state = AppState.THINKING
    app.last_hyps = [Hypothesis("run the tests", -1.0)]
    res = _practice_res()
    res.auto = True                             # even a "sure" result waits for the nod in practice
    app._show_result(res, "run the tests")
    assert got == [("preview", "Run the tests.", None)]
    assert app.state == AppState.PREVIEW
    app._on_face_event("nod")
    assert got[-1] == ("pasted", "Run the tests.", None)
    assert pasted == [] and app.state == AppState.SENT
    from lippy import history
    assert history.recent(5) == []              # practice never lands in the history


def test_practice_shake_and_errors_go_to_sink(app):
    got = []
    app.begin_practice(lambda ev, text, msg: got.append((ev, text, msg)))
    app.state = AppState.THINKING
    app.last_hyps = [Hypothesis("run the tests", -1.0)]
    app._show_result(_practice_res(), "run the tests")
    app._on_face_event("shake")
    assert got[-1][:2] == ("discarded", "Run the tests.") and app.state == AppState.IDLE
    app._fail(messages.for_kind("no_motion"))
    assert got[-1][0] == "error" and got[-1][2].kind == "no_motion"
    assert app.state == AppState.IDLE
    assert not shown(app)                       # practice errors stay in the window
    app.end_practice()
    assert app.practice_sink is None


def test_practice_stop_ends_any_clip(app, monkeypatch):
    """The setup window's Stop button stops a clip whatever started it (bug: it only toggled
    hands-free clips, and armed the pill's click-to-stop over the setup window)."""
    from lippy.types import Utterance
    finished = []
    monkeypatch.setattr(app, "_finish_locked", lambda: finished.append(app.utt.trigger))
    for trigger in ("key", "click", "toggle"):
        app.state = AppState.LISTENING
        app.utt = Utterance(started_at=0.0, trigger=trigger)
        assert app.practice_toggle() is False
    assert finished == ["key", "click", "toggle"]
    started = []
    app.state = AppState.IDLE
    monkeypatch.setattr(app, "_begin", lambda t: (started.append(t), setattr(app, "state", AppState.LISTENING)))
    assert app.practice_toggle() is True and started == ["click"]
    assert not [c for c in app.pill.calls if c[0] == "set_handsfree"]


def test_capture_sink_takes_the_hotkey(app):
    got = []
    app.begin_capture(got.append)
    app.reader_ready.set()
    app._begin("key")
    app._end_from_key()
    app._on_tap()
    app.toggle_handsfree()
    app._on_hold_cancel()
    assert got == ["start", "stop", "tap", "tap", "cancel"]
    assert app.state == AppState.IDLE           # nothing was dictated
    app.end_capture()
    assert app.capture_sink is None


def test_face_lost_after_half_a_second(app):
    from lippy.types import Utterance
    app.state = AppState.LISTENING
    app.utt = Utterance(started_at=10.0, trigger="key")
    app._last_face_t = 10.0
    app._update_face_lost(10.3)
    assert ("set_face_lost", (True,)) not in app.pill.calls
    app._update_face_lost(10.7)
    assert ("set_face_lost", (True,)) in app.pill.calls
    app._last_face_t = 10.8
    app._update_face_lost(10.9)
    assert app.pill.calls[-1] == ("set_face_lost", (False,))


def test_run_action_routes(app, monkeypatch):
    from lippy import onboarding, permissions
    seen = []
    monkeypatch.setattr(onboarding, "show", lambda a, step=None: seen.append(("show", step)))
    monkeypatch.setattr(permissions, "open_settings", lambda k: seen.append(("settings", k)))
    monkeypatch.setattr(permissions, "_open_url", lambda u: seen.append(("url", u)))
    app.run_action("key")
    app.run_action("settings:camera")
    app.run_action("url:https://example.com")
    app.run_action("setup")
    assert seen == [("show", "key"), ("settings", "camera"), ("url", "https://example.com"),
                    ("show", None)]


# ------------------------------------------------------------ model download gives up
def _run_ensure(app, monkeypatch, tmp_path, outcomes):
    """Run _ensure_checkpoint in a thread; ensure_checkpoint raises / returns from `outcomes`."""
    import threading
    from lippy import app as app_mod, config, model_download
    monkeypatch.setattr(config, "VSR_CKPT", tmp_path / "missing.pth")
    monkeypatch.setattr(app_mod, "MODEL_RETRY_WAIT_S", 0.01)
    calls = []

    def fake(progress=None):
        calls.append(1)
        o = outcomes.pop(0)
        if isinstance(o, BaseException):
            raise o
        return o
    monkeypatch.setattr(model_download, "ensure_checkpoint", fake)
    app.model_notice.set()
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("path", app._ensure_checkpoint()), daemon=True)
    t.start()
    return t, out, calls


def _wait_for(cond, timeout=3.0):
    import time
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


def test_quota_page_stops_at_once_and_offers_options(app, monkeypatch, tmp_path):
    from lippy import model_download
    good = tmp_path / "m.pth"
    t, out, calls = _run_ensure(app, monkeypatch, tmp_path,
                                [model_download.QuotaError("web page"), good])
    assert _wait_for(lambda: app.model_failure is not None)
    assert app.model_failure.kind == "model_quota" and app.model_failure.action == "model_fix"
    assert len(calls) == 1 and t.is_alive()        # waiting for the user, not retrying
    assert shown(app)[-1][2] == "Options…"
    assert app._model_not_ready_msg().kind == "model_quota"
    app.run_action("model_retry")
    t.join(3)
    assert out["path"] == good and app.model_failure is None


def test_checksum_mismatch_is_fatal(app, monkeypatch, tmp_path):
    from lippy import model_download
    t, out, calls = _run_ensure(app, monkeypatch, tmp_path,
                                [model_download.ChecksumError("checksum mismatch"), tmp_path / "x"])
    assert _wait_for(lambda: app.model_failure is not None)
    assert app.model_failure.kind == "model_checksum" and len(calls) == 1
    app.model_retry.set()
    t.join(3)


def test_network_failures_give_up_after_three_attempts(app, monkeypatch, tmp_path):
    from lippy import model_download
    errs = [model_download.DownloadError("connection reset") for _ in range(3)]
    t, out, calls = _run_ensure(app, monkeypatch, tmp_path, errs + [tmp_path / "x"])
    assert _wait_for(lambda: app.model_failure is not None)
    assert app.model_failure.kind == "model_download_failed" and len(calls) == 3
    app.model_retry.set()
    t.join(3)
    assert len(calls) == 4


def test_locate_installs_and_resumes(app, monkeypatch, tmp_path):
    from lippy import model_download, model_recovery
    got = []
    alerts = []
    monkeypatch.setattr(model_recovery, "_alert", lambda *a, **k: alerts.append(a) or 0)
    monkeypatch.setattr(model_download, "install_local", lambda p, progress=None: got.append(p) or p)
    assert model_recovery.install(app, tmp_path / "file.pth")
    assert got and app.model_retry.is_set()
    app.model_retry.clear()

    def bad(p, progress=None):
        raise model_download.ChecksumError("contents don't match")
    monkeypatch.setattr(model_download, "install_local", bad)
    assert not model_recovery.install(app, tmp_path / "file.pth")
    assert not app.model_retry.is_set()
    assert app.model_failure.title == "That isn't the lip-reading model"
    assert alerts and "isn't the lip-reading model" in alerts[-1][0]


def test_browser_url_is_the_drive_page():
    from lippy import model_recovery
    u = model_recovery.browser_url("https://drive.usercontent.google.com/download?id=AbC_1-x&export=download&confirm=t")
    assert u == "https://drive.google.com/file/d/AbC_1-x/view"
    assert model_recovery.browser_url("https://example.com/m.pth") == "https://example.com/m.pth"


# ------------------------------------------- edit / pick vs. the preview timeout (race)
def _previewing(app, monkeypatch, deadline_in=-1.0):
    import time
    from lippy import output
    app.result = CleanResult(text="hello world", confidence=0.9, source="claude", matched_phrase=None)
    app.options = ["hello world", "yellow world"]
    app.shown_text = "hello world"
    app.state = AppState.PREVIEW
    app.preview_deadline = time.monotonic() + deadline_in    # already expired
    order = []
    monkeypatch.setattr(output, "has_accessibility", lambda: True)
    monkeypatch.setattr(output, "paste", lambda t: order.append(("paste", t)))
    monkeypatch.setattr(app, "_remember", lambda *a, **k: order.append(("remember", a[1])))
    monkeypatch.setattr(app, "_learn", lambda *a, **k: order.append(("learn", a[1])))
    return order


def _join_threads(prefix=None):
    import threading
    for t in threading.enumerate():
        if t is not threading.current_thread() and t.daemon and t.name.startswith("Thread"):
            t.join(1.0)


def test_edit_submit_claims_before_timeout_can_discard(app, monkeypatch):
    import threading
    order = _previewing(app, monkeypatch)
    started = threading.Event()
    real_thread = threading.Thread

    class Held(real_thread):            # the paste thread never runs (only lippy.app's threads)
        def start(self):
            started.set()
    from lippy import app as app_mod
    monkeypatch.setattr(app_mod, "threading", types.SimpleNamespace(Thread=Held))
    app._on_edit_submit("hello there world")
    monkeypatch.setattr(app_mod, "threading", threading)
    assert started.is_set() and app.state == AppState.SENT    # claimed synchronously
    app._discard("preview timed out")                          # the ticker firing now is a no-op
    assert app.state == AppState.SENT and ("remember", "timed out") not in order


def test_edit_submit_pastes_then_learns(app, monkeypatch):
    order = _previewing(app, monkeypatch, deadline_in=60)
    app._on_edit_submit("hello there world")
    _join_threads()
    import time
    for _ in range(100):
        if any(k == "learn" for k, _ in order):
            break
        time.sleep(0.01)
    kinds = [k for k, _ in order]
    assert kinds.index("paste") < kinds.index("learn")
    assert ("paste", "hello there world") in order


def test_pick_claims_synchronously(app, monkeypatch):
    import threading
    order = _previewing(app, monkeypatch)

    class Held(threading.Thread):
        def start(self):
            pass
    from lippy import app as app_mod
    monkeypatch.setattr(app_mod, "threading", types.SimpleNamespace(Thread=Held))
    app._on_pick(1)
    monkeypatch.setattr(app_mod, "threading", threading)
    assert app.state == AppState.SENT
    app._discard("preview timed out")
    assert app.state == AppState.SENT


def test_log_says_length_not_text_unless_verbose(app, monkeypatch):
    from lippy import app as app_mod, config
    monkeypatch.setattr(config, "VERBOSE_LOG", False)
    assert app_mod.said("my secret plan") == "<14 chars>"
    lines = []
    app._log = lines.append
    _previewing(app, monkeypatch, deadline_in=60)
    monkeypatch.setattr(app, "_remember", lambda *a, **k: None)
    app._confirm()
    assert "pasted: <11 chars>" in lines and not any("hello" in ln for ln in lines)
    monkeypatch.setattr(config, "VERBOSE_LOG", True)
    assert app_mod.said("hi") == "'hi'"
