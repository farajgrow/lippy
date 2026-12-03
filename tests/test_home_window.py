"""Home window (lippy/home.py): event payloads (pure), and an offscreen WKWebView smoke test that
round-trips one bridge call when a window server is available."""
import threading
import time

import pytest

from lippy import bus, home


def test_event_payloads():
    item = {"id": "a1", "t": 5.0, "text": "hi there", "raw": "", "status": "pasted", "app": "Slack",
            "words": 2, "duration_s": 1.0, "edited": False, "extra": 1}
    p = home.event_payload({"kind": "history", "t": 9.0, "text": "hi there", "item": item})
    assert p == {k: v for k, v in item.items() if k != "extra"}
    assert home.event_payload({"kind": "history", "t": 1.0, "item": None}) is None
    assert home.event_payload({"kind": "stats", "t": 1.0}) == {}
    assert home.event_payload({"kind": "state", "t": 1.0, "state": "idle"}) == {"state": "idle", "text": ""}
    m = home.event_payload({"kind": "model", "t": 1.0, "done": 5, "total": 20, "phase": "download", "text": "x"})
    assert m == {"phase": "download", "progress": 0.25, "text": "x"}
    assert home.event_payload({"kind": "model", "t": 1.0, "text": ""})["progress"] is None
    assert home.event_payload({"kind": "tune", "t": 1.0, "progress": 1.0, "message": "m", "done": True}) == \
        {"progress": 1.0, "message": "m", "done": True}


def test_dock_always_regular_by_default(monkeypatch):
    from lippy import dock, settings
    applied = []
    monkeypatch.setattr(dock, "_apply", applied.append)
    monkeypatch.setattr(dock, "_owners", set())
    monkeypatch.setattr(settings, "get", lambda k, d=None: {"show_in_dock": True}.get(k, d))
    dock.apply()
    assert applied[-1] == dock.REGULAR       # launch: a normal Dock app
    dock.want("home", True)
    dock.want("home", False)
    assert applied[-1] == dock.REGULAR       # closing Home keeps the Dock icon


def test_dock_refcount_when_hidden_from_dock(monkeypatch):
    from lippy import dock, settings
    applied = []
    monkeypatch.setattr(dock, "_apply", applied.append)
    monkeypatch.setattr(dock, "_owners", set())
    monkeypatch.setattr(settings, "get", lambda k, d=None: {"show_in_dock": False}.get(k, d))
    dock.apply()
    assert applied[-1] == dock.ACCESSORY     # menu bar only
    dock.want("home", True)
    dock.want("onboarding", True)
    dock.want("onboarding", False)
    assert applied[-1] == dock.REGULAR       # Home still open: keep the Dock icon
    dock.want("home", False)
    assert applied[-1] == dock.ACCESSORY


def test_dock_default_setting():
    from lippy import settings
    assert settings.DEFAULTS["show_in_dock"] is True


def test_info_plist_is_a_dock_app():
    import plistlib
    from pathlib import Path
    raw = (Path(__file__).resolve().parent.parent / "packaging" / "Info.plist.in").read_bytes()
    info = plistlib.loads(raw)
    assert info.get("LSUIElement", False) is False   # Regular from launch: no Dock flash
    assert info["CFBundleIconFile"] == "AppIcon"


PAGE = """<!doctype html><meta charset="utf-8"><body><script>
var pending = {}, seq = 0;
window.events = [];
window.lippyBridge = {
  call: function (m, p) { var id = String(++seq); return new Promise(function (res, rej) {
      pending[id] = [res, rej];
      window.webkit.messageHandlers.lippy.postMessage({id: id, method: m, params: p || {}}); }); },
  _resolve: function (id, r, e) { var p = pending[id]; delete pending[id]; if (e) p[1](e); else p[0](r); },
  _event: function (name, payload) { window.events.push([name, payload]); }
};
lippyBridge.call("app.info").then(function (r) { document.title = "ok " + r.version; });
lippyBridge.call("no.such").catch(function (e) { window.unknown = e.code; });
</script>"""


class _App:
    from lippy.types import AppState
    state = AppState.IDLE
    model_progress = None

    def __init__(self):
        self.reader_ready = threading.Event()

    def settings(self):
        return {"enabled": True}


def _spin_until(fn, timeout=10.0):
    from Foundation import NSDate, NSRunLoop
    end = time.time() + timeout
    while time.time() < end:
        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(0.05))
        v = fn()
        if v:
            return v
    return None


def _js(web, expr):
    out = {}

    def done(result, error):
        out["v"] = result
    web.evaluateJavaScript_completionHandler_(expr, done)
    _spin_until(lambda: "v" in out, 3.0)
    return out.get("v")


def test_window_round_trip(tmp_path):
    if not home.available():
        pytest.skip("pyobjc-framework-WebKit is not installed")
    try:
        import Quartz
        if Quartz.CGSessionCopyCurrentDictionary() is None:
            pytest.skip("no window server")
        from AppKit import NSApplication
        NSApplication.sharedApplication()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no window server: {e!r}")
    import lippy
    (tmp_path / "index.html").write_text(PAGE)
    hw = home.HomeWindow(_App(), index=tmp_path / "index.html")
    hw.open(offscreen=True)
    try:
        title = _spin_until(lambda: (_js(hw.web, "document.title") or "").startswith("ok") and
                            _js(hw.web, "document.title"))
        assert title == f"ok {lippy.__version__}"
        assert _spin_until(lambda: _js(hw.web, "window.unknown")) == "unknown_method"
        bus.publish("stats")
        n = _spin_until(lambda: _js(hw.web, "window.events.length"))
        assert n and _js(hw.web, "JSON.stringify(window.events[0])") == '["stats",{}]'
    finally:
        hw.close()
    assert hw.web is None
    bus.publish("stats")     # closed: no longer forwarded, and nothing breaks


def test_appearance_event_carries_the_glow_style(monkeypatch, tmp_path):
    """The 'appearance' event tells the page which glow style is drawn now ("auto" flips it)."""
    from lippy import settings
    monkeypatch.setattr(settings, "path", lambda: tmp_path / "settings.json")
    settings._reset_for_tests()
    try:
        hw = home.HomeWindow(_App(), index=tmp_path / "index.html")
        sent = []
        monkeypatch.setattr(hw, "send_event", lambda name, payload: sent.append((name, payload)))
        for look, style in (("dark", "metallic"), ("light", "chromatic")):
            monkeypatch.setattr(home, "_appearance", lambda win=None, look=look: look)
            hw.appearance_changed()
            assert sent[-1] == ("appearance", {"appearance": look, "glow": True,
                                               "glow_setting": "auto", "glow_style": style})
    finally:
        settings._reset_for_tests()
