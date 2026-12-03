"""lippy.updater: a silent no-op wherever Sparkle can't work; drives Sparkle when it can."""
import threading

import pytest

from lippy import config, updater


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(updater, "_loaded", None)
    monkeypatch.setattr(updater, "_controller", None)
    monkeypatch.setattr(updater, "_classes", {})
    monkeypatch.setattr(updater, "_error", "")


def test_dev_checkout_is_a_noop(monkeypatch):
    monkeypatch.setattr(config, "IS_BUNDLE", False)
    assert updater.framework_path() is None
    assert updater.available() is False
    assert updater.start() is False
    assert updater.check_for_updates() is False
    st = updater.status()
    assert st["available"] is False and st["started"] is False


def test_bundle_without_framework(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "IS_BUNDLE", True)
    monkeypatch.setattr(config, "ROOT", tmp_path / "Contents" / "Resources" / "app")
    monkeypatch.setattr(updater, "_info", lambda k: "x")      # feed + key present
    monkeypatch.setattr(updater, "framework_path", lambda: None)
    assert updater.available() is False
    assert updater.start() is False
    assert updater.check_for_updates() is False
    assert "no Sparkle.framework" in updater.status()["error"]


@pytest.mark.parametrize("missing", ["SUFeedURL", "SUPublicEDKey"])
def test_bundle_without_feed_or_key(monkeypatch, missing):
    monkeypatch.setattr(config, "IS_BUNDLE", True)
    monkeypatch.setattr(updater, "_info", lambda k: "" if k == missing else "x")
    monkeypatch.setattr(updater, "_load", lambda: pytest.fail("must not load Sparkle"))
    assert updater.available() is False
    assert updater.start() is False


def test_framework_that_fails_to_load(monkeypatch, tmp_path):
    fw = tmp_path / "Sparkle.framework"
    (fw / "Versions" / "B").mkdir(parents=True)
    (fw / "Versions" / "B" / "Sparkle").write_bytes(b"not a mach-o")
    monkeypatch.setattr(config, "IS_BUNDLE", True)
    monkeypatch.setattr(updater, "_info", lambda k: "x")
    monkeypatch.setattr(updater, "framework_path", lambda: str(fw))
    import objc

    def boom(*a, **k):
        raise objc.error("cannot load")
    monkeypatch.setattr(objc, "loadBundle", boom)
    assert updater.available() is False
    assert updater.check_for_updates() is False
    assert "loading Sparkle failed" in updater.status()["error"]


def test_status_never_raises(monkeypatch):
    monkeypatch.setattr(config, "IS_BUNDLE", True)
    monkeypatch.setattr(updater, "framework_path", lambda: 1 / 0)
    assert updater.status()["available"] is False
    assert updater.available() is False


class _FakeController:
    instances: list = []

    def __init__(self):
        self.args = None
        self.checks = 0

    @classmethod
    def alloc(cls):
        inst = cls()
        cls.instances.append(inst)
        return inst

    def initWithStartingUpdater_updaterDelegate_userDriverDelegate_(self, start, d1, d2):
        self.args = (start, d1, d2)
        return self

    def checkForUpdates_(self, sender):
        self.checks += 1


def test_start_and_check_drive_sparkle_on_main_thread(monkeypatch):
    _FakeController.instances = []
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "_classes", {"SPUStandardUpdaterController": _FakeController})
    assert threading.current_thread() is threading.main_thread()
    assert updater.start() is True
    assert updater.start() is True                      # idempotent: one controller
    assert len(_FakeController.instances) == 1
    c = _FakeController.instances[0]
    assert c.args == (True, None, None)
    assert updater.check_for_updates() is True
    assert c.checks == 1


def test_off_main_thread_is_handed_to_the_main_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "_classes", {"SPUStandardUpdaterController": _FakeController})
    from PyObjCTools import AppHelper
    monkeypatch.setattr(AppHelper, "callAfter", lambda fn: calls.append(fn))
    out = []
    t = threading.Thread(target=lambda: out.append(updater.start()))
    t.start()
    t.join()
    assert out == [True] and len(calls) == 1 and updater._controller is None
    calls[0]()                                          # the main run loop would run this
    assert updater._controller is not None


def test_controller_errors_are_swallowed(monkeypatch):
    class Bad:
        @classmethod
        def alloc(cls):
            raise RuntimeError("nope")
    monkeypatch.setattr(updater, "available", lambda: True)
    monkeypatch.setattr(updater, "_classes", {"SPUStandardUpdaterController": Bad})
    assert updater.start() is True
    assert updater.check_for_updates() is True
    assert "nope" in updater.status()["error"]
