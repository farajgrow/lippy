import os
import stat

import pytest

from lippy import keystore


@pytest.fixture
def kf(tmp_path, monkeypatch):
    monkeypatch.setattr(keystore, "KEY_FILE", tmp_path / "cfg" / "env")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OTHER_VAR", raising=False)
    return keystore.KEY_FILE


def test_save_and_reload(kf):
    kf.parent.mkdir()
    kf.write_text("# c\nOTHER_VAR=keepme\nANTHROPIC_API_KEY=old\n")
    keystore.save_api_key("sk-new")
    assert stat.S_IMODE(kf.stat().st_mode) == 0o600
    assert stat.S_IMODE(kf.parent.stat().st_mode) == 0o700
    text = kf.read_text()
    assert "OTHER_VAR=keepme" in text and "old" not in text and "# c" in text
    keystore.load_into_environ()
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-new"
    assert os.environ["OTHER_VAR"] == "keepme"
    assert keystore.has_api_key()


def test_no_override(kf, monkeypatch):
    keystore.save_api_key("sk-file")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-env")
    keystore.load_into_environ()
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-env"


def test_missing_file(kf):
    keystore.load_into_environ()
    assert not keystore.has_api_key()


class FakeApp:
    from lippy.types import AppState
    state = AppState.IDLE
    stage = None
    has_ax = True

    def __init__(self):
        self.s = {"enabled": True, "wake": True, "wake_available": True, "level": "light",
                  "auto_paste": False, "jev": False}

    def settings(self): return dict(self.s)
    def set_enabled(self, on): self.s["enabled"] = on
    def set_wake(self, on): self.s["wake"] = on
    def set_level(self, l): self.s["level"] = l
    def set_auto_paste(self, on): self.s["auto_paste"] = on
    def reload_wake_templates(self): pass


def test_menubar_builds():
    try:
        from lippy.menubar import MenuBar
        mb = MenuBar(FakeApp())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create NSStatusItem in this environment: {e!r}")
    mb._rebuild()
    titles = [str(i.title()) for i in mb.menu.itemArray()]
    assert any("Lippy On" in t for t in titles) and "Quit Lippy" in titles
    mb.last_pasted = "hello world"
    mb._handle({"kind": "state", "state": "error", "text": "boom"})
    mb._rebuild()
    assert _status(_titles(mb.menu)) == "boom"
    for st in ("listening", "thinking", "idle"):
        mb._handle({"kind": "state", "state": st})


def _menubar(app=None):
    try:
        from lippy.menubar import MenuBar
        mb = MenuBar(app or FakeApp())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create NSStatusItem in this environment: {e!r}")
    mb._rebuild()
    return mb


def _titles(menu):
    return [str(i.title()) for i in menu.itemArray()]


def _status(titles):
    """The status line: the first item after "Open Lippy" and its separator."""
    return next(t for t in titles if t not in ("Open Lippy", ""))


def _submenu(mb, title):
    for it in mb.menu.itemArray():
        if str(it.title()) == title:
            return it.submenu()
    return None


def test_menu_structure():
    """v1 menu: status, dictation, recent, on/off, Settings…, Help, Quit; no Developer submenu
    and no settings toggles (they live in the Settings window)."""
    class App(FakeApp):
        def toggle_handsfree(self): pass
    mb = _menubar(App())
    titles = _titles(mb.menu)
    assert titles[0] == "Open Lippy" and _status(titles).startswith("Ready")
    for t in ("Start dictation", "Recent transcriptions", "Lippy On", "Settings…", "Help", "Quit Lippy"):
        assert t in titles, t
    assert titles.index("Start dictation") < titles.index("Recent transcriptions") < \
        titles.index("Lippy On") < titles.index("Settings…") < titles.index("Help") < titles.index("Quit Lippy")
    settings_item = mb.menu.itemArray()[titles.index("Settings…")]
    assert str(settings_item.keyEquivalent()) == ","
    for gone in ("Developer", "Auto-paste when sure", "Cleanup", "Stage view (demo screen)",
                 "Permissions", "Launch at Login"):
        assert gone not in titles, gone
    assert not any("Jev" in t or "Fast judge" in t or "Hey Lippy" in t and "Ready" not in t
                   for t in titles)
    help_titles = _titles(_submenu(mb, "Help"))
    assert "Open Log" in help_titles
    assert any(t.startswith("Camera permission") for t in help_titles)


def test_menu_optional_items(monkeypatch):
    """Set up / Check for Updates / diagnostics appear only when their modules are there."""
    import sys
    import types
    from lippy import menubar
    calls = []
    onboarding = types.SimpleNamespace(show=lambda app: calls.append("setup"))
    updater = types.SimpleNamespace(available=lambda: True, check_for_updates=lambda: calls.append("upd"))
    diag = types.SimpleNamespace(copy_diagnostics=lambda app=None: calls.append("diag"),
                                 report_problem=lambda app=None: calls.append("report"))
    mods = {"lippy.onboarding": onboarding, "lippy.updater": updater, "lippy.diagnostics": diag}
    monkeypatch.setattr(menubar, "_optional", lambda name: mods.get(name))
    mb = _menubar()
    titles = _titles(mb.menu)
    assert "Set up Lippy…" in titles and "Check for Updates…" in titles
    assert {"Copy Diagnostics", "Report a Problem…"} <= set(_titles(_submenu(mb, "Help")))
    for k in ("setup", "updates", "diag", "report"):
        mb._actions[k]()
    assert calls == ["setup", "upd", "diag", "report"]
    updater.available = lambda: False
    mods.pop("lippy.onboarding")
    mb._rebuild()
    titles = _titles(mb.menu)
    assert "Set up Lippy…" not in titles and "Check for Updates…" not in titles


def test_status_line_follows_hotkey(monkeypatch):
    from lippy import config
    monkeypatch.setattr(config, "HOTKEY", "f13")
    monkeypatch.setattr(config, "HOTKEY_MODE", "toggle")
    app = FakeApp()
    app.s["wake"] = False
    mb = _menubar(app)
    assert _status(_titles(mb.menu)) == "Ready — tap F13"


def test_save_key_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(keystore, "KEY_FILE", tmp_path / "cfg" / "env")
    monkeypatch.delenv(keystore.TYPESAFE_VAR, raising=False)
    mb = _menubar()
    app = mb.app
    monkeypatch.setattr(mb, "_notify", lambda t: None)
    published = []
    app._publish_settings = lambda: published.append(1)
    assert not mb._save_key("  ", keystore.TYPESAFE_VAR, None, "Jev key", "ok")
    assert mb._save_key("tsk-123", keystore.TYPESAFE_VAR, None, "Jev key", "ok")
    assert os.environ[keystore.TYPESAFE_VAR] == "tsk-123" and published
    monkeypatch.delenv(keystore.TYPESAFE_VAR, raising=False)
    assert not mb._save_key("bad", keystore.VAR, "sk-ant-", "Claude API key", "ok")


def test_model_recovery_items_only_after_download_gave_up():
    from lippy import messages
    ran = []

    class App(FakeApp):
        model_failure = None
        def run_action(self, a): ran.append(a)
    app = App()
    mb = _menubar(app)
    assert "Locate Model File…" not in _titles(mb.menu)
    app.model_failure = messages.for_kind("model_quota")
    mb._rebuild()
    titles = _titles(mb.menu)
    for t in ("Download Model in Browser…", "Locate Model File…", "Retry Model Download"):
        assert t in titles
    mb._actions["model_locate"]()
    assert ran == ["model_locate"]


def test_main_menu_is_a_real_app_menu():
    """Lippy is a Dock app, so its main menu shows while it is active: Lippy / Edit / Window."""
    mb = _menubar()
    main = mb.ns_app.mainMenu()
    assert _titles(main)[:3] == ["Lippy", "Edit", "Window"]
    app_items = _titles(main.itemAtIndex_(0).submenu())
    assert "Quit Lippy" in app_items and "Settings…" in app_items and "About Lippy" in app_items
    quit_it = main.itemAtIndex_(0).submenu().itemWithTitle_("Quit Lippy")
    assert str(quit_it.keyEquivalent()) == "q" and quit_it.action() == "terminate:"
    edit = _titles(main.itemAtIndex_(1).submenu())
    assert {"Cut", "Copy", "Paste", "Select All", "Undo"} <= set(edit)
