"""Menu bar account items: Sign in / signed-in email / Sign out (API key: Settings > Account)."""
import json

import pytest

from lippy import account
from tests.test_menubar import FakeApp


def _menu(monkeypatch):
    try:
        from lippy.menubar import MenuBar
        mb = MenuBar(FakeApp())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cannot create NSStatusItem in this environment: {e!r}")
    mb._rebuild()
    return mb


def _titles(menu):
    return [str(i.title()) for i in menu.itemArray()]


def _submenu(mb, title):
    for it in mb.menu.itemArray():
        if str(it.title()) == title:
            return it.submenu()
    return None


def test_developer_mode_has_no_account_items(monkeypatch):
    mb = _menu(monkeypatch)
    titles = _titles(mb.menu)
    assert "Sign in…" not in titles and "Sign out" not in titles
    assert _submenu(mb, "Developer") is None
    assert not any(t.startswith("Claude API key") for t in titles)


def test_signed_out_and_signed_in(monkeypatch):
    monkeypatch.setenv("LIPPY_BACKEND_URL", "https://proj.supabase.co")
    monkeypatch.setenv("LIPPY_BACKEND_ANON_KEY", "sb_publishable_test")
    mb = _menu(monkeypatch)
    assert "Sign in…" in _titles(mb.menu)

    account._store.set(json.dumps({"refresh_token": "r", "id": "u1", "email": "ada@tanda.co"}))
    account._reset()
    monkeypatch.setattr(account, "_info", {"signed_in": True, "org": {"name": "Tanda"},
                                           "subscription_status": "active", "has_seat": True})
    mb._rebuild()
    titles = _titles(mb.menu)
    assert "Signed in as ada@tanda.co · Tanda" in titles
    assert "Sign out" in titles and "Sign in…" not in titles
    assert not any(t.startswith("Lippy unavailable") for t in titles)

    monkeypatch.setattr(account, "_info", {"signed_in": True, "org": {"name": "Tanda"},
                                           "subscription_status": "past_due", "has_seat": True})
    mb._rebuild()
    assert "Lippy unavailable: subscription past_due ⚠" in _titles(mb.menu)
