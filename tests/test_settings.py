import json

from lippy import settings


def _fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "path", lambda: tmp_path / "settings.json")
    settings._reset_for_tests()


def test_defaults_and_persist(monkeypatch, tmp_path):
    _fresh(monkeypatch, tmp_path)
    assert settings.get("hotkey") == "alt_r"
    assert not settings.is_set("hotkey")
    settings.set("hotkey", "cmd_r")
    assert settings.get("hotkey") == "cmd_r"
    assert json.loads((tmp_path / "settings.json").read_text())["hotkey"] == "cmd_r"
    settings._reset_for_tests()          # re-read from disk
    assert settings.get("hotkey") == "cmd_r" and settings.is_set("hotkey")


def test_update_subscribe_reset(monkeypatch, tmp_path):
    _fresh(monkeypatch, tmp_path)
    seen = []
    unsub = settings.subscribe(seen.append)
    settings.update(org="tanda", camera_resolution="640x480")
    assert seen == [{"org": "tanda", "camera_resolution": "640x480"}]
    settings.reset("org")
    assert settings.get("org") == "" and settings.get("camera_resolution") == "640x480"
    unsub()
    settings.set("org", "x")
    assert len(seen) == 2


def test_corrupt_file_falls_back(monkeypatch, tmp_path):
    _fresh(monkeypatch, tmp_path)
    (tmp_path / "settings.json").write_text("{not json")
    assert settings.get("auto_paste") is True
    assert settings.all()["hotkey"] == "alt_r"
    assert settings.get("nope", 5) == 5
