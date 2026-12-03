"""lippy/diagnostics.py: the zip never contains keys, dictated text or video."""
import json
import os
import sys
import threading
import zipfile

import pytest

from lippy import config, diagnostics, settings

KEY = "sk-ant-api03-" + "A1b2C3d4" * 10


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    logs = tmp_path / "Logs"
    logs.mkdir()
    monkeypatch.setattr(diagnostics, "LOG_DIR", logs)
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    data = tmp_path / "data"
    data.mkdir()
    (data / "env").write_text(f"ANTHROPIC_API_KEY={KEY}\n")
    (data / "history.jsonl").write_text('{"text": "my secret dictation"}\n')
    (data / "recordings").mkdir()
    (data / "recordings" / "clip.mp4").write_bytes(b"\x00video")
    monkeypatch.setattr(config, "USER_DATA_DIR", data)
    monkeypatch.setattr(diagnostics, "permission_info",
                        lambda: {"camera": True, "accessibility": False, "input_monitoring": None})
    (logs / "lippy.log").write_text(
        "===== Lippy launch =====\n"
        "14:00:01 lip-reading model ready in 3.1s\n"
        "14:00:05 pasted: 'my secret dictation'\n"
        f"14:00:06 using key {KEY}\n"
        '14:00:07 {"app": "Slack", "dur_s": 1.2, "raw": ["my secret dictation"], '
        '"clean": "My secret dictation.", "source": "claude"}\n'
        "14:00:08 learned: 'secret' -> 'sequel'\n"
        "14:00:09 Authorization: Bearer abcdefghijklmnopqrstuvwxyz123\n")
    (logs / "lippy.log.1").write_text("older 14:00:00 copied from history: 'old secret'\n")
    return tmp_path


def _zip_text(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        blob = "\n".join(z.read(n).decode("utf-8", "replace") for n in names)
    return names, blob


def test_zip_contents_exclude_secrets(fake_home):
    settings.set("org", "tanda")
    diagnostics._recent.clear()
    diagnostics._recent.append("14:00:10 pasted: 'another secret thing'")
    out = diagnostics.build_zip(fake_home / "out" / "d.zip")
    names, blob = _zip_text(out)
    assert {"summary.json", "settings.json", "logs/lippy.log", "logs/lippy.log.1",
            "logs/this-run.log"} <= set(names)
    assert not any(n.endswith((".mp4", ".npz", "env", ".jsonl")) for n in names)
    assert KEY not in blob and "A1b2C3d4" not in blob
    assert "secret" not in blob.lower()
    assert "abcdefghijklmnopqrstuvwxyz123" not in blob
    assert "lip-reading model ready" in blob            # useful lines survive
    assert '"source": "claude"' in blob
    summary = json.loads(zipfile.ZipFile(out).read("summary.json"))
    assert summary["keys"] == {"claude_key_set": True, "claude_key_looks_valid": True}
    assert summary["permissions"]["accessibility"] is False
    assert "macos" in summary["system"]
    assert "exists" in summary["model"]
    assert json.loads(zipfile.ZipFile(out).read("settings.json"))["org"] == "tanda"


def test_copy_diagnostics_writes_to_desktop_and_reveals(fake_home, monkeypatch):
    desk = fake_home / "Desktop"
    desk.mkdir()
    monkeypatch.setattr(diagnostics, "_out_dir", lambda: desk)
    shown = []
    monkeypatch.setattr(diagnostics, "_reveal", lambda p: shown.append(p))
    p = diagnostics.copy_diagnostics()
    assert p is not None and p.parent == desk and p.suffix == ".zip" and p.exists()
    assert shown == [p]


def test_redact_line_keeps_ordinary_lines():
    line = "14:00:01 Camera stopped delivering frames\n"
    assert diagnostics.redact_line(line) == line


def test_redact_line_hides_home_dir():
    from pathlib import Path
    out = diagnostics.redact_line(f"no wake templates at {Path.home()}/Library/x\n")
    assert str(Path.home()) not in out and "~/Library/x" in out


def test_issue_url_is_prefilled(monkeypatch):
    monkeypatch.setattr(diagnostics, "permission_info", lambda: {"camera": True})
    url = diagnostics.issue_url(title="Paste failed")
    assert url.startswith(diagnostics.REPO_URL + "/issues/new?")
    assert "title=Paste+failed" in url and "macOS" in url.replace("%3A", ":").replace("+", " ")
    assert KEY not in url


def test_report_problem_opens_url(monkeypatch):
    opened = []
    import types
    fake = types.SimpleNamespace(
        NSWorkspace=types.SimpleNamespace(sharedWorkspace=lambda: types.SimpleNamespace(
            openURL_=lambda u: opened.append(u))))
    monkeypatch.setitem(sys.modules, "AppKit", fake)
    monkeypatch.setitem(sys.modules, "Foundation",
                        types.SimpleNamespace(NSURL=types.SimpleNamespace(URLWithString_=lambda s: s)))
    monkeypatch.setattr(diagnostics, "permission_info", lambda: {})
    diagnostics.report_problem()
    assert opened and opened[0].startswith(diagnostics.REPO_URL)


def test_crash_handlers_log_thread_exceptions(monkeypatch, capsys):
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(diagnostics, "_installed", False)
    monkeypatch.setattr(diagnostics.faulthandler, "enable", lambda **kw: None)
    diagnostics.install_crash_handlers()
    assert sys.excepthook is diagnostics._excepthook

    def boom():
        raise ValueError("kaput")
    t = threading.Thread(target=boom, name="worker")
    t.start()
    t.join()
    err = capsys.readouterr().err
    assert "UNCAUGHT EXCEPTION in thread 'worker'" in err and "kaput" in err
    _ = os


@pytest.mark.parametrize("line, expected", [
    ("14:00:05 pasted: <23 chars>\n", "14:00:05 pasted: <23 chars>\n"),
    ("14:00:05 pasted: 'my secret dictation'\n", "14:00:05 pasted: [redacted]\n"),
    ("14:00:05 pasted: my secret dictation\n", "14:00:05 pasted: [redacted]\n"),
    ("14:00:05 pasted: <23 chars> and my secret\n", "14:00:05 pasted: [redacted]\n"),
    ("14:00:05 re-pasted from history: 'my secret'\n", "14:00:05 re-pasted from history: [redacted]\n"),
    ("14:00:05 re-pasted from history: my secret\n", "14:00:05 re-pasted from history: [redacted]\n"),
    ("14:00:05 verbose: guess 1:   -3.21  my secret dictation\n", "14:00:05 verbose: guess 1: [redacted]\n"),
    ("14:00:05 verbose: guess 12: -9.00  secret\n", "14:00:05 verbose: guess 12: [redacted]\n"),
])
def test_redact_line_dictated_text(line, expected):
    assert diagnostics.redact_line(line) == expected


def test_zip_drops_identifying_settings(fake_home):
    settings.set("contrib_speaker_id", "spk-1234abcd")
    settings.set("camera_unique_id", "0x1234-camera-uid")
    out = diagnostics.build_zip(fake_home / "out" / "d.zip")
    names, blob = _zip_text(out)
    assert "spk-1234abcd" not in blob and "0x1234-camera-uid" not in blob
    s = json.loads(zipfile.ZipFile(out).read("settings.json"))
    assert "contrib_speaker_id" not in s and "camera_unique_id" not in s


def test_zip_redacts_unquoted_text_lines(fake_home):
    (fake_home / "Logs" / "lippy.log").write_text(
        "14:00:01 verbose: guess 1:  -2.50  my secret dictation\n"
        "14:00:02 re-pasted from history: my secret dictation\n"
        "14:00:03 pasted: my secret dictation\n"
        "14:00:04 pasted: <19 chars>\n")
    diagnostics._recent.clear()
    _, blob = _zip_text(diagnostics.build_zip(fake_home / "out" / "d.zip"))
    assert "secret" not in blob
    assert "pasted: <19 chars>" in blob and blob.count("[redacted]") >= 3


def _fake_bundle(monkeypatch, value):
    import types

    class _B:
        @staticmethod
        def mainBundle():
            return types.SimpleNamespace(objectForInfoDictionaryKey_=lambda k: value if k == "LippyRepo" else None)
    monkeypatch.setitem(sys.modules, "Foundation", types.SimpleNamespace(NSBundle=_B))


@pytest.mark.parametrize("value, expected", [
    ("someone/lippy-fork", "someone/lippy-fork"),
    (None, "farajgrow/lippy"),
    ("", "farajgrow/lippy"),
    ("farajgrow/lippy", "farajgrow/lippy"),
    ("/opt/src/lippy", "farajgrow/lippy"),               # dev build: LippyRepo is a path
    ("https://github.com/x/y", "farajgrow/lippy"),
])
def test_repo_slug_from_info_plist(monkeypatch, value, expected):
    _fake_bundle(monkeypatch, value)
    assert diagnostics.repo_slug() == expected


def test_repo_slug_without_foundation(monkeypatch):
    monkeypatch.setitem(sys.modules, "Foundation", None)      # import fails
    assert diagnostics.repo_slug() == "farajgrow/lippy"


def test_repo_url_is_real():
    assert "OWNER" not in diagnostics.REPO_URL
    assert diagnostics.REPO_URL.startswith("https://github.com/")
