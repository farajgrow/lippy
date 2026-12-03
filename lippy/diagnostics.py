"""Crash safety and Help-menu diagnostics.

    install_crash_handlers()   faulthandler + sys.excepthook + threading.excepthook -> the log
    copy_diagnostics(app=None) -> Path of a zip on ~/Desktop (or ~/Downloads), revealed in Finder
    report_problem(app=None)   opens a pre-filled GitHub "new issue" page in the browser

What the zip holds: the app logs (~/Library/Logs/Lippy, with dictated text and anything that looks
like a key redacted), the last lines logged by this run, version / build info, settings.json
(minus identifiers: camera id, contributor speaker id), permission status, macOS version, model
status. Never: video or mouth crops, API keys or other secrets (the env file is never read),
history, learned corrections or personal phrase files.
"""
from __future__ import annotations

import collections
import datetime as _dt
import faulthandler
import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import zipfile
from pathlib import Path
from typing import Optional

from lippy import config

DEFAULT_REPO = "farajgrow/lippy"
_REPO_SLUG = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def repo_slug() -> str:
    """GitHub owner/name for issues: the release build writes it to Info.plist `LippyRepo`
    (tools/build_release.sh, LIPPY_RELEASE_REPO). Dev builds put the repo *path* there, and a
    terminal run has no bundle, so anything that isn't owner/name falls back to DEFAULT_REPO."""
    try:
        from Foundation import NSBundle
        value = NSBundle.mainBundle().objectForInfoDictionaryKey_("LippyRepo")
    except Exception:  # noqa: BLE001
        value = None
    value = str(value).strip() if value else ""
    if _REPO_SLUG.match(value) and not value.startswith(("OWNER/", "./", "../")):
        return value
    return DEFAULT_REPO


REPO_URL = f"https://github.com/{repo_slug()}"
LOG_DIR = Path.home() / "Library" / "Logs" / "Lippy"
FAULT_LOG = LOG_DIR / "faults.log"
RECENT_LINES = 400

# Ring buffer of this run's log lines (fed from bus "log" events by install_log_tap()).
_recent: collections.deque[str] = collections.deque(maxlen=RECENT_LINES)
_fault_file = None
_installed = False


# --------------------------------------------------------------------------- crash handlers
def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _write_err(text: str) -> None:
    try:
        sys.stderr.write(text)
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _excepthook(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    _write_err(f"\n{_stamp()} UNCAUGHT EXCEPTION (main thread)\n"
               + "".join(traceback.format_exception(exc_type, exc, tb)))


def _thread_excepthook(args) -> None:
    if args.exc_type is SystemExit:
        return
    name = getattr(args.thread, "name", "?")
    _write_err(f"\n{_stamp()} UNCAUGHT EXCEPTION in thread {name!r}\n"
               + "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))


def install_crash_handlers() -> None:
    """Call once, first thing in main(). In the .app, stderr already is ~/Library/Logs/Lippy/lippy.log
    (packaging/launcher.c); from a terminal, hard crashes (segfaults) go to faults.log instead so
    they survive the terminal closing."""
    global _fault_file, _installed
    if _installed:
        return
    _installed = True
    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    try:
        if sys.stderr is not None and not sys.stderr.isatty():
            faulthandler.enable(file=sys.stderr, all_threads=True)
        else:
            LOG_DIR.mkdir(parents=True, exist_ok=True)
            _fault_file = open(FAULT_LOG, "a", buffering=1)
            _fault_file.write(f"\n===== {_stamp()} pid {os.getpid()} =====\n")
            faulthandler.enable(file=_fault_file, all_threads=True)
    except Exception as e:  # noqa: BLE001
        _write_err(f"[diagnostics] faulthandler not enabled: {e!r}\n")


def install_log_tap() -> None:
    """Keep this run's last log lines in memory, for copy_diagnostics() (works from a terminal too)."""
    from lippy import bus

    def tap(ev):
        if ev.get("kind") == "log":
            _recent.append(f"{time.strftime('%H:%M:%S', time.localtime(ev.get('t', time.time())))} "
                           f"{ev.get('msg', '')}")
    bus.subscribe(tap)


# --------------------------------------------------------------------------- redaction
_KEY_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)\b(api[_-]?key|x-api-key|authorization|bearer|token|secret|password)"
               r"(\s*[:=]\s*|\s+)['\"]?[A-Za-z0-9_\-\.]{12,}['\"]?"),
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),   # JWTs
]
# Log lines that carry what the user dictated: keep the event, drop the text.
# Whole rest of the line dropped (the text isn't always quoted):
_DROP_REST = re.compile(r"(verbose: guess \d+:|re-pasted from history:)")
# "pasted: <N chars>" is the default log form and is kept; anything else after "pasted:" is text.
_PASTED = re.compile(r"(?<![\w-])pasted:")
_PASTED_COUNT = re.compile(r"\s*<\d+ chars>\s*")
_REDACTED = "[redacted]"
_TEXT_PREFIXES = ("copied from history:", "learned:", "airpods-only:",
                  "no Accessibility permission; copied instead of pasting:", "practice:")
_TEXT_JSON_FIELDS = ("raw", "clean", "text", "notes", "hyps", "shown", "final")
_QUOTED = re.compile(r"('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")")


_HOME = str(Path.home())


def redact_line(line: str) -> str:
    out = line.replace(_HOME, "~") if len(_HOME) > 1 else line     # no user name in shared logs
    for pat in _KEY_PATTERNS:
        out = pat.sub(lambda m: (m.group(1) + m.group(2) if m.lastindex and m.lastindex >= 2 else "")
                      + "<redacted>", out)
    nl = "\n" if line.endswith("\n") else ""
    m = _DROP_REST.search(out)
    if m:
        return out[:m.end()] + " " + _REDACTED + nl
    m = _PASTED.search(out)
    if m and not _PASTED_COUNT.fullmatch(out[m.end():].rstrip("\n")):
        out = out[:m.end()] + " " + _REDACTED + nl     # (text before it still goes through below)
    hits = [i for i in (out.find(p) for p in _TEXT_PREFIXES) if i >= 0]
    if hits:
        i = min(hits)
        return out[:i] + _QUOTED.sub("<text>", out[i:])
    brace = out.find("{")
    if brace >= 0 and out.rstrip().endswith("}"):
        try:
            data = json.loads(out[brace:])
        except ValueError:
            data = None
        if isinstance(data, dict) and any(k in data for k in _TEXT_JSON_FIELDS):
            for k in _TEXT_JSON_FIELDS:
                if k in data:
                    v = data[k]
                    data[k] = (f"<{len(v)} items>" if isinstance(v, list)
                               else f"<{len(str(v))} chars>" if v else v)
            return out[:brace] + json.dumps(data) + ("\n" if line.endswith("\n") else "")
    return out


def redact_text(text: str) -> str:
    return "".join(redact_line(ln) for ln in text.splitlines(keepends=True))


# --------------------------------------------------------------------------- collection
def version_info() -> dict:
    info: dict = {"version": None}
    try:
        import lippy
        info["version"] = getattr(lippy, "__version__", None)
    except Exception:  # noqa: BLE001
        pass
    try:
        if config.BUNDLE_INFO_FILE.exists():
            b = json.loads(config.BUNDLE_INFO_FILE.read_text())
            info.update({k: b.get(k) for k in ("version", "build", "commit", "python") if b.get(k)})
    except Exception:  # noqa: BLE001
        pass
    if not info.get("commit"):
        try:
            r = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"],
                               capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                info["commit"] = r.stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    info["bundle"] = bool(config.IS_BUNDLE or os.environ.get("LIPPY_APP_BUNDLE") == "1")
    info["python"] = info.get("python") or sys.version.split()[0]
    return info


def system_info() -> dict:
    return {"macos": platform.mac_ver()[0], "machine": platform.machine(),
            "platform": platform.platform()}


def permission_info() -> dict:
    try:
        from lippy import permissions
        return permissions.status()
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def model_info(app=None) -> dict:
    ck = Path(config.VSR_CKPT)
    part = Path(config.USER_VSR_CKPT).with_name(Path(config.USER_VSR_CKPT).name + ".part")
    info = {"checkpoint": str(ck).replace(str(Path.home()), "~"), "exists": ck.exists(),
            "size": ck.stat().st_size if ck.exists() else None,
            "expected_size": config.VSR_CKPT_SIZE,
            "partial_download_bytes": part.stat().st_size if part.exists() else None}
    if app is not None:
        info["ready"] = bool(getattr(getattr(app, "reader_ready", None), "is_set", lambda: False)())
        info["error"] = getattr(app, "reader_error", None)
        info["warmup"] = getattr(app, "warmup_timing", None)
        info["device"] = str(getattr(getattr(app, "reader", None), "device", "")) or None
    return info


# Settings that identify a person or a device: never in the zip.
_PRIVATE_SETTINGS = ("contrib_speaker_id", "camera_unique_id")


def settings_info() -> dict:
    try:
        from lippy import settings
        return {k: v for k, v in settings.all().items() if k not in _PRIVATE_SETTINGS}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def key_info() -> dict:
    """Whether a key is configured (never the key itself)."""
    try:
        from lippy import keystore
        k = os.environ.get(keystore.VAR, "")
        return {"claude_key_set": bool(k.strip()), "claude_key_looks_valid": k.startswith("sk-ant-")}
    except Exception:  # noqa: BLE001
        return {}


def _log_files() -> list[Path]:
    if not LOG_DIR.exists():
        return []
    return sorted(p for p in LOG_DIR.iterdir()
                  if p.is_file() and (p.suffix == ".log" or ".log." in p.name))


def _tail(path: Path, max_bytes: int = 2_000_000) -> str:
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        return f.read().decode("utf-8", "replace")


def build_zip(dest: Path, app=None) -> Path:
    """Write the diagnostics zip to `dest` (a file path). Separate from copy_diagnostics for tests."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "lippy": version_info(), "system": system_info(), "permissions": permission_info(),
        "model": model_info(app), "keys": key_info(),
        "features": {k: getattr(config, k, None) for k in
                     ("ORG", "DEMO_MODE", "AIRPODS_ENABLED", "STAGE_ENABLED", "JEV_ENABLED")},
    }
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("summary.json", json.dumps(summary, indent=2, default=str))
        z.writestr("settings.json", redact_text(json.dumps(settings_info(), indent=2, default=str)))
        for p in _log_files():
            try:
                z.writestr(f"logs/{p.name}", redact_text(_tail(p)))
            except OSError:
                pass
        if _recent:
            z.writestr("logs/this-run.log", redact_text("\n".join(_recent) + "\n"))
        z.writestr("README.txt", "Lippy diagnostics. Contains logs (dictated text and keys redacted), "
                                 "settings, permission status and version info. No video, no keys, "
                                 "no history.\n")
    return dest


def _out_dir() -> Path:
    for d in (Path.home() / "Desktop", Path.home() / "Downloads"):
        if d.is_dir() and os.access(d, os.W_OK):
            return d
    return Path(config.USER_DATA_DIR)


def _reveal(path: Path) -> None:
    try:
        from AppKit import NSWorkspace
        from Foundation import NSURL
        NSWorkspace.sharedWorkspace().activateFileViewerSelectingURLs_([NSURL.fileURLWithPath_(str(path))])
    except Exception:  # noqa: BLE001
        try:
            subprocess.Popen(["open", "-R", str(path)])
        except Exception:  # noqa: BLE001
            pass


def copy_diagnostics(app=None, reveal: bool = True) -> Optional[Path]:
    """Help > Copy Diagnostics: zip on the Desktop (else Downloads), shown in Finder. Returns the
    path, or None on failure (never raises)."""
    try:
        name = time.strftime("Lippy-diagnostics-%Y%m%d-%H%M%S.zip")
        path = build_zip(_out_dir() / name, app)
    except Exception as e:  # noqa: BLE001
        _write_err(f"[diagnostics] could not write diagnostics: {e!r}\n")
        return None
    if reveal:
        _reveal(path)
    return path


def issue_url(app=None, title: str = "", body_extra: str = "") -> str:
    v = version_info()
    s = system_info()
    perms = permission_info()
    body = (
        "**What happened?**\n\n\n**What did you expect?**\n\n\n**Steps to reproduce**\n1. \n\n"
        "---\n"
        f"- Lippy: {v.get('version') or 'dev'} (build {v.get('build') or '-'}, {v.get('commit') or '-'})\n"
        f"- macOS: {s['macos']} ({s['machine']})\n"
        f"- Permissions: " + ", ".join(f"{k}={'yes' if x else 'no' if x is False else '?'}"
                                       for k, x in perms.items() if k != "error") + "\n"
        "- Diagnostics: Lippy menu > Help > Copy Diagnostics, then drag the zip here.\n"
        + (f"\n{body_extra}\n" if body_extra else "")
    )
    q = urllib.parse.urlencode({"title": title or "", "body": body, "labels": "bug"})
    return f"{REPO_URL}/issues/new?{q}"


def report_problem(app=None) -> None:
    """Help > Report a Problem: open a pre-filled GitHub issue (never raises)."""
    url = issue_url(app)
    try:
        from AppKit import NSWorkspace
        from Foundation import NSURL
        NSWorkspace.sharedWorkspace().openURL_(NSURL.URLWithString_(url))
    except Exception:  # noqa: BLE001
        try:
            subprocess.Popen(["open", url])
        except Exception:  # noqa: BLE001
            pass


__all__ = ["install_crash_handlers", "install_log_tap", "copy_diagnostics", "report_problem",
           "build_zip", "redact_line", "redact_text", "issue_url", "repo_slug", "REPO_URL"]
