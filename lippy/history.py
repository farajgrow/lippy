"""Transcription history: every result Lippy produced, including the ones that never got pasted
(discarded, timed out, failed), so nothing the user mouthed is lost.

Stored in ~/Library/Application Support/Lippy/history.jsonl (personal), one JSON object per line, newest last:

    {"id", "t", "text", "status", "app", "raw", "words", "duration_s", "edited"}

Lines written before the Home window (no id / words / duration_s / edited) still load: they get a
stable id derived from the line itself, words counted from the text, duration_s null, edited false.
Never raises.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from lippy import config

HISTORY_FILE = config.USER_DATA_DIR / "history.jsonl"
KEEP = 10000                   # lines kept on disk (the Home window's stats read them all)
STATUSES = ("pasted", "discarded", "timed out", "failed", "copied")
_lock = threading.RLock()


def _path() -> Path:
    return Path(os.environ.get("LIPPY_HISTORY_FILE") or HISTORY_FILE)


def word_count(text: str) -> int:
    return len((text or "").split())


def add(text: str, status: str, app: str = "", raw: str = "", duration_s: Optional[float] = None,
        edited: bool = False) -> Optional[dict]:
    """status: "pasted" | "discarded" | "timed out" | "failed" | "copied".
    duration_s: how long the user mouthed it (None when unknown). edited: the user changed the
    text (or picked another option) before it went out. Returns the stored item, or None."""
    text = (text or "").strip()
    if not text:
        return None
    dur = None
    try:
        if duration_s is not None and float(duration_s) > 0:
            dur = round(float(duration_s), 2)
    except (TypeError, ValueError):
        dur = None
    rec = {"id": uuid.uuid4().hex, "t": time.time(), "text": text, "status": status,
           "app": app or "", "raw": raw or "", "words": word_count(text), "duration_s": dur,
           "edited": bool(edited)}
    try:
        with _lock:
            p = _path()
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            _trim(p)
    except Exception:  # noqa: BLE001
        return None
    return rec


def _trim(p: Path) -> None:
    try:
        lines = p.read_text().splitlines()
        if len(lines) > KEEP * 1.2:
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text("\n".join(lines[-KEEP:]) + "\n")
            os.replace(tmp, p)
    except Exception:  # noqa: BLE001
        pass


def _normalize(d: dict, line: str) -> Optional[dict]:
    """A stored line -> a full item (old lines get the new fields). None if unusable."""
    if not isinstance(d, dict) or not d.get("text"):
        return None
    out = dict(d)
    text = str(out.get("text") or "")
    out["text"] = text
    out["id"] = str(out.get("id") or ("l" + hashlib.sha1(line.encode("utf-8", "replace")).hexdigest()[:23]))
    try:
        out["t"] = float(out.get("t") or 0.0)
    except (TypeError, ValueError):
        out["t"] = 0.0
    out["status"] = str(out.get("status") or "pasted")
    out["app"] = str(out.get("app") or "")
    out["raw"] = str(out.get("raw") or "")
    try:
        out["words"] = int(out["words"]) if out.get("words") is not None else word_count(text)
    except (TypeError, ValueError):
        out["words"] = word_count(text)
    try:
        dur = out.get("duration_s")
        out["duration_s"] = float(dur) if dur is not None and float(dur) > 0 else None
    except (TypeError, ValueError):
        out["duration_s"] = None
    out["edited"] = bool(out.get("edited", False))
    return out


def _lines() -> list[str]:
    try:
        return _path().read_text().splitlines()
    except Exception:  # noqa: BLE001
        return []


def _parse(line: str) -> Optional[dict]:
    try:
        return _normalize(json.loads(line), line)
    except Exception:  # noqa: BLE001
        return None


def all_items() -> list[dict]:
    """Every stored item, oldest first."""
    out = []
    for line in _lines():
        d = _parse(line)
        if d is not None:
            out.append(d)
    return out


def recent(n: int = 20) -> list[dict]:
    """Newest first."""
    out = []
    for line in reversed(_lines()):
        d = _parse(line)
        if d is not None:
            out.append(d)
        if len(out) >= n:
            break
    return out


def query(query: Optional[str] = None, app: Optional[str] = None, status: Optional[str] = None,
          limit: int = 100, before: Optional[float] = None) -> list[dict]:
    """Newest first, at most `limit` items. query: case-insensitive substring of the text (or the
    raw lip reading); app: exact app name (case-insensitive); status: exact; before: t < before."""
    q = (query or "").strip().lower()
    a = (app or "").strip().lower()
    st = (status or "").strip()
    limit = max(0, int(limit))
    out: list[dict] = []
    if limit == 0:
        return out
    for line in reversed(_lines()):
        d = _parse(line)
        if d is None:
            continue
        if before is not None and d["t"] >= float(before):
            continue
        if st and d["status"] != st:
            continue
        if a and d["app"].lower() != a:
            continue
        if q and q not in d["text"].lower() and q not in d["raw"].lower():
            continue
        out.append(d)
        if len(out) >= limit:
            break
    return out


def get(item_id: str) -> Optional[dict]:
    if not item_id:
        return None
    for line in reversed(_lines()):
        d = _parse(line)
        if d is not None and d["id"] == item_id:
            return d
    return None


def delete(item_id: str) -> bool:
    """Remove one entry. True if it was there."""
    if not item_id:
        return False
    with _lock:
        lines = _lines()
        keep, found = [], False
        for line in lines:
            d = _parse(line)
            if not found and d is not None and d["id"] == item_id:
                found = True
                continue
            keep.append(line)
        if not found:
            return False
        try:
            p = _path()
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text("".join(ln + "\n" for ln in keep))
            os.replace(tmp, p)
        except Exception:  # noqa: BLE001
            return False
    return True


def ago(t: float, now: float | None = None) -> str:
    s = max(0, int((now or time.time()) - t))
    if s < 60:
        return "just now"
    if s < 3600:
        return f"{s // 60} min ago"
    if s < 86400:
        return f"{s // 3600} h ago"
    return f"{s // 86400} d ago"


def clear() -> None:
    with _lock:
        try:
            _path().unlink()
        except Exception:  # noqa: BLE001
            pass
