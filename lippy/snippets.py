"""Snippets: mouth a short trigger ("my standup"), Lippy pastes the full saved text.

Stored in <USER_DATA_DIR>/snippets.yaml as a list of {id, trigger, text}, written atomically.
Reads never raise: a missing or corrupt file counts as no snippets.

How a snippet is used:
  - as_phrases() feeds snap.load_phrases() (after the user's own phrases), so each trigger is a
    known phrase with id "snippet:<id>": it gets lip-shape snapping and is listed in Claude's
    known-phrase block. Only the short trigger ever goes in the prompt, never the body.
  - fusion.decide() expands a result whose matched_phrase is "snippet:<id>" into the body
    (expand()), keeping the lip guess in raw_best and the trigger in notes.

    from lippy import snippets
    snippets.save(None, "sign off", "Thanks,\\nSam")   # -> {"id": "3f9a1c2e", "trigger": ..., "text": ...}
    snippets.list_snippets()
    snippets.delete("3f9a1c2e")
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path

import yaml

from lippy import config

PREFIX = "snippet:"          # phrase-id prefix in the known-phrase set
MAX_TRIGGER_WORDS = 8
MAX_TEXT_CHARS = 5000

_lock = threading.Lock()
_cache: tuple | None = None  # (stamp, items) - re-read only when mtime/size changes


def path() -> Path:
    return Path(config.USER_DATA_DIR) / "snippets.yaml"


def _stamp(p: Path) -> tuple:
    try:
        st = p.stat()
        return (str(p), st.st_mtime_ns, st.st_size)
    except OSError:
        return (str(p), None, None)


def _read() -> list[dict]:
    """All valid snippets on disk (bad entries skipped). Never raises."""
    global _cache
    p = path()
    stamp = _stamp(p)
    with _lock:
        if _cache is not None and _cache[0] == stamp:
            return [dict(s) for s in _cache[1]]
    items: list[dict] = []
    try:
        if p.exists():
            data = yaml.safe_load(p.read_text()) or []
            if isinstance(data, list):
                seen = set()
                for s in data:
                    if not isinstance(s, dict):
                        continue
                    sid, trig, text = (str(s.get(k) or "").strip() for k in ("id", "trigger", "text"))
                    text = str(s.get("text") or "")   # keep the body's own whitespace
                    if sid and trig and text.strip() and sid not in seen:
                        seen.add(sid)
                        items.append({"id": sid, "trigger": trig, "text": text})
    except Exception as e:  # noqa: BLE001  (a broken file must not break dictation)
        print(f"[lippy] snippets: could not read {p}: {e!r}", file=sys.stderr)
        items = []
    with _lock:
        _cache = (stamp, items)
    return [dict(s) for s in items]


def _write(items: list[dict]) -> None:
    global _cache
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump([{"id": s["id"], "trigger": s["trigger"], "text": s["text"]} for s in items],
                          allow_unicode=True, sort_keys=False)
    fd, tmp = tempfile.mkstemp(prefix=".snippets-", suffix=".yaml", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(body)
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    with _lock:
        _cache = None
    _publish()


def _publish() -> None:
    try:
        from lippy import bus
        bus.publish("snippets", items=list_snippets())
    except Exception:  # noqa: BLE001
        pass


def _norm(trigger: str) -> str:
    from lippy.snap import normalize
    return normalize(trigger)


def list_snippets() -> list[dict]:
    """[{id, trigger, text}] in saved order."""
    return _read()


def save(id: str | None, trigger: str, text: str) -> dict:  # noqa: A002  (bridge param name)
    """Create (id None / unknown) or update a snippet. Raises ValueError on invalid input."""
    trigger = " ".join(str(trigger or "").split())
    text = str(text or "")
    words = len(trigger.split())
    if not 1 <= words <= MAX_TRIGGER_WORDS or not _norm(trigger):
        raise ValueError(f"trigger must be 1 to {MAX_TRIGGER_WORDS} words")
    if not text.strip():
        raise ValueError("text must not be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"text must be at most {MAX_TEXT_CHARS} characters")
    items = _read()
    id = (str(id).strip() if id else "") or None
    key = _norm(trigger)
    for s in items:
        if s["id"] != id and _norm(s["trigger"]) == key:
            raise ValueError(f'another snippet already uses the trigger "{s["trigger"]}"')
    for s in items:
        if s["id"] == id:
            s.update(trigger=trigger, text=text)
            snip = s
            break
    else:
        ids = {s["id"] for s in items}
        new_id = uuid.uuid4().hex[:8]
        while new_id in ids:
            new_id = uuid.uuid4().hex[:8]
        snip = {"id": id or new_id, "trigger": trigger, "text": text}
        items.append(snip)
    _write(items)
    return dict(snip)


def delete(id: str) -> bool:  # noqa: A002
    """True if a snippet with this id existed and was removed."""
    items = _read()
    keep = [s for s in items if s["id"] != id]
    if len(keep) == len(items):
        return False
    _write(keep)
    return True


def as_phrases() -> dict[str, str]:
    """Known-phrase entries: "snippet:<id>" -> trigger text."""
    return {PREFIX + s["id"]: s["trigger"] for s in _read()}


def is_snippet(phrase_id: str | None) -> bool:
    return bool(phrase_id) and str(phrase_id).startswith(PREFIX)


def _get(phrase_id: str | None) -> dict | None:
    if not is_snippet(phrase_id):
        return None
    sid = str(phrase_id)[len(PREFIX):]
    return next((s for s in _read() if s["id"] == sid), None)


def expand(phrase_id: str | None) -> str | None:
    """The saved body for a "snippet:<id>" phrase id, or None (not a snippet / deleted)."""
    s = _get(phrase_id)
    return s["text"] if s else None


def trigger_for(phrase_id: str | None) -> str | None:
    s = _get(phrase_id)
    return s["trigger"] if s else None
