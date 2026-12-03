"""Personal memory: learn from the user's corrections so Lippy adapts to how they speak.

When the user edits a result in the pill ("arm" -> "GitHub") or picks an alternative, we store:
  1. word corrections   what the lip reading / Claude produced -> what they meant  ("arm" -> "GitHub")
  2. personal terms      words they had to type in (GitHub), added to Claude's vocabulary
  3. a full example      the lip-reading guesses -> the final text, appended to the calibration file
                         that cleanup.py already feeds to Claude as few-shot examples

cleanup.py adds prompt_block() to the system prompt, so Claude sees e.g.
  'arm' -> 'GitHub' (corrected 3 times)
and prefers GitHub next time the guesses look like "arm" in a fitting context. Nothing is replaced
blindly: "arm" can still be "arm" when the sentence is about arms.

Stored in ~/Library/Application Support/Lippy/memory.json (personal). Never raises.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

from lippy import config

MEMORY_FILE = config.USER_DATA_DIR / "memory.json"
MAX_SPAN_WORDS = 4            # ignore rewrites of longer stretches (that's a rephrase, not a word fix)
MAX_PROMPT_CORRECTIONS = 40   # most frequent / recent corrections shown to Claude
MAX_TERMS = 80

_lock = threading.Lock()
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'+#.\-]*")


def _path() -> Path:
    return Path(os.environ.get("LIPPY_MEMORY_FILE") or MEMORY_FILE)


def _empty() -> dict:
    return {"corrections": {}, "terms": {}, "updated": 0}


def load() -> dict:
    try:
        d = json.loads(_path().read_text())
        if isinstance(d, dict):
            d.setdefault("corrections", {})
            d.setdefault("terms", {})
            return d
    except Exception:  # noqa: BLE001
        pass
    return _empty()


def _save(d: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False))
    os.replace(tmp, p)


def _tokens(text: str) -> list[str]:
    # keep inner dots/apostrophes (node.js, don't) but drop sentence punctuation at the end
    return [w for w in (t.rstrip(".-'") for t in _WORD.findall(text or "")) if w]


def word_corrections(before: str, after: str) -> list[tuple[str, str]]:
    """Word-level spans that changed between two texts: [("arm", "GitHub"), ...].
    Case-insensitive alignment; only short replacements (not wholesale rewrites)."""
    a, b = _tokens(before), _tokens(after)
    la, lb = [w.lower() for w in a], [w.lower() for w in b]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=la, b=lb, autojunk=False).get_opcodes():
        if op != "replace":
            continue  # pure inserts/deletes are usually grammar, not mishearing
        src, dst = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if 0 < i2 - i1 <= MAX_SPAN_WORDS and 0 < j2 - j1 <= MAX_SPAN_WORDS and src.lower() != dst.lower():
            out.append((src, dst))
    return out


def learn(shown: str, final: str, hyps: Optional[list] = None, source: str = "edit") -> list[tuple[str, str]]:
    """Record that the user turned `shown` into `final`. Returns the word corrections learned."""
    shown, final = (shown or "").strip(), (final or "").strip()
    if not final or shown == final:
        return []
    pairs = word_corrections(shown, final)
    # The raw lip reading often holds the real confusion ("arm" in the guesses, Claude passed it on).
    try:
        with _lock:
            d = load()
            now = time.time()
            for src, dst in pairs:
                key = src.lower()
                c = d["corrections"].get(key) or {"to": dst, "count": 0}
                if c["to"].lower() != dst.lower():
                    c = {"to": dst, "count": 0}       # the newest meaning wins
                c["count"] += 1
                c["to"] = dst
                c["last"] = now
                d["corrections"][key] = c
                for w in _tokens(dst):
                    if w.lower() not in {x.lower() for x in _tokens(src)} and (w[0].isupper() or len(w) > 3):
                        t = d["terms"].get(w) or {"count": 0}
                        t["count"] += 1
                        t["last"] = now
                        d["terms"][w] = t
            d["updated"] = now
            _trim(d)
            _save(d)
        if hyps:
            _append_example(hyps, final, source)
    except Exception:  # noqa: BLE001
        return []
    return pairs


def _trim(d: dict) -> None:
    def keep(items: dict, n: int) -> dict:
        ranked = sorted(items.items(), key=lambda kv: (kv[1].get("count", 0), kv[1].get("last", 0)), reverse=True)
        return dict(ranked[:n])
    d["corrections"] = keep(d["corrections"], MAX_PROMPT_CORRECTIONS * 3)
    d["terms"] = keep(d["terms"], MAX_TERMS * 2)


def _append_example(hyps: list, truth: str, source: str) -> None:
    texts = [h.text if hasattr(h, "text") else str(h[0] if isinstance(h, (list, tuple)) else h) for h in hyps[:10]]
    line = json.dumps({"hyps": texts, "truth": truth, "source": source, "t": time.time()}, ensure_ascii=False)
    path = Path(config.CALIBRATION_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(line + "\n")


def terms() -> list[str]:
    d = load()
    ranked = sorted(d["terms"].items(), key=lambda kv: (kv[1].get("count", 0), kv[1].get("last", 0)), reverse=True)
    return [w for w, _ in ranked[:MAX_TERMS]]


def prompt_block() -> str:
    """Text for Claude's system prompt; "" when nothing has been learned."""
    d = load()
    if not d["corrections"]:
        return ""
    ranked = sorted(d["corrections"].items(),
                    key=lambda kv: (kv[1].get("count", 0), kv[1].get("last", 0)), reverse=True)
    lines = [f"- \"{src}\" -> \"{c['to']}\"" + (f" (corrected {c['count']} times)" if c["count"] > 1 else "")
             for src, c in ranked[:MAX_PROMPT_CORRECTIONS]]
    return ("This speaker's own past corrections (what Lippy produced -> what they meant). When the "
            "guesses contain the left side, or something that looks like it on the lips, and the "
            "right side fits the sentence, prefer the right side. They are strong hints about how "
            "this person speaks, not blind replacements.\n" + "\n".join(lines))


def stats() -> dict:
    d = load()
    return {"corrections": len(d["corrections"]), "terms": len(d["terms"])}


def forget() -> None:
    """Wipe learned corrections and terms (the calibration examples file is left alone)."""
    with _lock:
        try:
            _save(_empty())
        except Exception:  # noqa: BLE001
            pass


def corrections() -> list[tuple[str, str, int]]:
    """Learned word corrections as (heard, meant, times), most used first (Settings > Vocabulary)."""
    d = load()
    ranked = sorted(d["corrections"].items(),
                    key=lambda kv: (kv[1].get("count", 0), kv[1].get("last", 0)), reverse=True)
    return [(src, str(c.get("to", "")), int(c.get("count", 1))) for src, c in ranked]


def forget_correction(src: str) -> None:
    """Forget one learned correction (keyed by what Lippy produced)."""
    with _lock:
        try:
            d = load()
            if d["corrections"].pop(src, None) is not None:
                _save(d)
        except Exception:  # noqa: BLE001
            pass
