"""Home window numbers from the transcription history (lippy/history.py). Pure: pass the items
(and `now`) in; no I/O. Definitions are in docs/HOME_API.md ("Stats definitions").

    from lippy import history, stats
    stats.summary(history.all_items())
"""
from __future__ import annotations

import datetime as _dt
import time
from typing import Iterable, Optional

COUNTED = ("pasted", "copied")      # what counts as a dictation that went somewhere
TYPING_WPM = 40.0
ASSUMED_S_PER_WORD = 1.0 / 3.0      # entries without a mouthing time: 1 s per 3 words
FTR_DAYS = 30
FTR_MIN = 10
DAYS = 7


def _words(it: dict) -> int:
    w = it.get("words")
    if isinstance(w, (int, float)) and not isinstance(w, bool):
        return int(w)
    return len(str(it.get("text") or "").split())


def _dur(it: dict) -> Optional[float]:
    d = it.get("duration_s")
    try:
        d = float(d) if d is not None else None
    except (TypeError, ValueError):
        return None
    return d if d and d > 0 else None


def _day(t: float) -> _dt.date:
    return _dt.datetime.fromtimestamp(float(t)).date()      # local calendar day


def streak(items: Iterable[dict], now: Optional[float] = None) -> int:
    """Consecutive local days, ending today (or yesterday), with at least one pasted dictation."""
    days = {_day(it.get("t") or 0) for it in items if it.get("status") == "pasted"}
    d = _day(now if now is not None else time.time())
    if d not in days:
        d -= _dt.timedelta(days=1)
    n = 0
    while d in days:
        n += 1
        d -= _dt.timedelta(days=1)
    return n


def time_saved_min(items: Iterable[dict]) -> float:
    words = 0
    mouthing_s = 0.0
    for it in items:
        if it.get("status") not in COUNTED:
            continue
        w = _words(it)
        words += w
        d = _dur(it)
        mouthing_s += d if d is not None else w * ASSUMED_S_PER_WORD
    return round(max(0.0, words / TYPING_WPM - mouthing_s / 60.0), 1)


def first_time_right(items: Iterable[dict], now: Optional[float] = None) -> Optional[float]:
    """Pasted without edits / (pasted unedited + edited + discarded), last 30 days; None under 10."""
    now = now if now is not None else time.time()
    since = now - FTR_DAYS * 86400
    good = bad = 0
    for it in items:
        if float(it.get("t") or 0) < since:
            continue
        st = it.get("status")
        if st in COUNTED:
            if it.get("edited"):
                bad += 1
            else:
                good += 1
        elif st == "discarded":
            bad += 1
    n = good + bad
    return None if n < FTR_MIN else round(good / n, 3)


def avg_wpm(items: Iterable[dict]) -> Optional[float]:
    words, secs = 0, 0.0
    for it in items:
        d = _dur(it)
        if it.get("status") == "pasted" and d is not None:
            words += _words(it)
            secs += d
    return round(words / secs * 60.0, 1) if secs > 0 else None


def last_days(items: Iterable[dict], now: Optional[float] = None, days: int = DAYS) -> list[dict]:
    """[{date "YYYY-MM-DD", words, dictations}] oldest first, ending today, zero-filled."""
    today = _day(now if now is not None else time.time())
    span = [today - _dt.timedelta(days=i) for i in range(days - 1, -1, -1)]
    acc = {d: [0, 0] for d in span}
    for it in items:
        if it.get("status") not in COUNTED:
            continue
        d = _day(it.get("t") or 0)
        if d in acc:
            acc[d][0] += _words(it)
            acc[d][1] += 1
    return [{"date": d.isoformat(), "words": acc[d][0], "dictations": acc[d][1]} for d in span]


def summary(items: Iterable[dict], now: Optional[float] = None) -> dict:
    items = list(items)
    now = now if now is not None else time.time()
    today = _day(now)
    counted = [it for it in items if it.get("status") in COUNTED]
    todays = [it for it in counted if _day(it.get("t") or 0) == today]
    return {
        "total_words": sum(_words(it) for it in counted),
        "total_dictations": len(counted),
        "words_today": sum(_words(it) for it in todays),
        "dictations_today": len(todays),
        "streak_days": streak(items, now),
        "time_saved_min": time_saved_min(items),
        "first_time_right": first_time_right(items, now),
        "avg_wpm": avg_wpm(items),
        "last_7_days": last_days(items, now),
    }
