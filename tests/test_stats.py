import datetime as dt
import time

from lippy import stats


def _t(days_ago: int, hour: int = 12, now=None) -> float:
    base = dt.datetime.fromtimestamp(now or time.time()).replace(hour=hour, minute=0, second=0,
                                                                 microsecond=0)
    return (base - dt.timedelta(days=days_ago)).timestamp()


NOW = dt.datetime(2026, 11, 27, 15, 0).timestamp()


def it(days_ago=0, status="pasted", text="one two three", dur=None, edited=False, hour=12):
    d = {"t": _t(days_ago, hour, NOW), "text": text, "status": status, "edited": edited}
    if dur is not None:
        d["duration_s"] = dur
    return d


def test_streak_across_days():
    assert stats.streak([], NOW) == 0
    assert stats.streak([it(0), it(1), it(2), it(4)], NOW) == 3
    # nothing today yet: the streak up to yesterday still counts
    assert stats.streak([it(1), it(2)], NOW) == 2
    # a two-day gap breaks it
    assert stats.streak([it(2), it(3)], NOW) == 0
    # only pasted dictations count
    assert stats.streak([it(0, status="discarded"), it(1, status="copied")], NOW) == 0
    # early morning and late evening are the same local day
    assert stats.streak([it(0, hour=0), it(0, hour=23), it(1, hour=1)], NOW) == 2


def test_time_saved():
    # 80 words typed = 2 min; mouthed in 30 s -> 1.5 min saved
    words80 = " ".join(["w"] * 80)
    assert stats.time_saved_min([it(text=words80, dur=30.0)]) == 1.5
    # no duration: assume 1 s per 3 words -> 2 - 80/3/60 = 1.556
    assert stats.time_saved_min([it(text=words80)]) == 1.6
    # discarded doesn't count; slower than typing floors at 0
    assert stats.time_saved_min([it(text=words80, status="discarded")]) == 0.0
    assert stats.time_saved_min([it(text="hi", dur=60.0)]) == 0.0


def test_first_time_right_null_under_ten():
    assert stats.first_time_right([it() for _ in range(9)], NOW) is None
    items = [it() for _ in range(7)] + [it(edited=True), it(status="discarded"), it(status="discarded")]
    assert stats.first_time_right(items, NOW) == 0.7
    # entries older than 30 days and failed / timed out ones are left out
    old = [it(days_ago=40) for _ in range(20)] + [it(status="failed"), it(status="timed out")]
    assert stats.first_time_right(items + old, NOW) == 0.7
    assert stats.first_time_right(old, NOW) is None


def test_avg_wpm():
    assert stats.avg_wpm([it(), it(status="copied", dur=1.0)]) is None
    words60 = " ".join(["w"] * 60)
    assert stats.avg_wpm([it(text=words60, dur=30.0), it(text=words60, dur=30.0)]) == 120.0
    assert stats.avg_wpm([it(text=words60, dur=30.0), it(text=words60)]) == 120.0


def test_last_7_days_zero_filled_and_summary():
    items = [it(0), it(0, text="a b"), it(3, status="copied"), it(6), it(7), it(1, status="failed")]
    days = stats.last_days(items, NOW)
    assert [d["date"] for d in days] == [f"2026-11-{n}" for n in range(21, 28)]
    assert [d["dictations"] for d in days] == [1, 0, 0, 1, 0, 0, 2]
    assert days[-1]["words"] == 5 and days[1]["words"] == 0
    s = stats.summary(items, NOW)
    assert s["total_dictations"] == 5 and s["total_words"] == 14
    assert s["dictations_today"] == 2 and s["words_today"] == 5
    assert s["streak_days"] == 1 and s["first_time_right"] is None and s["avg_wpm"] is None
    assert set(s) == {"total_words", "total_dictations", "words_today", "dictations_today",
                      "streak_days", "time_saved_min", "first_time_right", "avg_wpm", "last_7_days"}


def test_words_field_wins_over_text():
    assert stats.summary([{**it(), "words": 10}], NOW)["total_words"] == 10
