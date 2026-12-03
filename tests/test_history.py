import time

from lippy import history


def test_add_recent_newest_first_and_skips_empty():
    history.add("first", "pasted", app="Terminal")
    history.add("", "discarded")
    history.add("second", "discarded", app="Slack")
    r = history.recent()
    assert [h["text"] for h in r] == ["second", "first"]
    assert r[0]["status"] == "discarded" and r[0]["app"] == "Slack"


def test_recent_limit_and_clear():
    for i in range(30):
        history.add(f"t{i}", "pasted")
    assert len(history.recent(20)) == 20 and history.recent(1)[0]["text"] == "t29"
    history.clear()
    assert history.recent() == []


def test_ago():
    now = time.time()
    assert history.ago(now - 5, now) == "just now"
    assert history.ago(now - 125, now) == "2 min ago"
    assert history.ago(now - 7300, now) == "2 h ago"


def _write_lines(lines):
    import os
    from pathlib import Path
    Path(os.environ["LIPPY_HISTORY_FILE"]).write_text("".join(ln + "\n" for ln in lines))


def test_add_new_fields_and_return_value():
    item = history.add("hello there world", "pasted", app="Slack", duration_s=1.234, edited=True)
    assert len(item["id"]) == 32 and item["words"] == 3
    assert item["duration_s"] == 1.23 and item["edited"] is True
    got = history.get(item["id"])
    assert got["text"] == "hello there world" and got["app"] == "Slack"
    assert history.add("   ", "pasted") is None
    assert history.add("x", "pasted", duration_s=0)["duration_s"] is None


def test_old_format_lines_still_load():
    import json
    _write_lines([json.dumps({"t": 100.0, "text": "old one two", "status": "pasted", "app": "Mail",
                              "raw": "old won"}),
                  "not json",
                  json.dumps({"t": 101.0, "text": "", "status": "pasted"}),
                  json.dumps({"t": 102.0, "text": "old two", "status": "discarded"})])
    items = history.recent()
    assert [d["text"] for d in items] == ["old two", "old one two"]
    old = items[1]
    assert old["words"] == 3 and old["duration_s"] is None and old["edited"] is False and old["id"]
    # ids of old lines are stable across reads, so the page can delete them
    assert history.recent()[1]["id"] == old["id"]
    assert history.get(old["id"])["raw"] == "old won"
    assert len(history.all_items()) == 2 and history.all_items()[0]["text"] == "old one two"


def test_delete_and_clear():
    a = history.add("alpha", "pasted")
    b = history.add("beta", "discarded")
    assert history.delete(a["id"]) is True
    assert history.delete(a["id"]) is False and history.delete("") is False
    assert [d["text"] for d in history.recent()] == ["beta"]
    assert history.get(b["id"]) is not None
    history.clear()
    assert history.recent() == [] and history.get(b["id"]) is None
    assert history.delete(b["id"]) is False


def test_query_filters_and_paging():
    import json
    _write_lines([json.dumps({"t": float(i), "text": f"note {i}" + (" GitHub" if i % 2 else ""),
                              "status": "pasted" if i % 3 else "discarded",
                              "app": "Slack" if i < 5 else "Mail", "raw": "rawword" if i == 7 else ""})
                  for i in range(10)])
    assert [d["t"] for d in history.query(limit=3)] == [9.0, 8.0, 7.0]
    assert [d["t"] for d in history.query(limit=3, before=7.0)] == [6.0, 5.0, 4.0]
    assert all("GitHub" in d["text"] for d in history.query(query="github"))
    assert [d["t"] for d in history.query(query="rawword")] == [7.0]
    assert {d["app"] for d in history.query(app="slack")} == {"Slack"}
    assert {d["status"] for d in history.query(status="discarded")} == {"discarded"}
    assert [d["t"] for d in history.query(query="github", app="Mail", status="pasted")] == [7.0, 5.0]
    assert history.query(limit=0) == []
