"""Learning from use (lippy/learn.py): save / skip rules, weights, cap, undo, split, auto-tune."""
import json
import threading
import time
import types

import numpy as np
import pytest

from lippy import adapter, config, learn, settings
from lippy.adapter import Sample
from lippy.types import CleanResult


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USER_DATA_DIR", tmp_path)
    settings._reset_for_tests()
    yield tmp_path
    settings._reset_for_tests()


def mouth(v=0):
    return np.full((96, 96), v, np.uint8)


def clip(n=50, face=1.0, dur=None):
    k = int(round(n * face))
    mouths = [mouth(i % 200) for i in range(k)] + [None] * (n - k)
    return learn.Clip(mouths, duration_s=dur if dur is not None else n / config.FPS)


def res(**kw):
    d = dict(text="x", confidence=0.9, source="claude", matched_phrase=None)
    d.update(kw)
    return CleanResult(**d)


# ------------------------------------------------------------------ save / skip rules
def test_defaults_and_disclosure():
    assert settings.DEFAULTS["learn_from_use"] is True and learn.enabled() is True
    t = learn.disclosure_text()
    assert "this Mac only" in t and "paste" in t and "Settings" in t
    assert "this Mac only" in learn.SETTING_TITLE


@pytest.mark.parametrize("text, ok", [
    ("Run the tests again.", "run the tests again"),
    ("Hi", None),                               # < 2 words
    ("fix issue 404 now", None),                # digits: spoken as words, label can't match
    ("rename user_id please", None),            # code-like
    ("open src/app.py now", None),
    ("call getUserName here", None),
    ("Don't merge it yet!", "don't merge it yet"),
])
def test_label_from_text(text, ok):
    assert learn.label_from_text(text) == ok


def test_skip_reasons():
    good = clip()
    assert learn.skip_reason("run the tests", good, "nod", res()) is None
    assert learn.skip_reason("run the tests", good, "nod", is_on=False) == "off"
    assert learn.skip_reason("run the tests", good, "discarded") is not None
    assert learn.skip_reason("run the tests", good, "nod", secure=True) == "secure field"
    assert learn.skip_reason("run the tests", good, "nod", res(source="airpods")) == "airpods"
    assert learn.skip_reason("run the tests", None, "nod") == "no clip"
    assert learn.skip_reason("run the tests", clip(n=8), "nod") == "too short"
    assert learn.skip_reason("run the tests", clip(n=40, dur=31.0), "nod") == "too long"
    assert learn.skip_reason("run the tests", clip(n=800), "nod") == "too long"
    assert learn.skip_reason("run the tests", clip(face=0.5), "nod") == "no face"
    assert learn.skip_reason("ok", good, "nod") == "label"


def test_snippet_is_skipped(monkeypatch):
    from lippy import snippets
    monkeypatch.setattr(snippets, "is_snippet", lambda pid: pid.startswith("snippet:"))
    assert learn.skip_reason("my standup notes here", clip(), "auto",
                             res(matched_phrase="snippet:standup")) == "snippet"


def test_record_paste_weights_and_layout(data_dir):
    for src in ("edit", "pick", "auto", "nod"):
        p = learn.record_paste("Run the tests again.", clip(), src, res(), history_id=f"h-{src}",
                               secure_check=lambda b: False)
        assert p is not None and p.parent == data_dir / "learn" / "clips"
    got = {m["source"]: m for _, m in learn._entries()}
    assert {k: v["weight"] for k, v in got.items()} == {"edit": 1.0, "pick": 1.0, "auto": 0.6, "nod": 0.6}
    meta = got["edit"]
    assert meta["text"] == "run the tests again" and meta["consent_version"] == "local-only"
    assert meta["history_id"] == "h-edit" and meta["frames"] == 50
    with np.load(next((data_dir / "learn" / "clips").glob("*.npz"))) as z:
        assert z["mouths"].shape == (50, 96, 96) and z["mouths"].dtype == np.uint8
        assert z["face_mask"].all()
    samples = learn.load_learned()
    assert sorted(s.weight for s in samples) == [0.6, 0.6, 1.0, 1.0]
    assert all(s.id.startswith("learn/") for s in samples)


def test_record_paste_never_saves_secure_or_when_off(data_dir):
    assert learn.record_paste("run the tests", clip(), "nod", secure_check=lambda b: True) is None
    settings.set("learn_from_use", False)
    assert learn.record_paste("run the tests", clip(), "nod", secure_check=lambda b: False) is None
    assert learn.usage()["count"] == 0


def test_secure_check_fails_closed(monkeypatch):
    from lippy import screen_context as sc
    assert learn.focused_is_secure(next(iter(sc.PASSWORD_MANAGERS))) is True
    monkeypatch.setattr(sc, "_ax", lambda: (_ for _ in ()).throw(RuntimeError("no AX")))
    assert learn.focused_is_secure("com.apple.Terminal") is True


# ------------------------------------------------------------------ cap, undo, delete
def test_cap_evicts_oldest_medium_first(data_dir):
    t0 = 1_000_000.0
    srcs = ["edit", "nod", "nod", "pick", "auto", "edit"]
    for i, src in enumerate(srcs):
        learn.save("run the tests again", clip(), src, now=t0 + i)
    assert learn.evict(max_samples=3) == 3
    left = [m["source"] for _, m in learn._entries()]
    assert left == ["edit", "pick", "edit"]          # all three medium ones went first
    assert learn.evict(max_samples=2) == 1
    assert [m["source"] for _, m in learn._entries()] == ["pick", "edit"]   # then the oldest high


def test_save_applies_the_cap(data_dir, monkeypatch):
    monkeypatch.setattr(learn, "MAX_SAMPLES", 2)
    for i in range(4):
        learn.save("run the tests again", clip(), "nod", now=1000.0 + i)
    assert learn.usage()["count"] == 2


def test_forget_history_recent_and_delete_all(data_dir):
    learn.save("run the tests again", clip(), "nod", history_id="a", now=time.time() - 100)
    learn.save("open a pull request", clip(), "edit", history_id="b", now=time.time() - 50)
    learn.save("push the branch now", clip(), "nod", history_id="", now=time.time())
    assert learn.forget_history("a") == 1 and learn.forget_history("nope") == 0
    assert learn.forget_recent(within_s=30) is True          # the newest, made just now
    assert learn.forget_recent(within_s=30) is False         # the next one is 50 s old
    assert learn.forget_all_history() == 1
    assert learn.usage()["count"] == 0
    learn.save("run the tests again", clip(), "nod")
    (learn.practice_dir() / "spk-00000000" / "clips").mkdir(parents=True)
    learn.log_run(RuntimeError("x"))
    u = learn.usage()
    assert u["count"] == 1 and u["bytes"] > 0
    learn.delete_all()
    assert learn.usage()["count"] == 0 and not learn.practice_dir().exists() and learn.runs() == []


def test_history_delete_drops_the_clip(data_dir, monkeypatch, tmp_path):
    from lippy import history, home_api
    monkeypatch.setenv("LIPPY_HISTORY_FILE", str(tmp_path / "h.jsonl"))
    item = history.add("run the tests again", "pasted")
    learn.save("run the tests again", clip(), "nod", history_id=item["id"])
    api = home_api.HomeAPI(app=types.SimpleNamespace())
    _, err = api.call("history.delete", {"id": item["id"]})
    assert err is None and learn.usage()["count"] == 0


# ---------------------------------------------------------------------------- split
def S(sid, text, created=0.0, weight=1.0):
    return Sample(sid, text, np.zeros((10, 96, 96), np.uint8), meta={"created": created}, weight=weight)


def sentences(n, prefix="p"):
    words = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike".split()
    return [f"{words[i % 13]} {words[(i // 13) % 13]} {prefix} sentence" for i in range(n)]


def test_split_never_overlaps_and_groups_sentences():
    prompted = [S(f"c/{i}_{t}", txt) for i, txt in enumerate(sentences(40)) for t in range(3)]
    learned = [S(f"learn/{i}", txt, created=1000 + i, weight=0.6 if i % 2 else 1.0)
               for i, txt in enumerate(sentences(60, "l"))]
    learned.append(S("learn/dup", sentences(40)[0], created=5000))   # a prompted sentence dictated
    train, hold, info = learn.split(prompted, learned)
    key = adapter.sentence_key
    assert {key(s.text) for s in train}.isdisjoint({key(s.text) for s in hold})
    assert {s.id for s in train}.isdisjoint({s.id for s in hold})
    assert info["n_holdout"] == len({key(s.text) for s in hold})
    assert info["n_holdout_learned"] >= 2 and info["n_holdout_prompted"] >= 1
    newest = sorted(learned, key=lambda s: -s.meta["created"])[0]
    assert newest in hold                                      # recent dictations are held out
    held = {key(s.text) for s in hold}
    assert key(sentences(40)[0]) not in held or "learn/dup" in {s.id for s in hold}
    assert all(key(o.text) not in held for o in train)         # no take of a held sentence trains


def test_prompted_holdout_is_stable_as_clips_are_added():
    base = [S(f"c/{i}", t) for i, t in enumerate(sentences(60))]
    _, h1, _ = learn.split(base, [])
    _, h2, _ = learn.split(base + [S(f"c/x{i}", t) for i, t in enumerate(sentences(30, "q"))], [])
    held1 = {adapter.sentence_key(s.text) for s in h1}
    held2 = {adapter.sentence_key(s.text) for s in h2}
    assert held1 and held1 <= held2           # nothing held out before is ever trained on later


def test_split_tops_up_to_minimum_and_caps_training():
    prompted = [S(f"c/{i}", t) for i, t in enumerate(sentences(12))]
    train, hold, info = learn.split(prompted, [], frac=0.0)
    assert info["n_holdout"] == learn.HOLDOUT_MIN and len(train) == 10
    learned = [S(f"learn/{i}", t, created=i, weight=1.0 if i < 5 else 0.6)
               for i, t in enumerate(sentences(40, "l"))]
    train, hold, _ = learn.split(prompted, learned, train_max=15)
    assert len(train) <= 15
    kept_learned = [s for s in train if s.id.startswith("learn/")]
    assert all(s.weight == 1.0 for s in kept_learned[:5])     # best labels kept first


def test_epochs_for():
    assert learn.epochs_for(30) == 8 and learn.epochs_for(400) == 4 and learn.epochs_for(5000) == 2


# ------------------------------------------------------------------- run log / status
def result(improved, base, new, prev=None, kept=None, holdout=3):
    r = adapter.TuneResult(improved, base, new, 40, holdout, 10, 12.0, 30.0, "m", prev_wer=prev)
    r.kept = improved if kept is None else kept
    return r


def test_log_run_and_improvement_line(data_dir):
    now = time.time()
    learn.log_run(result(True, 0.33, 0.21), "setup", {"n_holdout_learned": 0}, now=now - 86400 * 3)
    learn.log_run(InterruptedError("x"), "auto", now=now - 3600)
    learn.log_run(result(True, 0.35, 0.17, prev=0.21), "auto", {"n_holdout_learned": 4}, now=now - 60)
    learn.log_run(result(False, 0.35, 0.2, prev=0.17), "auto", now=now)
    runs = learn.runs()
    assert len(runs) == 4 and runs[1]["cancelled"] and runs[2]["prev_wer"] == 0.21
    li = learn.last_improvement(now)
    assert li["before"] == 0.21 and li["after"] == 0.17 and li["when"] == "today"
    assert learn.improvement_line(now) == \
        "Last improved today: error rate 21% → 17% on your recent dictations."
    tr = learn.trend()
    assert [r["kept"] for r in tr] == [True, True, False]       # cancelled runs aren't in the trend
    lines = learn.settings_lines()
    assert lines[0].startswith("0 dictations saved") and "wasn't better" in lines[2]


def test_new_since_last_run_counts_after_last_finished_run(data_dir):
    learn.save("run the tests again", clip(), "nod", now=100.0)
    learn.log_run(result(True, 0.3, 0.2), now=200.0)
    learn.save("open a pull request", clip(), "nod", now=300.0)
    learn.log_run(InterruptedError(), now=400.0)          # cancelled: doesn't reset the count
    assert learn.new_since_last_run() == 1
    assert learn.total_clips() == 2


def test_summary_has_only_measured_numbers(data_dir):
    s = learn.summary()
    assert s["last_improved"] is None and s["improvement_line"] == "" and s["trend"] == []
    h = learn.home_summary()
    assert set(h) >= {"count", "size", "trend", "improvement_line"}


# -------------------------------------------------------------------------- auto-tune
GOOD = dict(on=True, model_ready=True, plugged=True, idle_s=1000.0, dictating=False, training=False,
            n_new=50, n_total=100)


@pytest.mark.parametrize("change, reason", [
    ({}, "ready"), ({"on": False}, "learning is off"), ({"training": True}, "a tune-up is running"),
    ({"model_ready": False}, "model not loaded"), ({"n_new": 39}, "39 of 40 new clips"),
    ({"n_total": 5}, "not enough clips"), ({"dictating": True}, "dictating"),
    ({"idle_s": 10.0}, "Lippy was used recently"), ({"plugged": False}, "on battery"),
])
def test_should_autotune(change, reason):
    go, why = learn.should_autotune(**{**GOOD, **change})
    assert why == reason and go == (reason == "ready")


def fake_app(state="idle"):
    ev = threading.Event()
    ev.set()
    return types.SimpleNamespace(state=types.SimpleNamespace(value=state), reader_ready=ev,
                                 reader=types.SimpleNamespace(backend="auto_avsr"))


def test_autotuner_starts_only_when_everything_holds(monkeypatch, data_dir):
    started = []
    monkeypatch.setattr(adapter, "tune", lambda app, **kw: started.append(kw["trigger"]))
    monkeypatch.setattr(learn, "new_since_last_run", lambda now=None: 45)
    monkeypatch.setattr(learn, "total_clips", lambda: 80)
    clock = [0.0]
    power = [False]
    t = learn.AutoTuner(fake_app(), power=lambda: power[0], clock=lambda: clock[0], log=lambda m: None)
    assert t.check() is False and t.last_reason == "Lippy was used recently"
    clock[0] = learn.AUTO_IDLE_S + 1
    assert t.check() is False and t.last_reason == "on battery"
    power[0] = True
    assert t.check() is True and started == ["auto"] and t.running
    t.app.state = types.SimpleNamespace(value="listening")
    t.running = False
    assert t.check() is False and t.last_reason == "dictating"


def test_dictation_start_cancels_a_running_auto_tune(monkeypatch):
    cancelled = []
    monkeypatch.setattr(adapter, "cancel", lambda: cancelled.append(1))
    t = learn.AutoTuner(fake_app(), clock=lambda: 42.0, log=lambda m: None)
    t.start()
    try:
        t.running = True
        learn.on_dictation_start()
        assert cancelled == [1] and t.last_activity == 42.0
        t.running = False
        learn.on_dictation_start()
        assert cancelled == [1]
    finally:
        t.stop()


def test_power_parsing(monkeypatch):
    import subprocess
    out = types.SimpleNamespace(stdout="Now drawing from 'Battery Power'\n -InternalBattery-0\n")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert learn.on_ac_power() is False
    out.stdout = "Now drawing from 'AC Power'\n"
    assert learn.on_ac_power() is True


# ---------------------------------------------------------------- tune() integration
def _fake_run(improved, prev_wer=None):
    def run(samples, **kw):
        r = adapter.TuneResult(improved, 0.4, 0.2, len(samples), 2, 3, 1.0, 2.0,
                               adapter.gate_message(0.4, 0.2, prev_wer, improved), prev_wer=prev_wer)
        r.kept = improved
        run.kw = kw
        return r
    return run


def test_tune_uses_learn_split_logs_and_keeps_current_on_loss(monkeypatch, data_dir):
    train = [S(f"t{i}", "run the tests") for i in range(10)]
    hold = [S("h", "open a pull request")]
    monkeypatch.setattr(learn, "training_set", lambda: (train, hold, {"n_learned": 4, "n_holdout_learned": 1}))
    monkeypatch.setattr(adapter, "current_state", lambda directory=None: {"prev": 1})
    settings.set("adapter_enabled", True)
    run = _fake_run(False, prev_wer=0.1)
    monkeypatch.setattr(adapter, "run_tune", run)
    done = []
    adapter.tune(None, on_done=done.append, trigger="auto").join(5)
    assert run.kw["holdout"] == hold and run.kw["previous"] == {"prev": 1}
    assert run.kw["epochs"] == learn.epochs_for(10)
    assert settings.get("adapter_enabled") is True           # the current tune-up stays on
    rec = learn.runs()[-1]
    assert rec["trigger"] == "auto" and rec["kept"] is False and rec["prev_wer"] == 0.1
    assert rec["n_learned"] == 4


def test_tune_first_win_enables(monkeypatch, data_dir):
    monkeypatch.setattr(learn, "training_set", lambda: ([S(f"t{i}", "x y") for i in range(10)],
                                                         [S("h", "a b")], {}))
    monkeypatch.setattr(adapter, "current_state", lambda directory=None: None)
    monkeypatch.setattr(adapter, "run_tune", _fake_run(True))
    settings.set("adapter_enabled", False)
    adapter.tune(None).join(5)
    assert settings.get("adapter_enabled") is True and learn.runs()[-1]["kept"] is True


def test_tune_cancel_is_logged_as_cancelled(monkeypatch, data_dir):
    monkeypatch.setattr(learn, "training_set", lambda: ([], [], {}))

    def boom(*a, **k):
        raise InterruptedError("tune-up cancelled")
    monkeypatch.setattr(adapter, "run_tune", boom)
    monkeypatch.setattr(adapter, "current_state", lambda directory=None: None)
    adapter.tune(None, trigger="auto").join(5)
    assert learn.runs()[-1]["cancelled"] is True
    assert "cancelled" in adapter.status()["message"]


def test_training_set_ignores_learned_clips_when_off(data_dir):
    for i in range(3):
        learn.save(f"run the tests again {'abc'[i]}", clip(), "nod")
    assert learn.training_set()[2]["n_learned"] == 3
    settings.set("learn_from_use", False)
    assert learn.training_set()[2]["n_learned"] == 0


def test_learned_holdout_respects_the_clip_budget():
    # sentences dictated many times: holding one out holds out all its takes, so stop at the budget
    learned = [S(f"learn/{i}_{t}", txt, created=i * 10 + t) for i, txt in enumerate(sentences(12, "l"))
               for t in range(5)]
    train, hold, info = learn.split([], learned)
    assert info["n_holdout"] >= learn.HOLDOUT_MIN
    assert len(hold) <= max(5 * learn.HOLDOUT_MIN, learn.HOLDOUT_MAX_SHARE * len(learned))
    assert len(train) + len(hold) == len(learned)
