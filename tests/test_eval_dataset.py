"""tools/eval.py on the mouth-crop dataset: per-speaker / per-condition aggregation, oracle, the
calibration split (no leaks) and the crop loader, with fake hypotheses (no model, no network)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from lippy import config, contrib
from lippy.contrib import ConsentChoices, PlanItem
from lippy.types import Hypothesis as H

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("lippy_eval_tool_ds", ROOT / "tools" / "eval.py")
ev = importlib.util.module_from_spec(_spec)
sys.modules["lippy_eval_tool_ds"] = ev
_spec.loader.exec_module(ev)


def row(spk, cond, col, truth, out):
    return {"speaker": spk, "condition": cond, "column": col, "truth": truth, "output": out}


def test_aggregate_per_speaker_condition_pooled_and_macro():
    rows = [
        # speaker A: 2 clips, 1 word wrong out of 6 (loud perfect)
        row("spk-a", "loud", "raw", "run the tests", "run the tests"),
        row("spk-a", "silent_exag", "raw", "show the diff", "show a diff"),
        # speaker B: 1 clip, 4 words, 2 wrong
        row("spk-b", "loud", "raw", "why is it failing", "why is the feeling"),
    ]
    agg = ev.aggregate(rows)
    assert ev.agg_wer(agg, "spk-a", ev.ALL, "raw") == pytest.approx(1 / 6)
    assert ev.agg_wer(agg, "spk-b", ev.ALL, "raw") == pytest.approx(2 / 4)
    assert ev.agg_wer(agg, ev.ALL, ev.ALL, "raw") == pytest.approx(3 / 10)          # pooled (corpus-level)
    assert ev.macro_wer(agg, ev.ALL, "raw") == pytest.approx((1 / 6 + 2 / 4) / 2)   # each speaker counts once
    assert ev.agg_wer(agg, ev.ALL, "loud", "raw") == pytest.approx(2 / 7)
    assert ev.agg_wer(agg, "spk-a", "loud", "raw") == 0
    assert ev.agg_exact(agg, ev.ALL, ev.ALL, "raw") == pytest.approx(1 / 3)
    assert ev.agg_exact(agg, "spk-a", ev.ALL, "raw") == pytest.approx(1 / 2)
    assert ev.speakers_in(agg) == ["spk-a", "spk-b"]
    assert ev.conditions_in(agg) == ["loud", "silent_exag"]
    assert ev.agg_wer(agg, "spk-b", "silent_exag", "raw") is None


def _dataset(tmp_path, speakers=("spk-0000aaaa", "spk-0000bbbb")):
    root = tmp_path / "ds"
    for i, spk in enumerate(speakers):
        contrib.save_consent(ConsentChoices(True, True), spk, root)
        for sid, text in (("run_tests_again", "run the tests again"), ("show_diff", "show me the diff")):
            for cond in contrib.CONDITIONS:
                m = np.full((20, 96, 96), 10 * i + contrib.CONDITIONS.index(cond), np.uint8)
                q = contrib.Quality(True, 20, 1.0, 3.0)
                contrib.save_clip(spk, PlanItem(sid, text, cond), m, np.ones(20, bool), q, root)
    return root


def test_find_crop_clips_and_filters(tmp_path):
    root = _dataset(tmp_path)
    clips = ev.find_crop_clips(root)
    assert len(clips) == 12
    npz, meta = clips[0]
    assert npz.suffix == ".npz" and meta["speaker"] in ("spk-0000aaaa", "spk-0000bbbb")
    assert set(meta) >= {"truth", "condition", "phrase_id", "speaker", "sentence_id"}
    assert len(ev.find_crop_clips(root, speakers=["spk-0000aaaa"])) == 6
    assert len(ev.find_crop_clips(root, conditions=["silent_natural"])) == 4
    assert len(ev.find_crop_clips(root, "show_*")) == 6
    assert len(ev.find_crop_clips(root / "spk-0000bbbb")) == 6
    assert ev._cache_name(npz).startswith("crops__spk-0000")      # per-speaker cache, no collisions


def test_run_eval_on_crops_with_fake_hypotheses(tmp_path, monkeypatch, capsys):
    root = _dataset(tmp_path)
    clips = ev.find_crop_clips(root)

    def fake_hyps(clip, reader, use_cache=True):
        spk = clip.parent.parent.name
        truth = json.loads(clip.with_suffix(".json").read_text())["text"]
        if spk == "spk-0000aaaa":                       # A: top guess right
            return [H(truth, -1.0)], 0.1, True
        return [H("something else entirely", -1.0), H(truth, -2.0)], 0.1, True   # B: right answer 2nd

    monkeypatch.setattr(ev, "get_hyps", fake_hyps)
    agg = ev.run_eval(clips, reader=None, models=[], use_claude=False, csv_path=str(tmp_path / "r.csv"))
    assert ev.agg_wer(agg, "spk-0000aaaa", ev.ALL, "raw") == 0
    assert ev.agg_wer(agg, "spk-0000bbbb", ev.ALL, "raw") > 0.9
    assert ev.agg_wer(agg, "spk-0000bbbb", ev.ALL, "oracle") == 0           # n-best oracle finds it
    assert ev.agg_exact(agg, ev.ALL, "loud", "raw") == pytest.approx(0.5)
    out = capsys.readouterr().out
    assert "WER by speaker" in out and "mean of speakers" in out and "spk-0000bbbb" in out
    rows = (tmp_path / "r.csv").read_text().splitlines()
    assert rows[0].startswith("clip,speaker,condition") and len(rows) == 1 + 12 * 3


def test_calibration_split_never_leaks_a_scored_sentence():
    clips = []
    for spk in ("spk-a", "spk-b", "spk-c"):
        for k in range(20):
            for cond in contrib.CONDITIONS:
                clips.append((Path(f"{spk}/{k}__{cond}.npz"),
                              {"truth": f"sentence number {k}", "condition": cond, "speaker": spk,
                               "sentence_id": f"s{k}"}))
    scored, calib = ev.split_calibration(clips, 0.25)
    assert len(scored) + sum(len(v) for v in calib.values()) == len(clips)
    assert set(calib) <= {"spk-a", "spk-b", "spk-c"} and calib
    for spk, cs in calib.items():
        cal_sent = {m["sentence_id"] for _, m in cs}
        scored_sent = {m["sentence_id"] for _, m in scored if m["speaker"] == spk}
        assert not cal_sent & scored_sent
        # all three conditions of a calibration sentence are on the calibration side
        assert all(sum(1 for _, m in cs if m["sentence_id"] == s) == 3 for s in cal_sent)
    assert ev.split_calibration(clips, 0.25)[0] == scored                   # deterministic


def test_calibration_scope_points_cleanup_at_the_speakers_own_examples(tmp_path, monkeypatch):
    from lippy import cleanup
    orig = config.CALIBRATION_FILE
    calib_clips = {"spk-a": [(Path("a.npz"), {"truth": "run the tests"})],
                   "spk-b": [(Path("b.npz"), {"truth": "show me the diff"})]}
    monkeypatch.setattr(ev, "get_hyps", lambda clip, reader, use_cache=True:
                        ([H("ron the tests" if clip.name == "a.npz" else "show me the dog", -1.0)], 0.0, True))
    scope = ev.CalibrationScope("split", calib_clips, reader=None)
    try:
        scope.use("spk-a")
        ex = cleanup.load_calibration()
        assert ex == [{"hyps": ["ron the tests"], "truth": "run the tests"}]
        scope.use("spk-b")
        assert [e["truth"] for e in cleanup.load_calibration()] == ["show me the diff"]
        scope.use("spk-zzz")                       # no examples for this speaker
        assert cleanup.load_calibration() == []
    finally:
        scope.close()
    assert config.CALIBRATION_FILE == orig


def test_calibration_none_hides_app_calibration_and_memory(tmp_path, monkeypatch):
    from lippy import cleanup
    app_calib = tmp_path / "calibration.jsonl"
    app_calib.write_text(json.dumps({"hyps": ["x"], "truth": "secret answer"}) + "\n")
    monkeypatch.setattr(config, "CALIBRATION_FILE", app_calib)
    assert cleanup.load_calibration()
    scope = ev.CalibrationScope("none")
    try:
        assert cleanup.load_calibration() == []
        import os
        assert "lippy-eval-calib-" in os.environ["LIPPY_MEMORY_FILE"]
    finally:
        scope.close()
    assert cleanup.load_calibration()


def test_mp4_clips_still_default_to_local_speaker():
    assert ev.speaker_of({"truth": "x"}) == "local"
    assert ev.speaker_of({"truth": "x", "speaker": "octocat"}) == "octocat"
