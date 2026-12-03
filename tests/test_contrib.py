"""Contributed test clips: sentence set, consent gating, label schema, plan, quality, export / import."""
import importlib.util
import json
import re
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lippy import contrib, settings
from lippy.contrib import ConsentChoices, ConsentRequired, PlanItem

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ConsentChoices(adult=True, test_set=True)


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(f"lippy_tool_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def mouths(t=30, moving=True, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (96, 96), dtype=np.uint8)
    frames = []
    for i in range(t):
        f = base.copy()
        if moving:   # an opening / closing dark "mouth" in the middle
            h = 6 + int(10 * abs(np.sin(i / 3)))
            f[48 - h:48 + h, 28:68] = 20
        frames.append(f)
    return np.stack(frames)


@pytest.fixture
def root(tmp_path):
    return tmp_path / "contrib"


def consent(root, choices=REQUIRED, spk="spk-0000aaaa"):
    return contrib.save_consent(choices, spk, root)


def good_clip(root, spk="spk-0000aaaa", sid="run_tests_again", cond="loud", t=30):
    m = mouths(t, seed=contrib.CONDITIONS.index(cond))
    mask = np.ones(t, bool)
    q = contrib.quality_check(m, mask)
    return contrib.save_clip(spk, PlanItem(sid, "run the tests again", cond), m, mask, q, root)


# --- sentences ------------------------------------------------------------------------
def test_sentence_set_ids_unique_and_well_formed():
    ss = contrib.load_sentences(include_retired=True)
    ids = [s.id for s in ss]
    assert len(ids) == len(set(ids)) >= 60
    assert all(re.fullmatch(r"[a-z0-9_]+", i) for i in ids)
    assert sum(s.group == "engineer" for s in ss) >= 55
    assert sum(s.group == "general" for s in ss) >= 8
    assert 5 <= sum(s.core for s in ss) <= 15
    assert all(s.text == contrib.normalize_text(s.text) and s.text for s in ss)


def test_sentence_loader_rejects_duplicates(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("sentences:\n  - {id: a, text: one}\n  - {id: a, text: two}\n")
    with pytest.raises(ValueError, match="duplicate"):
        contrib.load_sentences(p)


# --- consent gating -------------------------------------------------------------------
def test_consent_requires_the_required_boxes(root):
    for c in (ConsentChoices(), ConsentChoices(adult=True), ConsentChoices(test_set=True, training=True)):
        with pytest.raises(ValueError):
            contrib.save_consent(c, "spk-0000aaaa", root)
    assert not contrib.has_consent("spk-0000aaaa", root)


def test_commercial_only_on_top_of_training(root):
    rec = consent(root, ConsentChoices(adult=True, test_set=True, commercial=True))
    assert rec["choices"] == {"adult": True, "test_set": True, "training": False, "commercial": False}
    rec = consent(root, ConsentChoices(True, True, True, True))
    assert rec["choices"]["commercial"] is True


def test_consent_record_contents(root):
    rec = consent(root)
    on_disk = json.loads((root / "spk-0000aaaa" / "consent.json").read_text())
    assert on_disk == rec
    assert rec["consent_version"] == contrib.CONSENT_VERSION
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["created"])
    assert len(rec["text_sha256"]) == 64


def test_save_consent_assigns_random_speaker_and_remembers_it():
    rec = contrib.save_consent(REQUIRED)
    assert contrib.SPEAKER_RE.match(rec["speaker_id"])
    assert settings.get("contrib_speaker_id") == rec["speaker_id"] == contrib.current_speaker_id()
    assert contrib.has_consent()


def test_no_clip_saved_without_consent(root):
    m = mouths()
    q = contrib.quality_check(m, np.ones(len(m), bool))
    with pytest.raises(ConsentRequired):
        contrib.save_clip("spk-0000aaaa", PlanItem("a", "a", "loud"), m, np.ones(len(m), bool), q, root)
    assert not (root / "spk-0000aaaa" / "clips").exists()


def test_old_consent_version_must_be_renewed(root):
    consent(root)
    p = root / "spk-0000aaaa" / "consent.json"
    d = json.loads(p.read_text())
    d["consent_version"] = "1999-old"
    p.write_text(json.dumps(d))
    assert not contrib.has_consent("spk-0000aaaa", root)
    assert contrib.consent_valid(d, current_version=False)    # still fine for import / eval


def test_consent_md_matches_version():
    assert contrib.CONSENT_VERSION in (ROOT / "docs" / "CONSENT.md").read_text()
    assert "lawyer" in (ROOT / "docs" / "CONSENT.md").read_text().splitlines()[2].lower()


def test_delete_speaker_withdraws_everything():
    rec = contrib.save_consent(REQUIRED)
    spk = rec["speaker_id"]
    good_clip(None, spk)
    contrib.delete_speaker(spk)
    assert not contrib.speaker_dir(spk).exists()
    assert contrib.current_speaker_id() == ""


# --- label schema / storage -----------------------------------------------------------
def test_saved_label_schema(root):
    consent(root)
    npz = good_clip(root)
    label = json.loads(npz.with_suffix(".json").read_text())
    assert contrib.validate_label(label) == []
    assert set(contrib.LABEL_FIELDS) <= set(label)
    assert label["speaker_id"] == "spk-0000aaaa"
    assert label["sentence_id"] == "run_tests_again" and label["condition"] == "loud"
    assert label["frames"] == 30 and label["face_ratio"] == 1.0
    assert label["consent_version"] == contrib.CONSENT_VERSION
    with np.load(npz, allow_pickle=False) as z:
        assert set(z.files) == {"mouths", "fps", "face_mask"}
        assert z["mouths"].dtype == np.uint8 and z["mouths"].shape == (30, 96, 96)
        assert float(z["fps"]) == 25.0


@pytest.mark.parametrize("bad", [
    np.zeros((10, 480, 640, 3), np.uint8),     # full colour frames
    np.zeros((10, 720, 1280), np.uint8),       # full grey frames
    np.zeros((10, 96, 96), np.float32),        # wrong dtype
])
def test_refuses_anything_but_mouth_crops(root, bad):
    consent(root)
    q = contrib.Quality(True, len(bad), 1.0, 5.0)
    with pytest.raises(ValueError):
        contrib.save_clip("spk-0000aaaa", PlanItem("a", "a", "loud"), bad, np.ones(len(bad), bool), q, root)


def test_validate_label_catches_problems():
    good = {"schema": 1, "speaker_id": "spk-0000aaaa", "sentence_id": "a", "text": "a", "condition": "loud",
            "frames": 3, "fps": 25.0, "face_ratio": 1.0, "motion": 2.0, "created": "x", "consent_version": "v"}
    assert contrib.validate_label(good) == []
    assert contrib.validate_label({**good, "condition": "shout"})
    assert contrib.validate_label({**good, "speaker_id": "octocat"})
    assert contrib.validate_label({**good, "name": "Jo Bloggs"})       # no extra (identifying) fields
    assert contrib.validate_label({k: v for k, v in good.items() if k != "text"})


# --- plan -------------------------------------------------------------------------------
def test_plan_is_deterministic_core_first_three_conditions():
    ss = contrib.load_sentences()
    p1 = contrib.build_plan("spk-0000aaaa", ss, 20)
    assert p1 == contrib.build_plan("spk-0000aaaa", ss, 20)
    assert len(p1) == 60
    assert [i.condition for i in p1[:3]] == list(contrib.CONDITIONS)
    sids = list(dict.fromkeys(i.sentence_id for i in p1))
    core = {s.id for s in ss if s.core}
    assert set(sids[:len(core)]) == core
    assert contrib.build_plan("spk-0000bbbb", ss, 20) != p1


def test_extend_plan_adds_new_sentences(root):
    consent(root)
    p = contrib.ensure_plan("spk-0000aaaa", 5, root)
    p2 = contrib.extend_plan("spk-0000aaaa", 5, root)
    assert p2[:15] == p and len(p2) == 30
    assert not {i.sentence_id for i in p} & {i.sentence_id for i in p2[15:]}


# --- quality ----------------------------------------------------------------------------
def test_quality_check():
    m = mouths(30)
    assert contrib.quality_check(m, np.ones(30, bool)).ok
    still = contrib.quality_check(mouths(30, moving=False), np.ones(30, bool))
    assert not still.ok and "lip movement" in still.problems[0]
    mask = np.ones(30, bool)
    mask[:5] = False
    q = contrib.quality_check(m, mask)
    assert not q.ok and q.face_ratio == pytest.approx(25 / 30)
    assert not contrib.quality_check(m[:5], np.ones(5, bool)).ok        # too short


def test_assemble_mouths_holds_gaps():
    a, b = np.full((96, 96), 1, np.uint8), np.full((96, 96), 2, np.uint8)
    m, mask = contrib.assemble_mouths([None, a, None, b])
    assert mask.tolist() == [False, True, False, True]
    assert [int(x[0, 0]) for x in m] == [1, 1, 1, 2]
    assert contrib.assemble_mouths([None, None])[0] is None


# --- export -----------------------------------------------------------------------------
def test_export_zip_contains_only_crops_labels_consent(root, tmp_path):
    consent(root)
    good_clip(root, cond="loud")
    good_clip(root, cond="silent_exag")
    sdir = root / "spk-0000aaaa"
    contrib.ensure_plan("spk-0000aaaa", 2, root)                     # plan.json: local only
    (sdir / "notes.txt").write_text("private")
    (sdir / "clips" / "frame.png").write_bytes(b"\x89PNG")
    (sdir / "clips" / "stray.mp4").write_bytes(b"video")
    out = contrib.export_zip("spk-0000aaaa", tmp_path / "Desktop", root)
    with zipfile.ZipFile(out) as z:
        names = sorted(z.namelist())
    assert names == ["spk-0000aaaa/clips/run_tests_again__loud.json", "spk-0000aaaa/clips/run_tests_again__loud.npz",
                     "spk-0000aaaa/clips/run_tests_again__silent_exag.json",
                     "spk-0000aaaa/clips/run_tests_again__silent_exag.npz", "spk-0000aaaa/consent.json"]
    assert all(contrib.EXPORT_NAME_RE.match(n) for n in names)
    assert out.name.startswith("lippy-clips-spk-0000aaaa-")


def test_export_refuses_a_full_frame_disguised_as_a_clip(root, tmp_path):
    consent(root)
    npz = good_clip(root)
    np.savez_compressed(npz, mouths=np.zeros((5, 480, 640), np.uint8), fps=np.float32(25))
    with pytest.raises(ValueError):
        contrib.export_zip("spk-0000aaaa", tmp_path, root)
    assert not list(tmp_path.glob("*.zip"))


def test_export_needs_consent(root, tmp_path):
    with pytest.raises(ConsentRequired):
        contrib.export_zip("spk-0000aaaa", tmp_path, root)


def test_export_tool(root, tmp_path, monkeypatch):
    tool = _load_tool("export_clips")
    monkeypatch.setattr("lippy.userdata.ensure", lambda: [])
    consent(root)
    good_clip(root)
    assert tool.main(["--speaker", "spk-0000aaaa", "--root", str(root), "--out", str(tmp_path / "out")]) == 0
    assert len(list((tmp_path / "out").glob("lippy-clips-spk-0000aaaa-*.zip"))) == 1


# --- import -----------------------------------------------------------------------------
def test_import_dedup_manifest_and_remove(root, tmp_path):
    imp = _load_tool("import_clips")
    consent(root, ConsentChoices(True, True, True, False))
    good_clip(root, cond="loud")
    good_clip(root, cond="silent_natural")
    z = contrib.export_zip("spk-0000aaaa", tmp_path / "a", root)
    ds = tmp_path / "ds"
    ds.mkdir()
    assert imp.import_zip(z, ds, log=lambda *_: None) == {"added": 2, "replaced": 0, "duplicate": 0, "rejected": 0}
    assert imp.import_zip(z, ds, log=lambda *_: None)["duplicate"] == 2          # same zip twice
    rows = imp.write_manifest(ds)
    assert len(rows) == 2 and {r["condition"] for r in rows} == {"loud", "silent_natural"}
    assert all(r["consent_training"] and not r["consent_commercial"] for r in rows)
    assert (ds / "manifest.csv").read_text().startswith("speaker_id,")
    assert imp.main(["--dataset", str(ds), "--remove", "spk-0000aaaa"]) == 0
    assert not (ds / "spk-0000aaaa").exists()


def test_import_rejects_hostile_zip(tmp_path):
    imp = _load_tool("import_clips")
    ds = tmp_path / "ds"
    ds.mkdir()
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("spk-0000aaaa/clips/../../evil.npz", b"x")
        z.writestr("../outside.json", b"{}")
    with pytest.raises(imp.ImportError_):
        imp.import_zip(bad, ds, log=lambda *_: None)
    assert not (tmp_path / "outside.json").exists() and not (tmp_path / "evil.npz").exists()
    noconsent = tmp_path / "nc.zip"
    with zipfile.ZipFile(noconsent, "w") as z:
        z.writestr("spk-0000aaaa/clips/a__loud.json", "{}")
    with pytest.raises(imp.ImportError_, match="consent"):
        imp.import_zip(noconsent, ds, log=lambda *_: None)


def test_iter_clips_reads_dataset_speaker_and_clips_dirs(root):
    consent(root)
    good_clip(root)
    for p in (root, root / "spk-0000aaaa", root / "spk-0000aaaa" / "clips"):
        assert len(contrib.iter_clips(p)) == 1


def test_quality_check_no_frames():
    q = contrib.quality_check(None, np.zeros(0, bool))
    assert not q.ok and "camera" in q.problems[0]
