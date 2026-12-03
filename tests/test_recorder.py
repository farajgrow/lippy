"""lippy/recorder.py Session: nothing is recorded before consent; takes, quality, skip / redo, resume."""
from types import SimpleNamespace

import numpy as np
import pytest

from lippy import contrib, recorder
from lippy.contrib import ConsentChoices, ConsentRequired

SENTENCES = [contrib.Sentence("run_tests_again", "run the tests again", core=True),
             contrib.Sentence("why_failing", "why is this failing"),
             contrib.Sentence("show_diff", "show me the diff")]


def frame(i, face=True, full=None):
    m = np.full((96, 96), 100, np.uint8)
    m[40:56 + int(8 * abs(np.sin(i / 2))), 28:68] = 10
    return SimpleNamespace(t=i / 25, bgr=full if full is not None else np.zeros((720, 1280, 3), np.uint8),
                           landmarks=np.zeros((468, 3)) if face else None, mouth=m if face else None)


def session(tmp_path, n=2):
    return recorder.Session(root=tmp_path, n_sentences=n, sentences=SENTENCES, speaker_id="spk-0000aaaa",
                            local=False)


def record(s, n=30, face_every=1):
    s.begin_take()
    for i in range(n):
        s.on_frame(frame(i, face=(i % face_every == 0) if face_every > 1 else True))
    return s.end_take()


def test_no_recording_before_consent(tmp_path):
    s = session(tmp_path)
    assert not s.consented and s.plan == []
    with pytest.raises(ConsentRequired):
        s.begin_take()
    for i in range(10):
        s.on_frame(frame(i))
    assert s._buf == [] and not s.recording
    assert not (tmp_path / "spk-0000aaaa").exists()


def test_frames_only_keep_the_mouth(tmp_path):
    s = session(tmp_path)
    s.give_consent(ConsentChoices(adult=True, test_set=True))
    s.begin_take()
    s.on_frame(frame(0))
    assert all(m is None or m.shape == (96, 96) for m in s._buf)
    s.cancel_take()


def test_full_session_flow_and_resume(tmp_path):
    s = session(tmp_path)
    s.give_consent(ConsentChoices(adult=True, test_set=True))
    assert len(s.plan) == 6 and s.current.sentence_id == "run_tests_again"
    q = record(s)
    assert q.ok
    p = s.keep()
    assert p.name == "run_tests_again__loud.npz"
    assert s.current.condition == "silent_exag"
    # bad take: face missing in half the frames -> not ok, can still keep anyway
    q = record(s, face_every=2)
    assert not q.ok and q.face_ratio < 0.9 and s.can_keep()
    s.cancel_take()
    s.skip()
    assert s.current.stem == "run_tests_again__silent_natural"
    s.redo_last()
    assert s.current.stem == "run_tests_again__silent_exag"
    record(s)
    s.keep()
    # resume in a new session: picks up at the first unrecorded item
    s2 = session(tmp_path)
    assert s2.consented and s2.done_count() == 2
    assert s2.current.stem == "run_tests_again__silent_natural"


def test_too_short_take_cannot_be_kept(tmp_path):
    s = session(tmp_path)
    s.give_consent(ConsentChoices(adult=True, test_set=True))
    q = record(s, n=5)
    assert not q.ok and not s.can_keep() and s.keep() is None


def test_finish_and_record_more(tmp_path):
    s = session(tmp_path, n=1)
    s.give_consent(ConsentChoices(adult=True, test_set=True))
    for _ in range(3):
        record(s)
        s.keep()
    assert s.finished
    s.record_more()
    assert not s.finished and len(s.plan) == 6


def test_withdraw_deletes_and_regates(tmp_path):
    s = session(tmp_path)
    s.give_consent(ConsentChoices(adult=True, test_set=True))
    record(s)
    s.keep()
    s.withdraw()
    assert not (tmp_path / "spk-0000aaaa").exists()
    assert not s.consented
    with pytest.raises(ConsentRequired):
        s.begin_take()


def test_show_exists_for_menu():
    assert callable(recorder.show)


# ---------------------------------------------------- "Help improve Lippy" off by default
def test_contrib_is_off_by_default(monkeypatch):
    from lippy import settings
    monkeypatch.delenv("LIPPY_CONTRIB", raising=False)
    assert settings.DEFAULTS["contrib_enabled"] is False
    monkeypatch.setattr(settings, "get", lambda k, d=None: False)
    assert not contrib.enabled()
    monkeypatch.setenv("LIPPY_CONTRIB", "1")
    assert contrib.enabled()


def test_local_session_records_without_consent_and_cannot_export(tmp_path, monkeypatch):
    monkeypatch.delenv("LIPPY_CONTRIB", raising=False)
    s = recorder.Session(root=tmp_path, n_sentences=1, sentences=SENTENCES, local=True)
    assert s.speaker_id.startswith("spk-") and s.consented and not s.can_export
    assert (tmp_path / s.speaker_id / contrib.LOCAL_ONLY_FILE).exists()
    assert not contrib.has_consent(s.speaker_id, tmp_path)
    q = record(s)
    assert q.ok and s.keep() is not None and s.done_count() == 1
    with pytest.raises(ConsentRequired):
        contrib.export_zip(s.speaker_id, dest_dir=tmp_path / "out", root=tmp_path)
    again = recorder.Session(root=tmp_path, n_sentences=1, sentences=SENTENCES, local=True)
    assert again.speaker_id == s.speaker_id and again.done_count() == 1


def test_menu_hides_help_improve_unless_enabled(monkeypatch):
    from lippy import menubar
    from tests.test_menubar import _menubar, _submenu, _titles
    monkeypatch.delenv("LIPPY_CONTRIB", raising=False)
    monkeypatch.setattr(contrib, "enabled", lambda: False)
    mb = _menubar()
    assert "Help improve Lippy…" not in _titles(_submenu(mb, "Help"))
    monkeypatch.setattr(contrib, "enabled", lambda: True)
    mb._rebuild()
    assert "Help improve Lippy…" in _titles(_submenu(mb, "Help"))


def test_local_clips_are_labelled_local_and_never_exported(tmp_path):
    s = recorder.Session(root=tmp_path, n_sentences=1, sentences=SENTENCES, local=True)
    record(s)
    s.keep()
    (label,) = [js for js in (tmp_path / s.speaker_id / "clips").glob("*.json")]
    import json
    assert json.loads(label.read_text())["consent_version"] == contrib.LOCAL_ONLY_VERSION
    contrib.save_consent(ConsentChoices(adult=True, test_set=True), s.speaker_id, tmp_path)
    with pytest.raises(ValueError, match="no clips"):
        contrib.export_zip(s.speaker_id, dest_dir=tmp_path / "out", root=tmp_path)
