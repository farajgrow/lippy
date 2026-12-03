"""User data dir: location, one-time migration from the old repo data/, user additions."""
import json
import os
import stat
from pathlib import Path

from lippy import cleanup, config, snap, userdata


def test_user_data_dir_is_outside_the_repo_and_isolated_in_tests():
    assert not str(config.USER_DATA_DIR).startswith(str(config.ROOT))
    assert "lippy-test-data-" in str(config.USER_DATA_DIR)       # tests/conftest.py
    for p in (config.CALIBRATION_FILE, config.WAKE_DIR, config.RECORDINGS_DIR, config.ENV_FILE,
              config.USER_VSR_CKPT):
        assert Path(p).is_relative_to(config.USER_DATA_DIR)
    # shipped defaults stay with the code
    assert Path(config.PHRASES_FILE).is_relative_to(config.ROOT)


def _old_repo(tmp_path) -> Path:
    repo = tmp_path / "repo"
    (repo / "data" / "wake").mkdir(parents=True)
    (repo / "data" / "memory.json").write_text('{"corrections": {}, "terms": {"GitHub": {}}}')
    (repo / "data" / "history.jsonl").write_text('{"text": "hi"}\n')
    (repo / "data" / "wake" / "templates.npz").write_bytes(b"npz")
    (repo / "recordings").mkdir()
    (repo / "recordings" / "clip.json").write_text("{}")
    return repo


def test_migration_copies_once_and_never_overwrites(tmp_path, monkeypatch):
    repo = _old_repo(tmp_path)
    dest = tmp_path / "support"
    env = tmp_path / "old_env"
    env.write_text("ANTHROPIC_API_KEY=sk-ant-x\n")
    monkeypatch.setattr(config, "IS_BUNDLE", True)                 # only LIPPY_MIGRATE_FROM counts
    monkeypatch.setenv("LIPPY_MIGRATE_FROM", str(repo))
    monkeypatch.setattr(config, "LEGACY_ENV_FILE", env)
    dest.mkdir()
    (dest / "history.jsonl").write_text("newer\n")                 # already there: keep it

    created = userdata.migrate(dest)
    names = {Path(p).name for p in created}
    assert names == {"memory.json", "wake", "recordings", "env"}
    assert (dest / "history.jsonl").read_text() == "newer\n"
    assert (dest / "wake" / "templates.npz").read_bytes() == b"npz"
    assert stat.S_IMODE(os.stat(dest / "env").st_mode) == 0o600
    assert (repo / "data" / "memory.json").exists()                # copy, not move
    marker = json.loads((dest / userdata.MARKER).read_text())
    assert str(repo.resolve()) in marker and str(env) in marker

    # second run: nothing, even if the user deleted a migrated file
    (dest / "memory.json").unlink()
    assert userdata.migrate(dest) == []
    assert not (dest / "memory.json").exists()


def test_dev_checkout_migrates_from_its_own_data(tmp_path, monkeypatch):
    repo = _old_repo(tmp_path)
    monkeypatch.setattr(config, "IS_BUNDLE", False)
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.delenv("LIPPY_MIGRATE_FROM", raising=False)
    monkeypatch.setattr(config, "LEGACY_ENV_FILE", tmp_path / "missing")
    dest = tmp_path / "support"
    dest.mkdir()
    assert "history.jsonl" in {Path(p).name for p in userdata.migrate(dest)}


def test_model_is_hard_linked_not_copied(tmp_path, monkeypatch):
    repo = _old_repo(tmp_path)
    (repo / "models").mkdir()
    ck = repo / "models" / config.VSR_CKPT_NAME
    ck.write_bytes(b"w" * 10)
    monkeypatch.setattr(config, "VSR_CKPT_SIZE", 10)
    monkeypatch.setattr(config, "IS_BUNDLE", False)
    monkeypatch.setattr(config, "ROOT", repo)
    monkeypatch.setattr(config, "LEGACY_ENV_FILE", tmp_path / "missing")
    dest = tmp_path / "support"
    dest.mkdir()
    userdata.migrate(dest)
    linked = dest / "models" / config.VSR_CKPT_NAME
    assert linked.exists() and os.stat(linked).st_ino == os.stat(ck).st_ino


def test_ensure_creates_private_dir(tmp_path, monkeypatch):
    d = tmp_path / "Lippy"
    monkeypatch.setattr(config, "USER_DATA_DIR", d)
    monkeypatch.setattr(config, "IS_BUNDLE", True)
    monkeypatch.delenv("LIPPY_MIGRATE_FROM", raising=False)
    monkeypatch.setattr(config, "LEGACY_ENV_FILE", tmp_path / "missing")
    userdata.ensure()
    assert (d / "models").is_dir() and (d / "wake").is_dir()
    assert stat.S_IMODE(os.stat(d).st_mode) == 0o700


def test_user_phrases_and_dictionary_extend_the_shipped_ones(tmp_path, monkeypatch):
    up, ud = tmp_path / "phrases.yaml", tmp_path / "dictionary.txt"
    monkeypatch.setattr(config, "USER_PHRASES_FILE", up)
    monkeypatch.setattr(config, "USER_DICTIONARY_FILE", ud)
    shipped = snap.load_phrases()
    up.write_text("my_deploy: Deploy the staging branch.\n")
    ud.write_text("# mine\nKubernetes\nZanzibar\n")
    merged = snap.load_phrases()
    assert merged["my_deploy"] == "Deploy the staging branch." and set(shipped) <= set(merged)
    words = cleanup._load_dictionary()
    assert "Zanzibar" in words and words[: len(cleanup._load_dictionary(config.DICTIONARY_FILE))] == \
        cleanup._load_dictionary(config.DICTIONARY_FILE)
