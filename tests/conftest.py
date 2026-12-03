import os
import tempfile

# Before any lippy import: config.USER_DATA_DIR must never be the real
# ~/Library/Application Support/Lippy during tests.
os.environ["LIPPY_DATA_DIR"] = tempfile.mkdtemp(prefix="lippy-test-data-")
for _v in ("LIPPY_MODEL_URL", "LIPPY_MODEL_SHA256", "LIPPY_MODEL_SIZE", "LIPPY_MIGRATE_FROM"):
    os.environ.pop(_v, None)

import pytest


@pytest.fixture(autouse=True)
def _no_live_jev(monkeypatch):
    """Tests must never call the real Jev API, even if TYPESAFE_API_KEY is set on this machine."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)


@pytest.fixture(autouse=True)
def _isolated_memory(monkeypatch, tmp_path):
    """Tests must never read or write the user's real learned corrections."""
    monkeypatch.setenv("LIPPY_MEMORY_FILE", str(tmp_path / "memory.json"))


@pytest.fixture(autouse=True)
def _isolated_history(monkeypatch, tmp_path):
    """Tests must never read or write the user's real transcription history."""
    monkeypatch.setenv("LIPPY_HISTORY_FILE", str(tmp_path / "history.jsonl"))


@pytest.fixture(autouse=True)
def _default_features(monkeypatch):
    """Tests start from the shipped defaults, whatever LIPPY_* is set on this machine."""
    from lippy import config
    for name, value in (("ORG", ""), ("DEMO_MODE", False), ("AIRPODS_ENABLED", False),
                        ("STAGE_ENABLED", False), ("JEV_ENABLED", False)):
        monkeypatch.setattr(config, name, value)


class _MemoryStore:
    def __init__(self):
        self.value = None

    def get(self):
        return self.value

    def set(self, v):
        self.value = v

    def delete(self):
        self.value = None


@pytest.fixture(autouse=True)
def _isolated_account(monkeypatch):
    """Tests must never touch the real Keychain or a real Lippy backend."""
    from lippy import account, cleanup
    monkeypatch.delenv("LIPPY_BACKEND_URL", raising=False)
    monkeypatch.delenv("LIPPY_BACKEND_ANON_KEY", raising=False)
    monkeypatch.setattr(account, "_store", _MemoryStore())
    account._reset()
    cleanup.reset_client()
    yield
    account._reset()
    cleanup.reset_client()


@pytest.fixture(autouse=True)
def _isolated_settings(monkeypatch, tmp_path):
    """Each test gets an empty settings.json (lippy/settings.py) in its own temp dir."""
    from lippy import settings
    f = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "path", lambda: f)
    settings._reset_for_tests()
    yield
    settings._reset_for_tests()
