"""Backend factory (lippy.vsr.make_reader) and USR 2.0 helpers, without loading any big weights."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch

from lippy import settings


class _FakeReader:
    def __init__(self, *a, **kw):
        self.kw = kw
        self.backend = "auto_avsr"


@pytest.fixture
def vsr(monkeypatch):
    from lippy import vsr as mod
    monkeypatch.setattr(mod, "LipReader", _FakeReader)
    return mod


def test_default_backend_is_auto_avsr(vsr):
    assert settings.get("vsr_backend") == "auto_avsr"
    assert settings.get("adapter_enabled") is False
    r = vsr.make_reader(device="cpu", beam_size=5)
    assert isinstance(r, _FakeReader) and r.kw["beam_size"] == 5


def test_usr2_missing_falls_back(vsr, monkeypatch):
    from lippy import vsr_usr
    monkeypatch.setattr(vsr_usr, "available", lambda size="large": False)
    settings.set("vsr_backend", "usr2")
    logs = []
    r = vsr.make_reader(device="cpu", log=logs.append)
    assert isinstance(r, _FakeReader)
    assert any("not installed" in m for m in logs)


def test_usr2_selected_when_available(vsr, monkeypatch):
    from lippy import vsr_usr

    class _U:
        backend = "usr2"

        def __init__(self, size, device, beam_size):
            self.size = size

    monkeypatch.setattr(vsr_usr, "available", lambda size="large": True)
    monkeypatch.setattr(vsr_usr, "UsrReader", _U)
    settings.update(vsr_backend="usr2", usr2_size="huge")
    r = vsr.make_reader(device="cpu")
    assert isinstance(r, _U) and r.size == "huge"


def test_usr2_load_error_falls_back(vsr, monkeypatch):
    from lippy import vsr_usr

    def boom(**kw):
        raise RuntimeError("bad weights")

    monkeypatch.setattr(vsr_usr, "available", lambda size="large": True)
    monkeypatch.setattr(vsr_usr, "UsrReader", boom)
    logs = []
    r = vsr.make_reader(device="cpu", backend="usr2", log=logs.append)
    assert isinstance(r, _FakeReader) and any("failed to load" in m for m in logs)


def test_unknown_backend(vsr):
    logs = []
    assert isinstance(vsr.make_reader(backend="nope", log=logs.append), _FakeReader)
    assert logs


def test_adapter_applied_only_when_enabled(vsr, monkeypatch):
    from lippy import adapter
    calls = []
    monkeypatch.setattr(adapter, "apply_saved", lambda r: calls.append(r) or {"created": "x"})
    vsr.make_reader()
    assert calls == []
    settings.set("adapter_enabled", True)
    r = vsr.make_reader(log=lambda m: None)
    assert calls == [r]


def test_adapter_failure_does_not_break_loading(vsr, monkeypatch):
    from lippy import adapter

    def boom(r):
        raise ValueError("corrupt")

    monkeypatch.setattr(adapter, "apply_saved", boom)
    settings.set("adapter_enabled", True)
    logs = []
    assert isinstance(vsr.make_reader(log=logs.append), _FakeReader)
    assert any("adapter failed" in m for m in logs)


def test_usr_preprocess_matches_auto_avsr_transform():
    from lippy import vsr_usr
    from lippy.vsr import VideoTransform
    m = np.random.default_rng(0).integers(0, 255, size=(5, 96, 96), dtype=np.uint8)
    ours = vsr_usr.preprocess(m)
    ref = VideoTransform(subset="test")(torch.from_numpy(m).float().unsqueeze(1)).squeeze(1)
    assert ours.shape == (5, 88, 88)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_usr_hyp_text_cleanup():
    from lippy import vsr_usr
    r = vsr_usr.UsrReader.__new__(vsr_usr.UsrReader)
    r.token_list = ["<blank>", "▁RUN", "▁THE", "▁TEST", "S", "<eos>"]
    H = types.SimpleNamespace
    raw = [H(yseq=[5, 1, 2, 3, 4, 5], score=-1.0), H(yseq=[5, 1, 2, 3, 4, 5], score=-2.0),
           H(yseq=[5, 1, 5], score=-3.0)]
    hyps = r._to_hyps(raw, nbest=5)
    assert [h.text for h in hyps] == ["run the tests", "run"]


def test_usr_import_isolation_keeps_auto_avsr_espnet():
    """Importing USR 2.0's espnet must leave Auto-AVSR's espnet modules in sys.modules untouched."""
    from lippy import vsr_usr
    import lippy.vsr  # noqa: F401  (imports Auto-AVSR's espnet)
    if not (vsr_usr.USR2_DIR / "espnet").is_dir():
        pytest.skip("USR 2.0 code not installed (tools/get_usr.sh)")
    before = sys.modules["espnet.nets.pytorch_backend.e2e_asr_conformer"]
    mods = vsr_usr._import_usr2()
    assert sys.modules["espnet.nets.pytorch_backend.e2e_asr_conformer"] is before
    assert "e2e_asr_transformer" in mods.E2E.__module__
    assert len(mods.token_list) == vsr_usr.USR2_ODIM
