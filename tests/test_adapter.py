"""Fast tests for lippy/adapter.py on a tiny dummy model (no big weights needed)."""
from __future__ import annotations

import json
import threading

import numpy as np
import pytest
import torch
from torch import nn

from lippy import adapter, settings
from lippy.adapter import LoRALinear, Sample


class _FF(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w_1 = nn.Linear(d, 2 * d)
        self.w_2 = nn.Linear(2 * d, d)

    def forward(self, x):
        return self.w_2(torch.relu(self.w_1(x)))


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.linear_q, self.linear_v, self.linear_out = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        return self.linear_out(self.linear_q(x) * self.linear_v(x))


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn, self.feed_forward = _Attn(d), _FF(d)

    def forward(self, x):
        return x + self.feed_forward(x + self.self_attn(x))


class _Tiny(nn.Module):
    def __init__(self, d=8, n=3):
        super().__init__()
        self.blocks = nn.ModuleList(_Block(d) for _ in range(n))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x


def test_lora_starts_as_identity_and_counts_params():
    torch.manual_seed(0)
    m = _Tiny()
    x = torch.randn(2, 5, 8)
    before = m(x)
    names = adapter.attach_lora(list(m.blocks)[-2:], rank=4, alpha=8)
    assert len(names) == 2 * 5          # q, v, out, w_1, w_2 per block (no macaron FF here)
    assert torch.allclose(m(x), before)  # B = 0 at init
    assert isinstance(m.blocks[2].self_attn.linear_q, LoRALinear)
    assert not isinstance(m.blocks[0].self_attn.linear_q, LoRALinear)
    # trainable = only LoRA; per Linear: r * (in + out)
    expect = 2 * (3 * 4 * (8 + 8) + 4 * (8 + 16) + 4 * (16 + 8))
    assert adapter.count_lora_params(m) == expect
    # idempotent
    assert adapter.attach_lora(list(m.blocks)[-2:], rank=4, alpha=8) == names
    assert adapter.count_lora_params(m) == expect


def test_lora_enable_disable_and_state_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = _Tiny()
    adapter.attach_lora(list(m.blocks)[-1:], rank=2, alpha=4)
    x = torch.randn(1, 3, 8)
    base = m(x).detach()
    for p in adapter.lora_parameters(m):
        nn.init.normal_(p)
    tuned = m(x).detach()
    assert not torch.allclose(tuned, base)
    adapter.set_lora_enabled(m, False)
    assert torch.allclose(m(x), base)
    adapter.set_lora_enabled(m, True)

    state = adapter.lora_state(m)
    torch.manual_seed(0)
    m2 = _Tiny()                                   # same base weights as m
    adapter.attach_lora(list(m2.blocks)[-1:], rank=2, alpha=4)
    adapter.load_lora_state(m2, state)
    assert torch.allclose(m2(x), tuned)

    m3 = _Tiny()
    adapter.attach_lora(list(m3.blocks)[-2:], rank=2, alpha=4)   # different layout
    with pytest.raises(ValueError):
        adapter.load_lora_state(m3, state)


class _DummyTask:
    """Minimal task: a tiny model, 'decode' = fixed strings depending on whether LoRA is on."""

    def __init__(self, adapted_text):
        self.model = _Tiny()
        adapter.attach_lora(list(self.model.blocks)[-1:], rank=2, alpha=4)
        self.config = dict(rank=2, alpha=4, last_n=1, targets=list(adapter.ADAPTER_TARGETS))
        self.on = True
        self.adapted_text = adapted_text

    def prepare(self, s):
        return {"x": torch.randn(1, 4, 8), "y": torch.zeros(1, 4, 8)}

    def losses(self, item):
        out = self.model(item["x"])
        return ((out - item["y"]) ** 2).sum(), torch.zeros(())

    def decode(self, s):
        return self.adapted_text if self.on else "wrong words here"

    def set_enabled(self, on):
        self.on = on
        adapter.set_lora_enabled(self.model, on)

    def state(self):
        return adapter.lora_state(self.model)

    def n_params(self):
        return adapter.count_lora_params(self.model)


def _distinct(n, takes=1):
    return [Sample(f"s{i}_{t}", f"sentence number {chr(97 + i % 26)} {chr(97 + i // 26)}",
                   np.zeros((10, 96, 96), np.uint8)) for i in range(n) for t in range(takes)]


def _samples(n):
    return [Sample(f"s{i}", "right words here", np.zeros((10, 96, 96), np.uint8)) for i in range(n)]


def test_fit_gates_on_holdout_wer_and_saves(tmp_path):
    task = _DummyTask("right words here")
    seen = []
    res = adapter.fit(task, _samples(8), _samples(2), epochs=2, accum=4,
                      on_progress=lambda f, m: seen.append(f))
    assert res.improved and res.base_wer == pytest.approx(1 / 3) and res.adapted_wer == 0.0
    assert res.steps == 4 and seen[-1] == pytest.approx(1.0)
    meta = adapter.save(task, res, "ckpt.pth", tmp_path)
    assert (tmp_path / adapter.ADAPTER_FILE).exists()
    assert json.loads((tmp_path / adapter.ADAPTER_META).read_text())["improved"] is True
    assert meta["n_train"] == 8 and meta["n_holdout"] == 1 and meta["n_holdout_clips"] == 2   # 1 sentence, 2 takes

    # load onto a fresh model; wrong checkpoint name is refused
    m = _Tiny()
    assert adapter.attach_saved(m, list(m.blocks), tmp_path, checkpoint="other.pth") is None
    got = adapter.attach_saved(m, list(m.blocks), tmp_path, checkpoint="ckpt.pth")
    assert got["rank"] == 2 and len(adapter.lora_modules(m)) == 5


def test_fit_no_improvement():
    task = _DummyTask("wrong words here")   # adapted == base
    res = adapter.fit(task, _samples(8), _samples(2), epochs=1)
    assert not res.improved
    assert "No improvement" in res.message


def test_fit_cancel():
    ev = threading.Event()
    ev.set()
    with pytest.raises(InterruptedError):
        adapter.fit(_DummyTask("x"), _samples(8), _samples(2), epochs=1, cancel=ev)


def test_should_enable_and_split():
    assert adapter.should_enable(0.5, 0.4)
    assert not adapter.should_enable(0.5, 0.5)
    assert not adapter.should_enable(0.4, 0.5)
    tr, ho = adapter.split_holdout(_distinct(30))
    assert len(ho) == 3 and len(tr) == 27
    assert {s.id for s in tr}.isdisjoint({s.id for s in ho})
    tr, ho = adapter.split_holdout(_distinct(10))
    assert len(ho) == 2                      # ADAPTER_MIN_HOLDOUT
    assert [s.id for s in adapter.split_holdout(_distinct(30))[1]] == \
        [s.id for s in adapter.split_holdout(_distinct(30))[1]]   # deterministic


def test_corpus_wer():
    assert adapter.corpus_wer([("run the tests", "run the tests")]) == 0
    assert adapter.corpus_wer([("run the tests", "run tests"), ("a b", "a b")]) == pytest.approx(1 / 5)


def test_npz_loader(tmp_path):
    d = tmp_path / "contrib" / "me"
    d.mkdir(parents=True)
    np.savez(d / "a.npz", mouths=np.full((20, 96, 96), 7, np.uint8))
    (d / "a.json").write_text(json.dumps({"text": "open a pull request", "mode": "silent_natural"}))
    np.savez(d / "b.npz", crops=np.zeros((20, 96, 96, 1), np.uint8), truth=np.array("run the tests"))
    np.savez(d / "bad.npz", mouths=np.zeros((20, 10, 10), np.uint8))
    (d / "bad.json").write_text(json.dumps({"text": "x"}))
    got = {s.id: s for s in adapter.load_npz_dir(tmp_path / "contrib")}
    assert set(got) == {"me/a", "me/b"}
    assert got["me/a"].text == "open a pull request" and got["me/a"].condition == "silent_natural"
    assert got["me/b"].mouths.shape == (20, 96, 96) and got["me/b"].text == "run the tests"


def test_status_enable_disable(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "adapter_dir", lambda: tmp_path)
    st = adapter.status()
    assert st["exists"] is False and st["enabled"] is False and st["training"] is False
    assert adapter.enable() is False                       # nothing trained yet
    assert settings.get("adapter_enabled") is False
    task = _DummyTask("right words here")
    res = adapter.fit(task, _samples(8), _samples(2), epochs=1)
    adapter.save(task, res, "ckpt.pth", tmp_path)
    assert adapter.enable() is True and adapter.status()["enabled"] is True
    adapter.disable()
    assert adapter.status()["enabled"] is False and adapter.status()["exists"] is True
    adapter.delete()
    assert adapter.status()["exists"] is False


def test_run_tune_refuses_too_few_clips():
    with pytest.raises(ValueError):
        adapter.run_tune(_samples(3))


def test_split_holdout_groups_takes_of_a_sentence():
    items = _distinct(12, takes=3)              # 12 sentences x 3 takes (the recorder's conditions)
    items[0].text = "Sentence number A, A!"     # same sentence, different punctuation / case
    tr, ho = adapter.split_holdout(items)
    held = {adapter.sentence_key(s.text) for s in ho}
    assert held and held.isdisjoint({adapter.sentence_key(s.text) for s in tr})
    assert len(held) >= adapter.ADAPTER_MIN_HOLDOUT
    assert len(ho) == 3 * len(held)             # every take of a held-out sentence is held out
    assert len(ho) <= len(items) // 2
    assert [s.id for s in adapter.split_holdout(items)[1]] == [s.id for s in ho]


def test_split_holdout_one_sentence_cannot_be_held_out():
    tr, ho = adapter.split_holdout(_samples(10))     # every clip says the same sentence
    assert ho == [] and len(tr) == 10


def test_fit_counts_held_out_sentences_not_clips():
    task = _DummyTask("right words here")
    res = adapter.fit(task, _samples(8), _samples(4), epochs=1)
    assert res.n_holdout == 1 and res.n_holdout_clips == 4


def test_fit_gate_must_beat_previous_too():
    task = _DummyTask("right words here")
    prev = task.state()
    calls = []

    def decode(s):          # the previous adapter is perfect too: new one is not better than it
        calls.append(task.on)
        return "right words here" if task.on else "wrong words here"
    task.decode = decode
    task.load_state = lambda st: adapter.load_lora_state(task.model, st)
    res = adapter.fit(task, _samples(8), _samples(2), epochs=1, previous=prev)
    assert res.base_wer > 0 and res.adapted_wer == 0 and res.prev_wer == 0
    assert not res.improved and "Kept your current" in res.message
    assert len(res.prev_texts) == 2


def test_gate():
    assert adapter.gate(0.5, 0.4) and adapter.gate(0.5, 0.4, 0.45)
    assert not adapter.gate(0.5, 0.4, 0.4)          # ties with the current adapter: keep current
    assert not adapter.gate(0.3, 0.4, 0.5)          # better than current but worse than base


def test_weighted_loss_scales_supervised_term():
    class T(_DummyTask):
        def losses(self, item):
            self.seen.append(item["w"])
            return torch.tensor(1.0, requires_grad=True), torch.zeros(())

        def prepare(self, s):
            return {"w": s.weight}
    task = T("right words here")
    task.seen = []
    tr = _samples(8)
    for i, s in enumerate(tr):
        s.weight = 0.5 if i % 2 else 1.0
    adapter.fit(task, tr, _samples(2), epochs=1)
    assert sorted(task.seen) == [0.5] * 4 + [1.0] * 4


def test_commit_keeps_previous_and_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "adapter_dir", lambda: tmp_path)
    t1 = _DummyTask("right words here")
    r1 = adapter.fit(t1, _samples(8), _samples(2), epochs=1)
    assert adapter.commit(t1, r1, "ckpt.pth", tmp_path) and adapter.exists(tmp_path)
    assert adapter.current_state(tmp_path) is not None
    first = adapter.load_meta(tmp_path)["created"]
    # a losing run with a current adapter changes nothing on disk
    lose = adapter.TuneResult(False, 0.3, 0.3, 8, 1, 1, 0, 0, "x", prev_wer=0.1)
    assert adapter.commit(t1, lose, "ckpt.pth", tmp_path, had_previous=True) is False
    assert not adapter.can_rollback()
    # a winning one moves the current to previous/
    win = adapter.TuneResult(True, 0.3, 0.05, 8, 1, 1, 0, 0, "won", prev_wer=0.1)
    assert adapter.commit(t1, win, "ckpt.pth", tmp_path, had_previous=True)
    assert adapter.can_rollback() and adapter.load_meta(tmp_path)["message"] == "won"
    assert adapter.load_meta(tmp_path)["prev_wer"] == 0.1
    assert adapter.rollback() is True
    assert adapter.load_meta(tmp_path)["created"] == first and settings.get("adapter_enabled") is True
    assert adapter.load_meta(tmp_path / adapter.PREVIOUS_DIR)["message"] == "won"
    adapter.delete()
    assert not adapter.exists(tmp_path) and not adapter.can_rollback()


def test_shadow_shares_frozen_weights():
    """The training shadow shares the live prefix + heads (no copy) and never touches the live model."""
    from torch import nn

    class MBlock(_Block):
        def forward(self, x, mask):
            return super().forward(x), mask

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(8, 8)
            self.encoders = nn.ModuleList([MBlock(8) for _ in range(4)])
            self.after_norm = nn.LayerNorm(8)
            self.normalize_before = True

    class Live(nn.Module):
        def __init__(self):
            super().__init__()
            self.frontend, self.proj_encoder = nn.Identity(), nn.Identity()
            self.encoder, self.decoder, self.ctc = Enc(), nn.Linear(8, 8), nn.Linear(8, 8)
            self.sos = self.eos = 7
            self.odim = 8

    live = Live()
    lock = threading.Lock()
    shadow = adapter._ShadowE2E(live, 2, lock)
    assert shadow.decoder is live.decoder and shadow.ctc is live.ctc
    assert shadow.encoder.encoders[0].inner is live.encoder.encoders[0]
    assert shadow.encoder.encoders[3] is not live.encoder.encoders[3]
    adapter.attach_lora(list(shadow.encoder.encoders)[2:], rank=2, alpha=4)
    assert adapter.lora_modules(live) == []                  # live untouched
    own = {id(p) for p in shadow.parameters()}
    assert not any(id(p) in own for p in live.encoder.encoders[0].parameters())   # not registered
    x = torch.randn(1, 3, 8)
    with torch.no_grad():
        out, _ = shadow.encoder(x, None)
    assert out.shape == (1, 3, 8) and not lock.locked()
