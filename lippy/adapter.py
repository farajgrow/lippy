"""Personal tune-up: a small LoRA adapter on the Auto-AVSR encoder, trained on the user's own clips.

Design (internal research: "Five minutes of calibration buys a few points"):
  * LoRA (rank 8, alpha 16) on the last ADAPTER_LAST_N conformer blocks of the visual encoder:
    attention q / v / out projections and both macaron + main feed-forward layers (~0.9M params on
    a frozen 250M model). Everything else stays frozen; BatchNorm/dropout stay in eval mode.
  * Loss = the model's own 0.1 * CTC + 0.9 * attention (label-smoothed) loss on (mouth crops, text)
    pairs, + ADAPTER_KL_WEIGHT * KL(base || adapted) over the CTC and decoder posteriors, so the
    adapted model stays close to the frozen base (the base is the same model with LoRA switched off).
  * The frozen front of the network (ResNet front-end + first 12-N blocks) is run once per clip
    and cached, so each step only runs N blocks + the decoder: a few minutes on an M-series GPU.
  * Gate: hold out ~10% of the clips (at least 2), decode them with beam search with and without the
    adapter, and only switch it on if held-out WER goes down. Otherwise report "no improvement".
  * Saved to <USER_DATA_DIR>/adapter/{adapter.pt, adapter.json}; lippy/vsr.make_reader applies it
    when settings "adapter_enabled" is on and the file matches the loaded checkpoint.

Data: the recorder's <USER_DATA_DIR>/contrib/<speaker>/*.npz (+ same-name .json label) and the dev
recordings/*.mp4 + .json sidecars ({"truth": ...}); see load_samples().

Licence note: an adapter trained on top of the Auto-AVSR checkpoint is a derivative of those
non-commercial weights; it stays on the user's Mac (MODEL_LICENSE.md).

UI entry points: tune(), status(), enable(), disable(), delete(), apply_saved(), set_active(),
rollback().

Learning from use (lippy/learn.py) adds, all optional and backward-compatible:
  * Sample.weight: the label's quality (an edited / picked dictation 1.0, a nod-accepted one less);
    the supervised loss of each clip is scaled by it (the KL term is not).
  * A three-way gate: with a current adapter, a new one is only kept if it beats BOTH the base
    model and the current adapter on the same held-out clips; the one it replaces is kept in
    adapter/previous/ for rollback().
  * Shared weights: given the app's live reader, training builds a "shadow" model that reuses the
    live model's frozen front (ResNet + first 12-N blocks, decoder, CTC head) instead of loading a
    second ~1 GB copy. Only the last N blocks (+ final norm) are copied. The shared front runs under
    the app's reader lock, so it never runs concurrently with a dictation.
"""
from __future__ import annotations

import json
import math
import random
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn

from lippy import config

# --- constants -----------------------------------------------------------------------
ADAPTER_RANK = 8
ADAPTER_ALPHA = 16.0
ADAPTER_LAST_N = 6                 # conformer blocks (of 12) that get LoRA
ADAPTER_TARGETS = ("self_attn.linear_q", "self_attn.linear_v", "self_attn.linear_out",
                   "feed_forward.w_1", "feed_forward.w_2",
                   "feed_forward_macaron.w_1", "feed_forward_macaron.w_2")
ADAPTER_LR = 1e-3
ADAPTER_EPOCHS = 8
ADAPTER_ACCUM = 4                  # clips per optimiser step
ADAPTER_KL_WEIGHT = 0.1
ADAPTER_HOLDOUT_FRAC = 0.10
ADAPTER_MIN_HOLDOUT = 2
ADAPTER_MIN_TRAIN = 8              # refuse to train on fewer clips
ADAPTER_MIN_GAIN = 1e-9            # held-out WER must drop by more than this to switch on
ADAPTER_EVAL_BEAM = 10
ADAPTER_FILE = "adapter.pt"
ADAPTER_META = "adapter.json"
PREVIOUS_DIR = "previous"           # adapter/previous/: the adapter the current one replaced (rollback)
KL_CACHE_MAX = 150                  # above this many training clips, KL targets are computed per step
                                    # (caching them costs ~2 MB per clip: 5000-way posteriors per frame)
CTC_WEIGHT = 0.1
LABEL_SMOOTHING = 0.1


def adapter_dir() -> Path:
    return Path(config.USER_DATA_DIR) / "adapter"


def contrib_dir() -> Path:
    return Path(config.USER_DATA_DIR) / "contrib"


# --- LoRA ------------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """y = W x + b + (alpha / r) * B A x, with W, b frozen and B initialised to zero."""

    def __init__(self, base: nn.Linear, rank: int = ADAPTER_RANK, alpha: float = ADAPTER_ALPHA):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.enabled = True

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.enabled:
            y = y + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scale
        return y


def _get(module: nn.Module, dotted: str) -> Optional[nn.Module]:
    for part in dotted.split("."):
        module = getattr(module, part, None)
        if module is None:
            return None
    return module


def attach_lora(blocks: Sequence[nn.Module], targets: Iterable[str] = ADAPTER_TARGETS,
                rank: int = ADAPTER_RANK, alpha: float = ADAPTER_ALPHA) -> list[str]:
    """Wrap block.<target> nn.Linear layers in LoRALinear (idempotent). Returns '<i>.<target>' names."""
    names = []
    for i, block in enumerate(blocks):
        for t in targets:
            parent_name, _, attr = t.rpartition(".")
            parent = _get(block, parent_name) if parent_name else block
            if parent is None:
                continue
            lin = getattr(parent, attr, None)
            if isinstance(lin, LoRALinear):
                names.append(f"{i}.{t}")
                continue
            if not isinstance(lin, nn.Linear):
                continue
            setattr(parent, attr, LoRALinear(lin, rank, alpha))
            names.append(f"{i}.{t}")
    return names


def lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear)]


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for _, m in lora_modules(model) for p in (m.lora_a, m.lora_b)]


def lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for n, m in lora_modules(model):
        out[f"{n}.lora_a"] = m.lora_a.detach().cpu().clone()
        out[f"{n}.lora_b"] = m.lora_b.detach().cpu().clone()
    return out


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    mods = dict(lora_modules(model))
    expected = {f"{n}.{w}" for n in mods for w in ("lora_a", "lora_b")}
    if set(state) != expected:
        missing, extra = sorted(expected - set(state))[:3], sorted(set(state) - expected)[:3]
        raise ValueError(f"adapter does not fit this model (missing {missing}, unexpected {extra})")
    with torch.no_grad():
        for key, t in state.items():
            name, _, w = key.rpartition(".")
            p = getattr(mods[name], w)
            if p.shape != t.shape:
                raise ValueError(f"adapter shape mismatch at {key}: {tuple(t.shape)} vs {tuple(p.shape)}")
            p.copy_(t.to(p.device, p.dtype))


def set_lora_enabled(model: nn.Module, on: bool) -> None:
    for _, m in lora_modules(model):
        m.enabled = on


def count_lora_params(model: nn.Module) -> int:
    return sum(p.numel() for p in lora_parameters(model))


def reset_lora(model: nn.Module) -> None:
    """Back to the identity adapter (A random, B zero), as freshly attached."""
    with torch.no_grad():
        for _, m in lora_modules(model):
            nn.init.kaiming_uniform_(m.lora_a, a=math.sqrt(5))
            m.lora_b.zero_()
            m.enabled = True


# --- shared-weight training model ------------------------------------------------------
class _Locked(nn.Module):
    """Runs a module it does NOT own (not registered: .to(), .parameters(), .train() on the
    shadow never reach it) while holding `lock`, so it never runs alongside a live dictation."""

    def __init__(self, inner: nn.Module, lock=None):
        super().__init__()
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "_lock", lock)

    def forward(self, *args, **kw):
        if self._lock is None:
            return self.inner(*args, **kw)
        with self._lock:
            return self.inner(*args, **kw)


class _ShadowEncoder(nn.Module):
    """The live ConformerEncoder's forward, over [locked shared prefix blocks] + [own suffix copies]."""

    def __init__(self, live_enc: nn.Module, split: int, lock=None):
        import copy
        super().__init__()
        blocks = list(live_enc.encoders)
        self.embed = _Locked(live_enc.embed, lock)
        self.encoders = nn.ModuleList([_Locked(b, lock) for b in blocks[:split]] +
                                      [copy.deepcopy(b) for b in blocks[split:]])
        self.after_norm = copy.deepcopy(live_enc.after_norm)
        self.normalize_before = getattr(live_enc, "normalize_before", True)

    def forward(self, xs, masks):
        xs = self.embed(xs)
        for blk in self.encoders:
            xs, masks = blk(xs, masks)
        if isinstance(xs, tuple):
            xs = xs[0]
        if self.normalize_before:
            xs = self.after_norm(xs)
        return xs, masks


class _ShadowE2E(nn.Module):
    """Auto-AVSR's E2E with the frozen front shared from the live model (locked), its own copy of
    the last N encoder blocks, and the live decoder + CTC head shared as-is (frozen, CPU)."""

    def __init__(self, live: nn.Module, split: int, lock=None):
        super().__init__()
        self.frontend = _Locked(live.frontend, lock)
        self.proj_encoder = _Locked(live.proj_encoder, lock)
        self.encoder = _ShadowEncoder(live.encoder, split, lock)
        self.decoder = live.decoder          # registered (so requires_grad_(False) reaches it) but
        self.ctc = live.ctc                  # never moved: AutoAvsrTask(heads_device="cpu")
        for k in ("sos", "eos", "odim", "blank", "ignore_id"):
            if hasattr(live, k):
                setattr(self, k, getattr(live, k))

    def scorers(self):
        from espnet.nets.scorers.ctc import CTCPrefixScorer   # noqa: PLC0415  (Auto-AVSR)
        return dict(decoder=self.decoder, ctc=CTCPrefixScorer(self.ctc, self.eos))


def shadow_reader(live, lock=None, last_n: int = ADAPTER_LAST_N, beam_size: int = ADAPTER_EVAL_BEAM):
    """A LipReader-like object for training that shares the live reader's frozen weights.

    Extra memory: the last `last_n` conformer blocks + final norm (~40% of the encoder, ~25% of
    the model) instead of a second full model. The shared parts run under `lock` (the app's
    reader lock). The live model is never modified: LoRA is attached to the copies only.
    """
    import copy
    blocks = list(live.model.encoder.encoders)
    shadow = copy.copy(live)                 # shares text/video transforms, device, ckpt
    shadow.model = _ShadowE2E(live.model, len(blocks) - last_n, lock).eval()
    for part in (shadow.model.encoder.encoders[len(blocks) - last_n:], shadow.model.encoder.after_norm):
        part.to(live.device)
    for p in list(shadow.model.decoder.parameters()) + list(shadow.model.ctc.parameters()):
        p.requires_grad_(False)              # no gradients ever accumulate on shared weights
    shadow.beam_size = beam_size
    shadow._decoder = shadow._make_decoder(beam_size)
    shadow._tracker = None
    shadow.adapter_meta = None
    shadow.last_timing = {}
    return shadow


# --- data ------------------------------------------------------------------------------
@dataclass
class Sample:
    id: str
    text: str
    mouths: np.ndarray                     # (T,96,96) uint8
    condition: str = ""
    meta: dict = field(default_factory=dict)
    weight: float = 1.0                    # label quality: scales this clip's supervised loss


def _label(meta: dict) -> str:
    for k in ("truth", "text", "label", "prompt", "sentence"):
        v = meta.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _npz_mouths(path: Path) -> Optional[np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        for k in ("mouths", "mouth", "crops", "frames", *z.files):
            if k in z.files:
                a = z[k]
                if a.ndim == 3 and a.shape[1:] == (96, 96):
                    return a.astype(np.uint8)
                if a.ndim == 4 and a.shape[1:3] == (96, 96):   # (T,96,96,1|3)
                    return (a[..., 0] if a.shape[-1] == 1 else a.mean(-1)).astype(np.uint8)
    return None


def load_npz_dir(root: Path) -> list[Sample]:
    """<root>/**/*.npz with a same-name .json label (or text/truth stored inside the npz)."""
    out = []
    for npz in sorted(Path(root).rglob("*.npz")):
        try:
            side = npz.with_suffix(".json")
            meta = json.loads(side.read_text()) if side.exists() else {}
            text = _label(meta)
            if not text:
                with np.load(npz, allow_pickle=False) as z:
                    for k in ("truth", "text", "label"):
                        if k in z.files:
                            text = str(z[k]); break
            mouths = _npz_mouths(npz)
            if text and mouths is not None and len(mouths) >= 3:
                out.append(Sample(f"{npz.parent.name}/{npz.stem}", text, mouths,
                                  str(meta.get("condition") or meta.get("mode") or ""), meta))
        except Exception as e:  # noqa: BLE001  (one bad clip must not stop the tune-up)
            print(f"[adapter] skip {npz}: {e!r}", file=sys.stderr)
    return out


def crop_video(mp4: Path, tracker_factory=None, cache_dir: Optional[Path] = None) -> Optional[np.ndarray]:
    """Mouth crops for a video with Lippy's own cropper (lippy/capture.py), cached by mtime."""
    cache = None
    if cache_dir is not None:
        cache = Path(cache_dir) / f"{mp4.stem}.{int(mp4.stat().st_mtime)}.npz"
        if cache.exists():
            try:
                return _npz_mouths(cache)
            except Exception:  # noqa: BLE001
                pass
    from lippy.capture import FaceTracker, crop_sequence
    from lippy.vsr import read_video

    frames = read_video(mp4)
    tracker = tracker_factory() if tracker_factory else FaceTracker()
    try:
        lms = [tracker(f) for f in frames]
    finally:
        if not tracker_factory:
            tracker.close()
    mouths = crop_sequence(frames, lms)
    if mouths is not None and cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, mouths=mouths)
    return mouths


def load_video_dir(root: Path, cache_dir: Optional[Path] = None, pattern: str = "*.mp4") -> list[Sample]:
    """<root>/*.mp4 + .json sidecars {"truth", "condition"} (tools/record_clip.py format)."""
    from lippy.capture import FaceTracker

    out, tracker = [], None
    for mp4 in sorted(Path(root).glob(pattern)):
        side = mp4.with_suffix(".json")
        if not side.exists():
            continue
        try:
            meta = json.loads(side.read_text())
            text = _label(meta)
            if not text:
                continue
            if tracker is None:
                tracker = FaceTracker()
            fresh = FaceTracker()     # tracking state must not leak between clips
            try:
                mouths = crop_video(mp4, lambda: fresh, cache_dir)
            finally:
                fresh.close()
            if mouths is not None and len(mouths) >= 3:
                out.append(Sample(mp4.stem, text, mouths, str(meta.get("condition") or ""), meta))
        except Exception as e:  # noqa: BLE001
            print(f"[adapter] skip {mp4}: {e!r}", file=sys.stderr)
    if tracker is not None:
        tracker.close()
    return out


def load_samples(sources: Optional[Iterable[str | Path]] = None) -> list[Sample]:
    """Default sources: <USER_DATA_DIR>/contrib (npz) + <USER_DATA_DIR>/recordings (mp4)."""
    if sources is None:
        sources = [contrib_dir(), config.RECORDINGS_DIR]
    out: list[Sample] = []
    for src in sources:
        src = Path(src)
        if not src.exists():
            continue
        if any(src.rglob("*.npz")):
            out += load_npz_dir(src)
        if any(src.glob("*.mp4")):
            out += load_video_dir(src, cache_dir=adapter_dir() / "crops")
    return out


def sentence_key(text: str) -> str:
    """Normalised label text: every take of the same sentence has the same key."""
    return " ".join(_norm_words(text))


def n_sentences(samples: Iterable[Sample]) -> int:
    return len({sentence_key(s.text) for s in samples})


def split_holdout(samples: Sequence[Sample], frac: float = ADAPTER_HOLDOUT_FRAC,
                  min_holdout: int = ADAPTER_MIN_HOLDOUT, seed: int = 0) -> tuple[list[Sample], list[Sample]]:
    """Deterministic split -> (train, holdout), grouped by sentence: all takes of a sentence (same
    normalised label) land on the same side, so held-out sentences were never trained on in any
    form. Sentences are shuffled (seeded) and held out until the holdout has at least
    max(min_holdout, round(frac * n)) clips and min_holdout sentences, never more than half the clips."""
    items = list(samples)
    groups: dict[str, list[Sample]] = {}
    for s in items:
        groups.setdefault(sentence_key(s.text), []).append(s)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = max(min_holdout, int(round(frac * len(items))))
    held: set[str] = set()
    n_held = 0
    for k in keys:
        if n_held >= target and len(held) >= min_holdout:
            break
        if n_held + len(groups[k]) > len(items) // 2:
            continue
        held.add(k)
        n_held += len(groups[k])
    train = [s for s in items if sentence_key(s.text) not in held]
    holdout = [s for s in items if sentence_key(s.text) in held]
    return train, holdout


# --- WER + gating ------------------------------------------------------------------------
def _norm_words(s: str) -> list[str]:
    import re
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> float:
    errs = words = 0
    for ref, hyp in pairs:
        r, h = _norm_words(ref), _norm_words(hyp)
        prev = list(range(len(h) + 1))
        for i, rw in enumerate(r, 1):
            cur = [i] + [0] * len(h)
            for j, hw in enumerate(h, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
            prev = cur
        errs += prev[-1]
        words += len(r)
    return errs / words if words else 0.0


def should_enable(base_wer: float, adapted_wer: float, min_gain: float = ADAPTER_MIN_GAIN) -> bool:
    return adapted_wer < base_wer - min_gain


# --- the Auto-AVSR task ----------------------------------------------------------------------
class AutoAvsrTask:
    """Wraps a lippy.vsr.LipReader for adapter training: cached frozen prefix, losses, decoding."""

    def __init__(self, reader, last_n: int = ADAPTER_LAST_N, rank: int = ADAPTER_RANK,
                 alpha: float = ADAPTER_ALPHA, targets: Sequence[str] = ADAPTER_TARGETS,
                 heads_device=None, fresh: bool = False):
        """heads_device: where the decoder + CTC head run while training. None = reader.device
        (moved there, the original behaviour); a shadow reader (shadow_reader) passes "cpu" so the
        decoder it shares with the live reader is never moved. fresh: re-initialise LoRA weights
        that were already attached (a shadow copies the live adapter's blocks)."""
        self.reader = reader
        self.model = reader.model
        self.device = reader.device
        self.heads_device = torch.device(heads_device) if heads_device is not None else self.device
        self._move_heads = heads_device is None
        self.cache_base = True     # fit() turns this off for big training sets (KL_CACHE_MAX)
        blocks = list(self.model.encoder.encoders)
        self.split = len(blocks) - last_n
        self.prefix_blocks, self.suffix_blocks = blocks[:self.split], blocks[self.split:]
        self.names = attach_lora(self.suffix_blocks, targets, rank, alpha)
        if fresh:
            reset_lora(self.model)
        for p in self.model.parameters():
            p.requires_grad_(False)
        for p in lora_parameters(self.model):
            p.requires_grad_(True)
        self.model.encoder.to(self.device)
        if self._move_heads:
            for part in (self.model.decoder, self.model.ctc):
                part.to(self.device)
        self.model.eval()
        self.config = dict(rank=rank, alpha=alpha, last_n=last_n, targets=list(targets))

    # frozen part, run once per clip
    def _train_devices(self) -> None:
        if self._move_heads:
            for part in (self.model.decoder, self.model.ctc):
                part.to(self.device)

    @torch.no_grad()
    def prepare(self, s: Sample) -> dict:
        self._train_devices()
        x = torch.from_numpy(np.ascontiguousarray(s.mouths)).float().unsqueeze(1)
        x = self.reader.video_transform(x).to(self.device)
        h = self.model.proj_encoder(self.model.frontend(x.unsqueeze(0)))
        h = self.model.encoder.embed(h)
        for blk in self.prefix_blocks:
            h, _ = blk(h, None)
        ids = self.reader.text_transform.tokenize(s.text.upper()).to(self.heads_device)
        item = {"h": h, "ids": ids}
        if self.cache_base:
            item["base_ctc"], item["base_dec"] = self._base(item)
        return item

    @torch.no_grad()
    def _base(self, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """CTC + decoder posteriors of the base model (LoRA off): the KL target."""
        set_lora_enabled(self.model, False)
        try:
            ctc_lp, dec_lp = self._heads(item)
        finally:
            set_lora_enabled(self.model, True)
        return ctc_lp.detach(), dec_lp.detach()

    def _encode_suffix(self, item: dict) -> torch.Tensor:
        h = item["h"]
        for blk in self.suffix_blocks:
            h, _ = blk(h, None)
        x = h[0] if isinstance(h, tuple) else h
        return self.model.encoder.after_norm(x)

    def _heads(self, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self._encode_suffix(item).to(self.heads_device)             # 1,T,768
        ctc_lp = torch.log_softmax(self.model.ctc.ctc_lo(enc), dim=-1)    # 1,T,V
        ids = item["ids"]
        sos = torch.tensor([self.model.sos], device=ids.device)
        ys_in = torch.cat([sos, ids]).unsqueeze(0)
        L = ys_in.shape[1]
        mask = torch.tril(torch.ones(L, L, dtype=torch.bool, device=ids.device)).unsqueeze(0)
        dec, _ = self.model.decoder(ys_in, mask, enc, None)
        return ctc_lp, torch.log_softmax(dec, dim=-1)                     # 1,L+1,V

    def losses(self, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
        self._train_devices()
        ctc_lp, dec_lp = self._heads(item)
        ids = item["ids"]
        # CTC on CPU (not every torch build has an MPS ctc_loss); autograd crosses devices fine.
        T = ctc_lp.shape[1]
        loss_ctc = nn.functional.ctc_loss(
            ctc_lp.transpose(0, 1).cpu(), ids.cpu().unsqueeze(0), torch.tensor([T]),
            torch.tensor([len(ids)]), blank=0, reduction="sum", zero_infinity=True).to(ctc_lp.device)
        eos = torch.tensor([self.model.eos], device=ids.device)
        ys_out = torch.cat([ids, eos])
        V = dec_lp.shape[-1]
        true = torch.full_like(dec_lp[0], LABEL_SMOOTHING / (V - 1))
        true.scatter_(1, ys_out.unsqueeze(1), 1.0 - LABEL_SMOOTHING)
        loss_att = -(true * dec_lp[0]).sum()                              # per utterance, like upstream
        sup = CTC_WEIGHT * loss_ctc + (1 - CTC_WEIGHT) * loss_att
        if "base_ctc" in item:
            base_ctc, base_dec = item["base_ctc"], item["base_dec"]
        else:                       # not cached (big training set): one extra no-grad pass
            base_ctc, base_dec = self._base(item)
        kl = _kl(base_ctc, ctc_lp) + _kl(base_dec, dec_lp)
        return sup, kl

    def decode(self, s: Sample) -> str:
        # beam search runs on CPU in LipReader (decoder + CTC prefix scorer); training moved them
        if self._move_heads:
            for part in (self.model.decoder, self.model.ctc):
                part.to("cpu")
        hyps = self.reader.transcribe_mouths(s.mouths, nbest=1)
        return hyps[0].text if hyps else ""

    def load_state(self, state: dict) -> None:
        load_lora_state(self.model, state)

    def set_enabled(self, on: bool) -> None:
        set_lora_enabled(self.model, on)

    def state(self) -> dict:
        return lora_state(self.model)

    def n_params(self) -> int:
        return count_lora_params(self.model)


def _kl(base_lp: torch.Tensor, new_lp: torch.Tensor) -> torch.Tensor:
    """KL(base || new), summed over the vocabulary, summed over positions (same scale as the losses)."""
    return (base_lp.exp() * (base_lp - new_lp)).sum()


# --- training loop (generic over the task, so it is testable on a tiny model) ---------------
@dataclass
class TuneResult:
    improved: bool
    base_wer: float
    adapted_wer: float
    n_train: int
    n_holdout: int                                # distinct held-out SENTENCES (not clips)
    steps: int
    train_s: float
    total_s: float
    message: str
    holdout: list = field(default_factory=list)   # [(id, truth, base_text, adapted_text)]
    meta: dict = field(default_factory=dict)
    prev_wer: Optional[float] = None              # the current adapter on the same held-out clips
    prev_texts: list = field(default_factory=list)  # its readings, in holdout order
    kept: bool = False                            # set by tune(): the new adapter is now the active one
    n_holdout_clips: int = 0                      # held-out clips (takes); n_holdout counts sentences


Progress = Callable[[float, str], None]


def gate(base_wer: float, new_wer: float, prev_wer: Optional[float] = None,
         min_gain: float = ADAPTER_MIN_GAIN) -> bool:
    """Keep a new adapter only if it beats the base model AND (if there is one) the current adapter."""
    return should_enable(base_wer, new_wer, min_gain) and (
        prev_wer is None or should_enable(prev_wer, new_wer, min_gain))


def gate_message(base_wer: float, new_wer: float, prev_wer: Optional[float], improved: bool) -> str:
    if prev_wer is None:
        return (f"Tuned: held-out word error rate {base_wer:.0%} -> {new_wer:.0%}." if improved else
                f"No improvement on your held-out clips ({base_wer:.0%} -> {new_wer:.0%}); left off.")
    if improved:
        return (f"Tuned: held-out word error rate {prev_wer:.0%} -> {new_wer:.0%} "
                f"(standard model {base_wer:.0%}).")
    return (f"Kept your current tune-up: the new one wasn't better on your held-out clips "
            f"({new_wer:.0%} vs {prev_wer:.0%} now, standard model {base_wer:.0%}).")


def _check(cancel: Optional[threading.Event]) -> None:
    if cancel is not None and cancel.is_set():
        raise InterruptedError("tune-up cancelled")


def fit(task, train: Sequence[Sample], holdout: Sequence[Sample], epochs: int = ADAPTER_EPOCHS,
        lr: float = ADAPTER_LR, kl_weight: float = ADAPTER_KL_WEIGHT, accum: int = ADAPTER_ACCUM,
        on_progress: Optional[Progress] = None, cancel: Optional[threading.Event] = None,
        seed: int = 0, previous: Optional[dict] = None) -> TuneResult:
    """Train task's LoRA on `train`, compare base vs adapted WER on `holdout`.

    Each clip's supervised loss is scaled by its Sample.weight (label quality). previous: the
    current adapter's LoRA state; if given it is decoded on the same holdout too and the new
    adapter must beat it as well as the base model (gate()). The task is left holding the NEW
    weights either way."""
    t_start = time.perf_counter()
    prog = on_progress or (lambda f, msg: None)
    torch.manual_seed(seed)
    if hasattr(task, "cache_base"):
        task.cache_base = len(train) <= KL_CACHE_MAX
    prog(0.0, "Preparing clips…")
    prepared = []
    for i, s in enumerate(train):
        _check(cancel)
        prepared.append(task.prepare(s))
        prog(0.1 * (i + 1) / len(train), "Preparing clips…")
    weights = [max(0.0, float(getattr(s, "weight", 1.0) or 0.0)) for s in train]
    params = [p for p in lora_parameters(task.model)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    total_steps = max(1, epochs * math.ceil(len(prepared) / accum))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / max(1, total_steps // 10)) * max(0.0, 1 - k / total_steps))
    rng = random.Random(seed)
    order = list(range(len(prepared)))
    step = 0
    t_train = time.perf_counter()
    for ep in range(epochs):
        rng.shuffle(order)
        for b in range(0, len(order), accum):
            _check(cancel)
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for j in order[b:b + accum]:
                sup, kl = task.losses(prepared[j])
                loss = (weights[j] * sup + kl_weight * kl) / len(order[b:b + accum])
                loss.backward()
                tot += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            sched.step()
            step += 1
            prog(0.1 + 0.7 * step / total_steps, f"Training… epoch {ep + 1}/{epochs}, loss {tot:.1f}")
    train_s = time.perf_counter() - t_train
    del prepared
    rows, prev_texts = [], []
    new_state = task.state() if previous is not None else None
    for i, s in enumerate(holdout):
        _check(cancel)
        task.set_enabled(False)
        base = task.decode(s)
        task.set_enabled(True)
        adapted = task.decode(s)
        rows.append((s.id, s.text, base, adapted))
        prog(0.8 + (0.1 if previous is not None else 0.2) * (i + 1) / max(1, len(holdout)),
             "Checking on held-out clips…")
    prev_wer = None
    if previous is not None:
        try:
            _load_task_state(task, previous)
            for i, s in enumerate(holdout):
                _check(cancel)
                prev_texts.append(task.decode(s))
                prog(0.9 + 0.1 * (i + 1) / max(1, len(holdout)), "Comparing with your current tune-up…")
        finally:
            _load_task_state(task, new_state)
        prev_wer = corpus_wer((r[1], t) for r, t in zip(rows, prev_texts))
    base_wer = corpus_wer((r[1], r[2]) for r in rows)
    ad_wer = corpus_wer((r[1], r[3]) for r in rows)
    improved = gate(base_wer, ad_wer, prev_wer)
    msg = gate_message(base_wer, ad_wer, prev_wer, improved)
    return TuneResult(improved, base_wer, ad_wer, len(train), n_sentences(holdout), step, train_s,
                      time.perf_counter() - t_start, msg, rows, prev_wer=prev_wer, prev_texts=prev_texts,
                      n_holdout_clips=len(holdout))


def _load_task_state(task, state: dict) -> None:
    if hasattr(task, "load_state"):
        task.load_state(state)
    else:
        load_lora_state(task.model, state)
    task.set_enabled(True)


# --- save / load ---------------------------------------------------------------------------
def save(task, result: TuneResult, ckpt_name: str, directory: Optional[Path] = None,
         extra: Optional[dict] = None) -> dict:
    d = Path(directory or adapter_dir())
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": 1, "backend": "auto_avsr", "checkpoint": ckpt_name,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), **task.config,
        "n_params": task.n_params(), "n_train": result.n_train, "n_holdout": result.n_holdout,
        "n_holdout_clips": result.n_holdout_clips or result.n_holdout,
        "steps": result.steps, "train_s": round(result.train_s, 1),
        "base_wer": round(result.base_wer, 4), "adapted_wer": round(result.adapted_wer, 4),
        "improved": result.improved, "message": result.message,
        "holdout": [list(r) for r in result.holdout],
    }
    if result.prev_wer is not None:
        meta["prev_wer"] = round(result.prev_wer, 4)
    if extra:
        meta.update(extra)
    tmp = d / (ADAPTER_FILE + ".tmp")
    torch.save({"meta": meta, "lora": task.state()}, tmp)
    tmp.replace(d / ADAPTER_FILE)
    (d / ADAPTER_META).write_text(json.dumps(meta, indent=2))
    return meta


def load_meta(directory: Optional[Path] = None) -> Optional[dict]:
    p = Path(directory or adapter_dir()) / ADAPTER_META
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def exists(directory: Optional[Path] = None) -> bool:
    return (Path(directory or adapter_dir()) / ADAPTER_FILE).exists()


def attach_saved(model: nn.Module, blocks: Sequence[nn.Module], directory: Optional[Path] = None,
                 checkpoint: Optional[str] = None) -> Optional[dict]:
    """Attach + load a saved adapter onto `blocks` (the last N blocks of `model`). None if absent/mismatched."""
    d = Path(directory or adapter_dir())
    f = d / ADAPTER_FILE
    if not f.exists():
        return None
    blob = torch.load(str(f), map_location="cpu", weights_only=True)
    meta = blob["meta"]
    if checkpoint and meta.get("checkpoint") and meta["checkpoint"] != checkpoint:
        print(f"[adapter] saved adapter is for {meta['checkpoint']}, not {checkpoint}; ignoring",
              file=sys.stderr)
        return None
    blocks = list(blocks)[-int(meta["last_n"]):]
    attach_lora(blocks, meta["targets"], int(meta["rank"]), float(meta["alpha"]))
    load_lora_state(model, blob["lora"])
    set_lora_enabled(model, True)
    return meta


def apply_saved(reader, directory: Optional[Path] = None) -> Optional[dict]:
    """Load the saved adapter into a live lippy.vsr.LipReader (Auto-AVSR only). Returns its metadata."""
    if getattr(reader, "backend", "") != "auto_avsr":
        return None
    meta = attach_saved(reader.model, list(reader.model.encoder.encoders), directory,
                        checkpoint=Path(str(getattr(reader, "ckpt", "") or config.VSR_CKPT_NAME)).name)
    if meta:
        for _, m in lora_modules(reader.model):
            m.to(reader.device)
        reader.adapter_meta = meta
    return meta


def set_active(reader, on: bool) -> bool:
    """Switch an already-attached adapter on/off in a live reader, no reload. True if it has one."""
    model = getattr(reader, "model", None)
    if model is None or not lora_modules(model):
        if on and model is not None:
            return apply_saved(reader) is not None
        return False
    set_lora_enabled(model, on)
    return True


# --- UI-facing API ---------------------------------------------------------------------------
_state_lock = threading.Lock()
_state: dict = {"training": False, "progress": 0.0, "message": "", "result": None, "auto": False}
_cancel: Optional[threading.Event] = None


def status() -> dict:
    """{"exists", "enabled", "training", "progress" 0..1, "message", "meta"} for the settings UI."""
    from lippy import settings

    with _state_lock:
        st = dict(_state)
    meta = load_meta()
    return {"exists": exists(), "enabled": bool(settings.get("adapter_enabled")) and exists(),
            "training": st["training"], "progress": st["progress"],
            "message": st["message"] or (meta or {}).get("message", ""), "meta": meta,
            "auto": bool(st.get("auto")), "can_rollback": can_rollback()}


def enable(reader=None) -> bool:
    """Turn the saved adapter on (setting + live reader if given). False if there is none."""
    from lippy import settings

    if not exists():
        return False
    settings.set("adapter_enabled", True)
    if reader is not None:
        set_active(reader, True)
    return True


def disable(reader=None) -> None:
    from lippy import settings

    settings.set("adapter_enabled", False)
    if reader is not None:
        set_active(reader, False)


def delete(reader=None) -> None:
    disable(reader)
    for d in (adapter_dir(), adapter_dir() / PREVIOUS_DIR):
        for name in (ADAPTER_FILE, ADAPTER_META):
            try:
                (d / name).unlink()
            except FileNotFoundError:
                pass


def previous_dir() -> Path:
    return adapter_dir() / PREVIOUS_DIR


def can_rollback() -> bool:
    return exists(previous_dir())


def current_state(directory: Optional[Path] = None) -> Optional[dict]:
    """The saved adapter's LoRA state if it is one that was kept (meta "improved"), else None:
    what a new adapter has to beat besides the base model."""
    d = Path(directory or adapter_dir())
    meta = load_meta(d)
    if not exists(d) or not meta or not meta.get("improved"):
        return None
    try:
        return torch.load(str(d / ADAPTER_FILE), map_location="cpu", weights_only=True)["lora"]
    except Exception as e:  # noqa: BLE001
        print(f"[adapter] can't read the current adapter ({e!r}); comparing with the base only",
              file=sys.stderr)
        return None


def _move_pair(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in (ADAPTER_FILE, ADAPTER_META):
        if (src / name).exists():
            (src / name).replace(dst / name)


def commit(task, result: TuneResult, ckpt_name: str, directory: Optional[Path] = None,
           had_previous: bool = False, extra: Optional[dict] = None) -> bool:
    """Save a finished tune-up according to the gate. Returns True if it is now the saved adapter.

    Won: the current adapter (if any) moves to previous/ (rollback) and the new one is saved.
    Lost with a current kept adapter: nothing changes on disk. Lost with none: saved but marked
    not improved (the original behaviour: status() shows the result, it stays off)."""
    d = Path(directory or adapter_dir())
    if result.improved:
        if exists(d):
            prev = d / PREVIOUS_DIR
            for name in (ADAPTER_FILE, ADAPTER_META):
                try:
                    (prev / name).unlink()
                except FileNotFoundError:
                    pass
            _move_pair(d, prev)
        result.meta = save(task, result, ckpt_name, d, extra)
        return True
    if had_previous:
        return False
    result.meta = save(task, result, ckpt_name, d, extra)
    return True


def rollback(reader=None, lock=None) -> bool:
    """Swap the current adapter with the one it replaced (adapter/previous/). The swapped-in one
    is switched on if it was a kept adapter. False if there is nothing to roll back to."""
    from lippy import settings

    d, prev = adapter_dir(), previous_dir()
    if not exists(prev):
        return False
    tmp = d / ".swap"
    _move_pair(d, tmp)
    _move_pair(prev, d)
    _move_pair(tmp, prev)
    try:
        tmp.rmdir()
    except OSError:
        pass
    meta = load_meta(d) or {}
    on = bool(meta.get("improved"))
    settings.set("adapter_enabled", on)
    if reader is not None and getattr(reader, "backend", "") == "auto_avsr":
        with (lock if lock is not None else _nolock()):
            if on:
                _reload_into(reader)
            else:
                set_active(reader, False)
    return True


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def cancel() -> None:
    if _cancel is not None:
        _cancel.set()


def _shareable(live) -> bool:
    """A live Auto-AVSR LipReader whose frozen weights a training shadow can share."""
    model = getattr(live, "model", None)
    return (getattr(live, "backend", "") == "auto_avsr" and model is not None
            and hasattr(getattr(model, "encoder", None), "encoders") and hasattr(live, "_make_decoder"))


def run_tune(samples: Sequence[Sample], ckpt=None, device: str = config.VSR_DEVICE,
             on_progress: Optional[Progress] = None, cancel_event: Optional[threading.Event] = None,
             directory: Optional[Path] = None, holdout: Optional[Sequence[Sample]] = None,
             save_result: bool = True, live=None, lock=None, previous: Optional[dict] = None,
             extra_meta: Optional[dict] = None, **fit_kw) -> TuneResult:
    """Synchronous tune-up. Never trains the app's live reader in place.

    live: the app's LipReader. If given (Auto-AVSR), training shares its frozen weights through
    shadow_reader() (under `lock`, the app's reader lock) instead of loading a second model.
    Otherwise a private model copy is loaded from `ckpt`, as before.
    previous: the current adapter's LoRA state (current_state()); the new one must beat it too.
    """
    from lippy.vsr import LipReader

    if holdout is None:
        train, holdout = split_holdout(samples)
    else:
        held = {sentence_key(s.text) for s in holdout}
        train = [s for s in samples if sentence_key(s.text) not in held]
    if len(train) < ADAPTER_MIN_TRAIN or not holdout:
        raise ValueError(f"need at least {ADAPTER_MIN_TRAIN + ADAPTER_MIN_HOLDOUT} labelled clips "
                         f"(have {len(train) + len(holdout)})")
    if live is not None and _shareable(live):
        ckpt = Path(str(getattr(live, "ckpt", "") or ckpt or config.VSR_CKPT))
        task = AutoAvsrTask(shadow_reader(live, lock), heads_device="cpu", fresh=True)
    else:
        ckpt = Path(ckpt or config.VSR_CKPT)
        reader = LipReader(ckpt=ckpt, device=device, beam_size=ADAPTER_EVAL_BEAM)
        task = AutoAvsrTask(reader)
    try:
        result = fit(task, train, holdout, on_progress=on_progress, cancel=cancel_event,
                     previous=previous, **fit_kw)
        if save_result:
            result.kept = commit(task, result, ckpt.name, directory, had_previous=previous is not None,
                                 extra=extra_meta) and result.improved
        return result
    finally:
        del task
        _free_memory()


def _free_memory() -> None:
    import gc
    gc.collect()
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def tune(app=None, clips: Optional[Sequence[Sample] | Iterable[str | Path]] = None,
         on_progress: Optional[Progress] = None, on_done: Optional[Callable[[TuneResult | Exception], None]] = None,
         device: Optional[str] = None, trigger: str = "manual") -> threading.Thread:
    """Start a background tune-up. Returns the (daemon) thread.

    app: the running LippyApp (or a LipReader, or None). If the adapter wins, the setting
         "adapter_enabled" is switched on and the adapter is hot-loaded into app.reader.
    clips: Samples, or source dirs for load_samples(); None = everything Lippy has for this user
         (lippy/learn.py training_set(): prompted clips + practice packs + dictations learned from
         use, with a held-out set that is never trained on).
    on_progress(fraction 0..1, message), on_done(TuneResult or the Exception) run on the worker thread.
    trigger: "manual" | "auto" | "setup" (recorded in the learning log; "auto" runs at low priority).

    With a current (kept) adapter, the new one only replaces it if it beats both the base model and
    the current adapter on the held-out clips; the replaced one is kept for rollback().
    """
    global _cancel
    from lippy import settings

    with _state_lock:
        if _state["training"]:
            raise RuntimeError("a tune-up is already running")
        _state.update(training=True, progress=0.0, message="Starting…", result=None,
                      auto=trigger == "auto")
    _cancel = threading.Event()
    cancel_event = _cancel

    def _prog(f: float, msg: str) -> None:
        with _state_lock:
            _state.update(progress=f, message=msg)
        if on_progress:
            try:
                on_progress(f, msg)
            except Exception:  # noqa: BLE001
                pass

    def _work() -> None:
        outcome: TuneResult | Exception
        info: dict = {}
        if trigger == "auto":
            _low_priority()
        try:
            _prog(0.0, "Loading your clips…")
            live = getattr(app, "reader", app)
            reader_lock = getattr(app, "_reader_lock", None)
            if clips is None:
                from lippy import learn
                samples, holdout, info = learn.training_set()
            else:
                samples = list(clips) if clips and all(isinstance(c, Sample) for c in clips) \
                    else load_samples(clips)
                holdout = None
            dev = device or str(getattr(live, "device", config.VSR_DEVICE))
            dev = "mps" if dev.startswith("mps") else ("cpu" if dev.startswith("cpu") else dev)
            previous = current_state()
            fit_kw = {}
            if clips is None:
                from lippy import learn
                fit_kw["epochs"] = learn.epochs_for(len(samples))
            res = run_tune(samples, device=dev, on_progress=_prog, cancel_event=cancel_event,
                           holdout=holdout, live=live if _shareable(live) else None, lock=reader_lock,
                           previous=previous, extra_meta={"trigger": trigger, **{
                               k: v for k, v in info.items() if k.startswith("n_")}}, **fit_kw)
            if res.improved:
                settings.set("adapter_enabled", True)
                if live is not None and getattr(live, "backend", "") == "auto_avsr":
                    with (reader_lock or getattr(app, "lock", None) or _nolock()):
                        _reload_into(live)
            elif previous is None:
                settings.set("adapter_enabled", False)
                if live is not None:
                    set_active(live, False)
            # else: the current adapter stays exactly as it was (on or off)
            outcome = res
            _prog(1.0, res.message)
        except Exception as e:  # noqa: BLE001
            outcome = e
            _prog(0.0, "Tune-up cancelled." if isinstance(e, InterruptedError) else f"Tune-up failed: {e}")
        finally:
            with _state_lock:
                _state["training"] = False
        with _state_lock:
            _state["result"] = outcome
        try:
            from lippy import learn
            learn.log_run(outcome, trigger, info)
        except Exception as e:  # noqa: BLE001
            print(f"[adapter] couldn't log the run: {e!r}", file=sys.stderr)
        if on_done:
            try:
                on_done(outcome)
            except Exception:  # noqa: BLE001
                pass

    t = threading.Thread(target=_work, name="lippy-tune", daemon=True)
    t.start()
    return t


def _low_priority() -> None:
    """Background (utility) QoS for this thread on macOS: efficiency cores, yields to the user."""
    try:
        import ctypes
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        QOS_CLASS_UTILITY = 0x11
        libc.pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0)
    except Exception:  # noqa: BLE001
        pass


def _reload_into(reader) -> None:
    """Load freshly saved weights into a live reader (attaching LoRA first if needed)."""
    if lora_modules(reader.model):
        blob = torch.load(str(adapter_dir() / ADAPTER_FILE), map_location="cpu", weights_only=True)
        load_lora_state(reader.model, blob["lora"])
        set_lora_enabled(reader.model, True)
        reader.adapter_meta = blob["meta"]
    else:
        apply_saved(reader)
