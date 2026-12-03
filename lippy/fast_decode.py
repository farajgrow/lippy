"""Faster Auto-AVSR beam search, same output (Lippy's own code; the vendored espnet is untouched).

LipReader installs these on the model and the beam search at load time by swapping the classes of
upstream's objects (same modules, same weights, same state_dict). The beam search (decoder + CTC
prefix scorer) runs on the CPU; on an M3 the lip stage went from ~0.77 s to ~0.25 s median on the
dev clips with identical n-best lists (tools/bench_decode.py; numbers in the commit message).

Where the time went, per beam step, in ESPnet's batch beam search + Transformer decoder:

1. Source attention re-projected the encoder output (the "memory", fixed for the utterance and
   identical for every hypothesis: the search passes `x.expand(n_batch, ...)`) into K/V in all 6
   layers, for every hypothesis. `CachedSourceAttention` projects ONE copy once per utterance
   (inside `memory_kv_cache()`, opened by `FastBatchBeamSearch` around each search) and attends
   with one GEMM per head over all hypotheses instead of broadcasting K/V to B copies.
2. Self attention re-normalised and re-projected the whole prefix of every hypothesis each step.
   `IncrementalDecoder.batch_score` keeps the per-layer K/V as the hypothesis state and runs each
   layer on the newest position only.
3. Every nn.Linear called Accelerate's GEMM with a transposed right operand, which is ~8x slower
   than the plain layout for a 10-row input on Apple silicon. `column_major_linears` stores the
   weights column-major (same values).
4. (Device) `DeviceCTCPrefixScorer` lets the CTC prefix scorer run on MPS too (upstream only knows
   cuda/cpu). Measured: the whole beam search on MPS is ~6x slower than on CPU (hundreds of tiny
   kernels + syncs per step), so LipReader keeps it on CPU; the encoder stays on MPS (~7x faster
   than CPU).

All of it is the same arithmetic; results differ from upstream only by float32 rounding (BLAS sums
in a different order for different GEMM shapes): max |score difference| ~1e-5 on the dev clips.
The fast paths step aside (upstream code runs) with autograd on, in training mode, outside a beam
search, or when the memory rows are not one broadcast tensor, so adapter training is unaffected.
The memory cache is thread-local and scoped to one search: the adapter's training shadow shares the
live decoder from another thread and never sees the live search's cache.
"""
from __future__ import annotations

import contextlib
import math
import sys
import threading

import torch

from lippy import config

if str(config.AUTO_AVSR_DIR) not in sys.path:
    sys.path.append(str(config.AUTO_AVSR_DIR))

from espnet.nets.batch_beam_search import BatchBeamSearch  # noqa: E402  (Auto-AVSR)
from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH  # noqa: E402
from espnet.nets.scorers.ctc import CTCPrefixScorer  # noqa: E402
from espnet.nets.pytorch_backend.decoder.transformer_decoder import DecoderLayer, TransformerDecoder  # noqa: E402
from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention  # noqa: E402

_local = threading.local()


@contextlib.contextmanager
def memory_kv_cache():
    """Scope in which CachedSourceAttention may reuse its memory K/V (one utterance)."""
    prev = getattr(_local, "cache", None)
    _local.cache = {}
    try:
        yield
    finally:
        _local.cache = prev


def _broadcast_rows(t: torch.Tensor) -> bool:
    """True if every batch row of t (B, T, D) is the same storage (B == 1 or a stride-0 expand)."""
    return t.dim() == 3 and (t.size(0) == 1 or t.stride(0) == 0)


class CachedSourceAttention(MultiHeadedAttention):
    """MultiHeadedAttention whose key/value projections of a fixed memory are computed once."""

    def forward(self, query, key, value, mask, rtn_attn=False):
        cache = getattr(_local, "cache", None)
        if (cache is None or rtn_attn or key is not value or not _broadcast_rows(key)
                or torch.is_grad_enabled() or self.training):
            return super().forward(query, key, value, mask, rtn_attn)
        sig = (key.data_ptr(), tuple(key.shape[1:]), tuple(key.stride()[1:]), key.dtype, key.device)
        hit = cache.get(id(self))
        if hit is None or hit[0] != sig:
            mem = key[:1]                                                    # (1, T, D): one copy
            t2 = mem.size(1)
            # per head: K^T as (h, d_k, T) and V as (h, T, d_k), both contiguous for plain GEMMs
            k_t = self.linear_k(mem).view(t2, self.h, self.d_k).permute(1, 2, 0).contiguous()
            v = self.linear_v(mem).view(t2, self.h, self.d_k).transpose(0, 1).contiguous()
            hit = (sig, k_t, v)
            cache[id(self)] = hit
        _, k_t, v = hit
        n_batch, t1 = query.size(0), query.size(1)
        if mask is not None:   # never in the beam search (memory_mask=None); keep upstream's masking
            q = self.linear_q(query).view(n_batch, -1, self.h, self.d_k).transpose(1, 2)
            scores = torch.matmul(q, k_t.unsqueeze(0)) / math.sqrt(self.d_k)
            return self.forward_attention(v.unsqueeze(0).expand(n_batch, -1, -1, -1), scores, mask)
        # All hypotheses x query positions attend over the same K/V: fold them into one GEMM per
        # head, (h, B*t1, d_k) @ (h, d_k, T), instead of broadcasting K/V to B copies.
        q = self.linear_q(query).view(n_batch * t1, self.h, self.d_k).transpose(0, 1)   # (h, B*t1, d_k)
        scores = torch.bmm(q, k_t) / math.sqrt(self.d_k)                                # (h, B*t1, T)
        attn = torch.softmax(scores, dim=-1)
        x = torch.bmm(attn, v)                                                          # (h, B*t1, d_k)
        x = x.transpose(0, 1).reshape(n_batch, t1, self.h * self.d_k)
        return self.linear_out(x)


class IncrementalDecoder(TransformerDecoder):
    """TransformerDecoder whose beam-search scoring (batch_score) keeps each layer's self-attention
    keys/values per hypothesis instead of the layer outputs.

    Upstream's state per hypothesis is every layer's output for all previous positions; each step
    it re-normalises that whole prefix and re-projects it into K/V (B*L rows per layer), then
    attends from the last position only. Here the state is the K/V themselves, so a step runs
    every layer on the single new position: K/V for that position are appended, the rest is the
    same arithmetic (LayerNorm is per position, the causal mask's last row is all ones).
    Everything except batch_score (forward / forward_one_step / score, i.e. training and the
    non-batch search) is upstream's code.
    """

    def _incremental_ok(self) -> bool:
        return self.normalize_before and all(
            type(layer) is DecoderLayer and not layer.concat_after and layer.normalize_before
            for layer in self.decoders)

    def batch_score(self, ys, states, xs):
        if self.training or torch.is_grad_enabled() or not self._incremental_ok():
            return super().batch_score(ys, states, xs)
        n_batch = ys.size(0)
        n_layers = len(self.decoders)
        if states[0] is not None and not isinstance(states[0][0], tuple):
            return super().batch_score(ys, states, xs)       # upstream-format state: stay upstream
        x = self.embed(ys)[:, -1:]                            # (B, 1, D): positional enc. of position L-1
        new_states = []
        for li, layer in enumerate(self.decoders):
            if states[0] is None:
                past_k = past_v = None
            else:
                past_k = torch.stack([states[b][li][0] for b in range(n_batch)])   # (B, L-1, D)
                past_v = torch.stack([states[b][li][1] for b in range(n_batch)])
            x, k, v = _layer_step(layer, x, past_k, past_v, xs)
            new_states.append((k, v))
        y = self.after_norm(x[:, -1])
        if self.output_layer is not None:
            y = torch.log_softmax(self.output_layer(y), dim=-1)
        state_list = [[(new_states[li][0][b], new_states[li][1][b]) for li in range(n_layers)]
                      for b in range(n_batch)]
        return y, state_list


def _layer_step(layer: DecoderLayer, x, past_k, past_v, memory):
    """One DecoderLayer (pre-norm, no concat) on the newest position x (B, 1, D), given the
    self-attention K/V of the earlier positions (B, L-1, D) or None. Returns (out, K, V)."""
    att = layer.self_attn
    residual = x
    t = layer.norm1(x)
    k, v = att.linear_k(t), att.linear_v(t)                   # (B, 1, D)
    if past_k is not None:
        k = torch.cat([past_k, k], dim=1)
        v = torch.cat([past_v, v], dim=1)
    n_batch, length = k.size(0), k.size(1)
    q = att.linear_q(t).view(n_batch, 1, att.h, att.d_k).transpose(1, 2)       # (B, h, 1, d_k)
    kh = k.view(n_batch, length, att.h, att.d_k).transpose(1, 2)                # (B, h, L, d_k)
    vh = v.view(n_batch, length, att.h, att.d_k).transpose(1, 2)
    scores = torch.matmul(q, kh.transpose(-2, -1)) / math.sqrt(att.d_k)        # (B, h, 1, L)
    a = torch.matmul(torch.softmax(scores, dim=-1), vh)                         # (B, h, 1, d_k)
    a = att.linear_out(a.transpose(1, 2).reshape(n_batch, 1, att.h * att.d_k))
    x = residual + layer.dropout(a)

    residual = x
    x = residual + layer.dropout(layer.src_attn(layer.norm2(x), memory, memory, None))
    residual = x
    x = residual + layer.dropout(layer.feed_forward(layer.norm3(x)))
    return x, k, v


class FastBatchBeamSearch(BatchBeamSearch):
    """BatchBeamSearch whose search runs inside memory_kv_cache() (one cache per utterance) and
    inference mode (the fast paths step aside whenever autograd is on)."""

    def forward(self, x, maxlenratio=0.0, minlenratio=0.0):
        with memory_kv_cache(), torch.inference_mode():
            return super().forward(x, maxlenratio, minlenratio)


class DeviceCTCPrefixScoreTH(CTCPrefixScoreTH):
    """CTCPrefixScoreTH that keeps its work tensors on the posteriors' own device.

    Upstream picks "cuda:N" or "cpu" only, so with MPS posteriors it builds its index tensors and
    forward variables on the CPU and fails on the first mixed-device op. On CPU (and CUDA) this
    is exactly upstream."""

    def __init__(self, x, xlens, blank, eos, margin=0):
        super().__init__(x, xlens, blank, eos, margin)
        if self.device != x.device:
            self.device = x.device
            self.idx_b = self.idx_b.to(x.device)
            self.idx_bo = self.idx_bo.to(x.device)
            if margin > 0:
                self.frame_ids = self.frame_ids.to(x.device)


class DeviceCTCPrefixScorer(CTCPrefixScorer):
    """CTCPrefixScorer whose batch scorer is DeviceCTCPrefixScoreTH (any device)."""

    def batch_init_state(self, x: torch.Tensor):
        logp = self.ctc.log_softmax(x.unsqueeze(0))          # assuming batch_size = 1, like upstream
        xlen = torch.tensor([logp.size(1)])
        self.impl = DeviceCTCPrefixScoreTH(logp, xlen, 0, self.eos)
        return None


def install_decoder(decoder: torch.nn.Module) -> int:
    """Swap the decoder to IncrementalDecoder and every layer's src_attn to CachedSourceAttention
    (in place: same modules, same weights, same state_dict). Returns how many layers were switched."""
    if type(decoder) is TransformerDecoder:
        decoder.__class__ = IncrementalDecoder
    n = 0
    for layer in getattr(decoder, "decoders", []):
        att = getattr(layer, "src_attn", None)
        if type(att) is MultiHeadedAttention:
            att.__class__ = CachedSourceAttention
            n += 1
    return n


def column_major_linears(module: torch.nn.Module) -> int:
    """Store every nn.Linear weight of `module` column-major (same values, same shape, same
    Parameter object; only the memory layout changes). Returns how many were changed.

    F.linear computes x @ W.T. With the default row-major W, the BLAS call is a GEMM with a
    transposed right operand, and Apple Accelerate is very slow at that shape when x has only a
    handful of rows (the beam search's 10 hypotheses x 1 new position): ~450 us vs ~55 us for a
    768x3072 layer measured on an M3. Storing W column-major makes W.T a plain contiguous matrix
    and the GEMM takes the fast path. Results agree to float rounding (BLAS may sum in a different
    order), the same order of difference as the cached K/V.
    """
    n = 0
    for m in module.modules():
        if isinstance(m, torch.nn.Linear) and m.weight.dim() == 2 and m.weight.is_contiguous():
            with torch.no_grad():
                m.weight.data = m.weight.data.t().contiguous().t()
            n += 1
    return n


def fast_beam_search(dec: BatchBeamSearch) -> BatchBeamSearch:
    """Make a BatchBeamSearch built by upstream's get_beam_search_decoder use the fast path."""
    if type(dec) is BatchBeamSearch:
        dec.__class__ = FastBatchBeamSearch
    ctc = dec.scorers.get("ctc")
    if type(ctc) is CTCPrefixScorer:
        ctc.__class__ = DeviceCTCPrefixScorer
    return dec
