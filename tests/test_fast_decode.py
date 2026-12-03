"""lippy/fast_decode.py must compute what upstream's espnet modules compute (random small models,
no big weights). Tolerances are float32 rounding: the fast path does the same arithmetic with
different GEMM shapes, so BLAS may sum in another order."""
from __future__ import annotations

import copy

import pytest
import torch

from lippy import config

pytestmark = pytest.mark.skipif(not (config.AUTO_AVSR_DIR / "espnet").is_dir(),
                                reason="Auto-AVSR code not present (third_party/auto_avsr)")

ATOL = 1e-5


@pytest.fixture(scope="module")
def fd():
    from lippy import fast_decode
    return fast_decode


def _mha(n_head=4, d=32, seed=0):
    from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention
    torch.manual_seed(seed)
    return MultiHeadedAttention(n_head, d, 0.1).eval()


def _cached_copy(fd, att):
    c = copy.deepcopy(att)
    c.__class__ = fd.CachedSourceAttention
    return c


@pytest.mark.parametrize("n_batch,t1", [(1, 1), (10, 1), (3, 4)])
def test_cached_src_attention_matches_original(fd, n_batch, t1):
    att = _mha()
    fast = _cached_copy(fd, att)
    torch.manual_seed(1)
    mem = torch.randn(1, 17, 32)
    with torch.inference_mode():
        with fd.memory_kv_cache():
            for step in range(3):                         # later calls hit the cache
                q = torch.randn(n_batch, t1, 32)
                xs = mem.expand(n_batch, -1, -1)          # what BatchBeamSearch passes
                want = att(q, xs, xs, None)
                got = fast(q, xs, xs, None)
                assert got.shape == want.shape
                torch.testing.assert_close(got, want, atol=ATOL, rtol=1e-5)


def test_cached_src_attention_with_mask(fd):
    att = _mha()
    fast = _cached_copy(fd, att)
    mem = torch.randn(1, 9, 32)
    mask = torch.ones(4, 1, 9, dtype=torch.bool)
    mask[:, :, 6:] = False
    q = torch.randn(4, 1, 32)
    xs = mem.expand(4, -1, -1)
    with torch.inference_mode(), fd.memory_kv_cache():
        torch.testing.assert_close(fast(q, xs, xs, mask), att(q, xs, xs, mask), atol=ATOL, rtol=1e-5)


def test_cached_src_attention_cache_is_per_memory_and_scoped(fd):
    att = _mha()
    fast = _cached_copy(fd, att)
    q = torch.randn(2, 1, 32)
    with torch.inference_mode():
        a, b = torch.randn(1, 7, 32), torch.randn(1, 7, 32)
        with fd.memory_kv_cache():
            fast(q, a.expand(2, -1, -1), a.expand(2, -1, -1), None)
            got_b = fast(q, b.expand(2, -1, -1), b.expand(2, -1, -1), None)   # new memory: recomputed
        torch.testing.assert_close(got_b, att(q, b.expand(2, -1, -1), b.expand(2, -1, -1), None),
                                   atol=ATOL, rtol=1e-5)
        assert getattr(fd._local, "cache", None) is None          # scope closed


def test_cached_src_attention_falls_back_outside_scope_and_for_real_batches(fd):
    att = _mha()
    fast = _cached_copy(fd, att)
    q = torch.randn(3, 2, 32)
    mem = torch.randn(3, 5, 32)                    # distinct rows: must not be cached
    with torch.inference_mode(), fd.memory_kv_cache():
        assert torch.equal(fast(q, mem, mem, None), att(q, mem, mem, None))
    # autograd on (adapter training): exactly upstream, gradients flow
    m1 = torch.randn(1, 5, 32, requires_grad=True)
    out = fast(torch.randn(1, 2, 32), m1, m1, None)
    out.sum().backward()
    assert m1.grad is not None


def test_column_major_linears_same_values(fd):
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 96)
    ref = copy.deepcopy(lin)
    w_before = lin.weight
    assert fd.column_major_linears(lin) == 1
    assert lin.weight is w_before and torch.equal(lin.weight, ref.weight)
    assert not lin.weight.is_contiguous() and lin.weight.t().is_contiguous()
    assert torch.equal(lin.state_dict()["weight"], ref.state_dict()["weight"])
    x = torch.randn(10, 64)
    torch.testing.assert_close(lin(x), ref(x), atol=ATOL, rtol=1e-5)


def _decoder(seed=0, odim=23):
    from espnet.nets.pytorch_backend.decoder.transformer_decoder import TransformerDecoder
    torch.manual_seed(seed)
    return TransformerDecoder(odim, attention_dim=32, attention_heads=4, linear_units=48, num_blocks=3).eval()


def test_incremental_decoder_batch_score_matches_upstream(fd):
    """Run 5 beam-search-like steps (with hypotheses reordered between steps, as the beam does)
    through upstream batch_score and through the fast decoder; scores must agree every step."""
    ref = _decoder()
    fast = copy.deepcopy(ref)
    assert fd.install_decoder(fast) == 3
    fd.column_major_linears(fast)
    torch.manual_seed(3)
    x = torch.randn(13, 32)
    n_batch = 4
    ys = torch.full((1, 1), 22)
    st_ref, st_fast = [None], [None]
    with torch.inference_mode(), fd.memory_kv_cache():
        for step in range(5):
            xs = x.expand(ys.size(0), *x.shape)
            lp_ref, st_ref = ref.batch_score(ys, st_ref, xs)
            lp_fast, st_fast = fast.batch_score(ys, st_fast, xs)
            torch.testing.assert_close(lp_fast, lp_ref, atol=ATOL, rtol=1e-5)
            # next step: pick (with repeats) n_batch parent hyps and append a token each
            parents = torch.randint(0, ys.size(0), (n_batch,))
            tokens = torch.randint(1, 22, (n_batch, 1))
            ys = torch.cat([ys[parents], tokens], dim=1)
            st_ref = [ref.select_state(st_ref, int(p)) for p in parents]
            st_fast = [fast.select_state(st_fast, int(p)) for p in parents]


def test_incremental_decoder_training_path_is_upstream(fd):
    ref = _decoder()
    fast = copy.deepcopy(ref)
    fd.install_decoder(fast)
    ys = torch.randint(1, 22, (2, 5))
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool)).unsqueeze(0)
    mem = torch.randn(2, 9, 32)
    assert torch.equal(fast(ys, mask, mem, None)[0], ref(ys, mask, mem, None)[0])


def test_device_ctc_prefix_scorer_is_upstream_on_cpu(fd):
    from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
    torch.manual_seed(0)
    logp = torch.log_softmax(torch.randn(1, 11, 9), -1)
    ref = CTCPrefixScoreTH(logp.clone(), torch.tensor([11]), 0, 8)
    new = fd.DeviceCTCPrefixScoreTH(logp.clone(), torch.tensor([11]), 0, 8)
    y = [torch.tensor([8]), torch.tensor([8])]
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    a, _ = ref(y, None, ids)
    b, _ = new(y, None, ids)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_device_ctc_prefix_scorer_runs_on_mps(fd):
    from espnet.nets.ctc_prefix_score import CTCPrefixScoreTH
    torch.manual_seed(0)
    logp = torch.log_softmax(torch.randn(1, 11, 9), -1)
    ref = CTCPrefixScoreTH(logp.clone(), torch.tensor([11]), 0, 8)
    new = fd.DeviceCTCPrefixScoreTH(logp.clone().to("mps"), torch.tensor([11]), 0, 8)
    y = [torch.tensor([8]), torch.tensor([8])]
    ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    a, _ = ref(y, None, ids)
    b, _ = new([t.to("mps") for t in y], None, ids.to("mps"))
    torch.testing.assert_close(b.cpu(), a, atol=1e-4, rtol=1e-5)
