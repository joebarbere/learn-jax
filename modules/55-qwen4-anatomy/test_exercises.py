import jax
import jax.numpy as jnp
import numpy as np
import pytest

KEY = jax.random.key(55)


def _r(i, shape, scale=1.0):
    return jax.random.normal(jax.random.fold_in(KEY, i), shape) * scale


# ---------------------------------------------------------------- count_params
def test_count_params(impl):
    t = {"token_embd.weight": {"ne": [4, 10]}, "output.weight": {"ne": [4, 10]},
         "blk.0.attn_q.weight": {"ne": [4, 4]},
         "blk.0.ffn_up_exps.weight": {"ne": [4, 3, 8]}, "blk.0.ffn_down_shexp.weight": {"ne": [3, 4]},
         "blk.1.ffn_up_exps.weight": {"ne": [4, 3, 8]},                      # the MTP block: excluded
         "per_layer_token_embd.weight": {"ne": [2, 1000]}}                   # the engram: excluded
    total, active = impl.count_params(t, n_trunk=1, n_experts=8, top_k=2)
    assert (total, active) == (40 + 40 + 16 + 96 + 12, 40 + 16 + 24 + 12)
    assert isinstance(total, int) and isinstance(active, int)


# ---------------------------------------------------------------- hc_combine
def test_hc_combine(impl):
    X, y = _r(0, (2, 3, 4, 5)), _r(1, (2, 3, 5))
    out = impl.hc_combine(X, y, jnp.zeros((2, 3, 4)))
    np.testing.assert_allclose(out, X + y[..., None, :], rtol=1e-6)          # zero logits: a plain residual add
    inj = jnp.array([-50.0, 0.0, 50.0, 0.0])
    out = impl.hc_combine(X[0, 0], y[0, 0], inj)
    np.testing.assert_allclose(out[0], X[0, 0, 0], atol=1e-6)                # stream 0 gets nothing
    np.testing.assert_allclose(out[2], X[0, 0, 2] + 2 * y[0, 0], rtol=1e-5)  # stream 2 gets twice the output


# ---------------------------------------------------------------- hc_mix
def _hc(i, S=4, d=6, r=3):
    return (jnp.abs(_r(i, (S, d))) + 0.5, _r(i + 1, (S * d, r)), _r(i + 2, (r, S * d)), _r(i + 3, (S * d, S)))


def test_hc_mix_shapes_and_reference(impl):
    X = _r(10, (2, 5, 4, 6), 3.0)
    norm, down, up, inj_w = _hc(20)
    m, inject = impl.hc_mix(X, norm, down, up, inj_w)
    assert m.shape == (2, 5, 6) and inject.shape == (2, 5, 4)
    x = np.asarray(X[1, 2], np.float64)
    xh = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * np.asarray(norm)
    flat = xh.reshape(-1)
    lo = flat @ np.asarray(down) / 4
    lo = lo / (1 + np.exp(-lo))
    g = (lo @ np.asarray(up)).reshape(4, 6)
    np.testing.assert_allclose(m[1, 2], (xh / (1 + np.exp(-g))).mean(0), rtol=2e-4, atol=1e-5)
    np.testing.assert_allclose(inject[1, 2], flat @ np.asarray(inj_w) / 4, rtol=2e-4, atol=1e-5)


def test_hc_mix_zero_up_is_half_the_mean(impl):
    X = _r(30, (3, 4, 6))
    norm, down, _, inj_w = _hc(40)
    m, _ = impl.hc_mix(X, norm, down, jnp.zeros((3, 24)), inj_w)             # g = 0: every gate is σ(0) = 1/2
    x = np.asarray(X, np.float64)
    xh = x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * np.asarray(norm)
    np.testing.assert_allclose(m, 0.5 * xh.mean(-2), rtol=2e-4, atol=1e-6)


# ---------------------------------------------------------------- engram_rows
M3 = [23703573157769, 20109073645365, 8052911324071]


def test_engram_rows_by_hand(impl):
    rows = impl.engram_rows([5, 7, 9], M3, [11, 13], eos=0)
    assert rows.shape == (3, 2) and rows.dtype == np.int64
    big = lambda *v: int(np.uint64(v[0]) * np.uint64(v[1]))
    with np.errstate(over="ignore"):
        b2 = big(9, M3[0]) ^ big(7, M3[1])
        t2 = b2 ^ big(5, M3[2])
    assert rows[2, 0] == b2 % 11 and rows[2, 1] == t2 % 13 + 11               # second head starts after the first


def test_engram_rows_eos_cuts_the_window(impl):
    a = impl.engram_rows([4, 0, 6, 8], M3, [101, 103, 107, 109], eos=0)
    b = impl.engram_rows([9, 0, 6, 8], M3, [101, 103, 107, 109], eos=0)
    np.testing.assert_array_equal(a[2:], b[2:])                               # what came before <eos> is invisible
    c = impl.engram_rows([6, 8], M3, [101, 103, 107, 109], eos=0)
    np.testing.assert_array_equal(a[2:], c)                                   # same as a fresh start
    assert (a[:, 2:] >= 101 + 103).all() and (a[:, :2] < 101 + 103).all()     # trigram heads use their own slices


# ---------------------------------------------------------------- block_select
def test_block_select_causal_tail_and_topk(impl):
    T, pool = 12, 4
    scores = jnp.broadcast_to(jnp.array([1.0, 5.0, 3.0]), (1, T, 3))
    m = np.asarray(impl.block_select(scores, T, pool, keep=1))
    assert m.shape == (1, T, T) and m.dtype == bool
    assert not np.triu(m[0], 1).any()                                         # causal
    np.testing.assert_array_equal(np.flatnonzero(m[0, 2]), [0, 1, 2])         # only its tail: no block complete
    np.testing.assert_array_equal(np.flatnonzero(m[0, 5]), [0, 1, 2, 3, 4, 5])   # block 0 (only complete) + tail
    np.testing.assert_array_equal(np.flatnonzero(m[0, 10]), [4, 5, 6, 7, 8, 9, 10])  # best block 1, + tail 8..10
    m2 = np.asarray(impl.block_select(scores, T, pool, keep=2))
    np.testing.assert_array_equal(np.flatnonzero(m2[0, 10]), np.arange(11))


def test_block_select_complete_block_needs_a_win(impl):
    T, pool = 8, 4
    scores = jnp.broadcast_to(jnp.array([2.0, 1.0]), (2, T, 2))
    m = np.asarray(impl.block_select(scores, T, pool, keep=1))
    # query 7 completes block 1, so it has no tail; block 0 outscores block 1, so query 7 sees only block 0
    np.testing.assert_array_equal(np.flatnonzero(m[1, 7]), [0, 1, 2, 3])
    np.testing.assert_array_equal(np.flatnonzero(m[1, 6]), [0, 1, 2, 3, 4, 5, 6])   # one step earlier: tail 4..6
    flipped = np.asarray(impl.block_select(scores[..., ::-1], T, pool, keep=1))
    np.testing.assert_array_equal(np.flatnonzero(flipped[1, 7]), [4, 5, 6, 7])       # now its own block wins


# ---------------------------------------------------------------- moe_route
def test_moe_route(impl):
    logits = jnp.log(jnp.array([[0.1, 0.4, 0.2, 0.3], [0.25, 0.25, 0.25, 0.25]]))
    top, w = impl.moe_route(logits, 2)
    assert top.shape == (2, 2) and w.dtype == jnp.float32
    np.testing.assert_array_equal(top[0], [1, 3])
    np.testing.assert_allclose(w[0], [0.4 / 0.7, 0.3 / 0.7], rtol=1e-5)
    np.testing.assert_allclose(w.sum(-1), 1.0, rtol=1e-5)
    top8, w8 = impl.moe_route(_r(50, (16, 256)), 8)
    assert top8.shape == (16, 8) and (np.diff(np.asarray(w8), axis=-1) <= 1e-7).all()   # highest first
    assert len({tuple(sorted(r)) for r in np.asarray(top8)}) > 1
    assert pytest.approx(1.0, rel=1e-5) == float(w8[3].sum())
