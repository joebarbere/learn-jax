import numpy as np
import pytest

CFG = {"vocab": 11, "d_model": 8, "n_layers": 2, "n_heads": 2, "d_ff": 12}


def _params(seed=0):
    r = np.random.default_rng(seed)
    V, d, L, ff = CFG["vocab"], CFG["d_model"], CFG["n_layers"], CFG["d_ff"]
    f = lambda *s: r.standard_normal(s).astype(np.float32)
    return {"tok_embd": f(V, d), "value_embd": f(V, d), "ve_scale": f(L), "out_norm": f(d), "output": f(d, V),
            "layers": {"attn_norm": f(L, d), "ffn_norm": f(L, d), "q_norm": f(L, 4), "k_norm": f(L, 4),
                       "wq": f(L, d, d), "wk": f(L, d, d), "wv": f(L, d, d), "wo": f(L, d, d),
                       "up": f(L, d, ff), "down": f(L, ff, d)}}


# ---------------------------------------------------------------- to_gguf
def test_to_gguf_names_and_shapes(impl):
    t = impl.to_gguf(_params(), CFG)
    assert len(t) == 4 + 10 * CFG["n_layers"]
    assert t["token_embd.weight"].shape == (11, 8) and t["output.weight"].shape == (11, 8)
    assert t["blk.1.ffn_up.weight"].shape == (12, 8) and t["blk.1.ffn_down.weight"].shape == (8, 12)
    assert t["blk.0.attn_q_norm.weight"].shape == (4,)
    assert all(a.dtype == np.float32 and a.flags["C_CONTIGUOUS"] for a in t.values())


def test_to_gguf_rows_are_output_units(impl):
    p = _params(1)
    t = impl.to_gguf(p, CFG)
    x = np.random.default_rng(2).standard_normal(8).astype(np.float32)
    # ggml computes W_gguf @ x; JAX computed x @ W. They must agree.
    np.testing.assert_allclose(t["blk.1.attn_output.weight"] @ x, x @ p["layers"]["wo"][1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(t["output.weight"] @ x, x @ p["output"], rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(t["value_embd.weight"], p["value_embd"])     # one row per token: unchanged
    np.testing.assert_array_equal(t["blk.1.ffn_norm.weight"], p["layers"]["ffn_norm"][1])


# ---------------------------------------------------------------- softcap
def test_softcap(impl):
    x = np.array([0.0, 1e-3, 15.0, 1e6, -1e6], np.float32)
    y = impl.softcap(x, 15.0)
    assert y.dtype == np.float32
    assert y[0] == 0.0 and y[1] == pytest.approx(1e-3, rel=1e-4)
    assert y[2] == pytest.approx(15 * np.tanh(1.0), rel=1e-6)
    assert y[3] <= 15.0 and y[4] >= -15.0 and y[3] == pytest.approx(15.0)


# ---------------------------------------------------------------- neox_to_norm_perm
def _rope(x, pos, neox, theta=10000.0):
    hd = x.shape[-1]
    inv = theta ** (-np.arange(0, hd, 2) / hd)
    ang = pos[:, None] * inv
    c, s = np.cos(ang), np.sin(ang)
    if neox:
        a, b = x[..., : hd // 2], x[..., hd // 2:]
        return np.concatenate([a * c - b * s, b * c + a * s], -1)
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = a * c - b * s, b * c + a * s
    return out


def test_neox_to_norm_perm_small(impl):
    np.testing.assert_array_equal(impl.neox_to_norm_perm(4), [0, 2, 1, 3])
    assert sorted(impl.neox_to_norm_perm(64)) == list(range(64))


def test_neox_to_norm_perm_rotates_the_same(impl):
    x = np.random.default_rng(3).standard_normal((7, 16))
    pos = np.arange(7.0)
    p = np.asarray(impl.neox_to_norm_perm(16))
    np.testing.assert_allclose(_rope(x[:, p], pos, neox=False), _rope(x, pos, neox=True)[:, p], atol=1e-12)


# ---------------------------------------------------------------- Q8_0
def test_q8_0_one_block_by_hand(impl):
    x = np.zeros(32, np.float32)
    x[0], x[1], x[2] = 1.27, -0.635, 0.005                   # d = 0.01; 0.005 / 0.01 = 0.5 rounds away from 0
    b = impl.quantize_q8_0(x)
    assert b.dtype == np.uint8 and b.shape == (34,)
    assert b[:2].view(np.float16)[0] == np.float16(0.01)
    q = b[2:].view(np.int8)
    assert list(q[:4]) == [127, -64, 1, 0]                   # -63.5 -> -64, 0.5 -> 1 (roundf, not banker's)


def test_q8_0_roundtrip_and_zero_block(impl):
    x = np.random.default_rng(4).standard_normal(96).astype(np.float32)
    x[64:] = 0.0                                             # a block of zeros: d = 0, no division by zero
    b = impl.quantize_q8_0(x)
    assert b.shape == (3 * 34,)
    y = impl.dequantize_q8_0(b, 96)
    assert y.dtype == np.float32 and y.shape == (96,)
    for k in range(2):
        d = np.abs(x[32 * k: 32 * k + 32]).max() / 127
        assert np.abs(y[32 * k: 32 * k + 32] - x[32 * k: 32 * k + 32]).max() <= 0.5 * d * 1.01 + 1e-7
    np.testing.assert_array_equal(y[64:], 0.0)
    assert impl.dequantize_q8_0(b, 40).shape == (40,)


# ---------------------------------------------------------------- first_divergence
def test_first_divergence(impl):
    r = np.random.default_rng(5)
    order = ["a-0", "b-0", "a-1", "b-1", "out"]
    ref = {k: r.standard_normal((3, 4)) for k in order}
    test = {k: v + 1e-6 for k, v in ref.items()}
    assert impl.first_divergence(ref, test, order) is None
    test["a-1"] = ref["a-1"] * 1.5
    test["out"] = ref["out"] * 2
    assert impl.first_divergence(ref, test, order) == "a-1"
    del test["b-0"]
    test["a-0"] = ref["a-0"][:2]                             # wrong shape counts as a divergence
    assert impl.first_divergence(ref, test, order) == "a-0"


# ---------------------------------------------------------------- compare_logits
def test_compare_logits(impl):
    a = np.random.default_rng(6).standard_normal((5, 9))
    same = impl.compare_logits(a, a.copy())
    assert same == {"max_abs": 0.0, "top1_agree": 1.0, "kl": pytest.approx(0.0, abs=1e-12)}
    shifted = impl.compare_logits(a, a + 3.0)                # softmax ignores a constant shift
    assert shifted["kl"] == pytest.approx(0.0, abs=1e-12) and shifted["max_abs"] == pytest.approx(3.0)
    b = a.copy()
    b[0] = -b[0]
    m = impl.compare_logits(a, b)
    assert m["kl"] > 0.01 and m["top1_agree"] == pytest.approx(0.8)
    assert all(isinstance(v, float) for v in m.values())
    big = np.array([[1000.0, 0.0]])
    assert np.isfinite(impl.compare_logits(big, big[:, ::-1])["kl"])
