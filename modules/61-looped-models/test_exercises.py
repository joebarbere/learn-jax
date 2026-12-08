import jax
import jax.numpy as jnp
import numpy as np
import pytest

KEY = jax.random.key(61)


# ---------------------------------------------------------------- pointer_jump
def test_pointer_jump_example(impl):
    par = np.array([0, 0, 1, 2, 3, 4])
    np.testing.assert_array_equal(impl.pointer_jump(par, 2, False), [0, 0, 0, 0, 1, 2])
    np.testing.assert_array_equal(impl.pointer_jump(par, 2, True), [0, 0, 0, 0, 0, 1])
    np.testing.assert_array_equal(impl.pointer_jump(par, 0, True), par)


def test_pointer_jump_reach_on_a_long_chain(impl):
    n = 33
    par = np.maximum(np.arange(n) - 1, 0)          # node i's parent is i-1; depth of node i is i
    for s in (1, 2, 3, 4):
        f = np.asarray(impl.pointer_jump(par, s, False))
        d = np.asarray(impl.pointer_jump(par, s, True))
        np.testing.assert_array_equal(f, np.maximum(np.arange(n) - (s + 1), 0))
        np.testing.assert_array_equal(d, np.maximum(np.arange(n) - 2 ** s, 0))
    # extra rounds never overshoot a root
    np.testing.assert_array_equal(impl.pointer_jump(par, 40, False), np.zeros(n))


# ---------------------------------------------------------------- layer_schedule
def test_layer_schedule_example_and_identity(impl):
    assert list(impl.layer_schedule(6, 2, 4, 3)) == [0, 1, 2, 3, 2, 3, 2, 3, 4, 5]
    assert list(impl.layer_schedule(5, 1, 3, 1)) == [0, 1, 2, 3, 4]


def test_layer_schedule_qwen4_and_edges(impl):
    s = list(impl.layer_schedule(40, 20, 24, 2))
    assert len(s) == 44 and s[20:28] == [20, 21, 22, 23] * 2 and s[28:] == list(range(24, 40))
    assert list(impl.layer_schedule(3, 0, 3, 2)) == [0, 1, 2, 0, 1, 2]       # the whole model, twice
    assert list(impl.layer_schedule(3, 2, 3, 3)) == [0, 1, 2, 2, 2]


# ---------------------------------------------------------------- cost_ratio
def test_cost_ratio(impl):
    per = np.ones(40)
    assert impl.cost_ratio(per, list(range(40)) + [20, 21, 22, 23]) == pytest.approx(1.1)
    assert impl.cost_ratio(per, list(range(40)) + [20, 21, 22, 23], fixed=40.0) == pytest.approx(1.05)
    per = np.array([1.0, 2.0, 3.0])
    assert impl.cost_ratio(per, [0, 1, 2, 2], fixed=0.0) == pytest.approx(9 / 6)
    assert isinstance(impl.cost_ratio(per, [0, 1, 2]), float)


# ---------------------------------------------------------------- cross_pass_mix
def test_cross_pass_mix_limits(impl):
    h1 = jax.random.normal(KEY, (2, 3, 8))
    h2 = jax.random.normal(jax.random.fold_in(KEY, 1), (2, 3, 8))
    U = jax.random.normal(jax.random.fold_in(KEY, 2), (8, 2))
    z = jnp.zeros((2, 8))
    np.testing.assert_allclose(impl.cross_pass_mix(h1, h2, jnp.zeros(8), U, z), h1, atol=1e-6)
    np.testing.assert_allclose(impl.cross_pass_mix(h1, h2, jnp.ones(8), U, z), h2, atol=1e-6)


def test_cross_pass_mix_general(impl):
    h1 = jax.random.normal(KEY, (5, 8)).astype(jnp.bfloat16)
    h2 = jax.random.normal(jax.random.fold_in(KEY, 1), (5, 8)).astype(jnp.bfloat16)
    g = jnp.linspace(-1, 1, 8)
    U = jax.random.normal(jax.random.fold_in(KEY, 2), (8, 3))
    V = jax.random.normal(jax.random.fold_in(KEY, 3), (3, 8))
    out = impl.cross_pass_mix(h1, h2, g, U, V)
    a, b = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    ref = a + np.asarray(g) * (b - a) + (b - a) @ np.asarray(U) @ np.asarray(V)
    assert out.dtype == jnp.float32 and out.shape == (5, 8)
    np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------- mcnemar
def test_mcnemar_example(impl):
    a = np.array([True] * 9 + [False] + [True] * 5)
    b = np.array([False] * 9 + [True] + [True] * 5)
    r = impl.mcnemar(a, b)
    assert (r["b_only"], r["a_only"]) == (1, 9)
    assert r["p"] == pytest.approx(2 * 11 / 1024)


def test_mcnemar_symmetric_and_no_disagreement(impl):
    a = np.array([True, False, True, False, True, True])
    b = np.array([False, True, True, False, False, True])
    r1, r2 = impl.mcnemar(a, b), impl.mcnemar(b, a)
    assert r1["p"] == pytest.approx(r2["p"]) and (r1["b_only"], r1["a_only"]) == (r2["a_only"], r2["b_only"])
    assert impl.mcnemar(a, a) == {"b_only": 0, "a_only": 0, "p": 1.0}
    r = impl.mcnemar(np.array([True, False]), np.array([False, True]))
    assert r["p"] == pytest.approx(1.0)                                         # 1 vs 1: capped at 1


# ---------------------------------------------------------------- capped_accuracy
def test_capped_accuracy_example(impl):
    r = impl.capped_accuracy([True, True, False, True], [100, 900, 50, 400], [100, 500, 1000])
    np.testing.assert_allclose(np.asarray(r, np.float64), [0.25, 0.5, 0.75])


def test_capped_accuracy_monotone_and_limits(impl):
    rng = np.random.default_rng(61)
    correct = rng.random(500) < 0.7
    tokens = rng.integers(10, 5000, 500)
    caps = np.array([0, 9, 10, 1000, 2500, 4999, 5000, 10**6])
    r = np.asarray(impl.capped_accuracy(correct, tokens, caps), np.float64)
    assert r.shape == (8,)
    assert np.all(np.diff(r) >= 0)
    assert r[0] == r[1] == 0.0                                                  # nothing fits
    assert r[-1] == pytest.approx(correct.mean()) and r[-2] == pytest.approx(correct.mean())
    assert r[2] == pytest.approx(np.mean(correct & (tokens == 10)))             # tokens == cap fits
