import jax
import jax.numpy as jnp
import numpy as np
import pytest

KEY = jax.random.key(52)


def _rand(i, shape):
    return jax.random.normal(jax.random.fold_in(KEY, i), shape, jnp.float32)


# ---------------------------------------------------------------- ema_update
def test_ema_update_mixes_every_leaf(impl):
    t = {"w": jnp.ones((2, 3)), "layers": [jnp.zeros(4)]}
    o = {"w": jnp.full((2, 3), 3.0), "layers": [jnp.full(4, 2.0)]}
    out = impl.ema_update(t, o, 0.75)
    np.testing.assert_allclose(out["w"], 1.5)                         # 0.75·1 + 0.25·3
    np.testing.assert_allclose(out["layers"][0], 0.5)
    assert jax.tree.structure(out) == jax.tree.structure(t)


def test_ema_update_ends(impl):
    t, o = {"a": _rand(0, (5,))}, {"a": _rand(1, (5,))}
    np.testing.assert_allclose(impl.ema_update(t, o, 1.0)["a"], t["a"])
    np.testing.assert_allclose(impl.ema_update(t, o, 0.0)["a"], o["a"])


# ---------------------------------------------------------------- block_mask
def test_block_mask_rows_and_columns(impl):
    m = np.asarray(impl.block_mask(1, 2, 2, 3, grid=7))
    assert m.shape == (49,) and m.dtype == bool and m.sum() == 6
    assert sorted(np.flatnonzero(m).tolist()) == [9, 10, 11, 16, 17, 18]


def test_block_mask_edge_and_empty(impl):
    m = np.asarray(impl.block_mask(5, 5, 4, 4, grid=7))                # runs off the corner: 2 × 2 left
    assert sorted(np.flatnonzero(m).tolist()) == [40, 41, 47, 48]
    assert not np.asarray(impl.block_mask(0, 0, 0, 3, grid=4)).any()


# ---------------------------------------------------------------- jepa_loss
def test_jepa_loss_only_masked_patches(impl):
    pred, target = jnp.zeros((2, 4, 3)), jnp.ones((2, 4, 3))
    target = target.at[:, 0].set(5.0)                                   # patch 0 is far off, but not masked
    mask = jnp.array([[False, True, True, False], [False, False, True, False]])
    assert float(impl.jepa_loss(pred, target, mask)) == pytest.approx(1.0)
    assert float(impl.jepa_loss(pred, target, jnp.zeros((2, 4), bool))) == 0.0


def test_jepa_loss_no_gradient_into_target(impl):
    pred, target, mask = _rand(2, (3, 5, 4)), _rand(3, (3, 5, 4)), jnp.ones((3, 5), bool)
    gp, gt = jax.grad(lambda p, t: impl.jepa_loss(p, t, mask), argnums=(0, 1))(pred, target)
    assert float(jnp.abs(gp).sum()) > 0 and float(jnp.abs(gt).sum()) == 0.0


# ---------------------------------------------------------------- feature_std
def test_feature_std_collapsed_and_spread(impl):
    same = jnp.tile(jnp.array([[3.0, 4.0]]), (8, 1))
    assert float(impl.feature_std(same)) == pytest.approx(0.0, abs=1e-6)
    z = _rand(4, (4096, 64))
    assert float(impl.feature_std(z)) == pytest.approx(1 / np.sqrt(64), rel=0.05)


def test_feature_std_ignores_scale_and_zero_rows(impl):
    z = _rand(5, (16, 8))
    assert float(impl.feature_std(z * 1000)) == pytest.approx(float(impl.feature_std(z)), rel=1e-4)
    assert np.isfinite(float(impl.feature_std(z.at[0].set(0.0))))


# ---------------------------------------------------------------- cosine_jepa_loss
def test_cosine_jepa_loss_values(impl):
    a = jnp.array([[1.0, 0.0], [0.0, 2.0]])
    assert float(impl.cosine_jepa_loss(a, 3 * a)) == pytest.approx(0.0, abs=1e-6)       # same directions
    assert float(impl.cosine_jepa_loss(a, -a)) == pytest.approx(2.0, abs=1e-6)
    assert float(impl.cosine_jepa_loss(a, a[::-1])) == pytest.approx(1.0, abs=1e-6)     # orthogonal pairs


def test_cosine_jepa_loss_zero_vector_is_finite(impl):
    out = float(impl.cosine_jepa_loss(jnp.zeros((2, 3)), _rand(6, (2, 3))))
    assert out == pytest.approx(1.0)


# ---------------------------------------------------------------- ece
def test_ece_perfect_and_overconfident(impl):
    probs = np.array([[0.9, 0.1]] * 10)
    labels = np.array([0] * 9 + [1])                                   # says 90%, right 9 of 10
    assert impl.ece(probs, labels) == pytest.approx(0.0, abs=1e-9)
    assert impl.ece(probs, np.array([0] * 5 + [1] * 5)) == pytest.approx(0.4)   # says 90%, right half the time


def test_ece_weights_bins_by_count(impl):
    probs = np.array([[0.95, 0.05]] * 3 + [[0.55, 0.45]])
    labels = np.array([0, 0, 0, 1])                                    # bin ~0.95: acc 1; bin ~0.55: acc 0
    assert impl.ece(probs, labels, n_bins=10) == pytest.approx(0.75 * 0.05 + 0.25 * 0.55)
    assert isinstance(impl.ece(probs, labels), float)


def test_brier_extremes_and_uniform(impl):
    assert impl.brier(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1])) == pytest.approx(0.0)
    assert impl.brier(np.array([[1.0, 0.0]]), np.array([1])) == pytest.approx(2.0)
    assert impl.brier(np.full((3, 4), 0.25), np.array([0, 1, 2])) == pytest.approx(0.75)
    assert isinstance(impl.brier(np.array([[0.7, 0.3]]), np.array([0])), float)


def test_brier_rewards_honest_probabilities(impl):
    labels = np.array([0] * 7 + [1] * 3)                               # right 70% of the time
    honest = impl.brier(np.array([[0.7, 0.3]] * 10), labels)
    over = impl.brier(np.array([[0.99, 0.01]] * 10), labels)
    assert honest == pytest.approx(0.42) and honest < over


def test_decision_fields_choice_and_noul(impl):
    f = impl.decision_fields([0.1, 0.6, 0.3], "choice")
    assert f["choice"] == 1 and f["confidence"] == pytest.approx((0.6 - 1 / 3) / (2 / 3))
    assert "score" not in f
    assert impl.decision_fields([0.5, 0.5], "noul") == {"choice": 0, "confidence": pytest.approx(0.0)}
    assert impl.decision_fields([0.0, 1.0], "noul")["confidence"] == pytest.approx(1.0)


def test_decision_fields_score(impl):
    f = impl.decision_fields([0.0, 0.2, 0.6, 0.2, 0.0], "score")
    assert f["choice"] == 2 and f["score"] == pytest.approx(2.0)
    assert f["confidence"] == pytest.approx(1 - 0.4 / 4)
    g = impl.decision_fields([0.5, 0.0, 0.0, 0.0, 0.5], "score")         # split between the ends
    assert g["choice"] == 0 and g["score"] == pytest.approx(2.0) and g["confidence"] == pytest.approx(0.5)
