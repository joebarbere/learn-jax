import jax
import jax.numpy as jnp
import numpy as np
import pytest

KEY = jax.random.key(58)


def _r(i, shape):
    return jax.random.normal(jax.random.fold_in(KEY, i), shape, jnp.float32)


# ---------------------------------------------------------------- layer_kernel
def test_layer_kernel_example(impl):
    np.testing.assert_allclose(impl.layer_kernel(5, 2, 2, 1.0, 0.5), [0.5, 0.75, 1.0, 0.75, 0.5], atol=1e-6)


def test_layer_kernel_fractional_and_zero_outside(impl):
    k = np.asarray(impl.layer_kernel(10, 6.5, 1.5, 1.2, 0.3))
    np.testing.assert_allclose(k, [0, 0, 0, 0, 0, 0.3, 0.9, 0.9, 0.3, 0], atol=1e-6)
    assert k.dtype == np.float32 and k.shape == (10,)


# ---------------------------------------------------------------- project_off
def test_project_off_orthogonal_and_batched(impl):
    r, m = _r(0, (4, 16)), _r(1, (4, 16)) + 3.0
    p = impl.project_off(r, m)
    np.testing.assert_allclose(jnp.sum(p * m, -1), 0.0, atol=1e-4)
    # what's left of r orthogonal to m is untouched
    q = _r(2, (16,))
    q = q - jnp.dot(q, m[0]) / jnp.dot(m[0], m[0]) * m[0]
    np.testing.assert_allclose(impl.project_off(q, m[0]), q, atol=1e-5)


def test_project_off_parallel_gives_zero(impl):
    m = _r(3, (8,))
    np.testing.assert_allclose(impl.project_off(2.5 * m, m), 0.0, atol=1e-5)


# ---------------------------------------------------------------- mpoa
def test_mpoa_keeps_column_norms_and_removes_most_of_u(impl):
    W, u = _r(4, (24, 12)), _r(5, (12,))
    e = impl.mpoa(W, u)
    np.testing.assert_allclose(jnp.linalg.norm(e, axis=0), jnp.linalg.norm(W, axis=0), rtol=1e-5)
    uh = u / jnp.linalg.norm(u)
    assert float(jnp.linalg.norm(e @ uh)) < 0.6 * float(jnp.linalg.norm(W @ uh))


def test_mpoa_zero_column_and_dtype(impl):
    W = _r(6, (10, 6)).at[:, 2].set(0.0).astype(jnp.bfloat16)
    e = impl.mpoa(W, _r(7, (6,)))
    assert e.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(e.astype(jnp.float32)))) and float(jnp.abs(e[:, 2]).max()) == 0.0


def test_mpoa_u_orthogonal_to_everything_changes_nothing(impl):
    W = _r(8, (10, 6)).at[:, 5].set(0.0)
    u = jnp.zeros(6).at[5].set(1.0)          # W never writes along u
    np.testing.assert_allclose(impl.mpoa(W, u), W, atol=1e-5)


# ---------------------------------------------------------------- pareto_front
def test_pareto_front(impl):
    pts = [(0.5, 0.1), (0.2, 0.3), (0.2, 0.5), (0.6, 0.05), (0.1, 0.9), (0.5, 0.2)]
    assert impl.pareto_front(pts) == [4, 1, 0, 3]


def test_pareto_front_ties_and_empty(impl):
    assert impl.pareto_front([(1, 1), (1, 1), (2, 0)]) == [0, 1, 2]
    assert impl.pareto_front([]) == []


# ---------------------------------------------------------------- knn_mean_distance / ara_loss
def test_knn_mean_distance(impl):
    a = jnp.array([[0.0, 0.0], [10.0, 0.0]])
    b = jnp.array([[3.0, 4.0], [1.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(impl.knn_mean_distance(a, b, 1), [1.0, np.hypot(7, 4)], rtol=1e-5)
    np.testing.assert_allclose(impl.knn_mean_distance(a, b, 3)[0], (5 + 1 + 2) / 3, rtol=1e-5)


def test_ara_loss_terms(impl):
    yg, yb = _r(9, (6, 4)), _r(10, (5, 4)) + 4.0
    # unchanged outputs: keep = 0, pull = distance from bad to good, push = distance of bad to itself = 0 (k=1)
    want = 0.1 * float(impl.knn_mean_distance(yb, yg, 1).mean())
    got = impl.ara_loss(yg, yb, yg, yb, keep_weight=1.0, steer_weight=0.1, overcorrect=0.5, k=1)
    assert float(got) == pytest.approx(want, rel=1e-5)
    # moving the good outputs costs keep_weight · mean squared shift
    got2 = impl.ara_loss(yg, yb, yg + 1.0, yb, keep_weight=2.0, steer_weight=0.0, overcorrect=0.5, k=1)
    assert float(got2) == pytest.approx(2.0, rel=1e-5)


def test_ara_loss_rewards_moving_bad_among_good(impl):
    yg, yb = _r(11, (8, 4)), _r(12, (8, 4)) + 5.0
    before = impl.ara_loss(yg, yb, yg, yb, 1.0, 1.0, 0.5, 3)
    after = impl.ara_loss(yg, yb, yg, yg[:8] + 0.01, 1.0, 1.0, 0.5, 3)
    assert float(after) < float(before)
