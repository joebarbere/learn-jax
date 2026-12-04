import jax
import jax.numpy as jnp
import numpy as np
import pytest

KEY = jax.random.key(53)


def _rand(i, shape, lo=0.0, hi=1.0):
    return jax.random.uniform(jax.random.fold_in(KEY, i), shape, jnp.float32, lo, hi)


def _linear_model(K=4, H=5, W=6):
    w = jax.random.normal(jax.random.fold_in(KEY, 99), (H * W * 3, K))
    return w, (lambda x: x.reshape(-1) @ w)


# ---------------------------------------------------------------- saliency
def test_saliency_of_a_linear_model(impl):
    w, f = _linear_model()
    s = np.asarray(impl.saliency(f, _rand(0, (5, 6, 3)), 2))
    assert s.shape == (5, 6) and s.dtype == np.float32
    np.testing.assert_allclose(s, np.abs(np.asarray(w[:, 2]).reshape(5, 6, 3)).max(-1), rtol=1e-5)


def test_saliency_zero_where_ignored(impl):
    def f(x):                                                       # only the top-left pixel's red channel counts
        return jnp.stack([x[0, 0, 0] * 3.0, x.sum()])
    s = np.asarray(impl.saliency(f, _rand(1, (4, 4, 3)), 0))
    assert s[0, 0] == pytest.approx(3.0) and np.count_nonzero(s) == 1


# ---------------------------------------------------------------- fgsm
def test_fgsm_moves_against_the_label(impl):
    _, f = _linear_model()
    x = _rand(2, (5, 6, 3), 0.2, 0.8)
    xa = impl.fgsm(f, x, 1, 0.05)
    assert float(jnp.abs(xa - x).max()) == pytest.approx(0.05, abs=1e-6)
    p0, p1 = jax.nn.softmax(f(x))[1], jax.nn.softmax(f(xa))[1]
    assert float(p1) < float(p0)


def test_fgsm_clips_to_valid_pixels(impl):
    _, f = _linear_model()
    xa = np.asarray(impl.fgsm(f, _rand(3, (5, 6, 3)), 0, 0.5))
    assert xa.min() >= 0.0 and xa.max() <= 1.0
    np.testing.assert_allclose(impl.fgsm(f, _rand(3, (5, 6, 3)), 0, 0.0), _rand(3, (5, 6, 3)))


# ---------------------------------------------------------------- dream_step
def test_dream_step_normalises_the_gradient(impl):
    x = jnp.full((1, 4, 4, 3), 0.5)
    g = _rand(4, (1, 4, 4, 3), -1, 1)
    small, big = impl.dream_step(g * 1e-3, x, 0.01), impl.dream_step(g * 1e3, x, 0.01)
    np.testing.assert_allclose(small, big, atol=1e-5)                   # scale of the gradient doesn't matter
    assert float(jnp.abs(small - x).mean()) == pytest.approx(0.01, rel=1e-3)


def test_dream_step_zero_gradient_and_clip(impl):
    x = _rand(5, (1, 3, 3, 3))
    np.testing.assert_allclose(impl.dream_step(jnp.zeros_like(x), x, 0.1), x)
    out = np.asarray(impl.dream_step(jnp.ones_like(x), x, 10.0))
    assert out.max() <= 1.0 and out.min() >= 0.0


# ---------------------------------------------------------------- gram_matrix
def test_gram_matrix_small_example(impl):
    f = jnp.array([[1.0, 0.0], [0.0, 2.0], [1.0, 2.0], [0.0, 0.0]]).reshape(1, 2, 2, 2)
    g = np.asarray(impl.gram_matrix(f))
    assert g.shape == (1, 2, 2) and g.dtype == np.float32
    np.testing.assert_allclose(g[0], [[0.5, 0.5], [0.5, 2.0]])          # (1+1)/4, (2)/4 ; (4+4)/4


def test_gram_matrix_ignores_position(impl):
    f = _rand(6, (2, 5, 7, 4))
    perm = jax.random.permutation(jax.random.fold_in(KEY, 7), 35)
    shuffled = f.reshape(2, 35, 4)[:, perm].reshape(2, 5, 7, 4)         # same pixels, different places
    np.testing.assert_allclose(impl.gram_matrix(f), impl.gram_matrix(shuffled), rtol=1e-5)
    np.testing.assert_allclose(impl.gram_matrix(f)[1], np.swapaxes(np.asarray(impl.gram_matrix(f)[1]), 0, 1))


# ---------------------------------------------------------------- total_variation
def test_total_variation_values(impl):
    assert float(impl.total_variation(jnp.full((2, 4, 4, 3), 0.3))) == pytest.approx(0.0)
    stripes = jnp.tile(jnp.array([0.0, 1.0]), 2)[None, :, None, None] * jnp.ones((1, 4, 3, 1))
    assert float(impl.total_variation(stripes)) == pytest.approx(1.0)  # every vertical step is 1, horizontal 0


def test_total_variation_single_row(impl):
    row = jnp.array([0.0, 1.0, 0.0])[None, None, :, None]
    assert float(impl.total_variation(row)) == pytest.approx(1.0)
    assert float(impl.total_variation(jnp.ones((1, 1, 1, 3)))) == 0.0


# ---------------------------------------------------------------- instance_norm
def test_instance_norm_per_image_and_channel(impl):
    x = _rand(8, (3, 6, 5, 4)) * jnp.array([1.0, 10.0, 100.0, 3.0]) + jnp.arange(3.0)[:, None, None, None]
    y = np.asarray(impl.instance_norm(x))
    np.testing.assert_allclose(y.mean((1, 2)), 0.0, atol=1e-4)
    np.testing.assert_allclose(y.std((1, 2)), 1.0, atol=1e-3)


def test_instance_norm_does_not_mix_the_batch(impl):
    a, b = _rand(9, (1, 4, 4, 2)), _rand(10, (1, 4, 4, 2)) * 50
    alone = np.asarray(impl.instance_norm(a))
    together = np.asarray(impl.instance_norm(jnp.concatenate([a, b])))[:1]
    np.testing.assert_allclose(alone, together, rtol=1e-5, atol=1e-6)
    assert np.isfinite(np.asarray(impl.instance_norm(jnp.ones((1, 3, 3, 2))))).all()
