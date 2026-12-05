"""Reference solutions for Module 58 (see exercises.py for the specifications)."""
import jax
import jax.numpy as jnp


def layer_kernel(n_layers, peak, width, max_w, min_w):
    d = jnp.abs(jnp.arange(n_layers, dtype=jnp.float32) - peak)
    w = max_w + (d / width) * (min_w - max_w)
    return jnp.where(d <= width, w, 0.0).astype(jnp.float32)


def project_off(r, m):
    r, m = jnp.asarray(r, jnp.float32), jnp.asarray(m, jnp.float32)
    mh = m / jnp.linalg.norm(m, axis=-1, keepdims=True)
    return r - jnp.sum(r * mh, -1, keepdims=True) * mh


def mpoa(W, u):
    Wf = jnp.asarray(W, jnp.float32)
    uh = jnp.asarray(u, jnp.float32) / jnp.linalg.norm(u)
    n = jnp.linalg.norm(Wf, axis=0, keepdims=True)
    V = Wf / jnp.maximum(n, 1e-12)
    V = V - (V @ uh)[:, None] * uh[None, :]
    V = V / jnp.maximum(jnp.linalg.norm(V, axis=0, keepdims=True), 1e-12)
    return (V * n).astype(jnp.asarray(W).dtype)


def pareto_front(points):
    pts = [tuple(map(float, p)) for p in points]
    keep = [i for i, (a, b) in enumerate(pts)
            if not any(a2 <= a and b2 <= b and (a2 < a or b2 < b) for a2, b2 in pts)]
    return sorted(keep, key=lambda i: pts[i])


def knn_mean_distance(a, b, k):
    a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
    d = jnp.sqrt(jnp.maximum(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1), 0.0))
    return -jax.lax.top_k(-d, k)[0].mean(-1)


def ara_loss(y_good, y_bad, new_good, new_bad, keep_weight, steer_weight, overcorrect, k):
    keep = jnp.mean((jnp.asarray(new_good, jnp.float32) - jnp.asarray(y_good, jnp.float32)) ** 2)
    pull = knn_mean_distance(new_bad, y_good, k).mean()
    push = knn_mean_distance(new_bad, y_bad, k).mean()
    return (keep_weight * keep + steer_weight * (pull - overcorrect * push)).astype(jnp.float32)
