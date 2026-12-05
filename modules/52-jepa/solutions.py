"""Module 52 reference solutions."""
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np


def ema_update(target, online, m):
    return jax.tree.map(lambda t, o: m * t + (1 - m) * o, target, online)


def block_mask(top, left, h, w, grid=7):
    m = np.zeros((grid, grid), bool)
    m[max(top, 0):max(top + h, 0), max(left, 0):max(left + w, 0)] = True
    return m.reshape(-1)


def jepa_loss(pred, target, mask):
    se = ((pred - jax.lax.stop_gradient(target)) ** 2).mean(-1)
    return ((se * mask).sum() / jnp.maximum(mask.sum(), 1)).astype(jnp.float32)


def feature_std(z):
    z = z / jnp.maximum(jnp.linalg.norm(z, axis=-1, keepdims=True), 1e-12)
    return z.std(0).mean().astype(jnp.float32)


def cosine_jepa_loss(a, b):
    cos = (a * b).sum(-1) / (jnp.linalg.norm(a, axis=-1) * jnp.linalg.norm(b, axis=-1) + 1e-8)
    return (1.0 - cos.mean()).astype(jnp.float32)


def ece(probs, labels, n_bins=15):
    probs, labels = np.asarray(probs), np.asarray(labels)
    conf, right = probs.max(-1), probs.argmax(-1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(right[m].mean() - conf[m].mean())
    return float(out)


def brier(probs, labels):
    p = np.asarray(probs, np.float64)
    onehot = np.eye(p.shape[1])[np.asarray(labels)]
    return float(((p - onehot) ** 2).sum(-1).mean())


def decision_fields(probs, kind):
    p = np.asarray(probs, np.float64)
    K = len(p)
    mode = int(np.argmax(p))
    out = {"choice": mode}
    if kind == "score":
        out["score"] = float((np.arange(K) * p).sum())
        out["confidence"] = float(1 - (p * np.abs(np.arange(K) - mode)).sum() / (K - 1))
    else:
        out["confidence"] = float((p.max() - 1 / K) / (1 - 1 / K))
    return out
