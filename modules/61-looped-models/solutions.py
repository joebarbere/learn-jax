"""Reference solutions for Module 61 (see exercises.py for the specifications)."""
import math

import jax.numpy as jnp
import numpy as np


def pointer_jump(parent, steps, doubling):
    parent = np.asarray(parent)
    p = parent.copy()
    for _ in range(steps):
        p = p[p] if doubling else parent[p]
    return p


def layer_schedule(n_layers, start, stop, passes):
    return list(range(stop)) + list(range(start, stop)) * (passes - 1) + list(range(stop, n_layers))


def cost_ratio(per_layer, schedule, fixed=0.0):
    per_layer = np.asarray(per_layer, np.float64)
    return float((fixed + per_layer[np.asarray(schedule, int)].sum()) / (fixed + per_layer.sum()))


def cross_pass_mix(h1, h2, gate, U, V):
    h1 = jnp.asarray(h1, jnp.float32)
    d = jnp.asarray(h2, jnp.float32) - h1
    return h1 + jnp.asarray(gate, jnp.float32) * d + (d @ jnp.asarray(U, jnp.float32)) @ jnp.asarray(V, jnp.float32)


def mcnemar(a_correct, b_correct):
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    b_only, a_only = int(np.sum(b & ~a)), int(np.sum(a & ~b))
    m = b_only + a_only
    if m == 0:
        return {"b_only": 0, "a_only": 0, "p": 1.0}
    k = min(b_only, a_only)
    tail = sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m
    return {"b_only": b_only, "a_only": a_only, "p": min(1.0, 2 * tail)}


def capped_accuracy(correct, tokens, caps):
    correct, tokens = np.asarray(correct, bool), np.asarray(tokens)
    caps = np.asarray(caps).reshape(-1, 1)
    return (correct[None, :] & (tokens[None, :] <= caps)).mean(axis=1).astype(np.float64)
