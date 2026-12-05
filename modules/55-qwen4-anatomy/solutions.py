"""Module 55 reference solutions."""
import jax
import jax.numpy as jnp
import numpy as np


def hc_combine(X, y, inject):
    return X + 2 * jax.nn.sigmoid(inject)[..., None] * y[..., None, :]


def hc_mix(X, norm, down, up, inject_w, eps=1e-6):
    S, d = X.shape[-2:]
    xf = X.astype(jnp.float32)
    xh = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps) * norm).reshape(*X.shape[:-2], S * d)
    lo = jax.nn.silu(xh @ down / S)
    g = (lo @ up).reshape(X.shape)
    return jnp.mean(xh.reshape(X.shape) * jax.nn.sigmoid(g), -2), xh @ inject_w / S


def engram_rows(tokens, multipliers, sizes, eos):
    t = np.asarray(tokens, np.uint64)
    m = np.asarray(multipliers, np.uint64)
    T = len(t)
    p1 = np.concatenate([[eos], t[:-1]]).astype(np.uint64)
    p2 = np.concatenate([[eos, eos], t[:-2]]).astype(np.uint64)[:T]
    p2 = np.where(p1 == np.uint64(eos), np.uint64(eos), p2)
    with np.errstate(over="ignore"):
        m2 = (t * m[0]) ^ (p1 * m[1])
        m3 = m2 ^ (p2 * m[2])
    sizes = [int(s) for s in sizes]
    offs = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.uint64)
    half = len(sizes) // 2
    out = np.empty((T, len(sizes)), np.int64)
    for h, s in enumerate(sizes):
        out[:, h] = ((m2 if h < half else m3) % np.uint64(s) + offs[h]).astype(np.int64)
    return out


def block_select(scores, T, pool, keep):
    nb = T // pool
    t = jnp.arange(T)
    complete = (jnp.arange(nb) + 1) * pool - 1 <= t[:, None]
    s = jnp.where(complete, scores, -jnp.inf)
    if nb >= keep:
        kth = jnp.sort(s, -1)[..., -keep][..., None]
    else:
        kth = jnp.full(s.shape[:-1] + (1,), -jnp.inf)
    chosen = (s >= kth) & complete
    kb = t // pool
    by_block = jnp.take(chosen, kb, axis=-1)
    tail = (kb[None, :] == (t // pool)[:, None]) & (t[None, :] <= t[:, None]) & ((t % pool) != pool - 1)[:, None]
    return (by_block | tail) & (t[None, :] <= t[:, None])


def moe_route(logits, k):
    p = jax.nn.softmax(jnp.asarray(logits, jnp.float32), -1)
    w, top = jax.lax.top_k(p, k)
    return top, w / jnp.maximum(w.sum(-1, keepdims=True), 6.1e-5)


def count_params(tensors, n_trunk, n_experts, top_k):
    total = active = 0
    for name, info in tensors.items():
        if name.startswith(("per_layer_token_embd", f"blk.{n_trunk}.")):
            continue
        n = int(np.prod(info["ne"]))
        total += n
        if name.startswith("token_embd"):
            continue
        active += n * top_k // n_experts if "_exps" in name else n
    return total, active
