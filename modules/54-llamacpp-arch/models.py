"""Module 54's model: "speedgpt", a small GPT with four tricks from the modded-nanogpt speedrun, in plain JAX.

    RoPE (NeoX halves) + QK-norm   queries and keys are RMS-normed per head (with a gain), then rotated
    ReLU² MLP                      down(relu(up(x))²), no gate
    value embeddings               a second token-embedding table, added to every layer's V with a learned
                                   per-layer scale
    logit soft-capping             c · tanh(logits / c), c = 15

No released llama.cpp knows this combination, which is the point: the lesson adds it (speedgpt.patch).
Same data and tokenizer as Module 16 (the detective corpus, 8,192-token BPE). Params are a plain dict; per-layer
weights are stacked on a leading axis and run with lax.scan. Weight matrices are stored (in, out), as JAX
multiplies x @ W — the GGUF export transposes them.

`forward(..., taps=True)` also returns per-layer intermediates, named like llama.cpp's graph callbacks
(attn_norm-0, Qcur_rope-0, Vcur_ve-0, ffn_out-0, l_out-0, result_norm, result_output), for layer-by-layer debugging.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "54-llamacpp-arch"

CONFIG = {"vocab": 8192, "d_model": 384, "n_layers": 6, "n_heads": 6, "d_ff": 1536, "seq_len": 256,
          "rope_theta": 10000.0, "softcap": 15.0, "eps": 1e-6}


def init(key, cfg=CONFIG):
    V, d, L, ff = cfg["vocab"], cfg["d_model"], cfg["n_layers"], cfg["d_ff"]
    hd = d // cfg["n_heads"]
    ks = iter(jax.random.split(key, 12))

    def normal(shape, std):
        return std * jax.random.normal(next(ks), shape, jnp.float32)

    out_std = 0.02 / np.sqrt(2 * L)                     # GPT-2's scaled init for the residual projections
    return {
        "tok_embd": normal((V, d), 0.02),
        "value_embd": normal((V, d), 0.02),
        "ve_scale": jnp.full((L,), 0.5, jnp.float32),
        "layers": {
            "attn_norm": jnp.ones((L, d)), "ffn_norm": jnp.ones((L, d)),
            "wq": normal((L, d, d), 0.02), "wk": normal((L, d, d), 0.02), "wv": normal((L, d, d), 0.02),
            "wo": normal((L, d, d), out_std),
            "q_norm": jnp.ones((L, hd)), "k_norm": jnp.ones((L, hd)),
            "up": normal((L, d, ff), 0.02), "down": normal((L, ff, d), out_std),
        },
        "out_norm": jnp.ones((d,)),
        "output": normal((d, V), 0.02),
    }


def rms_norm(x, w, eps):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)).astype(x.dtype) * w


def rope_neox(x, pos, theta):
    """x (..., T, H, hd): rotate the pair (i, i + hd/2) by pos · theta^(-2i/hd) — llama.cpp's NEOX mode."""
    hd = x.shape[-1]
    inv = theta ** (-jnp.arange(0, hd, 2, dtype=jnp.float32) / hd)                       # (hd/2,)
    ang = pos[:, None].astype(jnp.float32) * inv                                          # (T, hd/2)
    cos, sin = jnp.cos(ang)[:, None, :], jnp.sin(ang)[:, None, :]                         # (T, 1, hd/2)
    x1, x2 = x[..., : hd // 2].astype(jnp.float32), x[..., hd // 2:].astype(jnp.float32)
    return jnp.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).astype(x.dtype)


def forward(params, tokens, cfg=CONFIG, taps=False):
    """tokens (B, T) int -> logits (B, T, vocab) float32 (and a dict of intermediates if taps)."""
    B, T = tokens.shape
    H, eps = cfg["n_heads"], cfg["eps"]
    d = params["tok_embd"].shape[1]
    hd = d // H
    pos = jnp.arange(T)
    x = params["tok_embd"][tokens]
    ve = params["value_embd"][tokens].reshape(B, T, H, hd)
    mask = jnp.tril(jnp.ones((T, T), bool))

    def layer(x, lp):
        p, scale = lp
        h = rms_norm(x, p["attn_norm"], eps)
        q = (h @ p["wq"]).reshape(B, T, H, hd)
        k = (h @ p["wk"]).reshape(B, T, H, hd)
        v = (h @ p["wv"]).reshape(B, T, H, hd)
        q = rope_neox(rms_norm(q, p["q_norm"], eps), pos, cfg["rope_theta"])
        q_rope = q
        k = rope_neox(rms_norm(k, p["k_norm"], eps), pos, cfg["rope_theta"])
        v = v + scale.astype(v.dtype) * ve
        s = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) / np.sqrt(hd)
        a = jax.nn.softmax(jnp.where(mask, s, -jnp.inf), -1).astype(v.dtype)
        o = jnp.einsum("bhqk,bkhd->bqhd", a, v).reshape(B, T, d)
        x = x + o @ p["wo"]
        hf = rms_norm(x, p["ffn_norm"], eps)
        f = jnp.square(jax.nn.relu(hf @ p["up"])) @ p["down"]
        x = x + f
        return x, {"attn_norm": h, "Qcur_rope": q_rope, "Vcur_ve": v, "ffn_out": f, "l_out": x}

    x, per_layer = jax.lax.scan(layer, x, (params["layers"], params["ve_scale"]))
    hn = rms_norm(x, params["out_norm"], eps)
    raw = (hn @ params["output"]).astype(jnp.float32)
    c = cfg["softcap"]
    logits = c * jnp.tanh(raw / c)
    if not taps:
        return logits
    t = {f"{k}-{i}": per_layer[k][i] for k in per_layer for i in range(cfg["n_layers"])}
    t.update(result_norm=hn, result_output=logits)
    return logits, t


def loss_fn(params, tokens, cfg=CONFIG):
    logits = forward(params, tokens[:, :-1], cfg)
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), tokens[:, 1:, None], -1))


def count_params(params) -> int:
    return int(sum(np.prod(a.shape) for a in jax.tree.leaves(params)))


# ---------------------------------------------------------------- checkpoints (plain .npz, no pickle)
def save(params, out: Path, cfg=CONFIG, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    flat = {jax.tree_util.keystr(p): np.asarray(v, np.float32) for p, v in jax.tree_util.tree_flatten_with_path(params)[0]}
    np.savez(out / "params.tmp.npz", **flat)
    (out / "params.tmp.npz").replace(out / "params.npz")
    (out / "config.json").write_text(json.dumps({"model": cfg, **(extra or {})}, indent=1))


def load(out: Path = RUNS):
    """(params, cfg) from a run directory, or None if train.py hasn't run."""
    if not (out / "params.npz").exists():
        return None
    cfg = json.loads((out / "config.json").read_text())["model"]
    z = np.load(out / "params.npz")
    template = init(jax.random.key(0), cfg)
    params = jax.tree_util.tree_map_with_path(lambda p, _: jnp.asarray(z[jax.tree_util.keystr(p)]), template)
    return params, cfg


def generate(params, prompt, n, key, cfg=CONFIG, temperature=0.8, top_k=40):
    """Sample n tokens after prompt (a list of ids), re-running the whole window each step (no KV cache)."""
    T = cfg["seq_len"]
    f = jax.jit(lambda p, x: forward(p, x, cfg)[0, -1])
    toks = list(prompt)
    for _ in range(n):
        window = jnp.asarray(toks[-T:])[None]
        logits = f(params, window) / temperature
        kth = jnp.sort(logits)[-top_k]
        key, sub = jax.random.split(key)
        toks.append(int(jax.random.categorical(sub, jnp.where(logits < kth, -jnp.inf, logits))))
    return toks


def generate_fixed(params, prompt, n, key, cfg=CONFIG, temperature=0.8, top_k=40):
    """Like generate, but every step runs the same (1, seq_len) shape, so jit compiles once: the tokens sit at
    the start of a fixed window and causality makes the padding after them irrelevant."""
    T = cfg["seq_len"]

    @jax.jit
    def next_logits(p, window, i):
        return forward(p, window, cfg)[0, i]

    toks = list(prompt)
    for _ in range(n):
        ctx = toks[-T:]
        window = jnp.zeros((1, T), jnp.int32).at[0, : len(ctx)].set(jnp.asarray(ctx))
        logits = next_logits(params, window, len(ctx) - 1) / temperature
        kth = jnp.sort(logits)[-top_k]
        key, sub = jax.random.split(key)
        toks.append(int(jax.random.categorical(sub, jnp.where(logits < kth, -jnp.inf, logits))))
    return toks


# ---------------------------------------------------------------- reading a GGUF file (no llama.cpp needed)
def gguf_read(path):
    """(metadata, tensors) from a GGUF header: see learnjax/gguf.py, shared with Modules 55 and 56."""
    from learnjax import gguf
    return gguf.read(path)
