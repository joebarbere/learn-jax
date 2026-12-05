"""Module 54 reference solutions. NumPy only: convert.py imports this in the llama.cpp container, which has no JAX."""
import numpy as np


def to_gguf(params, cfg):
    t = {"token_embd.weight": params["tok_embd"],
         "value_embd.weight": params["value_embd"],
         "output_norm.weight": params["out_norm"],
         "output.weight": np.asarray(params["output"]).T}
    names = {"attn_norm": "attn_norm", "q_norm": "attn_q_norm", "k_norm": "attn_k_norm", "ffn_norm": "ffn_norm",
             "wq": "attn_q", "wk": "attn_k", "wv": "attn_v", "wo": "attn_output", "up": "ffn_up", "down": "ffn_down"}
    lp = params["layers"]
    for i in range(cfg["n_layers"]):
        for k, g in names.items():
            a = np.asarray(lp[k][i])
            t[f"blk.{i}.{g}.weight"] = a.T if a.ndim == 2 else a
    return {k: np.ascontiguousarray(v, np.float32) for k, v in t.items()}


def softcap(x, c):
    return (c * np.tanh(np.asarray(x, np.float64) / c)).astype(np.float32)


def neox_to_norm_perm(hd):
    half = np.arange(hd // 2)
    return np.stack([half, half + hd // 2], 1).reshape(-1)


def _roundf(x):
    a = np.abs(x)
    return np.sign(x) * (np.floor(a) + np.floor(2 * (a - np.floor(a))))


def quantize_q8_0(x):
    b = np.asarray(x, np.float32).reshape(-1, 32)
    d = np.abs(b).max(1, keepdims=True) / 127
    with np.errstate(divide="ignore"):
        q = _roundf(b * np.where(d == 0, 0, 1 / d))
    return np.concatenate([d.astype(np.float16).view(np.uint8), q.astype(np.int8).view(np.uint8)], 1).reshape(-1)


def dequantize_q8_0(buf, n):
    b = np.asarray(buf, np.uint8).reshape(-1, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (d * b[:, 2:].copy().view(np.int8).astype(np.float32)).reshape(-1)[:n]


def first_divergence(ref, test, order, rtol=1e-2):
    for name in order:
        if name not in ref or name not in test:
            continue
        r = np.asarray(ref[name], np.float64).reshape(-1)
        t = np.asarray(test[name], np.float64).reshape(-1)
        if r.shape != t.shape or np.linalg.norm(t - r) > rtol * np.linalg.norm(r):
            return name
    return None


def compare_logits(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    la = a - a.max(-1, keepdims=True)
    la -= np.log(np.exp(la).sum(-1, keepdims=True))
    lb = b - b.max(-1, keepdims=True)
    lb -= np.log(np.exp(lb).sum(-1, keepdims=True))
    kl = (np.exp(la) * (la - lb)).sum(-1)
    return {"max_abs": float(np.abs(a - b).max()),
            "top1_agree": float((a.argmax(-1) == b.argmax(-1)).mean()),
            "kl": float(kl.mean())}
