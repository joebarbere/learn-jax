"""Module 55: a tiny Qwen4 in plain JAX, built from the parts in ARCHITECTURE.md, scaled down ~200× in width.

    hyper-connections   4 residual streams, a sigmoid-gated low-rank mix before every block, 2σ(inject) writes
    Gated DeltaNet      3 of every 4 layers: the delta rule with a decay, run as a lax.scan over time
    sparse attention    every 4th layer: an indexer scores blocks of 4 pooled keys and keeps the top few blocks
    mixture of experts  every layer: softmax top-k over routed experts + a sigmoid-gated shared expert
    engram              layer 1: hashed bigrams and trigrams read from one big table, gated against the stream

Same data and tokenizer as Modules 16 and 54 (the detective corpus, 8,192 tokens). `variant(...)` switches parts
off for the ablations in train.py: hc=False uses one plain residual stream with RMSNorm before each block,
engram=False drops the table, gdn=False makes every layer full (dense) attention.

Shapes follow ARCHITECTURE.md with Qwen4's numbers divided down: d 2048 → 192, 40 layers → 8, 256 experts → 16
(top 8 → top 2), 512-token blocks kept → 8 blocks of 4 (so a 256-token window is sparse, as a ~10k-token one is
for the real model). Params are plain nested dicts; per-layer params are lists (layers differ in kind).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "55-qwen4-anatomy"

CONFIG = {
    "vocab": 8192, "d": 192, "n_layers": 8, "attn_every": 4,      # layers 3 and 7 are attention, as in Qwen4
    "streams": 4, "hc_rank": 32,
    "attn_heads": 4, "attn_kv_heads": 1, "attn_hd": 48, "rope_dims": 16, "rope_theta": 1e4,
    "idx_heads": 2, "idx_hd": 32, "pool": 4, "keep_blocks": 8,
    "gdn_heads": 4, "gdn_hd": 48, "conv": 4,
    "experts": 16, "top_k": 2, "d_expert": 128, "d_shared": 128,
    "engram": True, "engram_layer": 1, "engram_heads": 4, "engram_dim": 48, "engram_rows": 20011, "ngram": 3,
    "hc": True, "gdn": True, "seq_len": 256, "eps": 1e-6, "aux_coef": 0.01, "idx_coef": 0.1,
}


def variant(**over):
    return {**CONFIG, **over}


def is_attention(cfg, i):
    return (not cfg["gdn"]) or (i + 1) % cfg["attn_every"] == 0


# ---------------------------------------------------------------- the engram's hash (host side, NumPy)
MULTIPLIERS = np.array([23703573157769, 20109073645365, 8052911324071], dtype=np.uint64)   # Qwen4's own constants


def engram_rows(tokens, n_heads, rows, eos=0, multipliers=MULTIPLIERS):
    """(T,) token ids -> (T, n_heads) table rows. Heads [0, n/2) hash bigrams, [n/2, n) trigrams, each into its own
    prime-sized slice. A predecessor that is EOS (here the <|doc|> separator, id 0) or before the start cuts the
    window: it and anything older read as eos. ARCHITECTURE.md, 'Engram'."""
    t = np.asarray(tokens, np.uint64)
    T = len(t)
    prev1 = np.concatenate([[eos], t[:-1]]).astype(np.uint64)
    prev2 = np.concatenate([[eos, eos], t[:-2]]).astype(np.uint64)[:T]
    prev2 = np.where(prev1 == eos, np.uint64(eos), prev2)
    with np.errstate(over="ignore"):
        mixed2 = (t * multipliers[0]) ^ (prev1 * multipliers[1])
        mixed3 = mixed2 ^ (prev2 * multipliers[2])
    sizes = head_sizes(n_heads, rows)
    offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.uint64)
    half = n_heads // 2
    out = np.empty((T, n_heads), np.int64)
    for h in range(n_heads):
        m = mixed2 if h < half else mixed3
        out[:, h] = (m % np.uint64(sizes[h]) + offsets[h]).astype(np.int64)
    return out


def head_sizes(n_heads, rows):
    """n_heads distinct primes at or above `rows` (Qwen4: 16 primes ≈ 10,000,019 … 10,000,339)."""
    out, n = [], rows
    while len(out) < n_heads:
        if n > 1 and all(n % p for p in range(2, int(n ** 0.5) + 1)):
            out.append(n)
        n += 1
    return out


# ---------------------------------------------------------------- init
def _dense(key, fan_in, shape):
    return jax.random.normal(key, shape, jnp.float32) / math.sqrt(fan_in)


def init(key, cfg=CONFIG):
    d, S, V = cfg["d"], cfg["streams"] if cfg["hc"] else 1, cfg["vocab"]
    D = S * d
    keys = iter(jax.random.split(key, 400))
    nk = lambda: next(keys)

    def hc():
        return {"norm": jnp.ones((S, d)), "down": _dense(nk(), D, (D, cfg["hc_rank"])),
                "up": jnp.zeros((cfg["hc_rank"], D)), "inject": jnp.zeros((D, S))}

    def attn():
        H, KV, hd, I, ih = cfg["attn_heads"], cfg["attn_kv_heads"], cfg["attn_hd"], cfg["idx_heads"], cfg["idx_hd"]
        return {"wq": _dense(nk(), d, (d, H * hd)), "wgate": _dense(nk(), d, (d, H * hd)),
                "wk": _dense(nk(), d, (d, KV * hd)), "wv": _dense(nk(), d, (d, KV * hd)),
                "wo": _dense(nk(), H * hd, (H * hd, d)) * 0.5, "q_norm": jnp.ones(hd), "k_norm": jnp.ones(hd),
                "iq": _dense(nk(), d, (d, I * ih)), "ik": _dense(nk(), d, (d, ih)),
                "iq_norm": jnp.ones(ih), "ik_norm": jnp.ones(ih)}

    def gdn():
        H, hd = cfg["gdn_heads"], cfg["gdn_hd"]
        return {"wqkv": _dense(nk(), d, (d, 3 * H * hd)), "wz": _dense(nk(), d, (d, H * hd)),
                "conv": jnp.zeros((cfg["conv"], 3 * H * hd)).at[-1].set(1.0),
                "wba": _dense(nk(), d, (d, 2 * H)), "dt_bias": jnp.zeros(H),
                "a_log": jnp.log(jnp.linspace(1.0, 16.0, H)), "norm": jnp.ones(hd),
                "wo": _dense(nk(), H * hd, (H * hd, d)) * 0.5}

    def moe():
        E, de, ds = cfg["experts"], cfg["d_expert"], cfg["d_shared"]
        return {"router": jnp.zeros((d, E)),
                "gate": _dense(nk(), d, (E, d, de)), "up": _dense(nk(), d, (E, d, de)),
                "down": _dense(nk(), de, (E, de, d)) * 0.5,
                "s_gate": _dense(nk(), d, (d, ds)), "s_up": _dense(nk(), d, (d, ds)),
                "s_down": _dense(nk(), ds, (ds, d)) * 0.5, "s_router": jnp.zeros(d)}

    layers = []
    for i in range(cfg["n_layers"]):
        lp = {"mix_hc": hc(), "ffn_hc": hc(), "moe": moe()}
        lp["mixer"] = attn() if is_attention(cfg, i) else gdn()
        layers.append(lp)
    p = {"tok_embd": _dense(nk(), 1, (V, d)) * 0.02, "layers": layers, "head_hc": hc(),
         "output": _dense(nk(), d, (d, V))}
    if cfg["engram"]:
        n, e = cfg["engram_heads"], cfg["engram_dim"]
        table = sum(head_sizes(n, cfg["engram_rows"]))
        p["engram"] = {"table": jax.random.normal(nk(), (table, e)) * 0.02,
                       "key": _dense(nk(), n * e, (n * e, D)), "value": _dense(nk(), n * e, (n * e, d)),
                       "k_norm": jnp.ones((S, d)), "q_norm": jnp.ones((S, d)), "c_norm": jnp.ones((S, d)),
                       "conv": jnp.zeros((4, D))}
    return p


# ---------------------------------------------------------------- the pieces
def rms_norm(x, w, eps=1e-6):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + eps)).astype(x.dtype) * w


def hc_mix(p, X, cfg):
    """X (B, T, S, d) -> (m (B, T, d), inject (B, T, S)). The block's input: a gated average of normed streams."""
    S, d = X.shape[-2:]
    xh = rms_norm(X, p["norm"], cfg["eps"]).reshape(*X.shape[:-2], S * d)
    lo = jax.nn.silu(xh @ p["down"] / S)
    inject = xh @ p["inject"] / S
    g = (lo @ p["up"]).reshape(X.shape)
    m = jnp.mean(xh.reshape(X.shape) * jax.nn.sigmoid(g), axis=-2)
    return m, inject


def hc_combine(X, y, inject):
    """Write the block output y (B, T, d) into each stream, scaled by 2σ(inject) (1 when inject is 0)."""
    return X + 2 * jax.nn.sigmoid(inject)[..., None] * y[..., None, :]


def rope(x, pos, dims, theta):
    """Rotate the first `dims` of each head (NeoX pairs within them), leave the rest: Qwen4's partial RoPE."""
    r, rest = x[..., :dims], x[..., dims:]
    half = dims // 2
    inv = theta ** (-jnp.arange(half, dtype=jnp.float32) * 2 / dims)
    ang = pos[..., None].astype(jnp.float32) * inv
    c, s = jnp.cos(ang)[..., None, :], jnp.sin(ang)[..., None, :]
    a, b = r[..., :half].astype(jnp.float32), r[..., half:].astype(jnp.float32)
    return jnp.concatenate([(a * c - b * s).astype(x.dtype), (b * c + a * s).astype(x.dtype), rest], -1)


def block_select(scores, T, pool, keep):
    """scores (B, T, n_blocks) -> boolean mask (B, T, T) of the keys each query may attend to.

    A block is visible to query t once it is complete (its last token ≤ t). Keep the top `keep` visible blocks by
    score, plus the query's own unfinished block (its 'tail'). A query that completes its block has no tail: that
    block competes like the others. ARCHITECTURE.md, indexer."""
    nb = T // pool
    t = jnp.arange(T)
    complete = (jnp.arange(nb) + 1) * pool - 1 <= t[:, None]                   # (T, nb)
    s = jnp.where(complete, scores, -jnp.inf)
    kth = jnp.sort(s, -1)[..., -keep][..., None] if nb >= keep else jnp.full(s.shape[:-1] + (1,), -jnp.inf)
    chosen = (s >= kth) & complete                                            # (B, T, nb)
    key_block = jnp.arange(T) // pool                                         # (T,)
    by_block = jnp.take(chosen, key_block, axis=-1)                           # (B, T, T)
    # the tail: the query's own block while it is still incomplete (a query that completes its block has none)
    tail = (key_block[None, :] == (t // pool)[:, None]) & (t[None, :] <= t[:, None]) & ((t % pool) != pool - 1)[:, None]
    causal = t[None, :] <= t[:, None]
    return (by_block | tail) & causal


def attention(p, x, cfg):
    """Gated GQA attention whose mask comes from the block indexer. Returns (y, indexer KL loss)."""
    B, T, _ = x.shape
    H, KV, hd, pool = cfg["attn_heads"], cfg["attn_kv_heads"], cfg["attn_hd"], cfg["pool"]
    pos = jnp.arange(T)
    q = rope(rms_norm((x @ p["wq"]).reshape(B, T, H, hd), p["q_norm"]), pos, cfg["rope_dims"], cfg["rope_theta"])
    k = rope(rms_norm((x @ p["wk"]).reshape(B, T, KV, hd), p["k_norm"]), pos, cfg["rope_dims"], cfg["rope_theta"])
    v = (x @ p["wv"]).reshape(B, T, KV, hd)
    gate = (x @ p["wgate"]).reshape(B, T, H, hd)
    # the indexer: pooled keys per block of `pool`, ReLU-summed head scores
    I, ih = cfg["idx_heads"], cfg["idx_hd"]
    nb = T // pool
    ik = (x @ p["ik"]).reshape(B, nb, pool, ih).mean(2)
    ik = rope(rms_norm(ik[:, :, None], p["ik_norm"]), jnp.arange(nb) * pool, cfg["rope_dims"], cfg["rope_theta"])[:, :, 0]
    iq = rope(rms_norm((x @ p["iq"]).reshape(B, T, I, ih), p["iq_norm"]), pos, cfg["rope_dims"], cfg["rope_theta"])
    scores = jax.nn.relu(jnp.einsum("btid,bnd->btin", iq, ik)).sum(2) / math.sqrt(ih)     # (B, T, n_blocks)
    mask = block_select(jax.lax.stop_gradient(scores), T, pool, cfg["keep_blocks"])
    qg = q.reshape(B, T, KV, H // KV, hd)
    logits = jnp.einsum("btkgd,bskd->bkgts", qg, k).astype(jnp.float32) / math.sqrt(hd)
    att = jax.nn.softmax(jnp.where(mask[:, None, None], logits, -jnp.inf), -1)
    o = jnp.einsum("bkgts,bskd->btkgd", att.astype(v.dtype), v).reshape(B, T, H, hd)
    y = (o * jax.nn.sigmoid(gate)).reshape(B, T, H * hd) @ p["wo"]
    # train the indexer to predict where dense attention puts its mass (DeepSeek's recipe; Qwen's isn't public)
    dense = jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((T, T), bool)), jax.lax.stop_gradient(logits), -jnp.inf), -1)
    target = dense.mean((1, 2)).reshape(B, T, nb, pool).sum(-1)                # attention mass per block
    complete = (jnp.arange(nb) + 1) * pool - 1 <= jnp.arange(T)[:, None]
    logp = jax.nn.log_softmax(jnp.where(complete, scores, -1e9), -1)
    kl = jnp.sum(jnp.where(complete, target * (jnp.log(target + 1e-9) - logp), 0.0), -1)
    return y, jnp.mean(kl[:, pool:])


def causal_conv(x, w, dilation=1):
    """Depthwise causal conv over time: x (B, T, C), w (K, C); w[-1] multiplies the current step, w[-2] the step
    `dilation` back, and so on. One lax.conv_general_dilated call: written as a sum of shifted slices instead, its
    gradient compiled into a ROCm kernel that exceeded this GPU's dispatch limits."""
    K, C = w.shape
    return jax.lax.conv_general_dilated(
        x, w[:, None, :].astype(x.dtype), window_strides=(1,), padding=[((K - 1) * dilation, 0)],
        rhs_dilation=(dilation,), dimension_numbers=("NWC", "WIO", "NWC"), feature_group_count=C)


def gated_delta(q, k, v, beta, g):
    """The delta rule with decay, one step per token. q, k, v (B, T, H, hd); beta, g (B, T, H) -> (B, T, H, hd)."""
    B, _, H, hd = q.shape

    def step(S, inp):
        qt, kt, vt, bt, gt = inp
        S = S * jnp.exp(gt)[..., None, None]
        pred = jnp.einsum("bhkv,bhk->bhv", S, kt)
        S = S + jnp.einsum("bhk,bhv->bhkv", kt, bt[..., None] * (vt - pred))
        return S, jnp.einsum("bhkv,bhk->bhv", S, qt) / math.sqrt(hd)

    xs = tuple(jnp.moveaxis(a.astype(jnp.float32), 1, 0) for a in (q, k, v, beta, g))
    _, o = jax.lax.scan(step, jnp.zeros((B, H, hd, hd), jnp.float32), xs)
    return jnp.moveaxis(o, 0, 1)


def gated_delta_chunked(q, k, v, beta, g, chunk=64):
    """The same recurrence as gated_delta, chunk by chunk with matmuls (the WY representation): Module 41's
    chunked_gated_delta, inlined. q, k, v (B, T, H, hd); beta, g (B, T, H) -> (B, T, H, hd)."""
    mv = lambda a: jnp.moveaxis(a.astype(jnp.float32), 1, 2)            # (B, H, T, ...)
    q, k, v, beta, g = mv(q), mv(k), mv(v), mv(beta), mv(g)
    *lead, T_len, dk = q.shape
    dv, n = v.shape[-1], T_len // chunk
    f = lambda x, *s: x.reshape(*lead, n, chunk, *s)
    qc, kc, vc, bc, ac = f(q, dk), f(k, dk), f(v, dv), f(beta), f(g)
    cs = jnp.cumsum(ac, -1)
    diff = cs[..., :, None] - cs[..., None, :]
    decay = jnp.exp(jnp.where(jnp.tril(jnp.ones((chunk, chunk), bool)), diff, -jnp.inf))
    kk = jnp.einsum("...id,...jd->...ij", kc, kc)
    A = jnp.where(jnp.tril(jnp.ones((chunk, chunk), bool), -1), bc[..., :, None] * decay * kk, 0.0)
    eye = jnp.eye(chunk, dtype=q.dtype)
    Tm = jax.scipy.linalg.solve_triangular(eye + A, jnp.broadcast_to(eye, A.shape), lower=True, unit_diagonal=True)
    W = Tm @ ((bc * jnp.exp(cs))[..., None] * kc)
    U0 = Tm @ (bc[..., None] * vc)
    qk = jnp.einsum("...id,...jd->...ij", qc, kc) * decay
    to_end = jnp.exp(cs[..., -1:] - cs)

    def step(S, inp):
        qk_c, q_c, k_c, W_c, U0_c, cs_c, te_c = inp
        U = U0_c - W_c @ S
        y = qk_c @ U + jnp.exp(cs_c)[..., None] * (q_c @ S)
        S = jnp.exp(cs_c[..., -1])[..., None, None] * S + jnp.swapaxes(te_c[..., None] * k_c, -1, -2) @ U
        return S, y

    m = lambda x: jnp.moveaxis(x, len(lead), 0)
    _, y = jax.lax.scan(step, jnp.zeros((*lead, dk, dv), q.dtype), tuple(map(m, (qk, qc, kc, W, U0, cs, to_end))))
    y = jnp.moveaxis(y, 0, len(lead)).reshape(*lead, T_len, dv) / math.sqrt(dk)
    return jnp.moveaxis(y, 2, 1)


def gdn(p, x, cfg):
    B, T, _ = x.shape
    H, hd = cfg["gdn_heads"], cfg["gdn_hd"]
    qkv = jax.nn.silu(causal_conv(x @ p["wqkv"], p["conv"])).reshape(B, T, 3, H, hd)
    l2 = lambda a: a * jax.lax.rsqrt(jnp.sum(a.astype(jnp.float32) ** 2, -1, keepdims=True) + 1e-6)
    q, k, v = l2(qkv[:, :, 0]), l2(qkv[:, :, 1]), qkv[:, :, 2]
    ba = x @ p["wba"]
    beta = jax.nn.sigmoid(ba[..., :H])
    g = -jnp.exp(p["a_log"]) * jax.nn.softplus(ba[..., H:] + p["dt_bias"])   # log of the per-step decay, ≤ 0
    o = (gated_delta_chunked(q, k, v, beta, g) if T % 64 == 0 else gated_delta(q, k, v, beta, g)).astype(x.dtype)
    z = (x @ p["wz"]).reshape(B, T, H, hd)
    return (rms_norm(o, p["norm"]) * jax.nn.sigmoid(z)).reshape(B, T, H * hd) @ p["wo"], 0.0


def moe(p, x, cfg):
    """Softmax top-k over routed experts, renormalized, plus a sigmoid-gated shared expert. Returns (y, aux, top)."""
    B, T, d = x.shape
    E, k = cfg["experts"], cfg["top_k"]
    xf = x.reshape(-1, d)
    probs = jax.nn.softmax((xf @ p["router"]).astype(jnp.float32), -1)
    w, top = jax.lax.top_k(probs, k)
    w = w / jnp.maximum(w.sum(-1, keepdims=True), 6.1e-5)
    # dense dispatch: every expert runs on every token, then the router's weights pick (fine at 16 experts)
    h = jax.nn.silu(jnp.einsum("nd,edf->nef", xf, p["gate"])) * jnp.einsum("nd,edf->nef", xf, p["up"])
    ye = jnp.einsum("nef,efd->ned", h, p["down"])
    gates = jnp.zeros((xf.shape[0], E), ye.dtype).at[jnp.arange(xf.shape[0])[:, None], top].set(w.astype(ye.dtype))
    y = jnp.einsum("ne,ned->nd", gates, ye)
    shared = (jax.nn.silu(xf @ p["s_gate"]) * (xf @ p["s_up"])) @ p["s_down"]
    y = y + jax.nn.sigmoid(xf @ p["s_router"])[:, None] * shared
    # Switch-style balance loss: fraction of tokens per expert · mean router probability per expert
    frac = jnp.zeros(E).at[top.reshape(-1)].add(1.0) / top.size
    aux = E * jnp.sum(frac * probs.mean(0))
    return y.reshape(B, T, d), aux, top.reshape(B, T, k)


def engram(p, X, rows, cfg):
    """X (B, T, S, d) streams; rows (B, T, n_heads) table rows from engram_rows. Returns new X and the gate."""
    B, T, S, d = X.shape
    e = p["table"][rows].reshape(B, T, -1)                                    # (B, T, n·e)
    K = rms_norm((e @ p["key"]).reshape(B, T, S, d), p["k_norm"])
    Q = rms_norm(X, p["q_norm"])
    a = jnp.sum(K * Q, -1) / math.sqrt(d)
    gate = jax.nn.sigmoid(jnp.sign(a) * jnp.sqrt(jnp.maximum(jnp.abs(a), 1e-6)))     # (B, T, S)
    G = gate[..., None] * (e @ p["value"])[:, :, None, :]
    N = rms_norm(G, p["c_norm"]).reshape(B, T, S * d)
    # causal depthwise conv, kernel 4, dilation = ngram (taps t, t-3, t-6, t-9)
    C = jax.nn.silu(causal_conv(N, p["conv"], dilation=cfg["ngram"])).reshape(B, T, S, d)
    return X + G + C, gate


def forward(params, tokens, rows, cfg=CONFIG, collect=False):
    """tokens (B, T) -> logits (B, T, V) f32, and a dict of losses / observations."""
    B, T = tokens.shape
    S = cfg["streams"] if cfg["hc"] else 1
    x0 = params["tok_embd"][tokens]
    X = jnp.broadcast_to(x0[:, :, None], (B, T, S, x0.shape[-1]))
    aux, idx_kl, obs = 0.0, 0.0, {"inject": [], "top": [], "gate": None}
    for i, lp in enumerate(params["layers"]):
        if cfg["engram"] and i == cfg["engram_layer"]:
            X, gate = engram(params["engram"], X, rows, cfg)
            obs["gate"] = gate
        m, inj = hc_mix(lp["mix_hc"], X, cfg)
        y, kl = attention(lp["mixer"], m, cfg) if is_attention(cfg, i) else gdn(lp["mixer"], m, cfg)
        X = hc_combine(X, y, inj)
        m, inj2 = hc_mix(lp["ffn_hc"], X, cfg)
        y, a, top = moe(lp["moe"], m, cfg)
        X = hc_combine(X, y, inj2)
        aux, idx_kl = aux + a, idx_kl + kl
        if collect:
            obs["inject"] += [inj, inj2]
            obs["top"].append(top)
    m, _ = hc_mix(params["head_hc"], X, cfg)
    logits = (m @ params["output"]).astype(jnp.float32)
    return logits, {"aux": aux / cfg["n_layers"], "idx_kl": idx_kl, **(obs if collect else {})}


def loss_fn(params, tokens, rows, cfg=CONFIG):
    logits, extra = forward(params, tokens[:, :-1], rows[:, :-1], cfg)
    ce = -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), tokens[:, 1:, None], -1))
    return ce + cfg["aux_coef"] * extra["aux"] + cfg["idx_coef"] * extra["idx_kl"], ce


def count_params(params) -> int:
    return int(sum(np.prod(a.shape) for a in jax.tree.leaves(params)))


def active_params(cfg=CONFIG) -> int:
    """Parameters used per token: everything except the unused experts and the engram table."""
    p = jax.eval_shape(lambda: init(jax.random.key(0), cfg))
    total = count_params(p)
    E, k = cfg["experts"], cfg["top_k"]
    per_expert = sum(int(np.prod(p["layers"][0]["moe"][n].shape)) for n in ("gate", "up", "down")) // E
    unused = cfg["n_layers"] * (E - k) * per_expert
    table = int(np.prod(p["engram"]["table"].shape)) if cfg["engram"] else 0
    return total - unused - table


# ---------------------------------------------------------------- data, training
def windows(data, rows_all, key, batch, T):
    starts = jax.random.randint(key, (batch,), 0, data.shape[0] - T - 1)
    tok = jax.vmap(lambda s: jax.lax.dynamic_slice(data, (s,), (T + 1,)))(starts)
    rws = jax.vmap(lambda s: jax.lax.dynamic_slice(rows_all, (s, 0), (T + 1, rows_all.shape[1])))(starts)
    return tok, rws


def make_optimizer(lr, steps, warmup=200):
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(warmup, steps // 4), steps, lr * 0.1)
    return optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.1))


def save(params, cfg, out: Path, extra=None):
    out.mkdir(parents=True, exist_ok=True)
    flat = {jax.tree_util.keystr(p): np.asarray(v, np.float32) for p, v in jax.tree_util.tree_flatten_with_path(params)[0]}
    np.savez(out / "params.tmp.npz", **flat)
    (out / "params.tmp.npz").replace(out / "params.npz")
    (out / "config.json").write_text(json.dumps({"model": cfg, **(extra or {})}, indent=1))


def load(out: Path):
    if not (out / "params.npz").exists():
        return None
    cfg = json.loads((out / "config.json").read_text())["model"]
    z = np.load(out / "params.npz")
    template = init(jax.random.key(0), cfg)
    return jax.tree_util.tree_map_with_path(lambda p, _: jnp.asarray(z[jax.tree_util.keystr(p)]), template), cfg
