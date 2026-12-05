"""Module 52 models: a small I-JEPA on Fashion-MNIST, LLM-JEPA fine-tuning of SmolLM2-135M on NL-RX, and the
calibration tools for section 4. The lesson and train.py both import this file.

I-JEPA follows Assran et al. 2023 (arXiv 2301.08243) at toy scale: 28 × 28 images cut into a 7 × 7 grid of 4 × 4
patches; 4 target blocks of scale (0.15, 0.2) and aspect ratio (0.75, 1.5); one context block of scale (0.85, 1.0)
with every target patch removed; a ViT context encoder; a narrower ViT predictor run once per target block, with a
shared learnable mask token plus position embedding at the block's positions; and a target encoder that is an
exponential moving average (EMA) of the context encoder, momentum 0.996 rising linearly to 1.0, reading the whole
image. The loss is the squared error between predicted and target patch embeddings, the targets layer-normed as in
the official code. Masks are boolean arrays over the 49 positions rather than gathered index lists, so every
shape is static under jit; the attention mask keeps a block's computation exactly what it would be on the kept
patches alone.

LLM-JEPA follows Huang, LeCun and Balestriero 2025 (arXiv 2509.14252) and their code (galilai-group/llm-jepa):
loss = next-token loss on the regex + λ · (1 − cos(Pred(Enc(text)), Enc(regex))), where Enc is the last layer's
hidden state at the last token of a view, the text view ends in k [PRED] tokens (new embedding rows, so the
predictor is the language model itself), and both views are separate forward passes of the same weights.
"""
from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from learnjax import llama, sft
from learnjax.data import fashion_mnist, nlrx

RUNS = Path("/course/runs/52-jepa")
PATCH, GRID = 4, 7
N = GRID * GRID


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------- data
def load_fashion():
    """Fashion-MNIST as float32 in [0, 1] standardised by the training set's mean and std, plus labels."""
    d = fashion_mnist()
    x_tr, x_te = d["train_images"].astype(np.float32) / 255, d["test_images"].astype(np.float32) / 255
    mu, sd = x_tr.mean(), x_tr.std()
    return {"x_train": (x_tr - mu) / sd, "y_train": d["train_labels"], "x_test": (x_te - mu) / sd,
            "y_test": d["test_labels"]}


def patchify(x):
    """(B, 28, 28) -> (B, 49, 16): row-major 4 × 4 patches."""
    B = x.shape[0]
    x = x.reshape(B, GRID, PATCH, GRID, PATCH).transpose(0, 1, 3, 2, 4)
    return x.reshape(B, N, PATCH * PATCH)


# ---------------------------------------------------------------- masks (on the host, numpy)
def _block_shape(rng, scale, aspect):
    for _ in range(20):
        area = rng.uniform(*scale) * N
        ar = math.exp(rng.uniform(math.log(aspect[0]), math.log(aspect[1])))
        h, w = round(math.sqrt(area * ar)), round(math.sqrt(area / ar))
        if 1 <= h <= GRID and 1 <= w <= GRID:
            return h, w
    return 3, 3


def block(top, left, h, w):
    m = np.zeros((GRID, GRID), bool)
    m[top:top + h, left:left + w] = True
    return m.reshape(-1)


def sample_masks(rng, B, n_targets=4, t_scale=(0.15, 0.2), t_aspect=(0.75, 1.5), c_scale=(0.85, 1.0),
                 min_context=4):
    """I-JEPA's multi-block masks for a batch. One target shape and one context shape per batch (the paper fixes
    mask sizes per GPU for batching), positions random per image. Returns ctx (B, 49) and tgt (B, n_targets, 49)
    bools; the context block minus every target patch, at least `min_context` patches (rows short of that are
    redrawn)."""
    th, tw = _block_shape(rng, t_scale, t_aspect)
    ch, cw = _block_shape(rng, c_scale, (1.0, 1.0))
    r = np.arange(GRID)

    def blocks_at(top, left, h, w):              # top, left (...,) -> (..., 49)
        rows = (r >= top[..., None]) & (r < top[..., None] + h)
        cols = (r >= left[..., None]) & (r < left[..., None] + w)
        return (rows[..., :, None] & cols[..., None, :]).reshape(*top.shape, N)

    ctx = np.zeros((B, N), bool)
    tgt = np.zeros((B, n_targets, N), bool)
    todo = np.arange(B)
    while len(todo):
        n = len(todo)
        t = blocks_at(rng.integers(0, GRID - th + 1, (n, n_targets)), rng.integers(0, GRID - tw + 1, (n, n_targets)),
                      th, tw)
        c = blocks_at(rng.integers(0, GRID - ch + 1, n), rng.integers(0, GRID - cw + 1, n), ch, cw) & ~t.any(1)
        ok = c.sum(1) >= min_context
        ctx[todo[ok]], tgt[todo[ok]] = c[ok], t[ok]
        todo = todo[~ok]
    return ctx, tgt


# ---------------------------------------------------------------- a small ViT
def _dense(key, n_in, n_out):
    return {"w": jax.random.normal(key, (n_in, n_out)) * math.sqrt(2 / (n_in + n_out)), "b": jnp.zeros(n_out)}


def _ln_init(d):
    return {"g": jnp.ones(d), "b": jnp.zeros(d)}


def _ln(p, x):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) * jax.lax.rsqrt(var + 1e-6) * p["g"] + p["b"]


def init_blocks(key, depth, d, mlp=4):
    ks = jax.random.split(key, depth)

    def one(k):
        k1, k2, k3, k4 = jax.random.split(k, 4)
        return {"ln1": _ln_init(d), "qkv": _dense(k1, d, 3 * d), "proj": _dense(k2, d, d),
                "ln2": _ln_init(d), "fc": _dense(k3, d, mlp * d), "out": _dense(k4, mlp * d, d)}
    return jax.tree.map(lambda *a: jnp.stack(a), *[one(k) for k in ks])


def blocks(p, x, keep, heads):
    """Pre-norm transformer blocks over (B, N, d) where only `keep` (B, N) positions exist: every query attends
    to kept keys only, so kept outputs equal what the kept patches alone would give. The layers are unrolled (a
    Python loop): for 2-4 layers it compiles as fast as lax.scan and its backward pass ran 30% faster here."""
    B, n, d = x.shape
    bias = jnp.where(keep[:, None, None, :], 0.0, -1e9)
    for i in range(jax.tree.leaves(p)[0].shape[0]):
        lp = jax.tree.map(lambda a, i=i: a[i], p)
        h = _ln(lp["ln1"], x)
        q, k, v = jnp.split(h @ lp["qkv"]["w"] + lp["qkv"]["b"], 3, -1)
        sh = lambda a: a.reshape(B, n, heads, d // heads)
        s = jnp.einsum("bqhd,bkhd->bhqk", sh(q), sh(k)) / math.sqrt(d // heads) + bias
        a = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, -1), sh(v)).reshape(B, n, d)
        x = x + a @ lp["proj"]["w"] + lp["proj"]["b"]
        h = jax.nn.gelu(_ln(lp["ln2"], x) @ lp["fc"]["w"] + lp["fc"]["b"])
        x = x + h @ lp["out"]["w"] + lp["out"]["b"]
    return x


def init_jepa(key, d=128, depth=4, heads=4, d_pred=64, depth_pred=2):
    """Context encoder (the target encoder starts as a copy) and predictor; the predictor is narrower, as in the
    paper (384 wide against a ViT-H's 1280)."""
    k = jax.random.split(key, 6)
    enc = {"patch": _dense(k[0], PATCH * PATCH, d), "pos": jax.random.normal(k[1], (N, d)) * 0.02,
           "blocks": init_blocks(k[2], depth, d), "ln": _ln_init(d)}
    pred = {"in": _dense(k[3], d, d_pred), "mask": jnp.zeros(d_pred), "pos": jax.random.normal(k[4], (N, d_pred)) * 0.02,
            "blocks": init_blocks(k[5], depth_pred, d_pred), "ln": _ln_init(d_pred),
            "out": _dense(jax.random.fold_in(k[5], 1), d_pred, d)}
    return {"enc": enc, "pred": pred}, {"heads": heads}


def encode(enc, patches, keep, heads=4):
    """(B, 49, 16) patches -> (B, 49, d) embeddings, computed from the `keep` patches only."""
    x = patches @ enc["patch"]["w"] + enc["patch"]["b"] + enc["pos"]
    return _ln(enc["ln"], blocks(enc["blocks"], x, keep, heads))


def predict(pred, z_ctx, ctx, tgt, heads=4):
    """Predict one target block's embeddings: context embeddings (projected) at context positions, the shared mask
    token plus a position embedding at the block's positions. z_ctx (B, 49, d), ctx and tgt (B, 49) -> (B, 49, d)."""
    x = jnp.where(ctx[..., None], z_ctx @ pred["in"]["w"] + pred["in"]["b"], 0.0)
    x = x + jnp.where(tgt[..., None], pred["mask"] + pred["pos"], 0.0) + jnp.where(ctx[..., None], pred["pos"], 0.0)
    h = _ln(pred["ln"], blocks(pred["blocks"], x, ctx | tgt, heads))
    return h @ pred["out"]["w"] + pred["out"]["b"]


def layer_norm(z):
    mu = z.mean(-1, keepdims=True)
    return (z - mu) * jax.lax.rsqrt(((z - mu) ** 2).mean(-1, keepdims=True) + 1e-6)


def jepa_loss(pred, target, mask):
    """Mean squared error over the masked positions, no gradient into the target (the reference for exercise 3)."""
    t = jax.lax.stop_gradient(target)
    se = ((pred - t) ** 2).mean(-1)
    return (se * mask).sum() / jnp.maximum(mask.sum(), 1)


def feature_std(z):
    """Collapse metric (the reference for exercise 4): mean over dims of the batch std of L2-normalised rows."""
    z = z / jnp.maximum(jnp.linalg.norm(z, axis=-1, keepdims=True), 1e-8)
    return z.std(0).mean()


def make_trainer(cfgv, steps, lr=1e-3, wd=0.04, m0=0.996, collapse=False):
    """A jitted training step. The target encoder is an EMA of the context encoder (momentum m0 -> 1.0), or, with
    collapse=True, the context encoder itself with gradients flowing through it: the setup that collapses."""
    heads = cfgv["heads"]
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, max(steps // 20, 1), steps, lr * 0.01)
    opt = optax.adamw(sched, weight_decay=wd)

    def loss_fn(params, target_enc, patches, ctx, tgt):
        z_tgt = layer_norm(encode(params["enc"] if collapse else target_enc, patches, jnp.ones(ctx.shape, bool), heads))
        if not collapse:
            z_tgt = jax.lax.stop_gradient(z_tgt)
        z_ctx = encode(params["enc"], patches, ctx, heads)
        preds = jax.vmap(lambda t: predict(params["pred"], z_ctx, ctx, t, heads), in_axes=1, out_axes=1)(tgt)
        se = ((preds - z_tgt[:, None]) ** 2).mean(-1)                      # (B, M, 49)
        return (se * tgt).sum() / tgt.sum()

    @jax.jit
    def step(params, target_enc, opt_state, patches, ctx, tgt, i):
        loss, g = jax.value_and_grad(loss_fn)(params, target_enc, patches, ctx, tgt)
        upd, opt_state = opt.update(g, opt_state, params)
        params = optax.apply_updates(params, upd)
        m = m0 + (1.0 - m0) * i / steps
        target_enc = optax.incremental_update(params["enc"], target_enc, 1.0 - m)   # EMA: m·target + (1−m)·online
        return params, target_enc, opt_state, loss
    return step, opt


def train_jepa(data, steps=1500, batch=256, seed=0, collapse=False, log_every=100, d=128, depth=4, log=None):
    """Train from scratch; returns (params, target encoder, history of loss and feature std of a fixed batch)."""
    params, cfgv = init_jepa(jax.random.key(seed), d=d, depth=depth)
    target_enc = jax.tree.map(jnp.copy, params["enc"])
    step, opt = make_trainer(cfgv, steps, collapse=collapse)
    opt_state = opt.init(params)
    rng = np.random.default_rng(seed)
    probe_x = jnp.asarray(patchify(data["x_test"][:512]))
    full = jnp.ones((512, N), bool)
    pooled = jax.jit(lambda e: encode(e, probe_x, full, cfgv["heads"]).mean(1))
    train_p = jnp.asarray(patchify(data["x_train"]))           # on the device once; batches are gathered there
    hist = []
    for i in range(steps):
        idx = jnp.asarray(rng.integers(0, len(data["x_train"]), batch))
        ctx, tgt = sample_masks(rng, batch)
        params, target_enc, opt_state, loss = step(params, target_enc, opt_state, train_p[idx],
                                                   jnp.asarray(ctx), jnp.asarray(tgt), jnp.float32(i))
        if i % log_every == 0 or i == steps - 1:
            enc = params["enc"] if collapse else target_enc
            row = {"step": i, "loss": float(loss), "std": float(feature_std(pooled(enc)) * math.sqrt(d))}
            hist.append(row)
            if log:
                log(row)
    return params, target_enc, hist


# ---------------------------------------------------------------- linear probe and calibration
def features(enc, x, batch=1000, heads=4):
    """Mean-pooled embeddings of whole images, (B, d)."""
    f = jax.jit(lambda p: encode(enc, p, jnp.ones((p.shape[0], N), bool), heads).mean(1))
    return np.concatenate([np.asarray(f(jnp.asarray(patchify(x[i:i + batch])))) for i in range(0, len(x), batch)])


def linear_probe(f_tr, y_tr, f_te, y_te, steps=500, lr=0.05, wd=1e-4):
    """Multinomial logistic regression on frozen features (standardised by the training features): full-batch
    AdamW. Returns test accuracy and test logits."""
    mu, sd = f_tr.mean(0), f_tr.std(0) + 1e-6
    a, b = jnp.asarray((f_tr - mu) / sd), jnp.asarray((f_te - mu) / sd)
    ya = jnp.asarray(y_tr)
    w = {"w": jnp.zeros((a.shape[1], 10)), "b": jnp.zeros(10)}
    opt = optax.adamw(lr, weight_decay=wd)
    st = opt.init(w)

    def loss(w):
        return optax.softmax_cross_entropy_with_integer_labels(a @ w["w"] + w["b"], ya).mean()

    @jax.jit
    def one(w, st):
        g = jax.grad(loss)(w)
        u, st = opt.update(g, st, w)
        return optax.apply_updates(w, u), st
    for _ in range(steps):
        w, st = one(w, st)
    logits = np.asarray(b @ w["w"] + w["b"])
    return float((logits.argmax(-1) == y_te).mean()), logits


def ece(probs, labels, n_bins=15):
    """Expected calibration error, equal-width confidence bins (the reference for exercise 6)."""
    conf, pred = probs.max(-1), probs.argmax(-1)
    right = (pred == labels).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    out = 0.0
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs(right[m].mean() - conf[m].mean())
    return float(out)


def reliability(probs, labels, n_bins=15):
    """Per-bin (mean confidence, accuracy, count) for a reliability diagram."""
    conf, pred = probs.max(-1), probs.argmax(-1)
    right = pred == labels
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            rows.append((float(conf[m].mean()), float(right[m].mean()), int(m.sum())))
    return rows


_T_GRID = np.exp(np.linspace(np.log(0.05), np.log(20), 400))


def fit_temperature(logits, labels, grid=_T_GRID):
    """Guo et al.'s temperature scaling: the one T > 0 that minimises the NLL of softmax(logits / T) on held-out
    data (a grid search: it's one number)."""
    lg = np.asarray(logits, np.float64)
    best = (np.inf, 1.0)
    for t in grid:
        z = lg / t
        z = z - z.max(-1, keepdims=True)
        nll = -(z[np.arange(len(labels)), labels] - np.log(np.exp(z).sum(-1))).mean()
        best = min(best, (nll, float(t)))
    return best[1]


def brier(probs, labels):
    """Mean squared distance between predicted distributions and one-hot answers (the reference for brier)."""
    p = np.asarray(probs, np.float64)
    return float(((p - np.eye(p.shape[1])[np.asarray(labels)]) ** 2).sum(-1).mean())


def softmax_np(logits):
    z = np.asarray(logits, np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# ---------------------------------------------------------------- LLM-JEPA on NL-RX
T_FULL, T_VIEW, T_PROMPT, N_NEW = 112, 56, 72, 48


def load_lm(dtype="bfloat16", k_pred=1):
    """SmolLM2-135M with k extra embedding rows for the [PRED] tokens (initialised to the mean embedding, as
    Hugging Face's resize does), so the language model is its own predictor."""
    params, cfg, tok = llama.load(llama.SMOLLM_135M, dtype=dtype)
    e = params["embed"]
    params["embed"] = jnp.concatenate([e, jnp.broadcast_to(e.mean(0, keepdims=True), (k_pred, e.shape[1]))])
    return params, cfg, tok, [e.shape[0] + i for i in range(k_pred)]


def _chat(tok, turns):
    return tok.encode("".join(f"<|im_start|>{r}\n{c}<|im_end|>\n" for r, c in turns)).ids


def views(tok, chat, pred_ids):
    """The three sequences per example: full (system, user, assistant; loss on the assistant's tokens and its
    end marker), text view (user turn ending in the [PRED] tokens) and code view (assistant turn). The views end
    at their last content token, whose final hidden state is the embedding."""
    sys_, user, asst = (m["content"] for m in chat)
    prompt = _chat(tok, [("system", sys_), ("user", user)]) + tok.encode("<|im_start|>assistant\n").ids
    resp = tok.encode(asst + "<|im_end|>").ids
    text = tok.encode(f"<|im_start|>user\n{user}").ids + list(pred_ids)
    code = tok.encode(f"<|im_start|>assistant\n{asst}").ids
    return prompt, resp, text, code


def left_pad(seqs, T, pad=0):
    out = np.full((len(seqs), T), pad, np.int32)
    mask = np.zeros((len(seqs), T), bool)
    for i, s in enumerate(seqs):
        s = s[-T:]
        out[i, T - len(s):], mask[i, T - len(s):] = s, True
    return out, mask


def encode_split(tok, rows, pred_ids):
    """Fixed-shape arrays for a split: full, text and code views, left-padded."""
    full, starts, texts, codes = [], [], [], []
    for chat in rows:
        prompt, resp, text, code = views(tok, chat, pred_ids)
        full.append(prompt + resp)
        starts.append(len(prompt))
        texts.append(text)
        codes.append(code)
    tf, mf = left_pad(full, T_FULL)
    lens = np.array([len(f) for f in full])
    # target j (token j + 1) is a response token when j + 1 >= T - n + start
    j = np.arange(T_FULL - 1)[None, :]
    lm = (j + 1 >= (T_FULL - lens + np.array(starts))[:, None])
    tt, mt = left_pad(texts, T_VIEW)
    tc, mc = left_pad(codes, T_VIEW)
    return {"tf": tf, "mf": mf, "lm": lm, "tt": tt, "mt": mt, "tc": tc, "mc": mc}


def lm_jepa_loss(params, b, cfg, lam, use_jepa):
    """Mean next-token loss on the response tokens, plus λ · (1 − mean cosine) between the text view's predicted
    embedding and the code view's embedding when use_jepa."""
    h = sft.forward_train(params, b["tf"], b["mf"], cfg)[:, :-1]
    head = params["embed"].T
    nll = sft.chunked_nll(h.reshape(-1, h.shape[-1]), head, b["tf"][:, 1:].reshape(-1), b["lm"].reshape(-1))
    lm = nll / jnp.maximum(b["lm"].sum(), 1)
    if not use_jepa:
        return lm, (lm, jnp.float32(0))
    ht = sft.forward_train(params, b["tt"], b["mt"], cfg)[:, -1].astype(jnp.float32)
    hc = sft.forward_train(params, b["tc"], b["mc"], cfg)[:, -1].astype(jnp.float32)
    cos = (ht * hc).sum(-1) / (jnp.linalg.norm(ht, axis=-1) * jnp.linalg.norm(hc, axis=-1) + 1e-8)
    jl = 1.0 - cos.mean()
    return lm + lam * jl, (lm, jl)


def view_embeddings(params, cfg, d, idx, batch=64):
    """Final-layer last-token embeddings of the text and code views for rows idx: (n, d) each."""
    f = jax.jit(lambda p, t, m: sft.forward_train(p, t, m, cfg)[:, -1].astype(jnp.float32))
    et, ec = [], []
    for i in range(0, len(idx), batch):
        j = idx[i:i + batch]
        et.append(np.asarray(f(params, jnp.asarray(d["tt"][j]), jnp.asarray(d["mt"][j]))))
        ec.append(np.asarray(f(params, jnp.asarray(d["tc"][j]), jnp.asarray(d["mc"][j]))))
    return np.concatenate(et), np.concatenate(ec)


def view_stats(text, code):
    """How the text- and code-view embeddings (n, d) relate, pair by pair and as a cloud.

    raw_matched / raw_shuffled: mean cosine of each text view with its own code view / with the next pair's.
    spread: how far embeddings sit from their mean, as a fraction of their length (0 = every example the same
    vector). centered_matched / centered_shuffled: the two cosines after subtracting each view's mean, so a
    direction every example shares no longer counts. retrieval: how often a text view's nearest code view (by
    centered cosine) is its own; chance is 1/n."""
    t, c = np.asarray(text, np.float64), np.asarray(code, np.float64)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    cos = lambda a, b: float((unit(a) * unit(b)).sum(1).mean())
    tc, cc = t - t.mean(0), c - c.mean(0)
    sims = unit(tc) @ unit(cc).T
    return {"raw_matched": cos(t, c), "raw_shuffled": cos(t, np.roll(c, 1, 0)),
            "spread": float(np.linalg.norm(tc, axis=1).mean() / np.linalg.norm(t, axis=1).mean()),
            "centered_matched": cos(tc, cc), "centered_shuffled": cos(tc, np.roll(cc, 1, 0)),
            "retrieval": float((sims.argmax(1) == np.arange(len(t))).mean())}


def greedy_regexes(params, cfg, tok, rows, batch=128):
    """Greedy answers to each row's prompt (system + user), up to N_NEW tokens or <|im_end|>, with a fixed-length
    left-padded buffer (one compile). Logits are cut at the tokenizer's vocabulary: [PRED] is never generated."""
    stop, vocab = tok.token_to_id("<|im_end|>"), tok.get_vocab_size()

    @jax.jit
    def run(p, buf, mask):
        def body(i, c):
            buf, mask, done = c
            lg = llama.forward(p, buf, cfg, mask=mask)[0][:, T_PROMPT + i - 1, :vocab]
            nxt = jnp.where(done, stop, lg.argmax(-1)).astype(jnp.int32)
            buf = buf.at[:, T_PROMPT + i].set(nxt)
            mask = mask.at[:, T_PROMPT + i].set(True)
            return buf, mask, done | (nxt == stop)
        return jax.lax.fori_loop(0, N_NEW, body, (buf, mask, jnp.zeros(buf.shape[0], bool)))[0]

    out = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        prompts = [_chat(tok, [("system", c[0]["content"]), ("user", c[1]["content"])])
                   + tok.encode("<|im_start|>assistant\n").ids for c in chunk]
        tp, mp = left_pad(prompts, T_PROMPT)
        buf = np.zeros((len(chunk), T_PROMPT + N_NEW), np.int32)
        mask = np.zeros_like(buf, bool)
        buf[:, :T_PROMPT], mask[:, :T_PROMPT] = tp, mp
        res = np.asarray(run(params, jnp.asarray(buf), jnp.asarray(mask)))[:, T_PROMPT:]
        for r in res:
            ids = list(r)
            out.append(tok.decode(ids[:ids.index(stop)] if stop in ids else ids))
    return out


def exact_match(preds, rows):
    return float(np.mean([p.strip() == c[2]["content"].strip() for p, c in zip(preds, rows)]))


def nlrx_split(split="synth"):
    return nlrx(split)
