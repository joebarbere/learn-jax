"""Module 61's shared code: a tiny looped transformer on a task that needs a variable number of steps, and looping
the layers of a pretrained model (Qwen2.5-1.5B-Instruct, through learnjax.llama) with the measurements every loop
gets: KL from the original model and perplexity on held-out WikiText-103, and ARC-Easy accuracy.

The Qwen helpers reuse Module 58's prompt and ARC code (loaded from modules/58-heretic), so the two modules'
ARC numbers are comparable: same model, same 400 test questions, same letter-logit scoring.
"""

import functools
import importlib.util
import json
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
RUNS = Path("/course/runs/61-looped-models")


def read_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


# ============================================================================== part 1: a tiny looped transformer
# The task: find the root of every node of a forest. Position i of the input holds parent(i) (a root is its own
# parent); the target at position i is the root above i. A node at depth k needs k pointer hops, so harder inputs
# need more computation, and the depth of the forests can be raised at test time beyond anything seen in training.

N_NODES = 32


def random_forest(rng: np.random.Generator, n: int, depth: int, n_trees: int = 4) -> np.ndarray:
    """parent (n,) int32 of a random forest of n_trees trees whose deepest node is at exactly `depth`
    (1 <= depth <= n - n_trees): tree 0 gets a chain of `depth` nodes below its root, and every other node joins a
    random tree under a random node of it that isn't already at the maximum depth. Trees end up of similar size,
    so guessing one root is right about 1/n_trees of the time. Node labels are shuffled, so position carries no
    information about depth."""
    perm = rng.permutation(n)
    parent = np.arange(n, dtype=np.int32)                # nodes 0..n_trees-1 are the roots
    d = np.zeros(n, np.int32)
    tree = np.arange(n) % n_trees
    for k, i in enumerate(range(n_trees, n_trees + depth)):          # the spine, in tree 0
        parent[i], d[i], tree[i] = (0 if k == 0 else i - 1), k + 1, 0
    for i in range(n_trees + depth, n):
        t = int(rng.integers(n_trees))
        ok = np.flatnonzero((tree[:i] == t) & (d[:i] < depth))
        j = int(rng.choice(ok))
        parent[i], d[i], tree[i] = j, d[j] + 1, t
    out = np.empty(n, np.int32)
    out[perm] = perm[parent]                             # relabel node i as perm[i]
    return out


def roots(parent: np.ndarray) -> np.ndarray:
    """The root above each node, for (n,) or batched (..., n) parent arrays."""
    r = parent.copy()
    for _ in range(int(np.ceil(np.log2(max(parent.shape[-1], 2)))) + 1):   # pointer doubling: r <- r[r]
        r = np.take_along_axis(r, r, -1)
    return r


def depths(parent: np.ndarray) -> np.ndarray:
    """Depth of each node of one forest (roots are 0)."""
    n = len(parent)
    out = np.zeros(n, np.int32)
    for i in range(n):
        j = i
        while parent[j] != j:
            j, out[i] = parent[j], out[i] + 1
    return out


def forest_batch(rng: np.random.Generator, batch: int, depth_lo: int, depth_hi: int, n: int = N_NODES):
    """(parent, root, depth) arrays (batch, n), forest depths uniform in [depth_lo, depth_hi]."""
    ps = np.stack([random_forest(rng, n, int(rng.integers(depth_lo, depth_hi + 1))) for _ in range(batch)])
    return ps, roots(ps), np.stack([depths(p) for p in ps])


def init_tiny(key, d: int = 128, heads: int = 4, ff: int = 512, n_blocks: int = 1, n: int = N_NODES):
    """Embeddings for node ids and positions, `n_blocks` pre-norm transformer blocks (stacked), and a readout to
    the n node ids. A looped model uses n_blocks=1 and applies it T times; a deep one has T distinct blocks."""
    ks = jax.random.split(key, 8)
    s = 1 / math.sqrt(d)

    def w(k, shape, scale):
        return jax.random.normal(k, shape) * scale
    return {
        "tok": w(ks[0], (n, d), 1.0), "pos": w(ks[1], (n, d), 1.0),
        "blocks": {"wq": w(ks[2], (n_blocks, d, d), s), "wk": w(ks[3], (n_blocks, d, d), s),
                   "wv": w(ks[4], (n_blocks, d, d), s), "wo": w(ks[5], (n_blocks, d, d), s / 2),
                   "w1": w(ks[6], (n_blocks, d, ff), s), "w2": w(ks[7], (n_blocks, ff, d), 1 / math.sqrt(ff) / 2),
                   "n1": jnp.ones((n_blocks, d)), "n2": jnp.ones((n_blocks, d))},
        "nf": jnp.ones((d,)), "out": jax.random.normal(jax.random.fold_in(key, 9), (d, n)) * s,
    }


def _rms(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g


def tiny_block(b, x, heads: int = 4):
    """One pre-norm block: bidirectional multi-head attention, then a GELU MLP, both added to the stream."""
    B, n, d = x.shape
    h = _rms(x, b["n1"])
    q, k, v = (jnp.einsum("bnd,de->bne", h, b[m]).reshape(B, n, heads, d // heads) for m in ("wq", "wk", "wv"))
    a = jax.nn.softmax(jnp.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(d // heads), -1)
    x = x + jnp.einsum("bhqk,bkhe->bqhe", a, v).reshape(B, n, d) @ b["wo"]
    return x + jax.nn.gelu(_rms(x, b["n2"]) @ b["w1"]) @ b["w2"]


def tiny_forward(p, parent, T: int, looped: bool):
    """Logits (B, n, n) after T steps. Looped: the one block T times, with the input embedding added back before
    every step ("input injection", as in Huginn and Ouro: the loop can't forget the question). Deep: blocks 0..T-1."""
    e = p["tok"][parent] + p["pos"][None]
    if looped:
        b = jax.tree.map(lambda a: a[0], p["blocks"])
        x = jax.lax.fori_loop(0, T, lambda i, x: tiny_block(b, x + e), jnp.zeros_like(e))
    else:
        x, _ = jax.lax.scan(lambda x, b: (tiny_block(b, x + e), None), jnp.zeros_like(e),
                            jax.tree.map(lambda a: a[:T], p["blocks"]))
    return _rms(x, p["nf"]) @ p["out"]


def tiny_loss(p, parent, root, T, looped):
    lg = tiny_forward(p, parent, T, looped)
    return optax.softmax_cross_entropy_with_integer_labels(lg, root).mean()


def train_tiny(kind: str, steps: int = 4000, batch: int = 128, depth_hi: int = 8, seed: int = 0, log=print):
    """kind: 'deep' (8 distinct blocks, always 8 steps), 'loop-fixed' (one block, always 8 steps) or 'loop-random'
    (one block, a random 4..12 steps per batch: the model can't count on any particular depth). Trained on forests
    of depth 1..depth_hi. Returns (params, loss curve)."""
    looped = kind != "deep"
    p = init_tiny(jax.random.key(seed), n_blocks=8 if kind == "deep" else 1)
    sched = optax.warmup_cosine_decay_schedule(0, 1e-3, 200, steps, 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    st = opt.init(p)

    @functools.partial(jax.jit, static_argnames=("T",))
    def step(p, st, parent, root, T):
        loss, g = jax.value_and_grad(tiny_loss)(p, parent, root, T, looped)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, loss

    rng = np.random.default_rng(seed)
    curve = []
    for i in range(steps):
        par, rt, _ = forest_batch(rng, batch, 1, depth_hi)
        T = int(rng.integers(4, 13)) if kind == "loop-random" else 8
        p, st, loss = step(p, st, jnp.asarray(par), jnp.asarray(rt), T)
        if i % 100 == 0 or i == steps - 1:
            curve.append((i, float(loss)))
            if i % 1000 == 0:
                log(f"  {kind} step {i}: loss {float(loss):.4f}")
    return p, curve


def tiny_eval(p, looped: bool, Ts, depths_test, n_per: int = 256, seed: int = 1):
    """acc[t, k]: share of nodes at depth exactly k answered right after T=Ts[t] steps, on forests of maximum depth
    depths_test[k]; reported for the deepest nodes, the ones that need the most hops."""
    f = jax.jit(tiny_forward, static_argnames=("T", "looped"))
    rng = np.random.default_rng(seed)
    data = [forest_batch(rng, n_per, D, D) for D in depths_test]
    acc = np.zeros((len(Ts), len(depths_test)))
    for t, T in enumerate(Ts):
        for k, (par, rt, dp) in enumerate(data):
            pred = np.asarray(f(p, jnp.asarray(par), T=T, looped=looped)).argmax(-1)
            m = dp == depths_test[k]
            acc[t, k] = float((pred[m] == rt[m]).mean())
    return acc


# =============================================================================== part 2: looping a pretrained model
def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def m58():
    """Module 58's models.py (ARC items and prompts, the Qwen loader and chat encoding)."""
    return _load("m58_models", HERE.parent / "58-heretic" / "models.py")


def layer_schedule(n_layers: int, start: int, stop: int, passes: int) -> list[int]:
    """Which stored layer runs at each step: 0..stop-1, then start..stop-1 again (passes-1 more times), then the
    rest. Same as the exercise of that name."""
    return list(range(stop)) + list(range(start, stop)) * (passes - 1) + list(range(stop, n_layers))


def loop_spec(n_layers: int, start: int, stop: int, passes: int, alpha: float = 1.0):
    """(idx, scale): the stored layer to run at each step (`layer_schedule`) and how much that step writes. alpha
    scales what the extra passes add to the residual stream (both halves of the layer), so an extra pass adds
    alpha times its usual update; 1 everywhere else."""
    idx = layer_schedule(n_layers, start, stop, passes)
    scale = np.ones(len(idx), np.float32)
    scale[stop:stop + (passes - 1) * (stop - start)] = alpha
    return jnp.asarray(idx, jnp.int32), jnp.asarray(scale)


def run_layers(params, x, cfg, idx, scale, positions, mask=None):
    """Run the layers listed in idx (a 1-D int array) in order, each reading its weights from the one stored copy
    (no layer is duplicated in memory: the scan indexes the stack), step i adding scale[i] times its usual update."""
    from learnjax import llama

    def body(x, i_s):
        i, s = i_s
        lp = jax.tree.map(lambda a: jax.lax.dynamic_index_in_dim(a, i, 0, keepdims=False), params["layers"])
        a, _ = llama.attn_block(cfg, x, lp, positions, None, 0, mask)
        x = x + (s * a).astype(x.dtype)
        return x + (s * llama.mlp_block(cfg, x, lp)).astype(x.dtype), None
    return jax.lax.scan(jax.checkpoint(body), x, (idx, scale))[0]


def _positions(tokens, mask):
    B, T = tokens.shape
    if mask is None:
        return jnp.broadcast_to(jnp.arange(T), (B, T))
    return jnp.maximum(jnp.cumsum(mask.astype(jnp.int32), 1) - 1, 0)


def looped_logits(spec_params, tokens, mask=None, last=False, *, cfg):
    """Logits of the looped model; spec_params = (params, idx, scale) from `loop_spec`."""
    params, idx, scale = spec_params
    x = run_layers(params, params["embed"][tokens], cfg, idx, scale, _positions(tokens, mask), mask)
    return head(params, x[:, -1:] if last else x, cfg)


def wiki_tokens(tok, split: str = "validation", n_seq: int = 32, seq: int = 256, skip: int = 0) -> np.ndarray:
    """(n_seq, seq) token ids of WikiText-103: consecutive chunks of the articles joined, after `skip` chunks."""
    from learnjax.data import wikitext103
    out, need = [], (skip + n_seq) * seq
    for art in wikitext103(split):
        out.extend(tok.encode(art + "\n\n").ids)
        if len(out) >= need:
            break
    return np.asarray(out[skip * seq:need], np.int32).reshape(n_seq, seq)


class Measure:
    """KL from the original model's next-token distributions and NLL on held-out WikiText-103 (every position of
    32 × 256 tokens), and ARC-Easy accuracy (Module 58's 400 test questions, letter logits). The original model's
    numbers are computed once."""

    def __init__(self, params, cfg, tok, n_seq: int = 32):
        from learnjax import llama
        self.cfg, self.tok = cfg, tok
        self.wiki = wiki_tokens(tok, n_seq=n_seq)
        M = m58()
        items = M.arc_items()[slice(*M.ARC_SPLITS["test"])]
        self.arc_ans = np.array([it["labels"].index(it["answer"]) for it in items])
        self.arc_n = np.array([len(it["choices"]) for it in items])
        self.arc_prompts = M.encode(tok, [M.arc_prompt(it) for it in items])
        self.letters = [tok.encode(c).ids[0] for c in "ABCDE"]

        def default(p, t, m, last=False):
            h = llama.trunk(p, t, cfg, mask=m)[0]
            return head(p, h[:, -1:] if last else h, cfg)
        self.default = default
        self._fns = {}
        # the original's log-probabilities, kept on the host in bf16 (32 × 256 × 151,936 values: 2.5 GB)
        logp = self._jit(self.default)[0]
        self.base_logp = [np.asarray(logp(params, jnp.asarray(self.wiki[i:i + 2])).astype(jnp.bfloat16))
                          for i in range(0, len(self.wiki), 2)]
        self.base = self(params)

    def _jit(self, fn):
        """Jitted (log-probs, KL/NLL/top-1 agreement, last-position logits) for a logits function fn(p, t, mask)."""
        if fn not in self._fns:
            def logp(p, t):
                return jax.nn.log_softmax(fn(p, t, None, False), -1)

            def kl_nll(p, t, base):
                lp = logp(p, t)
                nll = -jnp.take_along_axis(lp[:, :-1], t[:, 1:, None], -1)[..., 0]
                base = base.astype(jnp.float32)
                kl = jnp.sum(jnp.exp(base) * (base - lp), -1)
                return kl.mean(), nll.mean(), (lp.argmax(-1) == base.argmax(-1)).mean()

            # last=True: only the last position goes through the output head (a 151,936-wide matmul; for every
            # position of 32 padded ARC prompts that alone would be 2.3 GB of float32 logits)
            self._fns[fn] = (jax.jit(logp), jax.jit(kl_nll), jax.jit(lambda p, t, m: fn(p, t, m, True)[:, -1]))
        return self._fns[fn]

    def arc(self, params, fn=None) -> float:
        from jaxprobe import batch as jb
        last = self._jit(fn or self.default)[2]
        out = np.zeros((len(self.arc_prompts), 5), np.float32)
        for b in jb.padded(self.arc_prompts, 32, buckets=(128, 256)):
            lg = np.asarray(last(params, jnp.asarray(b["tokens"]), jnp.asarray(b["mask"])))[:, self.letters]
            keep = b["index"] >= 0
            out[b["index"][keep]] = lg[keep]
        pred = np.where(np.arange(5)[None] < self.arc_n[:, None], out, -np.inf).argmax(-1)
        return float((pred == self.arc_ans).mean())

    def __call__(self, params, arc: bool = True, fn=None) -> dict:
        """fn(params, tokens, mask, last=False) -> logits replaces the plain forward pass (the adapter's trunk);
        with last=True it returns the last position's logits only."""
        kl_nll = self._jit(fn or self.default)[1]
        kl = nll = top = 0.0
        for j, i in enumerate(range(0, len(self.wiki), 2)):
            a, b, c = kl_nll(params, jnp.asarray(self.wiki[i:i + 2]), jnp.asarray(self.base_logp[j]))
            kl, nll, top = kl + float(a), nll + float(b), top + float(c)
        n = len(self.base_logp)
        out = {"kl": kl / n, "nll": nll / n, "ppl": math.exp(nll / n), "same_top": top / n}
        if arc:
            out["arc"] = self.arc(params, fn)
        return out


def head(params, h, cfg):
    """Final norm and output head: logits (float32) for the hidden states h."""
    from learnjax import llama
    h = llama.rms_norm(h, params["final_norm"], cfg.norm_eps)
    return (h @ (params["embed"].T if cfg.tied else params["head"])).astype(jnp.float32)


# ---------------------------------------------------------------------- part 3: a trained cross-pass adapter
def init_mixer(key, d: int, rank: int = 16):
    """gate (d,) = 0 and V (rank, d) = 0, so the adapter starts as the original model exactly (the second pass is
    computed and thrown away); U (d, rank) random so V gets gradients from the first step."""
    return {"gate": jnp.zeros((d,)), "U": jax.random.normal(key, (d, rank)) / math.sqrt(d),
            "V": jnp.zeros((rank, d))}


def mix(m, h1, h2):
    """h1 + gate ⊙ Δ + (Δ U) V with Δ = h2 − h1: how much of the second pass's change to keep, per channel and
    through a low-rank map (the exercise `cross_pass_mix`)."""
    dlt = (h2 - h1).astype(jnp.float32)
    return (h1.astype(jnp.float32) + m["gate"] * dlt + (dlt @ m["U"]) @ m["V"]).astype(h1.dtype)


def adapter_trunk(params, mixer, tokens, cfg, start: int, stop: int, mode: str, mask=None, last: bool = False):
    """Logits. mode 'loop': layers 0..stop-1, then start..stop-1 again from there, the two results mixed by the
    adapter, then the rest. mode 'control': no second pass; the same adapter applied to the first pass's output
    alone (h1 + gate ⊙ h1 + (h1 U) V): the same number of trained parameters at the same place and no extra
    compute, to tell what the extra pass buys from what fine-tuning a few parameters buys."""
    L = params["layers"]["wo"].shape[0]
    pos = _positions(tokens, mask)

    def run(x, a, b):
        return run_layers(params, x, cfg, jnp.arange(a, b), jnp.ones(b - a), pos, mask)
    h1 = run(params["embed"][tokens], 0, stop)
    if mode == "loop":
        h = mix(mixer, h1, run(h1, start, stop))
    else:
        f = h1.astype(jnp.float32)
        h = (f + mixer["gate"] * f + (f @ mixer["U"]) @ mixer["V"]).astype(h1.dtype)
    h = run(h, stop, L)
    return head(params, h[:, -1:] if last else h, cfg)
