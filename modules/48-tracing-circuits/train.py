"""Module 48's experiments on SmolLM2-135M.

    containers/run.sh python modules/48-tracing-circuits/train.py --patch          # IOI patching sweeps, ~3 min
    containers/run.sh python modules/48-tracing-circuits/train.py --transcoders    # 30 transcoders, ~45 min
    containers/run.sh python modules/48-tracing-circuits/train.py --graph          # attribution graphs, ~5 min
    containers/run.sh python modules/48-tracing-circuits/train.py --swap           # Texas ↔ California swaps, ~2 min
    containers/run.sh python modules/48-tracing-circuits/train.py --twohop         # Dallas → Texas → Austin, ~1 min
    LEARNJAX_SOLUTIONS=1 containers/run.sh python modules/48-tracing-circuits/train.py ...   # reference

--graph, --swap and --twohop need --transcoders. Uses *your* exercises.py (finish `make test N=48` first) or solutions.py with
LEARNJAX_SOLUTIONS=1. Writes /course/runs/48-tracing-circuits/: patch.json/.npz, transcoders.npz,
transcoders.json, graph_*.json, and circuit-tracer files under graphs/ (see the lesson for viewing them).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))  # the course root, for `learnjax`

import jaxprobe as jp

from learnjax import llama
from learnjax.course import load_exercises


def _models():
    spec = importlib.util.spec_from_file_location("m48_models", HERE / "models.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- transcoders
def run_transcoders(M, params, cfg, tok, tokens: float, batch: int, lr: float, dry_run: bool = False,
                    save_every: int = 2000):
    ids = M.wiki_tokens(tok, "train")
    _log(f"wikitext-103 train: {len(ids) / 1e6:.1f}M tokens")
    L, d = cfg.n_layers, cfg.d_model
    io = M.mlp_io(params, cfg)
    rng = np.random.default_rng(0)

    # per-layer scales (mean squared norm 1) and outlier thresholds, from 4 batches (~8k tokens)
    # one batch at a time, keeping only squared norms on the host (the 360M model's activations for 4 batches
    # don't fit next to the model)
    nx2, ny2 = [], []
    sq = jax.jit(lambda a: (a ** 2).sum(-1))
    for _ in range(4):
        x, y = io(params, jnp.asarray(M.windows(ids, batch, rng)))
        nx2.append(np.asarray(sq(x)))
        ny2.append(np.asarray(sq(y)))
        del x, y
    NX2, NY2 = np.concatenate(nx2, 1), np.concatenate(ny2, 1)  # (L, N)
    med_out = jnp.asarray(np.median(np.sqrt(NY2), axis=1))  # (L,)
    typ = np.sqrt(NY2) < M.OUTLIER * np.asarray(med_out)[:, None]
    ms = lambda A2: (A2 * typ).sum(1) / typ.sum(1)
    scale_in, scale_out = jnp.asarray(1 / np.sqrt(ms(NX2))), jnp.asarray(1 / np.sqrt(ms(NY2)))
    _log("outliers left out per layer (%):", np.round(100 * (1 - typ.mean(1)), 2).tolist())

    steps = int(tokens // (batch * (M.SEQ - 1)))
    sched = optax.warmup_cosine_decay_schedule(0.0, lr, min(200, steps // 4), steps, lr / 10)
    opt = optax.adam(sched)
    make = lambda: M.init_transcoders(jax.random.key(0), L, d, M.N_FEAT)
    if dry_run:  # shapes only
        tcs = jax.eval_shape(make)
        st = jax.eval_shape(opt.init, tcs)
        since = jax.ShapeDtypeStruct((L, M.N_FEAT), jnp.int32)
    else:
        tcs = make()
        st = opt.init(tcs)
        since = jnp.zeros((L, M.N_FEAT), jnp.int32)  # tokens since each latent last fired
    DEAD = 1_000_000

    @partial(jax.jit, donate_argnums=(0, 1, 2))  # reuse the old weights' and optimizer state's memory
    def step(tcs, st, since, t):
        x, y = io(params, t)
        mask = (jnp.linalg.norm(y, axis=-1) < M.OUTLIER * med_out[:, None]).astype(jnp.float32)
        dead = since > DEAD
        (_, m), g = jax.lax.map(
            lambda a: jax.value_and_grad(M.tc_loss, has_aux=True)(a[0], a[1] * a[3], a[2] * a[4], a[5], a[6]),
            (tcs, x, y, scale_in, scale_out, mask, dead))
        up, st = opt.update(g, st)
        tcs = optax.apply_updates(tcs, up)
        tcs = dict(tcs, W_dec=tcs["W_dec"] / jnp.linalg.norm(tcs["W_dec"], axis=-1, keepdims=True))
        since = jnp.where(m["fired"], 0, since + x.shape[1])
        return tcs, st, since, m["mse"], m["fvu"]

    if dry_run:  # compile only, from shapes: nothing big is allocated
        mem = step.lower(tcs, st, since, jax.ShapeDtypeStruct((batch, M.SEQ), jnp.int32)).compile().memory_analysis()
        gib = lambda b: b / 2 ** 30
        _log(f"dry run, {L} layers × {M.N_FEAT} features, batch {batch}: arguments {gib(mem.argument_size_in_bytes):.2f} "
             f"GiB, outputs {gib(mem.output_size_in_bytes):.2f} GiB (aliased {gib(mem.alias_size_in_bytes):.2f}), "
             f"temporaries {gib(mem.temp_size_in_bytes):.2f} GiB; model {gib(sum(x.nbytes for x in jax.tree.leaves(params))):.2f} GiB")
        _log("scale_in[:3]", np.asarray(scale_in)[:3].tolist(), "scale_out[:3]", np.asarray(scale_out)[:3].tolist())
        return None, None

    hist, t0 = [], time.time()
    for i in range(steps):
        tcs, st, since, _mse, fvu = step(tcs, st, since, jnp.asarray(M.windows(ids, batch, rng)))
        if i % 125 == 0 or i == steps - 1:
            f = np.asarray(fvu)
            dead = np.asarray((since > DEAD).mean(1))
            hist.append({"step": i, "tokens": (i + 1) * batch * (M.SEQ - 1), "fvu": f.tolist(),
                         "dead": dead.tolist()})
            rate = (i + 1) * batch * (M.SEQ - 1) / (time.time() - t0)
            if save_every and i and i % save_every < 125:  # a checkpoint every ~save_every steps (weights only)
                M.save_transcoders(M.RUNS / "transcoders.partial.npz", M.for_jaxprobe(tcs),
                                   {"scale_in": np.asarray(scale_in).tolist(), "scale_out": np.asarray(scale_out).tolist(),
                                    "k": M.K, "n": M.N_FEAT, "step": i})
            _log(f"step {i}/{steps}  FVU mean {f.mean():.3f} (min {f.min():.3f} L{f.argmin()}, max {f.max():.3f} "
                 f"L{f.argmax()})  dead {dead.mean():.1%}  {rate:,.0f} tok/s")
    meta = {"scale_in": np.asarray(scale_in).tolist(), "scale_out": np.asarray(scale_out).tolist(), "k": M.K,
            "n": M.N_FEAT, "tokens": steps * batch * (M.SEQ - 1), "seconds": time.time() - t0, "lr": lr,
            "batch": batch, "median_out": np.asarray(med_out).tolist()}
    M.save_transcoders(M.RUNS / "transcoders.npz", M.for_jaxprobe(tcs), meta)
    (M.RUNS / "transcoders_hist.json").write_text(json.dumps(hist))
    _log("saved transcoders.npz")
    return tcs, meta


def eval_transcoders(M, params, cfg, tok, n_windows: int = 256):
    """FVU per layer, and next-token loss with one / all MLPs replaced, on held-out Wikipedia."""
    tcs, meta = M.load_transcoders()
    ids = M.wiki_tokens(tok, "validation", max_tokens=1_000_000)
    W = jnp.asarray(M.windows(ids, n_windows, np.random.default_rng(7)))
    io = M.mlp_io(params, cfg)
    s_in, s_out = jnp.asarray(meta["scale_in"]), jnp.asarray(meta["scale_out"])
    med = jnp.asarray(meta["median_out"])
    num = np.zeros(cfg.n_layers)
    den = np.zeros(cfg.n_layers)

    def one_layer(a):
        tc, x, y, si, so, md = a
        yh = jp.sae.decode(tc, jp.sae.encode(tc, x * si, "topk", meta["k"])) / so
        mask = jnp.linalg.norm(y, axis=-1) < M.OUTLIER * md
        mu = (y * mask[:, None]).sum(0) / mask.sum()
        return (((y - yh) ** 2).sum(-1) * mask).sum(), (((y - mu) ** 2).sum(-1) * mask).sum()

    stats = jax.jit(lambda x, y: jax.lax.map(one_layer, (tcs, x, y, s_in, s_out, med)))
    for b in range(0, n_windows, 32):
        x, y = io(params, W[b:b + 32])
        nb, db = stats(x, y)
        num += np.asarray(nb)
        den += np.asarray(db)
    fvu = num / den
    clean_f = jax.jit(M.forward(params, cfg))
    ce = lambda f: float(np.mean([float(M.next_token_loss(f(W[b:b + 32]), W[b:b + 32]))
                                  for b in range(0, n_windows, 32)]))
    clean = ce(clean_f)
    all_ = ce(jax.jit(M.replacement_forward(params, cfg, tcs, meta)))
    per = [ce(jax.jit(M.replacement_forward(params, cfg, tcs, meta, [layer]))) for layer in range(cfg.n_layers)]
    # zero-ablating one MLP, for scale
    zero = []
    for layer in range(cfg.n_layers):
        f = jax.jit(lambda t, layer=layer: jp.run(M.forward(params, cfg), t, patch={
            "layers.mlp_out": jp.at(layer, lambda m: m.at[:, 1:].set(0))})[0])
        zero.append(ce(f))
    out = {"fvu": fvu.tolist(), "ce_clean": clean, "ce_all": all_, "ce_one": per, "ce_zero_one": zero,
           "tokens": meta["tokens"], "seconds": meta["seconds"]}
    (M.RUNS / "transcoders.json").write_text(json.dumps(out, indent=1))
    _log(f"FVU per layer: {np.round(fvu, 3).tolist()}")
    _log(f"CE clean {clean:.3f}, all {cfg.n_layers} MLPs replaced {all_:.3f}; one at a time: mean +{np.mean(per) - clean:.3f} "
         f"(zero-ablating one: mean +{np.mean(zero) - clean:.3f})")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--transcoders", action="store_true")
    ap.add_argument("--eval", action="store_true", help="evaluate saved transcoders only")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--swap", action="store_true", help="swap one concept's features for another's (section 8)")
    ap.add_argument("--twohop", action="store_true", help="two-hop facts: is the middle step there? (section 8)")
    ap.add_argument("--tokens", type=float, default=15e6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--model", choices=["135m", "360m"], default="135m",
                    help="360m: SmolLM2-360M-Instruct, results under runs/48-tracing-circuits/360m/")
    ap.add_argument("--n-feat", type=int, default=None, help="features per transcoder (default: per model)")
    ap.add_argument("--dry-run", action="store_true", help="with --transcoders: compile and report memory, no training")
    a = ap.parse_args()
    M = _models()
    M.use_model(a.model, a.n_feat)
    ex = load_exercises(HERE)
    if a.transcoders:
        params, cfg, tok = llama.load(M.REPO)  # bfloat16 activations for training
        run_transcoders(M, params, cfg, tok, a.tokens, a.batch, a.lr, dry_run=a.dry_run)
        if a.dry_run:
            return
    if a.transcoders or a.eval:
        params, cfg, tok = llama.load(M.REPO, dtype="float32")
        eval_transcoders(M, params, cfg, tok)
    if a.patch:
        run_patch(M, ex)
    if a.graph:
        run_graph(M, ex)
    if a.swap:
        run_swap(M, ex)
    if a.twohop:
        run_twohop(M, ex)  # returns first, so its model, transcoders and graphs are freed before the swap loads its own
        run_swap(M, ex, swaps=M.TWO_HOP_SWAPS, out_name="twohop_swap.json")


def run_patch(M, ex):
    """IOI on SmolLM2-135M: residual and head patching, attribution patching, head roles, and a sufficiency curve."""
    params, cfg, tok = llama.load(M.REPO, dtype="float32")
    D = M.ioi(tok, 96)
    fwd = M.forward(params, cfg)
    L, H, T = cfg.n_layers, cfg.n_heads, D["clean"].shape[1]
    ld = lambda lg: ex.logit_diff(lg, D["io"], D["s"])
    names = ["embed", "layers.resid", "layers.z", "layers.pattern", "final_scale"]
    run = jax.jit(lambda t: jp.run(fwd, t, capture=names))
    (lc, ac), (lf, af) = run(D["clean"]), run(D["flip"])
    ld_c, ld_f = float(ld(lc)), float(ld(lf))
    last_c = M.last_logits(lc)
    acc = float((jnp.take_along_axis(last_c, D["io"][:, None], 1) > jnp.take_along_axis(last_c, D["s"][:, None], 1))
                .mean())
    _log(f"logit diff clean {ld_c:.2f}, flipped {ld_f:.2f}; IO > S on {acc:.0%}")
    eff = lambda v: float(ex.patching_effect(v, ld_c, ld_f))

    # residual stream: patch clean h_layer at one position into the flipped run
    R_c = jnp.concatenate([ac["embed"][None], ac["layers.resid"]])

    @jax.jit
    def resid_patch(layer, pos):
        put = lambda x: x.at[:, pos].set(R_c[layer][:, pos])
        lg, _ = jp.run(fwd, D["flip"], patch={"embed": lambda x: jnp.where(layer == 0, put(x), x),
                                              "layers.resid": lambda x: jnp.where(jp.index() + 1 == layer, put(x), x)})
        return ld(lg)

    t0 = time.time()
    resid = np.array([[eff(resid_patch(layer, p)) for p in range(T)] for layer in range(L + 1)])
    t_resid = time.time() - t0

    # heads: patch one head's clean output (all positions)
    @jax.jit
    def head_patch(layer, head):
        lg, _ = jp.run(fwd, D["flip"], patch={"layers.z": lambda z: jnp.where(
            jp.index() == layer, z.at[:, :, head].set(ac["layers.z"][layer][:, :, head]), z)})
        return ld(lg)

    t0 = time.time()
    heads = np.array([[eff(head_patch(layer, h)) for h in range(H)] for layer in range(L)])
    t_heads = time.time() - t0

    # attribution patching: one forward + backward on the flipped run, then grad · (clean − flipped)
    def metric(dz, dr):
        lg, _ = jp.run(fwd, D["flip"], patch={"layers.z": lambda z: z + dz[jp.index()],
                                              "layers.resid": lambda x: x + dr[jp.index()]})
        return ld(lg)

    t0 = time.time()
    gz, gr = jax.jit(jax.grad(metric, argnums=(0, 1)))(jnp.zeros_like(af["layers.z"]),
                                                       jnp.zeros_like(af["layers.resid"]))
    jax.block_until_ready(gz)
    t_atp = time.time() - t0
    atp_heads = np.asarray(ex.attribution_patch(gz, ac["layers.z"], af["layers.z"]).sum((1, 2))) / (ld_c - ld_f)
    atp_resid = np.asarray(ex.attribution_patch(gr, ac["layers.resid"], af["layers.resid"]).sum(1)) / (ld_c - ld_f)

    # what the top heads attend to from the last position, and what they write toward IO − S
    rep = H // cfg.n_kv_heads
    b = np.arange(len(D["text"]))
    P = np.asarray(ac["layers.pattern"])  # (L, B, KV, rep, T, S)
    head_dirs = params["embed"][D["io"]] - params["embed"][D["s"]]  # (B, d): unembedding difference (tied)
    gf = params["final_norm"]
    scale = ac["final_scale"][:, -1]  # (B, 1)
    roles = []
    order = np.argsort(-np.abs(heads).ravel())[:10]
    for i in order:
        layer, h = int(i // H), int(i % H)
        w = P[layer, :, h // rep, h % rep, -1]  # (B, S)
        out = M.head_out(params, layer, h, ac["layers.z"][layer][:, -1, h], cfg)  # (B, d)
        dla = float(((out * scale * gf) * head_dirs).sum(-1).mean())
        roles.append({"layer": layer, "head": h, "patch": float(heads[layer, h]), "atp": float(atp_heads[layer, h]),
                      "attn_io": float(w[b, D["pos_io"]].mean()), "attn_s1": float(w[b, 4 - D["pos_io"]].mean()),
                      "attn_s2": float(w[:, M.POS["S2"]].mean()), "attn_first": float(w[:, 0].mean()),
                      "dla": dla})
        _log(roles[-1])

    # sufficiency: patch only the top-k heads (by |patching effect|) into the flipped run
    rank = np.argsort(-np.abs(heads).ravel())
    pos_rank = np.argsort(-heads.ravel())

    @jax.jit
    def keep_heads(mask):  # mask (L, H) bool: which heads get their clean output
        lg, _ = jp.run(fwd, D["flip"], patch={"layers.z": lambda z: jnp.where(
            mask[jp.index()][None, None, :, None], ac["layers.z"][jp.index()], z)})
        return ld(lg)

    curve = []
    for k in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, L * H]:
        m_abs = np.zeros(L * H, bool)
        m_abs[rank[:k]] = True
        m_pos = np.zeros(L * H, bool)
        m_pos[pos_rank[:k]] = True
        curve.append({"k": k, "top_abs": eff(keep_heads(jnp.asarray(m_abs.reshape(L, H)))),
                      "top_pos": eff(keep_heads(jnp.asarray(m_pos.reshape(L, H))))})
    _log("sufficiency:", curve)
    out = {"ld_clean": ld_c, "ld_flip": ld_f, "acc": acc, "n": len(D["text"]), "examples": D["text"][:4],
           "tokens": [tok.decode([int(t)]) for t in D["clean"][0]], "t_resid": t_resid, "t_heads": t_heads,
           "t_atp": t_atp, "n_resid": (L + 1) * T, "n_heads": L * H, "roles": roles, "curve": curve,
           "corr_heads": float(np.corrcoef(heads.ravel(), atp_heads.ravel())[0, 1]),
           "corr_resid": float(np.corrcoef(resid[1:].ravel(), atp_resid.ravel())[0, 1])}
    np.savez(M.RUNS / "patch.npz", resid=resid, heads=heads, atp_heads=atp_heads, atp_resid=atp_resid)
    (M.RUNS / "patch.json").write_text(json.dumps(out, indent=1))
    _log(f"resid patching {t_resid:.0f}s for {(L + 1) * T} runs; heads {t_heads:.0f}s for {L * H}; attribution "
         f"patching {t_atp:.1f}s for all; corr heads {out['corr_heads']:.3f}, resid {out['corr_resid']:.3f}")


def run_graph(M, ex, n_label: int = 40):
    """Attribution graphs for M.PROMPTS, feature labels from held-out text, interventions that test them, and
    circuit-tracer JSON files."""
    from jaxprobe import trace

    params, cfg, tok = llama.load(M.REPO, dtype="float32")
    tcs, meta = M.load_transcoders()
    fwd = M.forward(params, cfg)
    dec = lambda t: tok.decode([int(t)])
    val = M.wiki_tokens(tok, "validation", max_tokens=1_000_000)
    out = {}
    for name, (text, target) in M.PROMPTS.items():
        t0 = time.time()
        g = M.attribute(params, cfg, tok, tcs, meta, text)
        t_attr = time.time() - t0
        gp = trace.prune(g, max_features=M.VIEW_FEATURES, max_edges=M.VIEW_EDGES)
        # your normalize_rows / total_influence must agree with the library's
        A = np.asarray(ex.normalize_rows(jnp.asarray(g.adj)))
        w = np.zeros(len(A), np.float32)
        w[g.slices()["logit"]] = g.logit_probs / g.logit_probs.sum()
        mine = np.asarray(ex.total_influence(jnp.asarray(A), jnp.asarray(w)))
        agree = float(np.abs(mine - gp.influence).max())
        top = gp.top_features(n_label)
        mid = [f for f in gp.top_features(gp.N) if 1 <= f["layer"] <= cfg.n_layers - 2][:n_label]
        _log(f"{name}: {g.N} active features, {len(g.adj)} nodes; 80% of influence needs "
             f"{gp.scores['n_features_threshold']} features; kept {gp.scores['n_features']} features, "
             f"{gp.scores['n_edges']} edges; replacement {gp.scores['replacement']:.2f}, completeness "
             f"{gp.scores['completeness']:.2f}; logit check {g.scores['logit_check']:.1e}; {t_attr:.0f}s; "
             f"influence vs yours {agree:.1e}")
        out[name] = {"text": text, "target": target, "graph": gp, "top": top, "mid": mid, "seconds": t_attr,
                     "agree": agree}

    # labels: top contexts on held-out Wikipedia, and direct logit effects
    feats = sorted({(f["layer"], f["index"]) for o in out.values() for f in o["top"] + o["mid"]})
    _log(f"collecting contexts for {len(feats)} features")
    best, Wv = M.feature_contexts(params, cfg, tcs, meta, feats, val)
    labels = {}
    for (layer, f) in feats:
        up, down = M.logit_effects(params, cfg, tcs, layer, f)
        ctx = []
        for a, wi, p in best[(layer, f)][:5]:
            win = Wv[wi]
            ctx.append({"act": a, "left": tok.decode(win[max(0, p - 12):p].tolist()), "tok": dec(win[p]),
                        "right": tok.decode(win[p + 1:p + 4].tolist())})
        labels[f"{layer}/{f}"] = {"contexts": ctx, "promotes": [dec(t) for t in up], "suppresses": [dec(t) for t in down]}

    # interventions on the real model (dallas): ablate the graph's most influential features vs random active ones
    res = {}
    for name, o in out.items():
        g = o["graph"]
        ids = jnp.array([tok.encode(o["text"]).ids])
        tgt = tok.encode(o["target"]).ids[0]
        prob = lambda patch, ids=ids, tgt=tgt: float(jax.nn.softmax(jp.run(fwd, ids, patch=patch)[0][0, -1].astype(
            jnp.float32))[tgt])
        p0 = prob({})
        rows = []
        rng = np.random.default_rng(0)
        for n in (1, 3, 10, 30):
            top = [(f["layer"], f["pos"], f["index"]) for f in o["top"][:n]]
            acts = [f["act"] for f in o["top"][:n]]
            p_top = prob(trace.ablate_features(tcs, meta["scale_out"], top, acts))
            mid = [(f["layer"], f["pos"], f["index"]) for f in o["mid"][:n]]
            p_mid = prob(trace.ablate_features(tcs, meta["scale_out"], mid, [f["act"] for f in o["mid"][:n]]))
            p_rand = []
            for _ in range(5):
                j = rng.choice(g.N, n, replace=False)
                p_rand.append(prob(trace.ablate_features(tcs, meta["scale_out"], [tuple(int(v) for v in g.feat[i])
                                                                                  for i in j], [g.act[i] for i in j])))
            rows.append({"n": n, "p_top": p_top, "p_mid": p_mid, "p_random": float(np.mean(p_rand))})
        res[name] = {"p": p0, "ablate": rows}
        _log(name, f"P({o['target']!r}) = {p0:.3f};", rows)

    # export: circuit-tracer / Neuronpedia graph files
    gdir = M.RUNS / "graphs"
    for name, o in out.items():
        lab = {(f["layer"], f["index"]): "fires on " + ", ".join(
            dict.fromkeys(repr(c["tok"]) for c in labels[f"{f['layer']}/{f['index']}"]["contexts"][:4]))
               for f in o["top"] + o["mid"]}
        trace.write_graph(gdir, trace.to_json(o["graph"], dec, slug=f"smollm2-135m-{name}", scan="jaxprobe-smollm2-135m-tc",
                                              labels=lab, node_threshold=0.8))

    # what the lesson draws: kept nodes and their strongest edges
    summary = {}
    for name, o in out.items():
        g = o["graph"]
        keep = np.flatnonzero(g.keep & ((g.adj != 0).any(0) | (g.adj != 0).any(1)))
        nodes = [dict(g.node_info(int(i)), id=int(i), influence=float(g.influence[i])) for i in keep]
        for nd in nodes:
            if nd["kind"] == "logit":
                nd["tok"] = dec(nd["index"])
        sub = g.adj[np.ix_(keep, keep)]
        t_idx, s_idx = np.nonzero(sub)
        order = np.argsort(-np.abs(sub[t_idx, s_idx]))[:400]
        edges = [{"s": int(keep[s_idx[j]]), "t": int(keep[t_idx[j]]), "w": float(sub[t_idx[j], s_idx[j]])} for j in order]
        summary[name] = {"text": o["text"], "target": o["target"], "tokens": [dec(t) for t in g.tokens],
                         "logits": [{"tok": dec(t), "p": float(p)} for t, p in zip(g.logit_ids, g.logit_probs, strict=True)],
                         "n_active": int(g.N), "n_nodes": len(g.adj), "scores": g.scores, "seconds": o["seconds"],
                         "agree": o["agree"], "top": o["top"], "mid": o["mid"], "nodes": nodes, "edges": edges,
                         "layer_share": [float(g.influence[g.slices()["feature"]][g.feat[:, 0] == layer].sum() /
                                               max(g.influence[g.slices()["feature"]].sum(), 1e-12))
                                         for layer in range(cfg.n_layers)],
                         "intervene": res[name]}
    (M.RUNS / "graph.json").write_text(json.dumps({"graphs": summary, "labels": labels}, indent=1))
    _log("wrote graph.json and graphs/")


def _graphs(M, params, cfg, tok, tcs, meta, texts):
    from jaxprobe import trace
    out = {}
    for t in texts:
        if t not in out:
            g = M.attribute(params, cfg, tok, tcs, meta, t)
            out[t] = (g, trace.prune(g, max_features=M.VIEW_FEATURES, max_edges=M.VIEW_EDGES))
    return out


def _answer_probs(fwd, ids, toks, patch=None):
    lg = (jp.run(fwd, ids, patch=patch)[0] if patch else fwd(ids))[0, -1].astype(jnp.float32)
    p = jax.nn.softmax(lg)
    return [float(p[t]) for t in toks], int(jnp.argmax(lg))


def run_swap(M, ex, swaps=None, out_name: str = "swap.json", sizes=(10, 40, 100, 200), strengths=(1.0, 2.0, 4.0),
             n_random: int = 5):
    """Replace one concept with another on the real model: remove the features the prompt's graph uses and its
    donor's graph doesn't (Texas, say), and inject the donor's own (California) at the matching positions. Controls:
    remove only, inject only, and swapping the same number of random middle-layer features."""
    from jaxprobe import trace

    params, cfg, tok = llama.load(M.REPO, dtype="float32")
    tcs, meta = M.load_transcoders()
    fwd = M.forward(params, cfg)
    dec = lambda t: tok.decode([int(t)])
    L = cfg.n_layers
    swaps = swaps or M.SWAPS
    graphs = _graphs(M, params, cfg, tok, tcs, meta, [t for v in swaps.values() for t in (v[0], v[2])])
    as_feat = lambda fs, pos=lambda p: p: [(f["layer"], pos(f["pos"]), f["index"]) for f in fs]
    rng = np.random.default_rng(0)
    res = {}
    for name, (text, ans, donor, d_ans) in swaps.items():
        (g, gp), (gd, gpd) = graphs[text], graphs[donor]
        own, _ = M.concept_features(gp, gpd, ex.specific_features, L)
        add, _ = M.concept_features(gpd, gp, ex.specific_features, L)
        ids, dids = tok.encode(text).ids, tok.encode(donor).ids
        x = jnp.array([ids])
        toks = [tok.encode(ans).ids[0], tok.encode(d_ans).ids[0]]
        mapped = lambda p, dids=dids, ids=ids: M.map_position(p, dids, ids)
        (p0, q0), top0 = _answer_probs(fwd, x, toks)
        # random controls: middle-layer features active on each prompt (any influence)
        pool = [i for i in range(g.N) if 1 <= g.feat[i, 0] <= L - 2]
        dpool = [i for i in range(gd.N) if 1 <= gd.feat[i, 0] <= L - 2]
        rows = []
        for n in sizes:
            R, A = own[:n], add[:n]
            for st in strengths:
                row = {"n": n, "strength": st, "n_remove": len(R), "n_add": len(A)}
                for kind, patch in (
                        ("swap", trace.swap_features(tcs, meta["scale_out"], as_feat(R), [f["act"] for f in R],
                                                     as_feat(A, mapped), [f["act"] for f in A], strength=st)),
                        ("remove", trace.ablate_features(tcs, meta["scale_out"], as_feat(R), [f["act"] for f in R])),
                        ("add", trace.patch_features(tcs, meta["scale_out"], as_feat(A, mapped),
                                                     [st * f["act"] for f in A]))):
                    (p, q), top = _answer_probs(fwd, x, toks, patch)
                    row[kind] = {"p_answer": p, "p_donor": q, "top": dec(top)}
                rp, rq, rtop = [], [], []
                for _ in range(n_random):
                    i = rng.choice(pool, min(len(R), len(pool)), replace=False)
                    j = rng.choice(dpool, min(len(A), len(dpool)), replace=False)
                    patch = trace.swap_features(
                        tcs, meta["scale_out"], [tuple(int(v) for v in g.feat[k]) for k in i], [g.act[k] for k in i],
                        [(int(gd.feat[k, 0]), mapped(int(gd.feat[k, 1])), int(gd.feat[k, 2])) for k in j],
                        [gd.act[k] for k in j], strength=st)
                    (p, q), top = _answer_probs(fwd, x, toks, patch)
                    rp.append(p)
                    rq.append(q)
                    rtop.append(dec(top))
                row["random"] = {"p_answer": float(np.mean(rp)), "p_donor": float(np.mean(rq)),
                                 "top": max(set(rtop), key=rtop.count)}
                rows.append(row)
                _log(f"{name} n={n} x{st}: swap P({ans!r}) {row['swap']['p_answer']:.3f} P({d_ans!r}) "
                     f"{row['swap']['p_donor']:.3f} top {row['swap']['top']!r}; remove {row['remove']['p_answer']:.3f}; "
                     f"add top {row['add']['top']!r}; random P({ans!r}) {row['random']['p_answer']:.3f}")
        res[name] = {"text": text, "answer": ans, "donor": donor, "donor_answer": d_ans, "p_answer": p0,
                     "p_donor": q0, "top": dec(top0), "n_own": len(own), "n_add": len(add),
                     "own": own[:10], "add": add[:10], "rows": rows}
    (M.RUNS / out_name).write_text(json.dumps(res, indent=1))
    _log(f"wrote {out_name}")


def run_twohop(M, ex, out_name: str = "twohop.json"):
    """Two-hop facts: can the model answer them at all, and is the middle step (Texas) active on the way? The
    Texas features are the ones the one-hop Dallas graph uses and the Los Angeles one doesn't (as in --swap)."""
    params, cfg, tok = llama.load(M.REPO, dtype="float32")
    tcs, meta = M.load_transcoders()
    fwd = M.forward(params, cfg)
    L = cfg.n_layers
    dec = lambda t: tok.decode([int(t)])

    def answer(text, ans):
        lg = fwd(jnp.array([tok.encode(text).ids]))[0, -1].astype(jnp.float32)
        lp = jax.nn.log_softmax(lg)
        t = tok.encode(ans).ids[0]
        return {"text": text, "answer": ans, "p": float(jnp.exp(lp[t])), "rank": int((lp > lp[t]).sum()),
                "top": [dec(i) for i in np.argsort(-np.asarray(lg))[:3]]}

    rows = [dict(answer(t, a), intermediate=mid) for t, a, mid in M.TWO_HOP]
    one = [answer(t, a) for t, a in M.ONE_HOP]
    for r in rows + one:
        _log(f"{r['text']!r} → {r['answer']!r}: P {r['p']:.3f}, rank {r['rank']}, top {r['top']}")

    # is Texas there? the one-hop graph's Texas features, looked up among the two-hop prompt's active features
    one_hop, la = M.SWAPS["texas_to_california"][0], M.SWAPS["texas_to_california"][2]
    two_hop = M.TWO_HOP[0][0]
    graphs = _graphs(M, params, cfg, tok, tcs, meta, [one_hop, la, two_hop])
    texas, _ = M.concept_features(graphs[one_hop][1], graphs[la][1], ex.specific_features, L)
    g2 = graphs[two_hop][0]
    act2: dict = {}
    for (layer, pos, f), a in zip(g2.feat.tolist(), g2.act.tolist(), strict=True):
        act2[(layer, f)] = max(act2.get((layer, f), 0.0), a)
    found = [{"layer": f["layer"], "index": f["index"], "act_one_hop": f["act"],
              "act_two_hop": act2.get((f["layer"], f["index"]), 0.0)} for f in texas[:20]]
    n_on = sum(1 for f in found if f["act_two_hop"] > 0)
    _log(f"Texas features (top {len(found)} of {len(texas)}) active on the two-hop prompt: {n_on}")
    (M.RUNS / out_name).write_text(json.dumps({"two_hop": rows, "one_hop": one, "texas": found,
                                               "n_texas": len(texas), "n_active": n_on}, indent=1))
    _log(f"wrote {out_name}")


if __name__ == "__main__":
    main()
