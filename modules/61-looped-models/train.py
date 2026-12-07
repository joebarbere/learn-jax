"""Module 61's GPU runs. Each stage writes under runs/61-looped-models/ and skips work already saved.

    flock /tmp/learn-jax-gpu.lock containers/run.sh python modules/61-looped-models/train.py [--stages tiny,sweep,adapter]

tiny     the root-finding task (~6 min): three small transformers trained on forests of depth 1–8 — 'deep' (8
         distinct blocks), 'loop-fixed' (one block run 8 times) and 'loop-random' (one block run 4–12 times, a
         different number each batch) — then tested at every number of steps on forests up to depth 28.
         Writes tiny/{kind}.npz (parameters), tiny/results.json.
sweep    looping Qwen2.5-1.5B-Instruct's layers (~10 min): every single layer repeated once, every 4-layer block
         (start 0, 2, …, 24) and 8-layer block repeated once, the best and a typical 4-layer block at 2–6 passes, and
         extra passes damped to 0.25–0.75. Each measured for KL from the original model, WikiText perplexity and
         ARC-Easy accuracy. Writes sweep.jsonl.
adapter  a trained cross-pass mixer (~15 min): the 4-layer block the sweep found least harmful, run twice, the two
         results mixed by d + 2·16·d trained parameters (Titus's "cross-pass mixer", simplified), 800 steps of
         next-token loss on WikiText-103 train. And the control: the same parameters at the same place with no
         second pass. Writes adapter.json.

Needs ~10 GB of GPU memory: stop the Qwen4 server first (make qwen4-down) and start it again after.
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).resolve().parent))
import models as M

RUNS = M.RUNS
TINY_TS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]
TINY_DEPTHS = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28]


def log(*a):
    print(*a, flush=True)


def save_tree(path: Path, tree):
    flat, _ = jax.tree_util.tree_flatten_with_path(tree)
    np.savez(path, **{jax.tree_util.keystr(k): np.asarray(v) for k, v in flat})


def load_tree(path: Path, like):
    z = np.load(path)
    flat, treedef = jax.tree_util.tree_flatten_with_path(like)
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(z[jax.tree_util.keystr(k)]) for k, _ in flat])


# ------------------------------------------------------------------------------------------------------ tiny
def run_tiny():
    out = RUNS / "tiny"
    out.mkdir(parents=True, exist_ok=True)
    res = M.read_json(out / "results.json") or {}
    for kind in ("loop-random", "loop-fixed", "deep"):
        if kind in res:
            continue
        t0 = time.time()
        p, curve = M.train_tiny(kind, log=log)
        train_s = time.time() - t0
        save_tree(out / f"{kind}.npz", p)
        looped = kind != "deep"
        Ts = TINY_TS if looped else [1, 2, 4, 6, 8]
        acc = M.tiny_eval(p, looped, Ts, TINY_DEPTHS)
        n_params = int(sum(x.size for x in jax.tree.leaves(p)))
        res[kind] = {"Ts": Ts, "depths": TINY_DEPTHS, "acc": acc.round(4).tolist(), "curve": curve,
                     "train_s": round(train_s, 1), "params": n_params}
        log(f"{kind}: {n_params:,} params, {train_s:.0f} s; at T=8: " +
            " ".join(f"d{d}={a:.2f}" for d, a in zip(TINY_DEPTHS, acc[Ts.index(8)])))
        (out / "results.json").write_text(json.dumps(res))


# ----------------------------------------------------------------------------------------------------- sweep
def qwen():
    from learnjax import llama
    params, cfg, tok = llama.load(M.m58().QWEN)
    return params, cfg, tok


def run_sweep():
    path = RUNS / "sweep.jsonl"
    done = {r["name"] for r in M.read_jsonl(path)}
    params, cfg, tok = qwen()
    L = cfg.n_layers
    meas = M.Measure(params, cfg, tok)
    loop_fn = functools.partial(M.looped_logits, cfg=cfg)

    def rec(name, start, stop, passes, alpha=1.0, group=""):
        if name in done:
            return
        t0 = time.time()
        m = meas(params) if passes == 1 else meas((params, *M.loop_spec(L, start, stop, passes, alpha)), fn=loop_fn)
        r = {"name": name, "group": group, "start": start, "stop": stop, "passes": passes, "alpha": alpha,
             "layers": L + (passes - 1) * (stop - start), **m}
        r["s"] = round(time.time() - t0, 1)
        with path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        done.add(name)
        log(f"{name:>22}: KL {r['kl']:.3f}  ppl {r['ppl']:.2f}  top-1 same {r['same_top']:.3f}  ARC {r['arc']:.3f}")

    rec("original", 0, 0, 1, group="original")
    for s in range(L):
        rec(f"one {s}", s, s + 1, 2, group="width 1")
    for s in range(0, L - 3, 2):
        rec(f"block {s}-{s + 4}", s, s + 4, 2, group="width 4")
    for s in range(0, L - 7, 4):
        rec(f"block8 {s}-{s + 8}", s, s + 8, 2, group="width 8")
    rows = [r for r in M.read_jsonl(path) if r["group"] == "width 4"]
    best = min(rows, key=lambda r: r["kl"])
    mid = min(rows, key=lambda r: abs(r["start"] - (L // 2 - 2)))      # the middle block, whatever its KL
    for r in {best["name"]: best, mid["name"]: mid}.values():
        for n in (3, 4, 6):
            rec(f"{r['name']} x{n}", r["start"], r["stop"], n, group="passes")
        for a in (0.25, 0.5, 0.75):
            rec(f"{r['name']} x2 a{a}", r["start"], r["stop"], 2, a, group="alpha")


# --------------------------------------------------------------------------------------------------- adapter
def run_adapter(steps: int = 800, batch: int = 4, lr: float = 1e-3):
    path = RUNS / "adapter.json"
    res = M.read_json(path) or {}
    rows = [r for r in M.read_jsonl(RUNS / "sweep.jsonl") if r["group"] == "width 4"]
    if not rows:
        raise SystemExit("run the sweep stage first")
    best = min(rows, key=lambda r: r["kl"])
    a, b = best["start"], best["stop"]
    params, cfg, tok = qwen()
    meas = M.Measure(params, cfg, tok)
    res.setdefault("block", [a, b])
    res.setdefault("original", meas.base)
    if "plain loop" not in res:
        res["plain loop"] = meas((params, *M.loop_spec(cfg.n_layers, a, b, 2)),
                                 fn=functools.partial(M.looped_logits, cfg=cfg))
    train = M.wiki_tokens(tok, "train", n_seq=steps * batch // 2, seq=256)   # each chunk seen twice
    log(f"block {a}-{b}; {len(train)} training chunks of 256 tokens")
    for mode in ("loop", "control"):
        if mode in res:
            continue

        def fn(pm, t, m, last=False, mode=mode):
            return M.adapter_trunk(pm[0], pm[1], t, cfg, a, b, mode, m, last)

        def loss(mixer, t):
            lg = fn((params, mixer), t, None, False)
            return optax.softmax_cross_entropy_with_integer_labels(lg[:, :-1], t[:, 1:]).mean()

        mixer = M.init_mixer(jax.random.key(0), cfg.d_model)
        opt = optax.adamw(optax.warmup_cosine_decay_schedule(0, lr, 40, steps, lr / 10), weight_decay=0.0)
        st = opt.init(mixer)

        @jax.jit
        def step(mixer, st, t, opt=opt):
            lv, g = jax.value_and_grad(loss)(mixer, t)
            u, st = opt.update(g, st, mixer)
            return optax.apply_updates(mixer, u), st, lv

        rng = np.random.default_rng(0)
        order = np.concatenate([rng.permutation(len(train)), rng.permutation(len(train))])
        curve, t0 = [], time.time()
        for i in range(steps):
            t = jnp.asarray(train[order[i * batch:(i + 1) * batch]])
            mixer, st, lv = step(mixer, st, t)
            if i % 20 == 0 or i == steps - 1:
                curve.append((i, float(lv)))
                if i % 100 == 0:
                    log(f"  {mode} step {i}: loss {float(lv):.4f}")
        r = meas((params, mixer), fn=fn)
        r.update(curve=curve, train_s=round(time.time() - t0, 1),
                 gate_mean=float(jnp.mean(mixer["gate"])), gate_absmax=float(jnp.max(jnp.abs(mixer["gate"]))),
                 lowrank_norm=float(jnp.linalg.norm(mixer["U"] @ mixer["V"])),
                 n_params=int(sum(x.size for x in jax.tree.leaves(mixer))))
        res[mode] = r
        log(f"{mode}: {r}")
        path.write_text(json.dumps(res))
    path.write_text(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="tiny,sweep,adapter")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    for s in args.stages.split(","):
        {"tiny": run_tiny, "sweep": run_sweep, "adapter": run_adapter}[s]()
