"""Train module 55's tiny Qwen4 and its ablations on the detective corpus.

    containers/run.sh python modules/55-qwen4-anatomy/train.py                 # all variants, ~1 hour
    containers/run.sh python modules/55-qwen4-anatomy/train.py --only full     # one
    containers/run.sh python modules/55-qwen4-anatomy/train.py --steps 50      # smoke

GPU jobs: wrap in `flock /tmp/learn-jax-gpu.lock`.
Variants (models.variant): full (every part) · no-hc (one residual stream) · no-engram · dense (every layer full
attention, no Gated DeltaNet). Same data, batch (32 × 256), steps and seed for all. Writes
runs/55-qwen4-anatomy/<variant>/: params.npz, config.json, metrics.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import models as M

VARIANTS = {
    "full": {},
    "no-hc": {"hc": False},
    "no-engram": {"engram": False},
    "dense": {"gdn": False},
}


def rows_for(data, cfg):
    return M.engram_rows(data, cfg["engram_heads"], cfg["engram_rows"], eos=0).astype(np.int32)


def run(name, steps, lr, batch, chunk, out_root, corpus, compile_only=False):
    cfg = M.variant(**VARIANTS[name])
    out = out_root / name
    T = cfg["seq_len"]
    train = jnp.asarray(corpus["train"].astype(np.int32))
    rows_train = jnp.asarray(rows_for(corpus["train"], cfg))
    val = corpus["val"].astype(np.int32)
    rows_val = rows_for(val, cfg)
    rng = np.random.default_rng(1234)
    vstarts = rng.integers(0, len(val) - T - 1, (8, batch))
    vb = [(jnp.asarray(np.stack([val[s:s + T + 1] for s in row])), jnp.asarray(np.stack([rows_val[s:s + T + 1] for s in row])))
          for row in vstarts]

    params = M.init(jax.random.key(0), cfg)
    opt = M.make_optimizer(lr, steps)
    st = opt.init(params)

    def bf16(p):
        return jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a.ndim >= 2 and a.shape[0] < 100_000 else a, p)

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_chunk(params, st, key):
        def step(carry, k):
            p, s = carry
            tok, rws = M.windows(train, rows_train, k, batch, T)
            (loss, ce), g = jax.value_and_grad(lambda q: M.loss_fn(bf16(q), tok, rws, cfg), has_aux=True)(p)
            u, s = opt.update(g, s, p)
            return (jax.tree.map(lambda a, b: a + b, p, u), s), (loss, ce)
        (params, st), (losses, ces) = jax.lax.scan(step, (params, st), jax.random.split(key, chunk))
        return params, st, losses, ces

    if compile_only:   # check the compiled program without running it (see --compile-only)
        train_chunk.lower(params, st, jax.random.key(1)).compile()
        print(f"compiled {name}", flush=True)
        return
    evaluate = jax.jit(lambda p, t, r: M.loss_fn(p, t, r, cfg)[1])
    out.mkdir(parents=True, exist_ok=True)
    print(f"== {name}: {M.count_params(params) / 1e6:.1f}M params ({M.active_params(cfg) / 1e6:.2f}M active)", flush=True)
    key, t0 = jax.random.key(1), time.perf_counter()
    with open(out / "metrics.jsonl", "w") as log:
        for step in range(chunk, steps + 1, chunk):
            key, sub = jax.random.split(key)
            params, st, losses, ces = train_chunk(params, st, sub)
            if step % 250 == 0 or step == steps:
                row = {"step": step, "loss": float(np.mean(losses)), "ce": float(np.mean(ces)),
                       "val": float(np.mean([evaluate(params, t, r) for t, r in vb])),
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row), flush=True)
    M.save(params, cfg, out, {"steps": steps, "lr": lr, "batch": batch, "train_s": round(time.perf_counter() - t0, 1),
                              "params": M.count_params(params), "active": M.active_params(cfg)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--compile-only", action="store_true", help="compile the training step for this GPU, run nothing")
    ap.add_argument("--out", type=Path, default=M.RUNS)
    a = ap.parse_args()
    from learnjax.data import detective_corpus
    jax.config.update("jax_compilation_cache_dir", "/cache/jaxcache")
    corpus = detective_corpus()
    for name in VARIANTS:
        if a.only and name not in a.only:
            continue
        run(name, a.steps, a.lr, a.batch, a.chunk, a.out, corpus, a.compile_only)


if __name__ == "__main__":
    main()
