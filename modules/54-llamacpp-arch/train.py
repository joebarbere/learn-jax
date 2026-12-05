"""Train module 54's speedgpt on the detective corpus (the model the lesson ports to llama.cpp).

    containers/run.sh python modules/54-llamacpp-arch/train.py          # 6,000 steps, ~6 min on the RX 7600 XT
    containers/run.sh python modules/54-llamacpp-arch/train.py --steps 100   # a smoke run

GPU jobs: wrap in `flock /tmp/learn-jax-gpu.lock`.
Same data, tokenizer, batch (32 × 256) and optimizer as Module 16's GPT. bf16 compute, f32 master weights.
Writes runs/54-llamacpp-arch/: params.npz, config.json, metrics.jsonl, refs.npz (probe tokens with their float32
logits and per-layer intermediates: the reference every llama.cpp run is checked against).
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
import optax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import models as M

N_PROBE = 64           # probe length: the tokens every llama.cpp run is fed


def probe_tokens(val, n=N_PROBE):
    """A fixed stretch of held-out text, starting with the <|doc|> token (id 0) as llama.cpp's BOS."""
    start = int(np.flatnonzero(val == 0)[3]) if (val == 0).sum() > 3 else 1000
    return np.concatenate([[0], val[start + 1: start + n]]).astype(np.int32)


def write_refs(params, cfg, val, out: Path):
    """The reference on the CPU in float32, so it doesn't depend on a GPU's matmul precision."""
    toks = probe_tokens(val)
    cpu = jax.devices("cpu")[0]
    params = jax.device_put(params, cpu)
    with jax.default_device(cpu):
        logits, taps = jax.jit(lambda p, t: M.forward(p, t, cfg, taps=True))(params, jnp.asarray(toks)[None])
    np.savez(out / "refs.npz", tokens=toks, logits=np.asarray(logits[0]),
             **{k: np.asarray(v[0], np.float32) for k, v in taps.items()})
    toks.astype("<i4").tofile(out / "probe.i32")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--out", type=Path, default=M.RUNS)
    a = ap.parse_args(argv)

    from learnjax.data import detective_corpus
    jax.config.update("jax_compilation_cache_dir", "/cache/jaxcache")
    corpus = detective_corpus()
    cfg = M.CONFIG
    params = M.init(jax.random.key(0), cfg)
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, min(200, a.steps // 4), a.steps, a.lr * 0.1)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b1=0.9, b2=0.95, weight_decay=0.1))
    st = opt.init(params)
    train = jnp.asarray(corpus["train"].astype(np.int32))
    T = cfg["seq_len"]

    @partial(jax.jit, donate_argnums=(0, 1))
    def chunk(params, st, key):
        def step(carry, k):
            p, s = carry
            starts = jax.random.randint(k, (a.batch,), 0, train.shape[0] - T - 1)
            toks = jax.vmap(lambda i: jax.lax.dynamic_slice(train, (i,), (T + 1,)))(starts)
            v, g = jax.value_and_grad(lambda q: M.loss_fn(jax.tree.map(lambda x: x.astype(jnp.bfloat16), q), toks, cfg))(p)
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), v
        (params, st), losses = jax.lax.scan(step, (params, st), jax.random.split(key, a.chunk))
        return params, st, losses

    rng = np.random.default_rng(1234)
    val = corpus["val"]
    vb = [jnp.asarray(np.stack([val[s:s + T + 1] for s in rng.integers(0, len(val) - T - 1, a.batch)]).astype(np.int32))
          for _ in range(8)]
    evaluate = jax.jit(lambda p, t: M.loss_fn(p, t, cfg))
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"{M.count_params(params) / 1e6:.1f}M params | {a.steps} steps x {a.batch} x {T}", flush=True)
    key, t0 = jax.random.key(1), time.perf_counter()
    with open(a.out / "metrics.jsonl", "w") as log:
        for step in range(a.chunk, a.steps + 1, a.chunk):
            key, sub = jax.random.split(key)
            params, st, losses = chunk(params, st, sub)
            if step % 500 == 0 or step == a.steps:
                row = {"step": step, "loss": float(np.mean(losses)),
                       "val": float(np.mean([evaluate(params, b) for b in vb])),
                       "elapsed_s": round(time.perf_counter() - t0, 1)}
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row), flush=True)
    M.save(params, a.out, cfg, {"steps": a.steps, "lr": a.lr, "batch": a.batch,
                                "train_s": round(time.perf_counter() - t0, 1)})
    write_refs(params, cfg, val, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
