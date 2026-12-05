"""Module 52 long runs. Writes /course/runs/52-jepa/.

    containers/run.sh python modules/52-jepa/train.py --ijepa          # ~25 min: I-JEPA, probed as it trains
    containers/run.sh python modules/52-jepa/train.py --sweep          # ~10 min: learning rate for plain fine-tuning
    containers/run.sh python modules/52-jepa/train.py --llm            # ~1 h: plain vs LLM-JEPA fine-tuning, 2 seeds
    containers/run.sh python modules/52-jepa/train.py --decisions      # ~2 min: Qwen2.5-1.5B's answers as decisions

GPU jobs: wrap in `flock /tmp/learn-jax-gpu.lock` (one GPU job at a time).

--ijepa trains the small I-JEPA of the lesson for longer (batch 256) and fits a linear probe on its frozen target
encoder every 2,000 steps, next to two baselines: the same encoder untrained, and raw pixels. It keeps the final
probe's test logits for section 4 (calibration).

--sweep picks the learning rate the way the LLM-JEPA paper did, by plain fine-tuning's accuracy: 2 epochs on 7,000
NL-RX-SYNTH training examples, scored by exact match on the other 1,000 (the test set is not used).

--llm fine-tunes SmolLM2-135M on all 8,000 training examples for 4 epochs at that rate, plain (next-token loss) and
LLM-JEPA (λ = 1, one [PRED] token: the paper's best setting for Llama-3.2-1B), for seeds 0 and 1, and scores exact
match on the 2,000 test examples. It also measures the paper's representation claim on all 2,000 test pairs (see
linear_gap) and keeps the embeddings in emb-*.npz.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, str(Path(__file__).parent))
import models as M

from learnjax import sft


def log(path, row):
    print(json.dumps(row), flush=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------- I-JEPA
def run_ijepa(steps=12_000, batch=256, probe_every=2_000):
    out = M.RUNS / "ijepa"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.jsonl").unlink(missing_ok=True)
    d = M.load_fashion()
    probes = []

    def probe(enc, name, step):
        acc, logits = M.linear_probe(M.features(enc, d["x_train"]), d["y_train"], M.features(enc, d["x_test"]),
                                     d["y_test"])
        probes.append({"name": name, "step": step, "acc": acc})
        log(out / "metrics.jsonl", {"probe": name, "step": step, "acc": acc})
        return logits

    params0, _ = M.init_jepa(jax.random.key(0))
    probe(params0["enc"], "untrained encoder", 0)
    acc_px, _ = M.linear_probe(d["x_train"].reshape(-1, 784), d["y_train"], d["x_test"].reshape(-1, 784), d["y_test"])
    probes.append({"name": "raw pixels", "step": 0, "acc": acc_px})
    hist, logits, t0 = [], None, time.time()
    # train in chunks of probe_every steps, continuing the same schedule
    params, cfgv = M.init_jepa(jax.random.key(0))
    target = jax.tree.map(jnp.copy, params["enc"])
    step, opt = M.make_trainer(cfgv, steps)
    opt_state = opt.init(params)
    rng = np.random.default_rng(0)
    train_p = jnp.asarray(M.patchify(d["x_train"]))
    for i in range(steps):
        idx = jnp.asarray(rng.integers(0, len(train_p), batch))
        ctx, tgt = M.sample_masks(rng, batch)
        params, target, opt_state, loss = step(params, target, opt_state, train_p[idx], jnp.asarray(ctx),
                                               jnp.asarray(tgt), jnp.float32(i))
        if i % 200 == 0:
            hist.append({"step": i, "loss": float(loss)})
            log(out / "metrics.jsonl", {"step": i, "loss": float(loss), "min": round((time.time() - t0) / 60, 1)})
        if (i + 1) % probe_every == 0:
            logits = probe(target, "I-JEPA target encoder", i + 1)
    np.savez_compressed(out / "probe_logits.npz", logits=logits, labels=d["y_test"])
    (out / "results.json").write_text(json.dumps({"steps": steps, "batch": batch, "probes": probes, "loss": hist,
                                                  "minutes": round((time.time() - t0) / 60, 1)}, indent=1))


# ---------------------------------------------------------------- LLM-JEPA
def finetune(train, cfg, params, lr, epochs, seed, use_jepa, lam=1.0, batch=16, log_path=None):
    """Full fine-tuning, float32 master weights, bf16 compute (as learnjax.sft.Trainer)."""
    steps = epochs * (len(train["tf"]) // batch)
    opt, _ = sft.make_optimizer(lr, steps, warmup=max(steps // 20, 1))
    master = jax.tree.map(lambda a: a.astype(jnp.float32), params)
    st = opt.init(master)

    @jax.jit
    def one(master, st, b):
        def loss(m):
            return M.lm_jepa_loss(jax.tree.map(lambda a: a.astype(jnp.bfloat16), m), b, cfg, lam, use_jepa)
        (_, (lm, jl)), g = jax.value_and_grad(loss, has_aux=True)(master)
        u, st = opt.update(g, st, master)
        return optax.apply_updates(master, u), st, lm, jl

    rng = np.random.default_rng(seed)
    t0, s = time.time(), 0
    for ep in range(epochs):
        perm = rng.permutation(len(train["tf"]))
        for k in range(len(perm) // batch):
            j = perm[k * batch:(k + 1) * batch]
            b = {key: jnp.asarray(v[j]) for key, v in train.items()}
            master, st, lm, jl = one(master, st, b)
            if s % 100 == 0 and log_path:
                log(log_path, {"step": s, "epoch": ep, "lm": float(lm), "jepa": float(jl),
                               "min": round((time.time() - t0) / 60, 2)})
            s += 1
    return jax.tree.map(lambda a: a.astype(jnp.bfloat16), master), round((time.time() - t0) / 60, 1)


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def linear_gap(params, cfg, d, idx, save=None):
    """The paper's representation claim, measured on the text- and code-view embeddings of the test pairs `idx`.

    matched_cos: mean cosine of each text view with its own code view. shuffled_cos: the same with another pair's
    code view; if this is as high as matched_cos, the embeddings have collapsed towards one vector rather than
    lined up pair by pair. heldout_residual: fit code ≈ text · W by least squares on all but the last 500 pairs
    (more pairs than dimensions, so the fit is not exact by construction) and report ‖error‖ / ‖target‖ on those
    500. sv_rel: top singular values of (text − code), divided by the embeddings' mean norm."""
    et, ec = M.view_embeddings(params, cfg, d, idx)
    if save is not None:
        np.savez_compressed(save, text=et.astype(np.float16), code=ec.astype(np.float16))
    unit = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    ut, uc = unit(et), unit(ec)
    a = (et - et.mean(0)) / et.std(0).clip(1e-6)
    b = (ec - ec.mean(0)) / ec.std(0).clip(1e-6)
    w, *_ = np.linalg.lstsq(a[:-500], b[:-500], rcond=None)
    resid = float(np.linalg.norm(a[-500:] @ w - b[-500:]) / np.linalg.norm(b[-500:]))
    scale = float(np.linalg.norm(np.concatenate([et, ec]), axis=1).mean())
    sv = np.linalg.svd(et - ec, compute_uv=False) / scale
    return {**M.view_stats(et, ec), "matched_cos": float((ut * uc).sum(1).mean()),
            "shuffled_cos": float((ut * np.roll(uc, 1, 0)).sum(1).mean()),
            "heldout_residual": resid, "sv_rel": [float(x) for x in sv[:20]], "norm": scale}


def run_llm(sweep: bool, lrs=(2e-5, 5e-5, 1e-4, 2e-4), seeds=(0, 1), epochs=4):
    out = M.RUNS / "llm"
    out.mkdir(parents=True, exist_ok=True)
    params, cfg, tok, pred_ids = M.load_lm()
    rows = M.nlrx_split("synth")
    full = M.encode_split(tok, rows["train"], pred_ids)
    if sweep:
        perm = np.random.default_rng(123).permutation(len(rows["train"]))
        tr, va = perm[:7000], perm[7000:]
        res = []
        for lr in lrs:
            p, mins = finetune(subset(full, tr), cfg, params, lr, 2, 0, False, log_path=out / "sweep.jsonl")
            em = M.exact_match(M.greedy_regexes(p, cfg, tok, [rows["train"][i] for i in va]),
                               [rows["train"][i] for i in va])
            res.append({"lr": lr, "val_exact_match": em, "minutes": mins})
            log(out / "sweep.jsonl", res[-1])
        best = max(res, key=lambda r: r["val_exact_match"])
        (out / "sweep.json").write_text(json.dumps({"runs": res, "best_lr": best["lr"]}, indent=1))
        return
    sw = M.read_json(out / "sweep.json")
    lr = sw["best_lr"] if sw else 5e-5
    test = rows["test"]
    probe_idx = np.arange(len(test))
    test_d = M.encode_split(tok, test, pred_ids)
    results = {"lr": lr, "epochs": epochs, "lambda": 1.0, "k_pred": 1, "runs": []}
    base = linear_gap(params, cfg, test_d, probe_idx, out / "emb-before.npz")
    results["before"] = base
    for seed in seeds:
        for arm in ("plain", "llm-jepa"):
            p, mins = finetune(full, cfg, params, lr, epochs, seed, arm == "llm-jepa",
                               log_path=out / f"{arm}-s{seed}.jsonl")
            preds = M.greedy_regexes(p, cfg, tok, test)
            em = M.exact_match(preds, test)
            row = {"arm": arm, "seed": seed, "test_exact_match": em, "minutes": mins,
                   "examples": [[test[i][1]["content"], test[i][2]["content"], preds[i]] for i in range(8)],
                   **linear_gap(p, cfg, test_d, probe_idx, out / f"emb-{arm}-s{seed}.npz")}
            results["runs"].append(row)
            log(out / "progress.jsonl", {k: v for k, v in row.items() if k not in ("examples", "sv_rel")})
            (out / "results.json").write_text(json.dumps(results, indent=1))


def run_decisions(n_items=1200, batch=32):
    """Section 5's decision model built from a language model: Qwen2.5-1.5B-Instruct answers ARC-Easy questions
    as typed questions, and we keep the logits of the allowed answers only (no generation).
      choice: the question and its lettered options; the logits of the letters A-E at the first answer token.
      noul:   "Is this proposed answer correct?" for the right option and one wrong one per question; the logits
              of "Yes" and "No". Rows come in pairs per question: the right option, then a wrong one.
    Writes runs/52-jepa/decisions/arc.npz."""
    import random

    from learnjax import llama
    items = json.loads((Path("/cache/learnjax/arc_easy/test.json")).read_text())[:n_items]
    params, cfg, tok = llama.load("Qwen/Qwen2.5-1.5B-Instruct")
    system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."

    def chat(q):
        return tok.encode(f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n"
                          "<|im_start|>assistant\n").ids

    letters = "ABCDE"
    ids_letters = [tok.encode(c).ids[0] for c in letters]
    ids_yn = [tok.encode("No").ids[0], tok.encode("Yes").ids[0]]
    rng = random.Random(52)
    choice_p, noul_p, noul_y, ans, nch = [], [], [], [], []
    for it in items:
        k = len(it["choices"])
        a = it["labels"].index(it["answer"])
        opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(it["choices"]))
        choice_p.append(chat(f"{it['question']}\n{opts}\nAnswer with the letter only."))
        ans.append(a)
        nch.append(k)
        wrong = rng.choice([i for i in range(k) if i != a])
        for i in (a, wrong):
            noul_p.append(chat(f"Question: {it['question']}\nProposed answer: {it['choices'][i]}\n"
                               "Is the proposed answer correct? Answer Yes or No."))
            noul_y.append(int(i == a))

    @jax.jit
    def last(p, t, m, ids):
        h, _ = llama.trunk(p, t, cfg, mask=m)
        x = llama.rms_norm(h[:, -1], p["final_norm"], cfg.norm_eps)
        # only the allowed answers' rows of the (tied) read-out, in float32: bf16 logits near 27 are 0.125 apart,
        # so two answers would often tie
        return x.astype(jnp.float32) @ p["embed"][ids].astype(jnp.float32).T

    def logits_for(prompts, ids):
        ids = jnp.asarray(ids)
        out = np.zeros((len(prompts), len(ids)), np.float32)
        T = 64 * int(np.ceil(max(map(len, prompts)) / 64))
        for s in range(0, len(prompts), batch):
            chunk = prompts[s:s + batch]
            t = np.zeros((batch, T), np.int32)
            m = np.zeros((batch, T), bool)
            for r, x in enumerate(chunk):
                t[r, T - len(x):], m[r, T - len(x):] = x, True
            m[len(chunk):, -1] = True
            lg = np.asarray(last(params, jnp.asarray(t), jnp.asarray(m), ids))
            out[s:s + len(chunk)] = lg[:len(chunk)]
        return out

    t0 = time.time()
    out = M.RUNS / "decisions"
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "arc.npz", choice_logits=logits_for(choice_p, ids_letters), answer=np.array(ans),
             n_choices=np.array(nch), noul_logits=logits_for(noul_p, ids_yn), noul_y=np.array(noul_y))
    print(f"decisions: {len(choice_p)} choice and {len(noul_p)} yes/no questions in {time.time() - t0:.0f} s",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ijepa", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--decisions", action="store_true", help="section 5: an LLM's answers as typed decisions")
    ap.add_argument("--smoke", action="store_true", help="tiny settings, to check everything runs")
    a = ap.parse_args()
    if a.ijepa:
        run_ijepa(*((60, 64, 30) if a.smoke else ()))
    if a.sweep:
        run_llm(True, *(((1e-4,), (0,), 1) if a.smoke else ()))
    if a.llm:
        run_llm(False, *(((1e-4,), (0,), 1) if a.smoke else ()))
    if a.decisions:
        run_decisions(*((64,) if a.smoke else ()))
