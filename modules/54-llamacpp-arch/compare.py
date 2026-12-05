"""Compare every llama.cpp run of speedgpt with the JAX reference (the last step of run_port.sh).

    JAX_PLATFORMS=cpu containers/run.sh python modules/54-llamacpp-arch/compare.py

Reads runs/54-llamacpp-arch/refs.npz (JAX: probe tokens, float32 logits, per-layer intermediates) and
llama/*.f32 (dump-logits outputs, with taps-*/ tensor dumps), and writes results.json: compare_logits for every
run, the first diverging intermediate of the planted-bug file, the per-tensor errors of the precise run, the
benchmark and the sample. Uses your exercises' compare_logits / first_divergence (solutions with LEARNJAX_SOLUTIONS=1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from learnjax.course import load_exercises

RUN = HERE.parents[1] / "runs" / "54-llamacpp-arch"


def tap_order(n_layers):
    names = []
    for i in range(n_layers):
        names += [f"attn_norm-{i}", f"Qcur_rope-{i}", f"Vcur_ve-{i}", f"ffn_out-{i}", f"l_out-{i}"]
    return names + ["result_norm", "result_output"]


def read_taps(d: Path) -> dict:
    """The tensors dump-logits saved (learnjax.gguf.read_dump, shared with Module 55)."""
    from learnjax.gguf import read_dump
    return read_dump(d)


def rel_err(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(b - a) / np.linalg.norm(a))


def main():
    ex = load_exercises(HERE)
    ref = np.load(RUN / "refs.npz")
    L = ref["logits"]
    cfg = json.loads((RUN / "config.json").read_text())["model"]
    res = {"probe_tokens": len(ref["tokens"]), "runs": {}}
    for f in sorted((RUN / "llama").glob("*.f32")):
        got = np.fromfile(f, np.float32).reshape(L.shape)
        res["runs"][f.stem] = ex.compare_logits(L, got)
    order = tap_order(cfg["n_layers"])
    refs = {k: ref[k] for k in order}
    for name in ("cpu-f32-precise", "cpu-bug"):
        d = RUN / "llama" / f"taps-{name}"
        if d.exists():
            taps = read_taps(d)
            res[f"taps_{name}"] = {k: rel_err(refs[k], taps[k]) for k in order if k in taps}
            res[f"first_divergence_{name}"] = ex.first_divergence(refs, taps, order)
    if (RUN / "bench.jsonl").exists():
        res["bench"] = [{k: r[k] for k in ("backend", "quant", "n_prompt", "n_gen", "avg_ts", "stddev_ts", "model_size")}
                        for r in map(json.loads, (RUN / "bench.jsonl").read_text().splitlines()) if r]
    for name in ("sample", "stock"):
        p = RUN / f"{name}.txt"
        res[name] = p.read_text() if p.exists() else None
    sizes = {p.stem: p.stat().st_size for p in (RUN / "gguf").glob("*.gguf")}
    res["gguf_bytes"] = sizes
    (RUN / "results.json").write_text(json.dumps(res, indent=1))
    for k, v in res["runs"].items():
        print(f"{k:24s} max|Δ| {v['max_abs']:.2e}  top-1 {v['top1_agree']:.3f}  KL {v['kl']:.2e}")
    print("first divergence (bug):", res.get("first_divergence_cpu-bug"))


if __name__ == "__main__":
    main()
