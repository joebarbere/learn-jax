import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="57 · Unsloth: fine-tuning and quantizing, measured")


@app.cell
def _():
    import marimo as mo
    import json
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj
    from learnjax import gguf

    ex = lj.load_exercises(mo.notebook_dir())
    RUNS = Path(mo.notebook_dir()).parents[1] / "runs" / "57-unsloth"
    return Path, RUNS, ex, gguf, json, lj, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # 57 · Unsloth: fine-tuning and quantizing, measured

    **Take first:** Module 20 (LoRA in JAX, and its PyTorch + PEFT side-by-side), Module 27 (QLoRA on Qwen3.5-9B,
    quantization and imatrix), Modules 55–56 (Qwen4, whose GGUF files Unsloth made).

    **Goal:** Unsloth is two things people use every day: a library that makes fine-tuning in PyTorch faster (its
    own kernels for the hot parts of a transformer, and its own gradient checkpointing), and a source of
    quantized models (the "UD" files Module 56 ran). This module measures both on this card: the same fine-tunes
    as Modules 20 and 27 with plain PEFT and with Unsloth, side by side in one image, and the same Qwen4 file read
    tensor by tensor to see what "dynamic" quantization chose.

    **You will:** build Unsloth's ROCm stack in a container without installing ROCm on the host · time Module 20's
    LoRA and Module 27's 9B QLoRA with PEFT and with Unsloth · compare their memory with a back-of-envelope
    estimate (Unsloth is not always the leaner one) · read which precision Unsloth gave each part of Qwen4, and why · see what Unsloth Studio adds,
    and what it turns on by default.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    **LoRA** (Hu et al., **2021**) made fine-tuning a small set of added weights, and **QLoRA** (Dettmers et al.,
    **2023**) made the frozen base 4-bit, so a 7–9B model fits a consumer GPU (Module 27). Daniel and Michael Han
    started **Unsloth** in late **2023** by rewriting the slow parts of that loop by hand: RoPE, RMSNorm, the
    cross-entropy over a large vocabulary, and the LoRA backward pass, as Triton kernels, plus gradient
    checkpointing that offloads activations to system RAM. From **2024** they also published quantized models
    whose precision varies by layer ("Dynamic" quants; version 2.0 in **2025**) and, in **2026**, Unsloth Studio, a local
    app for chatting with, fine-tuning and exporting models. AMD support arrived through ROCm builds of PyTorch,
    Triton and bitsandbytes.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · The stack, in a container

    Unsloth's installer (which this machine also ran on the host, for the Studio app) pulls PyTorch, Triton and
    the ROCm runtime from AMD's wheel index for this GPU family (gfx110X), as ordinary pip packages:
    `rocm-sdk-core` and `rocm-sdk-libraries-gfx110X-all` *are* ROCm, so nothing is installed system-wide.
    `containers/Containerfile.unsloth` reproduces that exact set (`requirements-unsloth.txt`, 250 packages frozen
    from the working host install): torch 2.11 on ROCm 7.13, unsloth 2026.12.3, transformers 5.5.4, peft 0.18.1,
    and a bitsandbytes pre-release with ROCm kernels. Two things it leaves out: Studio's own plugins, and a
    Triton-only flash-attention build that Unsloth doesn't use for language models (attention stays on PyTorch's
    `scaled_dot_product_attention`).

    Module 20's PyTorch notebook ran in a different image (torch 2.14, ROCm 10.1). To compare libraries and not
    builds, everything below runs plain PEFT *and* Unsloth in this one image.
    """)
    return


@app.cell
def _(RUNS, json, mo):
    def _load(name):
        p = RUNS / name
        return json.loads(p.read_text()) if p.exists() else None

    lora = {k: _load(f"lora-{k}.json") for k in ("peft", "unsloth")}
    qlora = {k: _load(f"qlora-{k}.json") for k in ("peft", "unsloth")}
    have = all(lora.values())
    mo.stop(not have, mo.callout(mo.md(
        "**Run the benchmarks first:** `modules/57-unsloth/run_all.sh` (about 40 minutes: builds nothing, downloads "
        "Qwen3.5-9B if needed). The exercises work without it."), kind="warn"))
    return lora, qlora


@app.cell
def _(lora, mo, np, plt):
    _p, _u = lora["peft"], lora["unsloth"]
    _fig, _ax = plt.subplots(figsize=(6, 2.6))
    _ax.semilogy(_p["losses"], label="PEFT", lw=1)
    _ax.semilogy(_u["losses"], label="Unsloth", lw=1)
    _ax.set_xlabel("step"); _ax.set_ylabel("training loss"); _ax.legend(fontsize=8); _ax.grid(alpha=0.3)
    mo.vstack([mo.md(f"""
    ## 2 · Module 20's fine-tune, three ways

    SmolLM2-360M-Instruct, the shipping-order-to-JSON task, LoRA rank 8 on `q_proj` and `v_proj`, batch 16,
    120 steps, the same data order:

    | | your JAX LoRA (Module 20) | PEFT | Unsloth |
    |---|---|---|---|
    | time per step | ~180 ms | **{_p['step_ms_median']:.0f} ms** | **{_u['step_ms_median']:.0f} ms** |
    | peak GPU memory | — | {_p['peak_gib']:.2f} GiB | {_u['peak_gib']:.2f} GiB |
    | first step (compiling kernels) | — | {_p['first_step_s']:.1f} s | {_u['first_step_s']:.1f} s |
    | exact match, test (before → after) | 0% → 100% | {_p['em_before']['test']:.0%} → **{_p['em_after']['test']:.0%}** | {_u['em_before']['test']:.0%} → **{_u['em_after']['test']:.0%}** |
    | exact match, held-out phrasings | → 100% | → {_p['em_after']['heldout']:.0%} | → {_u['em_after']['heldout']:.0%} |

    Unsloth is **{_p['step_ms_median'] / _u['step_ms_median']:.2f}×** PEFT's speed here, and both learn the task.
    """), _fig])
    return


@app.cell
def _(mo):
    mo.md(r"""
    At 360M parameters there isn't much for Unsloth's kernels to win: the step is short, and a good part of it is
    fixed overhead. Its claimed speedups (2× and more) are for the regime Module 27 trained in: a 7–9B model,
    4-bit, with gradient checkpointing, where the time goes into re-running the forward pass, dequantizing weights
    and the cross-entropy over a 248,000-token vocabulary.
    """)
    return


@app.cell
def _(mo, plt, qlora):
    mo.stop(not all(qlora.values()), mo.md("*(the QLoRA comparison hasn't run: `run_all.sh`)*"))
    _p, _u = qlora["peft"], qlora["unsloth"]
    _fig, _ax = plt.subplots(figsize=(6, 2.6))
    _ax.plot(_p["losses"], label="PEFT + bitsandbytes", lw=1)
    _ax.plot(_u["losses"], label="Unsloth", lw=1)
    _ax.set_xlabel("step"); _ax.set_ylabel("training loss"); _ax.legend(fontsize=8); _ax.grid(alpha=0.3)
    mo.vstack([mo.md(f"""
    ## 3 · Module 27's QLoRA on a 9B model

    Qwen3.5-9B in 4-bit NF4, LoRA rank 16 on every linear layer ({len(_p['targets'])} kinds:
    {', '.join(f'`{t}`' for t in _p['targets'])}), English → regex, 16 examples per step, gradient checkpointing, the
    same 40 steps of data in the same order:

    | | PEFT + bitsandbytes | Unsloth |
    |---|---|---|
    | seconds per step | **{_p['step_s_median']:.2f}** | **{_u['step_s_median']:.2f}** |
    | peak GPU memory | {_p['peak_gib']:.1f} GiB | {_u['peak_gib']:.1f} GiB |
    | trainable LoRA weights | {_p['trainable'] / 1e6:.1f} M | {_u['trainable'] / 1e6:.1f} M |
    | loading the model | {_p['load_s']:.0f} s | {_u['load_s']:.0f} s |

    Unsloth: **{_p['step_s_median'] / _u['step_s_median']:.2f}×** the speed, at **{_u['peak_gib'] / _p['peak_gib']:.0%}**
    of PEFT's peak memory: faster, but here not smaller. (Module 27 measured PEFT at 5.75–6.1 s per step in the course's other PyTorch image, with a
    bitsandbytes library compiled for this card; the numbers here are both from this image.) The loss curves
    track each other step for step: the same math, computed differently.
    """), _fig])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · Where the memory goes

    QLoRA's fixed cost is the frozen base at about 4.25 bits per weight (NF4 plus its scales, double-quantized), and
    16 bytes for every *trainable* weight: the float32 value, its gradient, and AdamW's two moments. Everything
    else is activations, which gradient checkpointing trades for recomputation (and which Unsloth's version also
    offloads to system RAM).

    **Your turn:** `qlora_static_gib`.
    """)
    return


@app.cell
def _(ex, lj, mo, qlora):
    _q = qlora.get("unsloth") or qlora.get("peft")
    _a = lj.attempt(ex.qlora_static_gib, 9.0e9, 4.25, (_q or {}).get("trainable", 4.3e7))
    _msg = mo.md("")
    if _a.ok and _q:
        _msg = mo.md(f"Static memory **{_a.value:.1f} GiB** for 9.0 B base weights and {_q['trainable'] / 1e6:.0f} M LoRA "
                     f"weights. Measured peaks: PEFT {qlora['peft']['peak_gib']:.1f} GiB, Unsloth {qlora['unsloth']['peak_gib']:.1f} GiB. "
                     "The rest is activations, temporary buffers and each library's workspace. A likely reason (not "
                     "measured): Unsloth's fused "
                     "kernels keep larger intermediate buffers to go faster, and on this small-batch run that outweighed "
                     "what its checkpointing saved; its memory advantage is claimed at long sequences and big batches, "
                     "where activations dominate (not measured here).")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · "Dynamic" quantization: reading Unsloth's Qwen4 file

    A plain llama.cpp quant like Q4_K_M uses one recipe for every model: mostly 4-bit, a few tensor kinds bumped
    to 6-bit. Unsloth's "UD" (Unsloth Dynamic) files choose the precision tensor by tensor, from measurements of
    how much each tensor's quantization hurts the model, and use an importance matrix (Module 27, section 15) to
    spend the bits where activations are large. Module 56 ran `UD-Q4_K_XL`. Its tensor table says exactly what was
    chosen.

    **Your turn:** `bits_per_weight` and `type_shares`.
    """)
    return


@app.cell
def _(Path, ex, gguf, lj, mo):
    _m = Path("/cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    mo.stop(not _m.exists(), mo.md("*(needs Qwen4: `modules/56-llamacpp-qwen4/serve.sh download`)*"))
    q4meta, q4t = gguf.read(_m)

    def role(n):
        if "_exps" in n:
            return "routed experts"
        if "shexp" in n:
            return "shared expert"
        if n.startswith("blk.40."):
            return "MTP layer"
        if "ssm" in n or "attn_qkv_gate" in n:
            return "Gated DeltaNet"
        if "indexer" in n:
            return "indexer"
        if any(s in n for s in ("attn_q", "attn_k", "attn_v", "attn_output")):
            return "attention"
        if "hc_" in n:
            return "hyper-connections"
        if n.startswith("token_embd"):
            return "token embedding"
        if n.startswith("output."):
            return "output head"
        return "norms, router, engram mixer"

    _all = lj.attempt(ex.bits_per_weight, q4t)
    _sh = lj.attempt(ex.type_shares, q4t, role)
    _out = [_all.view(mo), _sh.view(mo)]
    if _all.ok and _sh.ok:
        _rows = []
        for _r in sorted(_sh.value, key=lambda r: -sum(1 for _ in [0])):
            _bpw = ex.bits_per_weight(q4t, lambda n, r=_r: role(n) == r)
            _mix = ", ".join(f"{k} {v:.0%}" for k, v in sorted(_sh.value[_r].items(), key=lambda kv: -kv[1]) if v >= 0.01)
            _rows.append((_bpw, f"| {_r} | {_bpw:.2f} | {_mix} |"))
        _rows.sort(key=lambda x: -x[0])
        _out.append(mo.md(
            f"The whole file (without the engram table): **{_all.value:.2f} bits per weight**.\n\n"
            "| part | bits per weight | types (share of its weights) |\n|---|---|---|\n" + "\n".join(r for _, r in _rows)
            + f"\n\nImportance matrix: `{q4meta.get('quantize.imatrix.dataset')}`, "
              f"{q4meta.get('quantize.imatrix.chunks_count')} chunks, {q4meta.get('quantize.imatrix.entries_count')} tensors."))
    mo.vstack(_out)
    return


@app.cell
def _(mo):
    mo.md(r"""
    The pattern is the point of "dynamic". Everything a token always passes through (attention, the delta-net
    layers, the shared expert, the hyper-connections) is stored at Q8_0, 8.5 bits, and the small indexer stays
    at 16-bit BF16: they are a few percent of the file, and every token's quality depends on them. The routed
    experts, about 89% of the bytes but each used by about 3% of tokens, average 5.3 bits, and not uniformly:
    the down-projections, which write into the residual stream, get one more step than the gate and up
    projections (Q5_K or Q6_K against Q4_K or Q5_K), and the later layers get more than the early ones. Two choices
    go the other way: the token-embedding table is only 4.5 bits (IQ4_NL), because a token reads one row of it,
    so its error enters once instead of through every multiply; and the output head sits between, at Q6_K. Module
    56's memory plan followed the same logic with VRAM: spend the scarce resource on what every token touches.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 · Unsloth Studio

    The host install on this machine also gave Unsloth Studio: `unsloth studio -p 8888` opens a local web app to
    chat with GGUF or Hugging Face models, fine-tune them with the library above, and export GGUF files, and
    `unsloth run --model <repo>` starts its own llama.cpp server with Unsloth's settings. Two defaults worth knowing
    before you use it:

    * **Server-side tools are on.** `unsloth run`'s web search and code execution answer every request that asks
      for them, on any bind address, unless started with `--disable-tools`. A model that can run code on your
      machine is a model a prompt can talk into running code on your machine.
    * **It downloads its own copy.** `unsloth run --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` fetches the
      36 GB again into `~/.unsloth`, unless given a local path.

    Module 56 ran its llama.cpp build directly: about 5% faster generation than ggml-org's at the same placement,
    and its GPU expert cache *slower* on this machine.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"It changes the model: Unsloth's LoRA learns something PEFT's can't": "a",
                 "It computes the same training step with faster kernels; the math is the same": "b",
                 "It trains fewer weights": "c"},
        label="**Check yourself:** what does Unsloth change about a QLoRA fine-tune?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("Same LoRA, same loss: section 3's loss curves track each other."), kind="warn"),
        "b": mo.callout(mo.md("Right: fused kernels (RoPE, norms, cross-entropy, the LoRA backward) and its own "
                              "checkpointing. Speed (and on some workloads memory), not results."), kind="success"),
        "c": mo.callout(mo.md("The trainable count is the same rank-16 adapters on the same layers (section 3's table)."),
                        kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(57))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Unsloth, [documentation](https://unsloth.ai/docs) — fine-tuning guides, the AMD install page, and each model's
      run guide (Qwen4's is the one Module 56 tested).
    * Unsloth, [Unsloth Dynamic GGUFs](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs) — how the per-tensor
      precision in section 5 is chosen, and their KL-divergence benchmarks.
    * Tim Dettmers et al., [QLoRA](https://arxiv.org/abs/2305.14314) — NF4, double quantization, paged optimizers.
    * unslothai, [unsloth on GitHub](https://github.com/unslothai/unsloth) — the kernels, readable Triton.

    **Next:** Module 58 — automatic abliteration: Heretic's refinements of Module 50, rebuilt in JAX and measured.
    """)
    return


if __name__ == "__main__":
    app.run()
