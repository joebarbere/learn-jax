import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="54 · Your own architecture in llama.cpp")


@app.cell
def _():
    import marimo as mo
    import json
    import sys

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj

    ex = lj.load_exercises(mo.notebook_dir())
    sys.path.insert(0, str(mo.notebook_dir()))
    import models as M
    return M, ex, jax, jnp, json, lj, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # 54 · Your own architecture in llama.cpp

    **Take first:** Module 19 (serving GGUF models with llama.cpp) and Module 27 (exporting the course's models to
    GGUF). Module 17's RMSNorm and RoPE come back here.

    **Goal:** Module 27 got your models into llama.cpp by dressing them up as architectures it already knew (GPT-2,
    Llama). That works until your model does something no released architecture does. This module builds such a
    model, *speedgpt*: a GPT with four tricks from the modded-nanogpt speedrun. It then teaches llama.cpp to run it: a
    GGUF converter in Python, about 150 lines of C++ in llama.cpp's own source tree, and a check that the C++
    computes what the JAX model computes, to six decimal places.

    **You will:** train speedgpt in JAX · watch a released llama.cpp refuse it · write its GGUF file, tensor by
    tensor · read the C++ that registers the architecture and builds its graph · compare llama.cpp's logits with
    JAX's on CPU and Vulkan, prefill and token by token · find a planted bug by comparing intermediates layer by
    layer · quantize to Q8_0 byte for byte · benchmark and serve your model.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    In **March 2023**, days after Meta's LLaMA weights leaked, Georgi Gerganov released **llama.cpp**: LLaMA
    inference in plain C/C++ on a MacBook, built on his tensor library **ggml**. It ran on CPUs with 4-bit
    weights when everyone else needed a big GPU, and people ported model after model to it. Each port added an
    *architecture*: a name, a list of tensors, and a function that builds the model's compute graph out of ggml
    operations. In **August 2023** the file format became **GGUF**, which stores that architecture name and every
    hyperparameter next to the weights, so one file runs anywhere. llama.cpp now knows about 185 architectures, and
    new models (Qwen4 among them, Modules 55 and 56) arrive as pull requests that look like the one you'll read here.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(M, json):
    RUN = M.RUNS
    res = json.loads((RUN / "results.json").read_text()) if (RUN / "results.json").exists() else None
    trained = M.load()
    ready = res is not None and trained is not None
    return RUN, ready, res, trained


@app.cell
def _(mo, ready):
    mo.stop(ready, mo.callout(mo.md(
        "**Run the long job first:** `modules/54-llamacpp-arch/run_port.sh` (about 20 minutes the first time: it "
        "trains speedgpt, builds llama.cpp twice, and runs every comparison). The exercises below work without it."),
        kind="warn"))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · What "supported" means

    A GGUF file is a header of key–value metadata followed by named tensors. The first key that matters is
    `general.architecture`. When llama.cpp opens a file it looks that string up in a table, and the entry tells it
    three things:

    1. **which hyperparameters to read**, such as `speedgpt.block_count` or `speedgpt.attention.head_count`, every
       key prefixed with the architecture's name;
    2. **which tensors must exist, and their shapes**, such as `blk.0.attn_q.weight` with 384 × 384 entries;
    3. **how to build the compute graph**: a C++ function that strings ggml operations together, layer by layer.

    Unknown name, no entry: the file doesn't load, however ordinary its tensors are. The released build (b12973,
    from December 2026), given speedgpt:
    """)
    return


@app.cell
def _(mo, ready, res):
    mo.stop(not ready)
    from pathlib import Path as _Path

    _src = _Path("/cache/llama.cpp/m54/src/llama-arch.cpp")
    _n_arch = None
    if _src.exists():
        _t = _src.read_text()
        _block = _t[_t.index("LLM_ARCH_NAMES"):_t.index("LLM_ARCH_UNKNOWN,")]
        _n_arch = _block.count("{ LLM_ARCH_")
    mo.vstack([
        mo.md(f"```\n{(res['stock'] or '(no output captured)').strip()}\n```"),
        mo.md(f"The patched tree's `LLM_ARCH_NAMES` table has **{_n_arch}** entries, speedgpt included."
              if _n_arch else "(the llama.cpp source tree isn't in /cache yet: run `run_port.sh`)"),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · speedgpt, the model llama.cpp has never seen

    The same size, data and tokenizer as Module 16's GPT (6 layers, width 384, the detective corpus, 8,192 BPE
    tokens), with four changes from the modded-nanogpt speedrun:

    | trick | what it does | llama.cpp has it? |
    |---|---|---|
    | RoPE (NeoX halves) + **QK-norm** | queries and keys RMS-normed per head, with a gain, before rotating | yes (Qwen3, OLMo 2) |
    | **ReLU²** MLP | `down(relu(up(x))²)`, no gate | yes, as an op (`LLM_FFN_RELU_SQR`) |
    | **value embeddings** | a second embedding table, looked up by token and added to every layer's V, times a learned per-layer scale | a table, yes (the *limite* architecture); the per-layer scale, no |
    | **logit soft-capping** | `15 · tanh(logits / 15)` | yes (Gemma 2's key and ops) |

    Every *piece* exists somewhere in llama.cpp, but no architecture combines them, so no existing name fits. That
    is the common case for a new model: new arrangement, few new operations. `train.py` trains it for 6,000 steps
    (about 6 minutes):
    """)
    return


@app.cell
def _(M, mo, np, plt, ready, trained, RUN):
    mo.stop(not ready)
    import json as _json

    params, cfg = trained
    _rows = [_json.loads(l) for l in (RUN / "metrics.jsonl").read_text().splitlines()]
    _meta = _json.loads((RUN / "config.json").read_text())
    _fig, _ax = plt.subplots(figsize=(6, 2.6))
    _ax.plot([r["step"] for r in _rows], [r["loss"] for r in _rows], label="train")
    _ax.plot([r["step"] for r in _rows], [r["val"] for r in _rows], label="validation")
    _ax.set_xlabel("step"); _ax.set_ylabel("loss (nats/token)"); _ax.legend(); _ax.grid(alpha=0.3)
    _ve = ", ".join(f"{s:.2f}" for s in np.asarray(params["ve_scale"]))
    mo.vstack([_fig, mo.md(
        f"{M.count_params(params) / 1e6:.1f}M parameters · final validation loss **{_rows[-1]['val']:.3f}** · "
        f"trained in {_meta['train_s'] / 60:.1f} min · learned value-embedding scales per layer: {_ve}")])
    return cfg, params


@app.cell
def _(M, jax, mo, ready, cfg, params):
    mo.stop(not ready)
    from tokenizers import Tokenizer as _Tok
    from learnjax.data import detective_corpus as _dc

    tok = _Tok.from_file(str(_dc()["tokenizer_path"]))
    _prompt = [0] + tok.encode("Holmes looked up from the letter and said").ids
    _out = M.generate_fixed(params, _prompt, 60, jax.random.key(54), cfg)
    mo.md(f"**JAX samples it** (temperature 0.8, top-k 40):\n\n> {tok.decode(_out[1:])}")
    return (tok,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · The GGUF file, tensor by tensor

    The converter (`convert.py`) has two jobs: write the metadata keys the C++ will read, and write every weight
    under the name and layout the C++ will expect. The layout is where ports go wrong. JAX computes `x @ W`, with
    `W` stored `(in, out)`. ggml's matrix multiply wants each output unit's weights contiguous: a row-major
    `(out, in)` array, which ggml describes fastest dimension first, as `ne = [in, out]`. So every matrix is
    transposed on the way out; the embedding tables are already one row per token and pass through unchanged.

    **Your turn:** `to_gguf` builds the `{name: array}` dict that `convert.py` writes.
    """)
    return


@app.cell
def _(ex, lj, mo, np, ready, cfg, params):
    mo.stop(not ready)
    _np_params = {"layers": {k: np.asarray(v) for k, v in params["layers"].items()},
                  **{k: np.asarray(v) for k, v in params.items() if k != "layers"}}
    _a = lj.attempt(ex.to_gguf, _np_params, cfg)
    if _a.ok:
        _t = _a.value
        _x = np.random.default_rng(0).standard_normal(384).astype(np.float32)
        _ok = np.allclose(_t["blk.0.attn_q.weight"] @ _x, _x @ _np_params["layers"]["wq"][0], atol=1e-4)
        _msg = mo.md(f"{len(_t)} tensors. `blk.0.attn_q.weight @ x` {'matches' if _ok else '**does not match**'} "
                     f"JAX's `x @ wq[0]`.")
    else:
        _msg = mo.md("")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(M, RUN, mo, ready):
    mo.stop(not ready)
    meta, tensors = M.gguf_read(RUN / "gguf" / "speedgpt-f32.gguf")
    _kv = "\n".join(f"| `{k}` | `{v}` |" for k, v in meta.items() if not k.startswith("tokenizer.ggml.") or
                    k in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.bos_token_id"))
    _ts = "\n".join(f"| `{n}` | {t['ne']} | {t['type']} |" for n, t in list(tensors.items())[:14])
    mo.hstack([
        mo.md(f"**Metadata** (tokenizer lists abbreviated)\n\n| key | value |\n|---|---|\n{_kv}"),
        mo.md(f"**Tensors** (first 14 of {len(tensors)})\n\n| name | ne (fastest first) | type |\n|---|---|---|\n{_ts}"),
    ], widths=[1, 1], align="start")
    return meta, tensors


@app.cell
def _(mo):
    mo.md(r"""
    Note `output.weight` is listed `[384, 8192]`: 8,192 rows of 384, one per vocabulary entry, the transpose of
    JAX's `(384, 8192)`. And `speedgpt.value_embd_scale` is a metadata array, not a tensor. llama.cpp's guide to
    adding models says a constant scale belongs in the metadata, applied in the graph, rather than folded into a
    weight.

    ## 4 · Two RoPE layouts

    llama.cpp's `ggml_rope_ext` rotates dimension pairs in one of two layouts, chosen per architecture:
    **NEOX** pairs dimension *i* with *i + d/2* (GPT-NeoX, Qwen, and speedgpt's `rope_neox`); **NORM** pairs
    *2i* with *2i + 1* (the original Llama code). Pick the wrong one and nothing crashes: the model loads, runs,
    and writes nonsense. Hugging Face's Llama uses the halves, llama.cpp's `llama` architecture uses NORM, and
    that is why `convert_hf_to_gguf.py` has a `permute` function that reorders the rows of every q and k weight.

    **Your turn:** `neox_to_norm_perm` is that reordering, for one head.
    """)
    return


@app.cell
def _(M, ex, jnp, lj, mo, np):
    _a = lj.attempt(ex.neox_to_norm_perm, 8)

    def _rope_norm(x, pos, theta=10000.0):
        hd = x.shape[-1]
        inv = theta ** (-np.arange(0, hd, 2) / hd)
        ang = pos[:, None] * inv
        c, s = np.cos(ang), np.sin(ang)
        out = np.empty_like(x)
        out[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
        out[..., 1::2] = x[..., 1::2] * c + x[..., 0::2] * s
        return out

    _msg = mo.md("")
    if _a.ok:
        _p = np.asarray(_a.value)
        _x = np.random.default_rng(1).standard_normal((5, 1, 8))
        _neox = np.asarray(M.rope_neox(jnp.asarray(_x, jnp.float32), jnp.arange(5), 10000.0))[:, 0]
        _norm = _rope_norm(_x[:, 0, _p], np.arange(5.0))
        _err = np.abs(_norm - _neox[:, _p]).max()
        _msg = mo.md(f"`perm(8) = {list(map(int, _p))}`. NORM RoPE on the permuted vector equals the permuted NEOX "
                     f"RoPE to {_err:.1e}. speedgpt needs no permutation: its C++ asks for NEOX "
                     "(`LLAMA_ROPE_TYPE_NEOX`, one line in `llama_model_rope_type`).")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · The C++ side

    `speedgpt.patch` changes seven files in llama.cpp's tree, nearly all of it one new file. llama.cpp's
    `docs/development/HOWTO-add-model.md` lists the steps, and the patch follows them:

    | step | file | what speedgpt adds |
    |---|---|---|
    | name the architecture | `src/llama-arch.h`, `.cpp` | `LLM_ARCH_SPEEDGPT` ↔ `"speedgpt"`, and the key `%s.value_embd_scale` |
    | say what a batch may contain | `src/llama-arch.cpp` | no mixed token/embedding batches (value embeddings need token ids) |
    | create the model object | `src/llama-model.cpp` | `case LLM_ARCH_SPEEDGPT: return new llama_model_speedgpt(params);` |
    | choose RoPE's layout | `src/llama-model.cpp` | speedgpt joins the `LLAMA_ROPE_TYPE_NEOX` list |
    | declare the class | `src/models/models.h` | `llama_model_speedgpt`, with a per-layer float array |
    | hparams, tensors, graph | `src/models/speedgpt.cpp` | the three functions below |
    | the Python side | `gguf-py/gguf/constants.py`, `gguf_writer.py` | the arch enum, its tensor list, `add_value_embd_scale` |

    Two things happened while writing it that are worth knowing. First, the patch originally added a new tensor
    name, `value_embd`, and the build failed with *redefinition of `LLM_TENSOR_VALUE_EMBD`*: the *limite*
    architecture had added exactly that tensor already. The guide's rule, "before adding a new tensor name, be
    sure the equivalent naming does not already exist", is there for a reason; speedgpt now reuses limite's name
    and its slot in `llama_model`. Second, reading the per-layer scales with `ml.get_arr(...)` compiled but failed to
    *link*: the loader's array reader is a template that only exists for the types someone instantiated, and
    float arrays of `LLAMA_MAX_LAYERS` weren't one of them. The per-layer reader `get_key_or_arr` was.
    """)
    return


@app.cell
def _(mo):
    from pathlib import Path as _P

    _patch = (_P(mo.notebook_dir()) / "speedgpt.patch").read_text()
    _start = _patch.index("+llama_model_speedgpt::graph::graph")
    _end = _patch.index("+    cur = build_norm(inpL, model.output_norm")
    _code = "\n".join(l[1:] for l in _patch[_start:_end].splitlines())
    mo.vstack([
        mo.md("**The graph builder** (from `src/models/speedgpt.cpp`): it runs once to *describe* the computation; "
              "ggml then executes the description on whichever backend holds the weights. `cb(t, name, il)` names a "
              "tensor, which is what makes the debugging in section 7 possible."),
        mo.md(f"```cpp\n{_code}\n```"),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Read it next to `models.forward`. Most lines are one-for-one:

    | JAX (`models.py`) | ggml (`speedgpt.cpp`) |
    |---|---|
    | `params["value_embd"][tokens]` | `ggml_get_rows(ctx0, model.value_embd, res->t_inp_tokens)` |
    | `rms_norm(x, p["attn_norm"], eps)` | `build_norm(inpL, attn_norm, NULL, LLM_NORM_RMS, il)` |
    | `h @ p["wq"]`, reshaped to heads | `build_qkv(...)` (three `ggml_mul_mat`s and reshapes) |
    | `rope_neox(rms_norm(q, q_norm))` | `build_rope(build_norm(Qcur, attn_q_norm, ...))` |
    | `v + scale * ve` | `ggml_add(Vcur, ggml_scale(ve, value_embd_scale[il]))` |
    | softmax attention with a causal mask | `build_attn(...)`: the KV cache, mask and flash attention |
    | `jnp.square(relu(hf @ up)) @ down` | `build_ffn(..., LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il)` |
    | `c * tanh(raw / c)` | `ggml_scale`, `ggml_tanh`, `ggml_scale` |

    The one real difference is attention. JAX recomputes it over the whole window. `build_attn` writes each new
    token's K and V into a cache and attends over the cache, which is Module 18's KV cache, written once in
    llama.cpp for every architecture.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 · Does the C++ compute what JAX computes?

    `dump_logits.cpp`, about 120 lines against `libllama`, feeds the same 64 held-out tokens through each GGUF
    file and saves every position's logits. Two ways to feed them: **prefill**, all 64 in one batch (the prompt
    path), and **step**, one token per call (the generation path, where every position reads its past from the
    KV cache). And two settings: llama.cpp's **default** (an f16 KV cache, flash attention when the backend has
    it) or **precise** (f32 cache, no flash attention).

    **Your turn:** `compare_logits` reports the largest logit difference, how often the top token agrees, and the
    KL divergence between the two next-token distributions.
    """)
    return


@app.cell
def _(RUN, ex, lj, mo, np, ready):
    mo.stop(not ready)
    _ref = np.load(RUN / "refs.npz")["logits"]
    _got = np.fromfile(RUN / "llama" / "cpu-f32-prefill.f32", np.float32).reshape(_ref.shape)
    _a = lj.attempt(ex.compare_logits, _ref, _got)
    mo.vstack([_a.view(mo), mo.md(f"`{_a.value}`" if _a.ok else "")])
    return


@app.cell
def _(mo, ready, res):
    mo.stop(not ready)
    _order = ["cpu-f32-precise", "cpu-f32-precise-step", "cpu-f32-prefill", "cpu-f32-step", "vulkan-f32-precise",
              "vulkan-f32-prefill", "vulkan-f32-step", "cpu-f16", "cpu-q8_0", "vulkan-q8_0", "cpu-q4_0", "cpu-bug"]
    _what = {"cpu-f32-precise": "CPU · f32 weights · precise · prefill", "cpu-f32-precise-step": "CPU · f32 · precise · step",
             "cpu-f32-prefill": "CPU · f32 · default · prefill", "cpu-f32-step": "CPU · f32 · default · step",
             "vulkan-f32-precise": "Vulkan · f32 · precise · prefill", "vulkan-f32-prefill": "Vulkan · f32 · default · prefill",
             "vulkan-f32-step": "Vulkan · f32 · default · step", "cpu-f16": "CPU · f16 weights", "cpu-q8_0": "CPU · Q8_0",
             "vulkan-q8_0": "Vulkan · Q8_0", "cpu-q4_0": "CPU · Q4_0", "cpu-bug": "CPU · f32 · **planted bug**"}
    _rows = "\n".join(f"| {_what[k]} | {res['runs'][k]['max_abs']:.1e} | {res['runs'][k]['top1_agree']:.3f} | "
                      f"{res['runs'][k]['kl']:.1e} |" for k in _order if k in res["runs"])
    mo.md(f"| run (64 tokens) | max \\|Δ logit\\| | top-1 agree | KL (nats) |\n|---|---|---|---|\n{_rows}")
    return


@app.cell
def _(mo, ready, res):
    mo.stop(not ready)
    _r = res["runs"]
    mo.md(f"""
    Read the table from the top. In precise mode the CPU agrees with JAX to
    **{_r['cpu-f32-precise']['max_abs']:.0e}** in the logits, which is float32 rounding: the port is right. In
    default mode the difference grows to {_r['cpu-f32-prefill']['max_abs']:.0e}. That's flash attention, which
    keeps its intermediate values in f16; the top token still agrees everywhere and the KL is
    {_r['cpu-f32-prefill']['kl']:.0e} nats. Prefill and step agree with each other, so the KV-cache path is right too.
    Vulkan is a different set of kernels, written for the GPU: there the difference is
    {_r.get('vulkan-f32-precise', dict()).get('max_abs', float('nan')):.0e} even in precise mode, still with every
    top token the same. Most of that is deliberate: on this card ggml's Vulkan backend
    multiplies matrices with f16 arithmetic (the GPU's cooperative-matrix units and f16 shaders). Turning both off
    (`GGML_VK_DISABLE_COOPMAT=1 GGML_VK_DISABLE_F16=1`) brings it down to 2.7e-3; the rest we didn't trace to a single
    kernel, and at KL 4e-8 it isn't a porting bug.

    Then the deliberate losses. f16 weights add little; Q8_0 (8.5 bits per weight) moves the KL to
    {_r['cpu-q8_0']['kl']:.0e}; Q4_0 (4.5 bits) to {_r['cpu-q4_0']['kl']:.0e}, and the top token now changes at
    {(1 - _r['cpu-q4_0']['top1_agree']) * 100:.0f}% of positions. Module 18 measured the same trade on SmolLM2;
    this is your architecture paying it. The last row is a broken file, and section 7 finds the break.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7 · Debugging a port, layer by layer

    When a port is wrong, the logits only tell you *that* it is wrong. To find *where*, compare intermediates.
    llama.cpp's scheduler can call a function on every tensor it computes (`cb_eval`, the hook
    `llama-eval-callback` prints with). `dump_logits` uses it to save each tensor named `attn_norm-i`,
    `Qcur_rope-i` (the queries after their norm and RoPE), `Vcur_ve-i`, `ffn_out-i`, `l_out-i`, `result_norm` and
    `result_output`, and `models.forward(..., taps=True)` returns the JAX tensors under the same names.

    `run_port.sh` also writes `speedgpt-f32-bug.gguf` with one mistake planted in the converter: one layer's
    `attn_q` written without its transpose. A 384 × 384 matrix is the same shape either way, so the file loads
    and runs.

    **Your turn:** `first_divergence` walks the tensors in graph order and returns the first one that stops
    matching.
    """)
    return


@app.cell
def _(M, RUN, ex, lj, mo, np, plt, ready, res):
    mo.stop(not ready)
    import compare as _C

    _order = _C.tap_order(6)
    _ref = np.load(RUN / "refs.npz")
    _refs = {k: _ref[k] for k in _order}
    _bug = _C.read_taps(RUN / "llama" / "taps-cpu-bug")
    _a = lj.attempt(ex.first_divergence, _refs, _bug, _order)
    _fig, _ax = plt.subplots(figsize=(7.5, 2.8))
    for _name, _lab in (("taps_cpu-f32-precise", "correct file"), ("taps_cpu-bug", "planted bug")):
        _e = res.get(_name, {})
        _ax.semilogy(range(len(_order)), [max(_e.get(k, np.nan), 1e-9) for k in _order], "o-", ms=3, label=_lab)
    _ax.set_xticks(range(0, len(_order), 4), [_order[i] for i in range(0, len(_order), 4)], rotation=30, fontsize=7)
    _ax.set_ylabel("relative error vs JAX"); _ax.axhline(1e-2, color="gray", lw=0.8, ls="--"); _ax.legend(fontsize=8)
    _ax.grid(alpha=0.3)
    mo.vstack([_a.view(mo), mo.md(f"First divergence: **`{_a.value}`**" if _a.ok else ""), _fig])
    return


@app.cell
def _(mo, ready, res):
    mo.stop(not ready)
    _e = res.get("taps_cpu-bug", {})
    mo.md(f"""
    Everything matches through layer 1 to float32 rounding (relative errors near 1e-6). In layer 2, `attn_norm-2`
    still matches ({_e.get('attn_norm-2', float('nan')):.0e}): it is computed before any layer-2 weight is used. The
    next tensor, `Qcur_rope-2`, is off by {_e.get('Qcur_rope-2', float('nan')):.0%}, while `Vcur_ve-2`, computed
    from the same input with a different weight, still matches ({_e.get('Vcur_ve-2', float('nan')):.0e}). So the bug
    is in what makes the queries: `blk.2.attn_q.weight`, its norm or its RoPE. From there the error spreads to
    everything downstream (`ffn_out-2` {_e.get('ffn_out-2', float('nan')):.0%}) and never recovers. Name the tensors
    in your graph generously (`cb(...)`) so this search has small steps; with only `ffn_out` and `l_out` to look at,
    it would have stopped at "somewhere in layer 2".
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 · Q8_0, byte for byte

    `llama-quantize` turned the f16 file into Q8_0. The format is simple enough to write by hand: blocks of 32
    weights, each stored as one float16 scale `d = max|w| / 127` and 32 int8 values `round(w / d)`: 34 bytes per
    32 weights, 8.5 bits each. Because llama.cpp needs the *same bytes* on every machine, the rounding rules are
    exact: divide by the float32 scale before storing it as float16, and round halves away from zero (C's `roundf`).

    **Your turn:** `quantize_q8_0` and `dequantize_q8_0`. The cell below quantizes layer 0's `attn_q` (from the
    f16 file's values, as llama-quantize did) and compares your bytes with the ones in `speedgpt-q8_0.gguf`.
    """)
    return


@app.cell
def _(M, RUN, ex, lj, mo, np, ready):
    mo.stop(not ready)
    _m16, _t16 = M.gguf_read(RUN / "gguf" / "speedgpt-f16.gguf")
    _m8, _t8 = M.gguf_read(RUN / "gguf" / "speedgpt-q8_0.gguf")
    _name = "blk.0.attn_q.weight"
    _n = int(np.prod(_t16[_name]["ne"]))
    _w16 = np.fromfile(RUN / "gguf" / "speedgpt-f16.gguf", np.float16, _n, offset=_t16[_name]["offset"]).astype(np.float32)
    _theirs = np.fromfile(RUN / "gguf" / "speedgpt-q8_0.gguf", np.uint8, _n // 32 * 34, offset=_t8[_name]["offset"])
    _a = lj.attempt(ex.quantize_q8_0, _w16)
    _msg = mo.md("")
    if _a.ok:
        _mine = np.asarray(_a.value)
        _same = _mine.shape == _theirs.shape and bool((_mine == _theirs).all())
        _d = lj.attempt(ex.dequantize_q8_0, _mine, _n)
        _err = float(np.abs(np.asarray(_d.value) - _w16).max()) if _d.ok else float("nan")
        _msg = mo.md(f"{_n:,} weights → {_mine.size:,} bytes. Identical to llama-quantize's: **{_same}** "
                     f"({int((_mine != _theirs).sum()) if _mine.shape == _theirs.shape else 'shape differs'} bytes differ). "
                     f"Largest dequantization error: {_err:.2e} (each block's error is at most d/2).")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(mo, ready, res):
    mo.stop(not ready)
    _b = res.get("bench", [])
    _rows = "\n".join(f"| {r['backend']} | {r['quant']} | {r['model_size'] / 1e6:.0f} MB | "
                      f"{'prompt (pp' + str(r['n_prompt']) + ')' if r['n_prompt'] else 'generate (tg' + str(r['n_gen']) + ')'} | "
                      f"{r['avg_ts']:,.0f} ± {r['stddev_ts']:,.0f} |" for r in _b)
    mo.md(f"""
    ## 9 · Speed, and serving it

    `llama-bench` on the same files (3 repetitions each):

    | backend | weights | size | phase | tokens/s |
    |---|---|---|---|---|
    {_rows}

    A 20M-parameter model is too small to keep a GPU busy. Processing a prompt is one big batch of matrix
    multiplies, and Vulkan wins it; generating is one token at a time, where each step's fixed cost (launching
    kernels, waiting for results) dominates, and the CPU keeps up or wins, at Q8_0 easily. Module 56 measures the
    opposite case, a model too big for the GPU. The point here is that the same C++ graph runs on both with no
    backend-specific code from you: ggml has a Vulkan (or CUDA, or
    Metal) kernel for every op speedgpt.cpp uses. An op with no kernel on some backend would fall back to the CPU, and
    the guide asks porters to check the main backends for exactly that reason.

    And because it is now an ordinary llama.cpp model, every tool works: `llama-completion` wrote this from the
    Q8_0 file (temperature 0.8, top-k 40):

    > {(res.get('sample') or '(no sample)').strip()[:400]}

    `llama-server -m speedgpt-q8_0.gguf` would serve it on an OpenAI-compatible API, as in Module 19. It has no chat
    template, since it was never trained to chat, so use `/v1/completions`, not `/v1/chat/completions`.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 10 · From a patch to a pull request

    The patch is enough to run your model on your machine. Upstreaming it to ggml-org/llama.cpp takes more. From the
    guide and from how recent model PRs went:

    * **A converter in `convert_hf_to_gguf.py`**: a `TextModel` subclass registered for the Hugging Face
      architecture name, so anyone with the weights can convert them. `convert.py` writes the file directly
      because speedgpt's weights aren't in Hugging Face format.
    * **Pick the arch string once.** Published GGUF files carry it, so renaming it later breaks them.
    * **Test the tools, not just inference**: `llama-cli`, `llama-server`, `llama-quantize`, `llama-imatrix`,
      `llama-perplexity` on CPU, CUDA and Metal, and CI's `test-llama-archs`, which iterates over every
      architecture.
    * **Prefer conversion-time changes to graph-time ones.** Permutations and constant offsets (Gemma's `1 +
      weight`) go into the converter, so the graph stays plain.
    * **Reuse before adding**, as limite's `value_embd` showed.

    And when the architecture is a *variant* of an existing one, the smallest change is often a flag on that
    architecture rather than a new one. Here, four tricks spread over five existing architectures made a new
    name the simpler choice.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"It crashes on load because the tensor has the wrong shape": "a",
                 "It loads and runs, and the outputs are wrong": "b",
                 "llama.cpp transposes it back automatically": "c"},
        label="**Check yourself:** a converter forgets to transpose a square (384 × 384) weight. What happens in llama.cpp?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("Only for a non-square matrix: there the shape check in `create_tensor` catches it. A square "
                              "one has the right shape either way."), kind="warn"),
        "b": mo.callout(mo.md("Right, which is why section 6 compares logits and section 7 compares intermediates: the "
                              "loader can't know the numbers are in the wrong order."), kind="success"),
        "c": mo.callout(mo.md("No: GGUF has no notion of 'JAX layout'. The file is the contract, and the graph uses what "
                              "it's given."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(54))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * ggml-org, [Add a new model architecture to llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/development/HOWTO-add-model.md)
      — the guide this module follows, with the RoPE and conversion tips.
    * ggml-org, [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) — the file format,
      byte by byte: header, metadata types, tensor infos, alignment.
    * Georgi Gerganov, [llama.cpp](https://github.com/ggml-org/llama.cpp) — `src/models/` has one file per
      architecture; reading three of them (`llama.cpp`, `qwen3.cpp`, `gemma2.cpp`) teaches most of the helpers.
    * Keller Jordan et al., [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) — the speedrun these
      four tricks come from, with each record's change documented.
    * ggml-org, [ggml](https://github.com/ggml-org/ggml) — the tensor library underneath: graphs, backends,
      quantization types.

    **Next:** Module 55 — Qwen4's anatomy: one model that combines Modules 17, 40, 41 and 44, read tensor by
    tensor, rebuilt small in JAX, and inspected while it runs.
    """)
    return


if __name__ == "__main__":
    app.run()
