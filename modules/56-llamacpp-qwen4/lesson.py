import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="56 · Serving Qwen4 on a 16 GB card")


@app.cell
def _():
    import marimo as mo
    import json
    import re
    from pathlib import Path

    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj

    ex = lj.load_exercises(mo.notebook_dir())
    HERE = Path(mo.notebook_dir())
    RUNS = HERE.parents[1] / "runs" / "56-llamacpp-qwen4"
    return HERE, Path, RUNS, ex, json, lj, mo, np, plt, re


@app.cell
def _(mo):
    mo.md(r"""
    # 56 · llama.cpp in depth: serving Qwen4 on a 16 GB card

    **Take first:** Module 19 (serving GGUF models with llama.cpp), Module 55 (Qwen4's anatomy). Module 18's
    speculative decoding and KV-cache arithmetic come back.

    **Goal:** Qwen4-35B-A3B's 4-bit file is 36 GB; the RX 7600 XT has 16 GB and also drives the display. Module 19
    served models that fit. This one doesn't, and it is still usable on this machine: 300 tokens a second of
    prompt, 30 of generation. The trick is choosing *which* weights live where, and the rest of the module measures
    every setting that matters: expert placement, speculative decoding with the model's own MTP head, long context,
    four builds of llama.cpp (Vulkan, ROCm prebuilt and compiled here, and Unsloth's), thinking or not, and how
    precisely to store the engram.

    **You will:** read what `serve.sh` asks llama.cpp to do, flag by flag · predict what fits in VRAM, then check ·
    model generation speed as a function of placement and extrapolate to a bigger card · measure MTP, long
    context and an 8-bit KV cache · compare Vulkan, ROCm and Unsloth's build, fix ROCm's MTP by compiling for this
    card, and test one of Unsloth's claims ·
    measure thinking against not thinking on arithmetic · show the model a photo · find out whether the engram
    table's precision changes what the model predicts, and when the bigger table is worth keeping.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    Running a model bigger than the GPU used to mean "offload some *layers* to the CPU" (llama.cpp's `-ngl`, from
    **2023**), which is slow because every token waits for the CPU's layers. Mixture-of-experts models changed the
    arithmetic: most of their bytes are experts, and each token uses only a few. In **2025** llama.cpp users found
    that keeping attention and shared weights on the GPU and only the *experts* in system RAM (`-ot exps=CPU`,
    then `--n-cpu-moe`) ran DeepSeek, Qwen3 and gpt-oss on gaming cards at usable speeds. Models now ship parts
    designed for this split: Qwen4's engram table is meant to live on the SSD, and its MTP head drafts tokens for
    free.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(HERE, mo):
    _serve = (HERE / "serve.sh").read_text()
    _cmd = _serve[_serve.index('"${run[@]}" "$IMAGE"'):].strip()
    mo.md(f"""
    ## 1 · The command, flag by flag

    `serve.sh` starts ggml-org's llama.cpp server image (build b12973, the first with Qwen4) and passes:

    ```bash
    {_cmd}
    ```

    | flag | what it does |
    |---|---|
    | `-m …-00001-of-00002.gguf` | the model; llama.cpp finds the second file (the engram table) by its name |
    | `--mmproj mmproj-BF16.gguf` | the vision tower (section 9) |
    | `--jinja` | apply the chat template stored in the GGUF (thinking on/off, tool calls) |
    | `--load-mode mmap` | map the files into memory instead of reading them: the page cache holds them, shared |
    | `--lazy-mode on` | read the engram table's rows from disk only when a token needs them |
    | `-ot per_layer_token_embd=CPU` | keep the 11.5 GB engram table out of VRAM |
    | `--fit off -ngl 999 --n-cpu-moe N` | every layer on the GPU except the routed experts of the first N layers |
    | `-c 32768` | context length (the KV cache is sized for it) |
    | `--spec-type draft-mtp --spec-draft-n-max 2` | speculative decoding with the model's MTP layer, 2 drafts deep |
    | `--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0` | Qwen's recommended sampling for thinking mode, as the default |

    Placement is explicit for a reason worth knowing. llama.cpp's `--fit` (on by default) estimates memory and
    moves weights to the CPU until everything fits. But as soon as you pass `-ot`, it gives up
    ("tensor_buft_overrides already set by user, abort"), and the fallback is *every layer on the GPU*. While this
    module was being written that filled the card to 15.7 of 16 GB before it was stopped by hand. On a GPU that also
    drives your desktop, an out-of-memory can hang the display, so `serve.sh` also runs a watchdog that stops the
    server above 14 GB.
    """)
    return


@app.cell
def _(RUNS, json, mo):
    sweep = {}
    if (RUNS / "sweep.jsonl").exists():
        for _l in (RUNS / "sweep.jsonl").read_text().splitlines():
            _r = json.loads(_l)
            sweep[_r["name"]] = _r
    mo.stop(not sweep, mo.callout(mo.md(
        "**Run the measurements first:** `flock /tmp/learn-jax-gpu.lock python3 modules/56-llamacpp-qwen4/sweep.py` "
        "(about 40 minutes, needs `serve.sh download`). The exercises work without it."), kind="warn"))
    return (sweep,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · What fits

    Module 55 split the file by role: a shared part every token uses (attention, delta-net, shared experts,
    hyper-connections, embedding and head), the routed experts in 41 layers, and the engram table. The GPU must hold
    the shared part, the KV cache, *compute buffers* (scratch space for a batch of activations), and as many
    layers' experts as fit in what's left.

    **Your turn:** `kv_cache_bytes`, `vram_estimate` and `pick_n_cpu_moe`. The cell takes the weights' sizes from
    the GGUF file, the cache from your formula, and the one number no formula gives, the compute buffers, from a
    single measurement (all experts on the CPU). Then it predicts the other placements.
    """)
    return


@app.cell
def _(Path, ex, lj, mo, sweep):
    from learnjax import gguf as _gguf

    _m = Path("/cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    _, _t = _gguf.read(_m)
    _gib = 2 ** 30
    expert_layer = sum(v["nbytes"] for k, v in _t.items() if "_exps" in k) / 41 / _gib
    shared = sum(v["nbytes"] for k, v in _t.items() if "_exps" not in k) / _gib
    _kv = lj.attempt(ex.kv_cache_bytes, 32768, 10, 2, 256, 2)
    _out = [_kv.view(mo)]
    if _kv.ok and "vulkan-ncmoe41" in sweep:
        cache = _kv.value / _gib + 32768 * 10 * 256 * 2 / _gib          # + the indexer's key cache (Module 55)
        _r41 = sweep["vulkan-ncmoe41"]
        _base = lj.attempt(ex.vram_estimate, shared, expert_layer, 41, 41, cache, 0.0)
        if _base.ok:
            compute = (_r41["vram_loaded_mib"] - _r41["vram_idle_mib"]) / 1024 - _base.value
            _rows = []
            for _n in ("vulkan-ncmoe41", "vulkan-ncmoe34", "vulkan-ncmoe29"):
                _r = sweep[_n]
                _pred = ex.vram_estimate(shared, expert_layer, 41, _r["n_cpu_moe"], cache, compute)
                _rows.append(f"| {41 - _r['n_cpu_moe']} | {_pred:.2f} GiB | "
                             f"{(_r['vram_loaded_mib'] - _r['vram_idle_mib']) / 1024:.2f} GiB |")
            _budget = 16.0 - _r41["vram_idle_mib"] / 1024 - 3.0
            _pick = lj.attempt(ex.pick_n_cpu_moe, _budget, shared, expert_layer, 41, cache, compute)
            _r29 = sweep["vulkan-ncmoe29"]
            _slope = ((_r29["vram_loaded_mib"] - _r41["vram_loaded_mib"]) / 1024) / (41 - _r29["n_cpu_moe"])
            _pick2 = ex.pick_n_cpu_moe(_budget, shared, _slope, 41, cache, compute) if _pick.ok else None
            _out += [_base.view(mo), _pick.view(mo), mo.md(
                f"Shared weights **{shared:.2f} GiB**, one layer of experts **{expert_layer:.2f} GiB**, KV and indexer "
                f"cache at 32k tokens **{cache:.2f} GiB** (your formula), and **{compute:+.2f} GiB** for everything else: "
                "the measured remainder with no experts on the GPU, which is the compute buffers minus what llama.cpp "
                "keeps on the CPU anyway (the token-embedding table, for one).\n\n"
                "| expert layers on the GPU | predicted | measured (VRAM in use minus the desktop's) |\n|---|---|---|\n"
                + "\n".join(_rows)
                + (f"\n\nWith the desktop's {_r41['vram_idle_mib'] / 1024:.1f} GiB and 3 GiB kept free, the budget is "
                   f"{_budget:.1f} GiB, and with the average layer `pick_n_cpu_moe` says **{_pick.value}**. But the "
                   f"measured cost per layer is **{_slope:.2f} GiB**, not {expert_layer:.2f}: `--n-cpu-moe N` keeps the "
                   "*first* N layers' experts in RAM, so the GPU gets the *last* layers' experts, and Unsloth stored those "
                   f"at more bits (Module 57). With the measured cost the answer is **{_pick2}**, the setting `serve.sh` "
                   "uses. An estimate built from averages is a starting point; measure before trusting it with the "
                   "desktop's VRAM." if _pick.ok else ""))]
    mo.vstack(_out)
    return


@app.cell
def _(mo, np, plt, sweep):
    _names = ["vulkan-ncmoe41", "vulkan-ncmoe34", "vulkan-ncmoe29"]
    _rs = [sweep[n] for n in _names if n in sweep]
    _on_gpu = np.array([41 - r["n_cpu_moe"] for r in _rs])
    _ms = np.array([1000 / r["tg_tok_s"] for r in _rs])
    _slope, _icpt = np.polyfit(_on_gpu, _ms, 1)
    _all = _icpt + 41 * _slope
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 2.8))
    _ax[0].plot(_on_gpu, [r["tg_tok_s"] for r in _rs], "o-", label="generate")
    _ax[0].plot(_on_gpu, [r["pp_tok_s"] / 10 for r in _rs], "s-", label="prompt ÷ 10")
    _ax[0].set_xlabel("expert layers on the GPU (of 41)"); _ax[0].set_ylabel("tokens / s"); _ax[0].legend(fontsize=7)
    _x = np.arange(0, 42)
    _ax[1].plot(_on_gpu, _ms, "o", label="measured")
    _ax[1].plot(_x, _icpt + _slope * _x, "--", lw=1, label="straight-line fit")
    _ax[1].set_xlabel("expert layers on the GPU"); _ax[1].set_ylabel("ms per generated token"); _ax[1].legend(fontsize=7)
    mo.vstack([mo.md(r"""
    ## 3 · Placement and speed

    The sweep started a server for each placement and measured prompt processing (a 4,264-token scene) and
    generation (256 tokens, two seeds). Moving expert layers onto the GPU helps both, but less than you might hope:
    """), _fig, mo.md(f"""
    Generation time per token is close to a straight line in the number of expert layers on the GPU: each layer
    moved saves **{-_slope:.2f} ms**. The fit extrapolates to {_all:.1f} ms per token ({1000 / _all:.0f} tokens/s)
    with all 41 on the GPU, which would need a 24 GB card at this quantization. Here the 29 layers still on the CPU
    cost about {-_slope * 29:.0f} ms of every token's {_ms[-1]:.0f}. The CPU side (a 6-core Ryzen 5600X reading
    experts from dual-channel DDR4) is the bottleneck, and the GPU waits for it once per layer.
    """)])
    return


@app.cell
def _(ex, lj, mo, sweep):
    _on, _off = sweep.get("vulkan-ncmoe29", {}), sweep.get("vulkan-ncmoe29-nomtp", {})
    _acc = _on.get("draft_accepted", 0) / max(_on.get("draft_n", 1), 1)
    _e = lj.attempt(ex.expected_tokens_per_pass, _acc, 2)
    _ideal = (f"With each draft accepted {_acc:.0%} of the time, your `expected_tokens_per_pass` says a pass yields "
              f"**{_e.value:.2f}** tokens instead of 1, which would be {_e.value - 1:+.0%} if a pass cost the same "
              "with drafts as without. " if _e.ok else "")
    mo.vstack([_e.view(mo), mo.md(f"""
    ## 4 · Speculative decoding with the model's own head

    Qwen4's 41st layer predicts a token ahead (Module 55, section 9). With `--spec-type draft-mtp` llama.cpp runs it
    to draft two tokens, then checks both with one pass of the full model (Module 18's speculative decoding, without
    a separate draft model). Same placement, MTP off and on:

    | | generation tokens/s | drafts accepted |
    |---|---|---|
    | MTP off | {_off.get('tg_tok_s', float('nan')):.1f} | — |
    | MTP on, 2 deep | **{_on.get('tg_tok_s', float('nan')):.1f}** | {_on.get('draft_accepted', 0)} of {_on.get('draft_n', 0)} ({_acc:.0%}) |

    Measured: **{_on.get('tg_tok_s', 1) / _off.get('tg_tok_s', 1) - 1:+.0%}**. {_ideal}It doesn't: drafting
    costs a pass through the MTP layer per draft, and checking three tokens means the CPU computes three tokens'
    worth of experts instead of one, and they usually aren't the same experts. Prompt processing is unchanged
    ({_on.get('pp_tok_s', 0):.0f} vs {_off.get('pp_tok_s', 0):.0f} tokens/s): drafting only helps one-token-at-a-time
    generation.
    """)])
    return


@app.cell
def _(mo, sweep):
    _a, _b, _c = sweep.get("vulkan-ncmoe34", {}), sweep.get("vulkan-ncmoe34-128k", {}), sweep.get("vulkan-ncmoe34-128k-kvq8", {})
    _gi = lambda r: (r.get("vram_loaded_mib", 0) - r.get("vram_idle_mib", 0)) / 1024  # noqa: E731
    mo.md(f"""
    ## 5 · Long context

    Only the 10 attention layers keep a KV cache (Module 55, section 7: 20 KiB per token at f16), so context is
    cheap. The same placement (7 expert layers on the GPU) at three settings:

    | context | KV cache | VRAM used | generation tokens/s |
    |---|---|---|---|
    | 32,768 | f16 | {_gi(_a):.2f} GiB | {_a.get('tg_tok_s', 0):.1f} |
    | 131,072 | f16 | {_gi(_b):.2f} GiB | {_b.get('tg_tok_s', 0):.1f} |
    | 131,072 | q8_0 (`-ctk q8_0 -ctv q8_0`) | {_gi(_c):.2f} GiB | {_c.get('tg_tok_s', 0):.1f} |

    Four times the context costs {_gi(_b) - _gi(_a):.1f} GiB, and an 8-bit cache gives {_gi(_b) - _gi(_c):.1f} GiB of it
    back (about two expert layers' worth). Generation speed here is measured on a short prompt, so it doesn't show
    the cost of *using* a long context: Module 55's indexer caps each token at 2,048 attended tokens, which is what
    keeps that cost flat at 128k.
    """)
    return


@app.cell
def _(mo, sweep):
    _rows = [("Vulkan (ggml-org, b12973)", "vulkan-ncmoe29", "vulkan-ncmoe29-nomtp"),
             ("ROCm / HIP (ggml-org, b12973)", "rocm-ncmoe29", "rocm-ncmoe29-nomtp"),
             ("ROCm / HIP, compiled here for gfx1102 (ROCm 10.1)", "hip-ncmoe29", "hip-ncmoe29-nomtp"),
             ("Unsloth's build (b12966, Vulkan)", "unsloth-ncmoe29", None)]
    _t = []
    for _label, _on, _off in _rows:
        _r1, _r0 = sweep.get(_on, {}), sweep.get(_off, {}) if _off else {}
        _acc = f"{_r1.get('draft_accepted', 0)}/{_r1.get('draft_n', 0)}" if _r1.get("draft_n") else "—"
        _off_tg = f"{_r0['tg_tok_s']:.1f}" if "tg_tok_s" in _r0 else "—"
        _t.append(f"| {_label} | {max(_r1.get('pp_tok_s', 0), _r0.get('pp_tok_s', 0)):.0f} | "
                  f"{_off_tg} | {_r1.get('tg_tok_s', float('nan')):.1f} | {_acc} | "
                  f"{(_r1.get('vram_loaded_mib', 0) - _r1.get('vram_idle_mib', 0)) / 1024:.2f} GiB |")
    _rocm = sweep.get("rocm-ncmoe29", {})
    _hip, _vk = sweep.get("hip-ncmoe29", {}), sweep.get("vulkan-ncmoe29", {})
    _hipnote = "" if not _hip else f"""

    **The fix: compile it for this card.** `make build-llamacpp-hip` builds the same b12973 source with HIP for
    gfx1102 exactly, using the ROCm 10.1 SDK that ships (as pip packages) in the rocm/pytorch image the PyTorch
    notebooks already use; `make qwen4-up BACKEND=hip` serves it. Its drafts are accepted
    ({_hip.get('draft_accepted', 0)}/{_hip.get('draft_n', 0)}), so it keeps ROCm's prompt speed
    ({_hip.get('pp_tok_s', 0):.0f} tokens/s) *and* gets MTP's gain: {_hip.get('tg_tok_s', 0):.1f} tokens/s generating,
    against Vulkan's {_vk.get('tg_tok_s', 0):.1f}, for about 0.2 GiB more VRAM: the fastest of the four at both. Two checks before trusting it:
    `test-backend-ops -o MUL_MAT` (every matrix-multiply kernel against the CPU's, 2,845 cases) passes, and its
    next-token distributions are as close to the CPU build's as Vulkan's are (mean KL 0.022 vs 0.019 on 24 × 512
    WikiText tokens; perplexity 5.955, 5.944 and 5.936 for HIP, Vulkan and CPU). The three backends differ from
    each other by about that much because each rounds intermediate results its own way. Which part of ggml-org's
    image broke the draft path (its compiler, or the GPU targets it was built for) isn't pinned down here; a
    native build for the card you have is the first thing to try when a prebuilt backend misbehaves."""
    mo.md(f"""
    ## 6 · Four builds of llama.cpp

    Same model files, same placement (12 expert layers on the GPU), same prompts. ggml-org publishes each build
    for several GPU backends; Module 27 compared Vulkan and ROCm on small models that fit. Unsloth Studio installs
    its own build, which is ggml-org's code plus Unsloth's patches; here its `llama-server` binary is run directly
    with the same flags.

    | build | prompt tokens/s | generate, MTP off | generate, MTP on | drafts accepted | VRAM |
    |---|---|---|---|---|---|
    {chr(10).join(_t)}

    Three findings. **ROCm processes prompts {_rocm.get('pp_tok_s', 0) / max(sweep.get('vulkan-ncmoe29', {}).get('pp_tok_s', 1), 1):.1f}×
    faster** than Vulkan: prompt processing is big batched matrix multiplies, presumably where rocBLAS and the HIP
    kernels have the edge. **ROCm's MTP is
    broken in this build**: not one draft was accepted, so with MTP on it is *slower* than with it off. Its main
    model is fine (greedy output matches Vulkan's for the first ~25 tokens, then drifts as floating-point
    differences do). Only the draft path is wrong, the kind of backend-specific bug Module 54's section 9 warned
    about. And **Unsloth's build** is a little faster at generation and uses about 1 GiB less VRAM at the same
    placement. Of the three prebuilt builds, that makes it the fastest for chatting, and ggml-org's ROCm without MTP
    the best for long prompts.{_hipnote}
    """)
    return


@app.cell
def _(mo, sweep):
    _p, _c = sweep.get("unsloth-ncmoe34", sweep.get("vulkan-ncmoe34", {})), sweep.get("unsloth-ncmoe34-moecache2g", {})
    mo.md(f"""
    ## 7 · Testing a claim: the GPU expert cache

    Unsloth's Qwen4 page says its `--moe-cache-mib` option (a GPU-side cache for experts that live in system RAM,
    filled as tokens use them) nearly doubles generation speed on a 16 GB card: 127 vs 70 tokens/s. Module 55
    found the routing has the locality a cache needs: consecutive tokens share about half their experts. Measured
    here, with a 2 GiB cache at the placement that leaves room for it:

    | Unsloth's build, 7 expert layers on the GPU | generation tokens/s |
    |---|---|
    | without the cache | {_p.get('tg_tok_s', 0):.1f} |
    | `--moe-cache-mib 2048` | **{_c.get('tg_tok_s', 0):.1f}** |

    Slower. A plausible reason, not measured here: when an expert misses the cache, copying 3 MB of its weights over
    PCIe to compute one token costs more than letting the CPU compute it where it sits, and a 2 GiB cache holds
    about 5% of the 20 GiB of experts. The page's numbers were presumably measured on hardware with faster
    links and more cache; a claim about speed is a claim about a machine. (The option has a `--moe-cache-cpu-share`
    knob for exactly this trade, not explored here.)
    """)
    return


@app.cell
def _(RUNS, json, mo):
    quality = json.loads((RUNS / "quality.json").read_text()) if (RUNS / "quality.json").exists() else None
    mo.stop(quality is None, mo.md("*(run `quality.py` for sections 8 and 9)*"))
    _rows = []
    for _set, _label in (("thinking", "16 three-step word problems"), ("thinking_hard", "12 counting and modular-power problems")):
        for _m in ("off", "on"):
            _r = quality.get(_set, {}).get(_m)
            if _r:
                _rows.append(f"| {_label} | thinking {_m} | {_r['accuracy']:.0%} | {_r['mean_tokens']:.0f} | {_r['mean_seconds']:.0f} |")
    _h = quality.get("thinking_hard", {})
    _note = ""
    if "on" in _h and "off" in _h:
        _ratio = _h["on"]["mean_tokens"] / max(_h["off"]["mean_tokens"], 1)
        if _h["on"]["accuracy"] == _h["off"]["accuracy"]:
            _note = (f"The harder set didn't separate them either: {_h['on']['accuracy']:.0%} both ways. Look at the token "
                     f"counts instead. With thinking off, the model still writes out its working, as the answer itself "
                     f"({_h['off']['mean_tokens']:.0f} tokens per problem against {quality['thinking']['off']['mean_tokens']:.0f} "
                     f"on the easy set), and thinking adds only {_ratio - 1:.0%} more. A model trained to reason "
                     "reasons where it can, hidden or not: the switch decides where the working goes and how much "
                     "of it the model allows itself, more than whether it happens. A benchmark hard enough to "
                     "separate the modes would take hours at this speed.")
        else:
            _note = (f"On the harder set, thinking moves accuracy from {_h['off']['accuracy']:.0%} to "
                     f"**{_h['on']['accuracy']:.0%}** at {_ratio:.1f}× the tokens.")
    mo.md(f"""
    ## 8 · Thinking, or not

    Qwen4 is a hybrid: the chat template's `enable_thinking` switch decides whether it reasons before answering,
    and Qwen recommends different sampling for each mode (temperature 1.0 and no presence penalty when thinking;
    0.7, top-p 0.8 and presence penalty 1.5 when not). `quality.py` asked both modes two sets of generated problems
    with exact answers:

    | problems | mode | correct | tokens per answer | seconds per answer |
    |---|---|---|---|---|
    {chr(10).join(_rows)}

    The word problems are too easy to separate the modes: both get all of them, and with thinking on the model
    thinks for only a few hundred characters before answering. It decides how long to think. {_note} Tokens are
    time here, about 30 a second, so for lookups and chat turn thinking off (`"chat_template_kwargs": {{"enable_thinking": false}}` per
    request, or `--reasoning off` for the server), and leave it on for problems with steps.
    Module 26 trained a small model to reason; this is the trade at full size.
    """)
    return (quality,)


@app.cell
def _(Path, mo, quality):
    _v = quality.get("vision") if quality else None
    mo.stop(not _v)
    _img = Path("/cache/learnjax/coco/val2017") / _v["photo"]
    mo.vstack([mo.md("## 9 · Showing it a picture"),
               mo.hstack([mo.image(src=str(_img), width=260) if _img.exists() else mo.md(f"`{_v['photo']}`"),
                          mo.md(f"""
    > {_v['text']}

    The vision tower (`mmproj-BF16.gguf`, a Qwen3-VL encoder) turned the photo into
    **{_v['prompt_tokens']:,}** prompt tokens before the question; the whole answer took {_v['seconds']:.0f} s. Images
    are expensive context: one photo is a page of text's worth of tokens. Module 43 built a vision-language model;
    this is the same projector idea at full size.
    """)], widths=[1, 2])])
    return


@app.cell
def _(RUNS, mo, re):
    _d = RUNS / "engram"

    def _get(name, pattern):
        p = _d / f"{name}.txt"
        if not p.exists():
            return None
        m = re.findall(pattern, p.read_text())
        return m[-1] if m else None

    _ppl8 = _get("q8", r"Final estimate: PPL = ([\d.]+)")
    _ppl4 = _get("iq4", r"Mean PPL\(Q\)\s+:\s+([\d.]+)")
    _ratio = _get("iq4", r"Mean PPL\(Q\)/PPL\(base\)\s+:\s+([\d.]+ ±\s+[\d.]+)")
    _kld = _get("iq4", r"Mean\s+KLD:\s+([\d.]+)")
    _top = _get("iq4", r"Same top p:\s+([\d.]+)")
    _kld0 = _get("q8-again", r"Mean\s+KLD:\s+(-?[\d.]+)")
    _top0 = _get("q8-again", r"Same top p:\s+([\d.]+)")
    mo.stop(_ppl8 is None or _ppl4 is None, mo.md("*(run `engram_kld.sh` for section 10)*"))
    mo.md(f"""
    ## 10 · Does the engram's precision matter?

    The engram table can be stored at several precisions (Unsloth publishes BF16, Q8_0, Q5_1 and IQ4_NL), and since
    it lives in system RAM, a bigger one costs RAM and disk, not VRAM or speed (the sweep: same tokens/s with the
    Q8_0 table). `engram_kld.sh` scored the same 12,000 tokens of WikiText-103 twice with `llama-perplexity`, with
    every other weight identical: first with the Q8_0 table (relative error 0.005 against the original), saving
    every next-token distribution, then with the bundled IQ4_NL table (relative error 0.076), comparing:

    | engram table | size | perplexity | KL divergence from Q8_0 | same top token |
    |---|---|---|---|---|
    | Q8_0 | 21.8 GB | {_ppl8} | — | — |
    | Q8_0 again (noise floor) | 21.8 GB | — | {_kld0 or "—"} | {(_top0 + "%") if _top0 else "—"} |
    | IQ4_NL (bundled) | 11.5 GB | {_ppl4} | **{_kld}** | **{_top}%** |

    Two measures, two answers. **Perplexity can't tell the tables apart**: their ratio is {_ratio}, a difference
    smaller than its own uncertainty. **The next-token distributions can**: a mean KL divergence of {_kld} nats,
    and a different top token at {100 - float(_top):.0f}% of positions, well above the noise floor of the repeat run.
    Perplexity averages over all tokens, and the errors go both ways; KL looks at every distribution. Module 55
    saw why the effect is small but real: the engram gate is closed for most tokens, so the table's values reach
    the stream only where it opens, and there the 15× larger quantization error of IQ4_NL shows.

    **Is the bigger table worth keeping?** On what this module measured, no. Perplexity is unchanged, the sweep
    ran at the same speed (30.6 vs 30.7 tokens/s generated, same VRAM), and section 8's arithmetic was 100% right
    with the bundled table. What the KL numbers say is narrower: about 1 position in 17 picks a different top
    token, and the divergence is concentrated in a few positions (median KL 0.0065, 99th percentile 0.24). No task
    here was sensitive enough to show it. Keep the Q8_0 table when the *exact* output
    matters more than 10 GB of disk: a reference run that other quantizations are compared against (as here),
    greedy-decoded evaluations you want to reproduce against the BF16 model, or measuring the error of some other
    part of the model, where the table's error would otherwise mix in. Otherwise download it when needed: it is
    one 21.8 GB file.

    **Getting and using it.** Unsloth's `engram/` folder holds the same table at four precisions (BF16 41 GB,
    Q8_0 21.8 GB, Q5_1 15.4 GB, IQ4_NL 11.5 GB; its README gives each one's error). llama.cpp's `--ple FILE`
    loads one in place of the table in the quant's second file:

    ```bash
    make qwen4-download-engram                 # Q8_0 by default; ENGRAM=Q5_1 or BF16 for the others
    make qwen4-down && make qwen4-up ENGRAM=Q8_0
    ```

    `serve.sh` adds `--ple /cache/gguf/qwen4/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file` and keeps
    `-ot per_layer_token_embd=CPU`, so the table is memory-mapped from disk into system RAM as rows are needed. Budget
    RAM for it: with `NCMOE=29` about 15 GB of experts also live in RAM, so Q8_0 brings the total to about 37 GB
    of this machine's 62 GB, while BF16 would need about 56 GB and leave little for the page cache. Rerun
    `engram_kld.sh` once the Q8_0 file is back to repeat this section's measurement.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 11 · Using it

    The server speaks the OpenAI API on `http://127.0.0.1:8080` (Module 19's client code works unchanged) and
    Anthropic's Messages API too (Module 27's Claude Code setup). Settings worth remembering for this model on
    this machine:

    * `NCMOE=29` (12 expert layers on the GPU) is the most that leaves 3 GB free on an idle desktop (Vulkan); with
      the HIP build in everyday use `make qwen4-up` uses `NCMOE=30` (see the tuning note below). With a headless
      GPU, `NCMOE=25` would fit.
    * MTP on for Vulkan and for the native HIP build, the fastest here at both prompts and generation and what
      `make qwen4-up` serves by default (`BACKEND=vulkan` for the other); **off** for ggml-org's ROCm image, whose
      draft path is broken.
    * Tuned on the HIP build (`sweep.py --gen-runs 4 --copy-task`, configurations `hip-*`): prompt batches of
      1,024 tokens (`UBATCH=1024`) process prompts 35% faster at no cost to generation, for +0.3 GB of VRAM
      (2,048 crossed the watchdog). That left too little room: in everyday use the desktop's own VRAM grew and the
      total crossed the 14 GB watchdog mid-reply. Measured with the desktop running, only one more expert layer in
      RAM left real headroom, so `make qwen4-up` now uses `NCMOE=30 UBATCH=512` (12.9 GB at peak, over 1 GB below
      the watchdog; generation about 5% slower than at 29), and `UBATCH=1024` remains an option for long documents.
      The lesson: measure a placement's margin with the desktop as you actually use it, not on an idle one. The other ideas didn't pay: 2 drafted tokens per step beat
      1, 3 and 4 (longer drafts are accepted less often and each rejected token costs a verification); adding
      n-gram drafting next to MTP *slowed* a copy-heavy reply (35 vs 44 tokens/s); hipBLASLt, loading the weights
      into RAM instead of mapping the file, and busy-polling CPU threads changed nothing beyond run-to-run noise.
    * The card's memory clock: generation reads the GPU-side weights once per token, so it follows memory speed.
      Raising it from 1,125 to 1,200 MHz (`echo "m 1 1200"` into `pp_od_clk_voltage`, like the undervolt; it
      resets on reboot) took generation from 35.0 to 37.4 tokens/s (+7%), with prompts +1% and perplexity
      unchanged (5.9546); 1,250 MHz, the driver's limit, added nothing more. `serve.sh` warns when it isn't set.
    * Thinking on for multi-step problems, off for everything else; send it per request.
    * For a long document, an 8-bit KV cache buys back VRAM for one more expert layer at 128k.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 12 · Talking to it from the command line

    Anything that speaks OpenAI's Chat Completions API can use this server: point it at
    `http://127.0.0.1:8080/v1` with any non-empty key. The quickest check is curl:

    ```bash
    curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "What is 17*23?"}],
           "chat_template_kwargs": {"enable_thinking": false}}' | jq -r '.choices[0].message.content'
    ```

    Module 59 is about everything after that: curl, Simon Willison's `llm` and the `openai` package side by side,
    tool calling, structured output, images, batch throughput and search over your own files, all measured
    against this server.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"Put as many whole layers on the GPU as fit (-ngl)": "a",
                 "Keep every layer's shared weights on the GPU and move routed experts to RAM, layer by layer": "b",
                 "Quantize to 2 bits so the whole model fits in 16 GB": "c"},
        label="**Check yourself:** for a 36 GB mixture-of-experts file on a 16 GB card, which placement does this module use, and why?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("That's how dense models are split, and every token then waits for the CPU's layers in full. With "
                              "an MoE most bytes are experts a token mostly doesn't use, so those are the ones to move."), kind="warn"),
        "b": mo.callout(mo.md("Right: every token uses the shared 2.6 GiB, so it stays on the GPU; each token touches only 8 of "
                              "256 experts per layer, so experts are the cheapest bytes to leave in RAM."), kind="success"),
        "c": mo.callout(mo.md("Possible (Unsloth publishes 1- and 2-bit quants), but quality drops and the page warns they "
                              "loop. Section 3 shows the split costs speed, not quality."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(56))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Unsloth, [Qwen4 35B-A3B: How to Run Locally](https://unsloth.ai/docs/models/qwen4) — the quant table, the
      recommended sampling, and the claims section 7 tests.
    * ggml-org, [llama-server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) — every
      flag used here, the HTTP API, and the timing fields the sweep reads.
    * Leviathan, Kalman, Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
      — why checking k drafted tokens costs one pass, and when it pays.

    **Next:** Module 57 — Unsloth: fine-tuning on this card with PyTorch, against Module 20's JAX LoRA.
    """)
    return


if __name__ == "__main__":
    app.run()
