import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="55 · Qwen4's anatomy")


@app.cell
def _():
    import marimo as mo
    import json
    import sys
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np

    import learnjax as lj
    from learnjax import gguf

    ex = lj.load_exercises(mo.notebook_dir())
    sys.path.insert(0, str(mo.notebook_dir()))
    import models as M
    return M, Path, ex, gguf, jax, jnp, json, lj, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # 55 · Qwen4's anatomy: one model, five course modules

    **Take first:** Modules 17 (mixture of experts, multi-token prediction), 40 (Engram), 41 (Gated DeltaNet
    hybrids) and 44 (sparse attention). Module 54's tensor dumps come back here.

    **Goal:** Qwen4-35B-A3B, released in December 2026, is a model you can run on this machine (Module 56), and
    almost every part of it is something this course has already built: a 3 : 1 hybrid of Gated DeltaNet and
    attention, sparse attention with a learned indexer, a fine-grained mixture of experts, an Engram table and a
    multi-token-prediction head. One part is new: **hyper-connections**, four residual streams instead of one.
    There was no technical report when this module was written, so everything here is read from the source:
    llama.cpp's implementation (summarized in `ARCHITECTURE.md`, next to this notebook) and the weights themselves.

    **You will:** read the GGUF file's metadata and tensor table · count the parameters and settle what
    "35B-A3B" means · implement hyper-connections, the engram hash, block selection and the router · watch the real
    model route experts, pick attention blocks, weight its streams and gate its engram on a 4,300-token prompt ·
    train a tiny Qwen4 in JAX with parts switched off, one at a time.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    Qwen (Alibaba) published open-weight models from **2023** on. In **September 2025**, **Qwen3-Next** replaced
    three of every four attention layers with **Gated DeltaNet** (Yang, Kautz and Hatamizadeh, 2024: Module 41),
    put a sigmoid gate on attention's output (Qiu et al., 2025), and ran an 80-billion-parameter mixture of experts
    with 3 billion active. Qwen3.5 kept that design. Meanwhile **DeepSeek** published sparse attention with a
    learned "lightning indexer" (V3.2, **2025**: Module 44) and **Engram**, hashed n-gram memory beside the
    experts (**January 2026**: Module 40), and ByteDance proposed **hyper-connections** (Zhu et al., **2024**),
    widening the residual stream into several. **Qwen4** (December 2026) combines all of them in one model that
    fits on a desktop.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(M, Path, gguf, mo):
    MODEL = Path("/cache/gguf/qwen4/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    TABLE = MODEL.with_name(MODEL.name.replace("00001", "00002"))
    have_model = MODEL.exists()
    meta, tensors = gguf.read(MODEL, max_array=64) if have_model else ({}, {})
    if have_model:
        _m2, _t2 = gguf.read(TABLE)
        tensors = {**tensors, **_t2}
    INSPECT = M.RUNS / "inspect"
    have_inspect = (INSPECT / "long" / "taps" / "index.txt").exists()
    mo.stop(not have_model, mo.callout(mo.md(
        "**Download the model first:** `modules/56-llamacpp-qwen4/serve.sh download` (~37 GB). The exercises below "
        "work without it."), kind="warn"))
    return INSPECT, have_inspect, have_model, meta, tensors


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · Read the file

    Module 54 showed that a GGUF file starts with key–value metadata naming the architecture and every
    hyperparameter. Qwen4's is `qwen4exp`, and its metadata is a compact description of the whole design:
    """)
    return


@app.cell
def _(meta, mo):
    _keys = ["general.architecture", "qwen4exp.block_count", "qwen4exp.embedding_length",
             "qwen4exp.attention.head_count", "qwen4exp.attention.head_count_kv", "qwen4exp.attention.key_length",
             "qwen4exp.full_attention_interval", "qwen4exp.attention.indexer.top_k",
             "qwen4exp.expert_count", "qwen4exp.expert_used_count", "qwen4exp.expert_feed_forward_length",
             "qwen4exp.ssm.state_size", "qwen4exp.hyper_connection.count", "qwen4exp.hyper_connection.low_rank",
             "qwen4exp.ple.layers", "qwen4exp.ple.ngram_size", "qwen4exp.ple.heads_per_ngram",
             "qwen4exp.nextn_predict_layers", "qwen4exp.context_length"]
    _rows = "\n".join(f"| `{k}` | `{meta.get(k)}` |" for k in _keys)
    mo.md(f"| key | value |\n|---|---|\n{_rows}")
    return


@app.cell
def _(meta, mo, np, plt):
    _rl = meta["qwen4exp.attention.recurrent_layers"]
    _n = len(_rl)
    _fig, _ax = plt.subplots(figsize=(8, 1.5))
    for _i, _r in enumerate(_rl):
        _c = "#4c78a8" if _r else "#e45756"
        if _i == _n - 1:
            _c = "#999999"
        _ax.add_patch(plt.Rectangle((_i, 0), 0.9, 1, color=_c))
    _ax.add_patch(plt.Rectangle((1, 1.1), 0.9, 0.3, color="#54a24b"))
    _ax.text(2.2, 1.12, "engram (layer 1)", fontsize=8)
    _ax.set_xlim(0, _n); _ax.set_ylim(0, 1.6); _ax.set_yticks([])
    _ax.set_xticks(np.arange(0, _n, 4) + 0.45, np.arange(0, _n, 4))
    _ax.set_xlabel("layer   (blue: Gated DeltaNet · red: attention with the indexer · grey: MTP head)")
    _attn = [i for i, r in enumerate(_rl[:-1]) if not r]
    mo.vstack([_fig, mo.md(
        f"{_n - 1} layers plus one multi-token-prediction layer. Attention at layers {_attn}: every fourth, as "
        f"`full_attention_interval = 4` says; the other {sum(_rl[:-1])} are Gated DeltaNet. Every layer, "
        "of either kind, ends in a mixture of experts.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · Where the bytes are

    The tensor table lists every weight with its shape and storage type, so the file's 36 GB can be split by
    what the weights *do*. This is the table Module 56 plans memory with.
    """)
    return


@app.cell
def _(mo, np, plt, tensors):
    def _kind(n):
        if "_exps" in n:
            return "routed experts"
        if n.startswith("per_layer_token_embd"):
            return "engram table"
        if "shexp" in n:
            return "shared experts"
        if n.startswith("blk.40."):
            return "MTP layer"
        if "ssm" in n or "attn_qkv_gate" in n:
            return "Gated DeltaNet"
        if any(s in n for s in ("attn_q", "attn_k", "attn_v", "attn_output", "indexer")):
            return "attention + indexer"
        if "hc_" in n:
            return "hyper-connections"
        if n.startswith(("token_embd", "output.")):
            return "embedding + head"
        return "norms, router, engram mixer"

    by_kind = {}
    for _n, _t in tensors.items():
        by_kind[_kind(_n)] = by_kind.get(_kind(_n), 0) + _t["nbytes"]
    _items = sorted(by_kind.items(), key=lambda kv: kv[1])
    _fig, _ax = plt.subplots(figsize=(7, 2.8))
    _ax.barh([k for k, _ in _items], [v / 2**30 for _, v in _items], color="#4c78a8")
    for _i, (_k, _v) in enumerate(_items):
        _ax.text(_v / 2**30 + 0.2, _i, f"{_v / 2**30:.2f}", va="center", fontsize=8)
    _ax.set_xlabel("GiB in the UD-Q4_K_XL files")
    _tot = sum(by_kind.values())
    _dense = _tot - by_kind["routed experts"] - by_kind["engram table"]
    mo.vstack([_fig, mo.md(
        f"Of {_tot / 2**30:.1f} GiB, the routed experts are {by_kind['routed experts'] / _tot:.0%} and the engram "
        f"table {by_kind['engram table'] / _tot:.0%}. Everything every token uses (attention, delta-net, shared "
        f"experts, hyper-connections, embedding, head) is **{_dense / 2**30:.1f} GiB**. That split is what lets a "
        "16 GB card run a 36 GB file: the small always-used part on the GPU, as many experts as fit next to it, "
        "and the rest in system RAM (Module 56).")])
    return (by_kind,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · How many parameters, really?

    Reports about Qwen4 disagreed: 35 billion parameters or 56; 3 billion active per token or 3.8. The weights
    settle it. **Total** counts every weight except the engram table (a lookup memory, not computation, and
    reported separately) and the MTP layer (only used for drafting). **Active** is what one token touches: 8 of 256
    routed experts in each layer, everything else in the layers, and the output head (the embedding lookup reads
    one row, so it doesn't count).

    **Your turn:** `count_params`.
    """)
    return


@app.cell
def _(Path, ex, gguf, lj, meta, mo, np, tensors):
    _a = lj.attempt(ex.count_params, tensors, meta.get("qwen4exp.block_count", 41) - 1, 256, 8)
    _msg = mo.md("")
    if _a.ok:
        _total, _active = _a.value
        _engram = 1
        for _d in tensors["per_layer_token_embd.weight"]["ne"]:
            _engram *= _d
        _mm = gguf.read(Path("/cache/gguf/qwen4/mmproj-BF16.gguf"))[1]
        _vision = sum(int(np.prod(t["ne"])) for t in _mm.values())
        _msg = mo.md(
            f"**{_total / 1e9:.2f} B** total and **{_active / 1e9:.2f} B** active: \"35B-A3B\" is exact. The engram "
            f"table adds {_engram / 1e9:.1f} B values, and the vision tower ({_vision / 1e9:.2f} B, in `mmproj`) and the "
            "MTP layer more; counting all of them is how a report reaches \"56B\". Nothing in the shapes supports 3.8 B "
            "active: "
            "the only way there is to count the embedding table as active too, which a lookup isn't.")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · Hyper-connections: four residual streams

    Every model in this course so far had one residual stream: each block reads it (through a norm) and adds its
    output back. Hyper-connections (Zhu et al., 2024) keep **several** streams, here 4 copies of the 2,048-wide
    state, and let the model learn how each block reads from and writes to them. Qwen4's version, read from
    llama.cpp (`ARCHITECTURE.md`):

    * **read**: RMS-normalize each stream with its own gains, flatten the four into one 8,192-vector, pass it
      through a small low-rank network (8,192 → 256 → 8,192) that produces a sigmoid gate per stream and
      channel, and average the gated streams. The block sees one 2,048-vector, as before.
    * **write**: the same low-rank pass also produces 4 logits, `inject`; stream *s* gets the block's output times
      2σ(inject_s). A logit of 0 is a plain residual add; −∞ skips that stream, +∞ doubles the write.

    So different streams can carry different mixtures of what earlier blocks wrote, and each block can choose,
    *per token*, what it reads. (The paper also learns a stream-to-stream mixing matrix; Qwen4 doesn't.) The
    price is width: four streams make the residual 4× bigger to carry between blocks.

    **Your turn:** `hc_combine`, then `hc_mix`. The cell checks them against `models.py`'s versions.
    """)
    return


@app.cell
def _(M, ex, jax, jnp, lj, mo, np):
    _cfg = M.CONFIG
    _p = M.init(jax.random.key(1), _cfg)["layers"][0]["mix_hc"]
    _p = {**_p, "up": jax.random.normal(jax.random.key(2), _p["up"].shape) * 0.1,
          "inject": jax.random.normal(jax.random.key(3), _p["inject"].shape) * 0.1}
    _X = jax.random.normal(jax.random.key(4), (2, 7, 4, _cfg["d"])) * 2
    _y = jax.random.normal(jax.random.key(5), (2, 7, _cfg["d"]))
    _ref_m, _ref_inj = M.hc_mix(_p, _X, _cfg)
    _a = lj.attempt(ex.hc_combine, _X, _y, _ref_inj)
    _b = lj.attempt(ex.hc_mix, _X, _p["norm"], _p["down"], _p["up"], _p["inject"])
    _lines = []
    if _a.ok:
        _lines.append(f"`hc_combine` matches: {np.allclose(_a.value, M.hc_combine(_X, _y, _ref_inj), atol=1e-5)}")
    if _b.ok:
        _m, _inj = _b.value
        _lines.append(f"`hc_mix` matches: {np.allclose(_m, _ref_m, atol=1e-4) and np.allclose(_inj, _ref_inj, atol=1e-4)}")
    mo.vstack([_a.view(mo), _b.view(mo), mo.md(" · ".join(_lines))])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Watching the real model write

    `inspect_qwen4.sh` ran a 4,264-token scene from *Coriolanus* through the real model on the CPU, with Module 54's
    `dump-logits` capturing tensors by the names llama.cpp gives them. `hc_inject-L` is one of them. llama.cpp
    reuses that name for both of a layer's writes, so the file holds the second, the mixture of experts' write.
    Here is 2σ(inject), averaged over the scene, for every layer and stream:
    """)
    return


@app.cell
def _(INSPECT, have_inspect, mo, np, plt):
    mo.stop(not have_inspect, mo.md("*(run `modules/55-qwen4-anatomy/inspect_qwen4.sh` to see the real model)*"))
    from learnjax.gguf import read_dump as _read

    taps = _read(INSPECT / "long" / "taps")
    short_taps = _read(INSPECT / "short" / "taps")
    T_long = int(np.fromfile(INSPECT / "long" / "tokens.i32", np.int32).size)
    _layers = sorted(int(k.split("-")[1]) for k, v in taps.items() if k.startswith("hc_inject-") and v.shape == (T_long, 4))
    _w = np.stack([2 / (1 + np.exp(-taps[f"hc_inject-{L}"])) for L in _layers])          # (L, T, 4)
    _fig, (_a1, _a2) = plt.subplots(1, 2, figsize=(9, 2.8), gridspec_kw={"width_ratios": [3, 1]})
    _im = _a1.imshow(_w.mean(1).T, aspect="auto", cmap="viridis", vmin=0, vmax=2)
    _a1.set_xlabel("layer"); _a1.set_ylabel("stream"); _a1.set_xticks(range(0, len(_layers), 4), _layers[::4])
    _a1.set_title("mean write weight 2σ(inject)", fontsize=9)
    plt.colorbar(_im, ax=_a1)
    _a2.hist(_w.reshape(-1, 4), bins=40, range=(0, 2), histtype="step", label=[f"stream {s}" for s in range(4)])
    _a2.set_xlabel("2σ(inject), every token"); _a2.legend(fontsize=6); _a2.set_yticks([])
    _sm = _w.mean((0, 1))
    mo.vstack([_fig, mo.md(
        f"The streams are not copies. Averaged over all layers and tokens the four write weights are "
        f"{', '.join(f'{v:.2f}' for v in _sm)}: two streams take most of each expert block's output, one takes "
        "much less, and the weights move per token (the histograms span the whole range from 0 to 2). Some layers "
        "write almost nothing to some streams.")])
    return T_long, short_taps, taps


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · The engram: hashed bigrams and trigrams

    Module 40 built Engram: a big table read by hashing the last few tokens, so the model can look up what it
    "knows" about a phrase instead of recomputing it. Qwen4 reads one at layer 1: 16 hash heads, 8 over bigrams
    (this token and the one before) and 8 over trigrams, each into its own prime-sized slice of a 160-million-row
    table of 128-wide vectors. Per token: 16 rows, 2,048 numbers. The hash is integer arithmetic with wraparound,
    so it must be computed exactly, and a document separator cuts the window: what came before it can't leak in.

    **Your turn:** `engram_rows`, with Qwen4's own multipliers, checked against `models.engram_rows` on detective
    text.
    """)
    return


@app.cell
def _(M, ex, lj, mo, np):
    from learnjax.data import detective_corpus as _dc

    _toks = _dc()["val"][:2000].astype(np.int64)
    _sizes = M.head_sizes(4, M.CONFIG["engram_rows"])
    _a = lj.attempt(ex.engram_rows, _toks, M.MULTIPLIERS, _sizes, 0)
    _msg = mo.md("")
    if _a.ok:
        _ref = M.engram_rows(_toks, 4, M.CONFIG["engram_rows"], eos=0)
        _bi = np.unique(_ref[:, 0]).size
        _msg = mo.md(f"Matches the reference on all {len(_toks):,} positions: **{bool((np.asarray(_a.value) == _ref).all())}**. "
                     f"Bigram head 0 used {_bi:,} distinct rows of its {_sizes[0]:,}.")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(Path, have_inspect, mo, np, plt, short_taps, taps):
    mo.stop(not have_inspect)
    _d = Path(mo.notebook_dir()).parents[1] / "runs" / "55-qwen4-anatomy" / "inspect" / "short"
    _ids = np.fromfile(_d / "tokens.i32", np.int32)
    _g = short_taps["ple_gate-1"].reshape(len(_ids), -1)                       # (T, 4 streams)
    _G = taps["ple_gate-1"].reshape(-1, 4)
    _pieces = _d / "pieces.txt"
    _labels = _pieces.read_text().splitlines() if _pieces.exists() else [str(i) for i in _ids]
    _txt = (_d.parent / "short.txt").read_text()
    _fig, _ax = plt.subplots(figsize=(8, 2.4))
    _ax.bar(range(len(_ids)), _g.max(1), color="#54a24b")
    _ax.set_xticks(range(len(_ids)), _labels, rotation=90, fontsize=6)
    _ax.set_ylabel("engram gate (max over streams)")
    _top = np.argsort(-_g.max(1))[:3]
    mo.vstack([mo.md(f"The gate on *\"{_txt}\"*, token by token:"), _fig, mo.md(
        f"On the long scene the gate averages **{_G.mean():.3f}**, with 95% of (token, stream) values below "
        f"{np.percentile(_G, 95):.2f}: the engram is closed most of the time and opens for a few positions "
        f"(here positions {sorted(_top.tolist())}). That is the design working as intended: a lookup the model "
        "consults when a phrase matches something it stored, and otherwise ignores. Module 56 measures whether "
        "storing the table at higher precision changes the model's answers.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6 · Sparse attention: blocks chosen by an indexer

    Module 44 met DeepSeek's lightning indexer: a cheap scorer that decides which past tokens each query attends
    to. Qwen4 scores **blocks**: every 4 consecutive keys are averaged into one pooled indexer key, a 4-head ReLU
    scorer rates each block for each query, and attention keeps the top 512 blocks (2,048 tokens), plus the
    query's own unfinished block. Attention itself then runs at full resolution over the kept tokens. Below
    about 2,000 tokens of context nothing is dropped; at 1 million, 99.8% is.

    **Your turn:** `block_select` turns block scores into the attention mask.
    """)
    return


@app.cell
def _(M, ex, jax, lj, mo, np):
    _T, _pool, _keep = 32, 4, 3
    _s = jax.random.normal(jax.random.key(6), (2, _T, _T // _pool))
    _a = lj.attempt(ex.block_select, _s, _T, _pool, _keep)
    _msg = mo.md("")
    if _a.ok:
        _same = bool((np.asarray(_a.value) == np.asarray(M.block_select(_s, _T, _pool, _keep))).all())
        _msg = mo.md(f"Matches the reference mask: **{_same}**. Query 31 attends to "
                     f"{int(np.asarray(_a.value)[0, 31].sum())} of 32 keys.")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(T_long, have_inspect, mo, np, plt, taps):
    mo.stop(not have_inspect)
    _layers = sorted(int(k.split("-")[1]) for k in taps if k.startswith("indexer_top_k-"))
    _nb = T_long // 4
    _img = np.zeros((len(_layers), _nb + 1))
    for _i, _L in enumerate(_layers):
        _sel = taps[f"indexer_top_k-{_L}"][-1]
        _img[_i, _sel[(_sel >= 0) & (_sel <= _nb)]] = 1
    _fig, _ax = plt.subplots(figsize=(9, 2.4))
    _ax.imshow(_img, aspect="auto", cmap="Greys", interpolation="nearest")
    _ax.set_yticks(range(len(_layers)), _layers, fontsize=7); _ax.set_ylabel("layer")
    _ax.set_xlabel(f"block of 4 tokens (0 = start of the scene, {_nb} = the last)")
    _recent = np.mean([np.mean(taps[f"indexer_top_k-{L}"][-1] * 4 >= T_long - 512) for L in _layers])
    _a, _b = set(taps[f"indexer_top_k-{_layers[0]}"][-1]), set(taps[f"indexer_top_k-{_layers[-1]}"][-1])
    mo.vstack([mo.md(f"What the **last** token of the {T_long:,}-token scene kept, in each attention layer (black = kept):"), _fig, mo.md(
        f"Each layer keeps 512 of {_nb + 1:,} blocks, a bit under half the scene, and they are spread over the whole "
        f"text: on average only {_recent:.0%} come from the most recent 512 tokens. It isn't a sliding window. "
        f"Layers choose differently ({len(_a & _b) / len(_a):.0%} of layer {_layers[0]}'s blocks are also "
        f"layer {_layers[-1]}'s), so each attention layer has its own view of what matters.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7 · Gated DeltaNet, and what it saves

    Thirty of the forty layers carry no KV cache at all. Each keeps a fixed-size state per head (a 128 × 128
    matrix, Module 41's delta rule with a decay) and updates it once per token, so its memory doesn't grow with
    the context. Qwen4's one change from Qwen3.5's version is a sigmoid instead of SiLU on the output gate.
    The cell below is the memory arithmetic that makes 1 million tokens of context plausible on a desktop.
    """)
    return


@app.cell
def _(meta, mo):
    _attn = 10
    _kv_tok = _attn * 2 * meta["qwen4exp.attention.head_count_kv"] * meta["qwen4exp.attention.key_length"] * 2
    _state = 30 * 32 * 128 * 128 * 4
    _dense_kv = 40 * 2 * 2 * 256 * 2
    _rows = "\n".join(
        f"| {n:,} | {n * _kv_tok / 2**30:.2f} GiB | {_state / 2**20:.0f} MiB | {n * _dense_kv / 2**30:.2f} GiB |"
        for n in (32_768, 131_072, 1_048_576))
    mo.md(f"""
    | context | KV cache (10 attention layers, f16) | delta-net state (30 layers, f32) | if all 40 layers were attention |
    |---|---|---|---|
    {_rows}

    {_kv_tok / 1024:.0f} KiB per token for the KV cache, a fixed {_state / 2**20:.0f} MiB for the delta-net
    state, and the indexer's cache on top (one 128-wide key per token, pooled per block). Module 56 measures the
    real buffers.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8 · The mixture of experts

    Every layer routes each token to 8 of 256 experts (SwiGLU, width 512) with a softmax over all 256, keeping the
    top 8 and renormalizing their weights to sum to 1, and adds a shared expert through a sigmoid gate. Module
    17 built the same thing with 16 experts.

    **Your turn:** `moe_route`.
    """)
    return


@app.cell
def _(M, ex, jax, lj, mo, np):
    _logits = jax.random.normal(jax.random.key(7), (64, 256)) * 2
    _a = lj.attempt(ex.moe_route, _logits, 8)
    _msg = mo.md("")
    if _a.ok:
        _top, _w = _a.value
        _probs = jax.nn.softmax(_logits, -1)
        _rw, _rt = jax.lax.top_k(_probs, 8)
        _ok = bool((np.asarray(_top) == np.asarray(_rt)).all()) and np.allclose(_w, _rw / _rw.sum(-1, keepdims=True), atol=1e-6)
        _msg = mo.md(f"Matches softmax → top-8 → renormalize: **{_ok}**.")
    mo.vstack([_a.view(mo), _msg])
    return


@app.cell
def _(T_long, have_inspect, mo, np, plt, taps):
    mo.stop(not have_inspect)
    _layers = sorted(int(k.split("-")[1]) for k, v in taps.items() if k.startswith("ffn_moe_topk-") and v.shape[0] == T_long)
    _used, _hot, _stick = [], [], []
    for _L in _layers:
        _k = taps[f"ffn_moe_topk-{_L}"]
        _c = np.bincount(_k.reshape(-1), minlength=256)
        _used.append((_c > 0).sum())
        _hot.append(_c.max() / T_long)
        _stick.append(np.mean([len(set(_k[i]) & set(_k[i + 1])) / 8 for i in range(T_long - 1)]))
    _fig, _ax = plt.subplots(1, 2, figsize=(9, 2.6))
    _c20 = np.bincount(taps[f"ffn_moe_topk-{_layers[20]}"].reshape(-1), minlength=256)
    _ax[0].bar(range(256), np.sort(_c20)[::-1] / T_long, width=1.0, color="#4c78a8")
    _ax[0].set_xlabel(f"expert, busiest first (layer {_layers[20]})"); _ax[0].set_ylabel("share of tokens")
    _ax[1].plot(_layers, _stick, "o-", ms=3, label="consecutive tokens' top-8 overlap")
    _ax[1].plot(_layers, _hot, "s-", ms=3, label="busiest expert's share of tokens")
    _ax[1].axhline(8 / 256, color="gray", ls="--", lw=0.8)
    _ax[1].set_xlabel("layer"); _ax[1].legend(fontsize=7); _ax[1].set_ylim(0, 1.05)
    mo.vstack([_fig, mo.md(f"""
    On the scene, each layer used between {min(_used)} and {max(_used)} of its 256 experts. Two things stand out.
    In most layers one expert is chosen for almost every token (its share is up to {max(_hot):.0%}), a second,
    always-on expert beside the explicit shared one. And consecutive tokens share **{np.mean(_stick):.0%}** of
    their 8 experts on average, against {8 / 256:.0%} if routing were random (dashed line): routing has strong
    locality. Both matter for Module 56: the hot experts are worth keeping on the GPU, and an expert fetched for
    one token is likely to be needed for the next.
    """)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9 · Multi-token prediction

    The 41st layer is a full layer (attention and experts) that reads the trunk's final streams plus the embedding
    of the next token and predicts the one after. Training with it improves the trunk (Module 17); at inference,
    llama.cpp uses it to *draft* tokens for speculative decoding (Module 18), chained two deep. Module 56 measures
    it: on this card's Vulkan backend about half the drafts are accepted, worth +26% generation speed.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 10 · A tiny Qwen4, with parts switched off

    `models.py` builds the whole design at 1/10 of the width and 1/5 of the depth: 8 layers (attention at 3 and 7),
    4 streams, 16 experts (top 2) plus a shared one, an engram at layer 1, an indexer keeping 8 blocks of 4 (so a
    256-token window is sparse, as a 10,000-token one is for the real model). `train.py` trained it on Module 16's
    detective corpus for 2,000 steps, four times: whole, without hyper-connections (one plain residual stream),
    without the engram, and with every layer dense attention instead of Gated DeltaNet. Same data, seed and steps.
    """)
    return


@app.cell
def _(M, json, mo, np, plt):
    _names = {"full": "full tiny Qwen4", "no-hc": "one residual stream", "no-engram": "no engram",
              "dense": "all attention (no delta-net)"}
    _runs = {}
    for _n in _names:
        _p = M.RUNS / _n / "metrics.jsonl"
        if _p.exists() and (M.RUNS / _n / "config.json").exists():
            _runs[_n] = ([json.loads(l) for l in _p.read_text().splitlines()],
                         json.loads((M.RUNS / _n / "config.json").read_text()))
    mo.stop(not _runs, mo.md("*(run `modules/55-qwen4-anatomy/train.py` to train the tiny models, ~1 hour)*"))
    _fig, _ax = plt.subplots(figsize=(6.5, 2.8))
    for _n, (_rows, _c) in _runs.items():
        _ax.plot([r["step"] for r in _rows], [r["val"] for r in _rows], label=_names[_n])
    _ax.set_xlabel("step"); _ax.set_ylabel("validation loss"); _ax.set_ylim(top=5.0); _ax.legend(fontsize=7)
    _ax.grid(alpha=0.3)
    _full = _runs.get("full", (None, None))[0]
    _tab = "\n".join(
        f"| {_names[n]} | {c['params'] / 1e6:.1f} M | {c['active'] / 1e6:.2f} M | **{r[-1]['val']:.3f}** | "
        f"{(r[-1]['val'] - _full[-1]['val']):+.3f} | {c['train_s'] / 60:.1f} min |" if _full else ""
        for n, (r, c) in _runs.items())
    mo.vstack([_fig, mo.md(f"| variant | params | active | final val loss | vs full | time |\n|---|---|---|---|---|---|\n{_tab}")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    Read the differences with care. One seed per variant, 2,000 steps, 20 million parameters: on runs this size,
    changing only the seed typically moves the final loss by one or two hundredths of a nat, so only differences
    well beyond that mean anything. Small models are also where some of these parts are *expected* not to help: hyper-connections
    and Engram were proposed for models with billions of parameters and trillions of tokens, and Gated DeltaNet
    trades a little quality for memory that only matters at long context. What the tiny model does show is that
    the parts compose, train together, and can each be removed cleanly, which is how the people who built Qwen4
    would have tested them, at a scale this machine can't reach.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"About 35 billion: the routed experts are stored and computed on every token": "a",
                 "About 3.3 billion: 8 of 256 experts per layer, plus everything shared, plus the output head": "b",
                 "About 56 billion: the engram table is read for every token": "c"},
        label="**Check yourself:** how many of Qwen4-35B-A3B's weights does one token's forward pass multiply with?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("All 35 billion are *stored*, but the router sends each token to 8 of 256 experts per layer."),
                        kind="warn"),
        "b": mo.callout(mo.md("Right: section 3's count. The engram adds 2,048 looked-up numbers per token, not a matrix "
                              "multiply over its 20 billion."), kind="success"),
        "c": mo.callout(mo.md("The engram is a lookup: 16 rows of 128 per token, out of 160 million rows."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(55))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * ggml-org, [`src/models/qwen4exp.cpp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen4exp.cpp)
      — the implementation this module reads, about 1,500 lines; `ARCHITECTURE.md` summarizes it with line numbers.
    * Hugging Face, [Welcome Qwen 4](https://huggingface.co/blog/qwen4) — the release post; compare its numbers with
      section 3's.
    * Defa Zhu et al., [Hyper-Connections](https://arxiv.org/abs/2409.19606) — the paper behind section 4, with the
      learned stream-mixing matrix Qwen4 leaves out.
    * Qwen team, [Qwen3-Next-80B-A3B model card](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) — the
      model that introduced the 3 : 1 delta-net/attention design Qwen4 keeps.
    * Sebastian Raschka, [The Big LLM Architecture Comparison](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
      — side-by-side diagrams of the 2025–2026 open models these parts come from.

    **Next:** Module 56 — llama.cpp in depth: serving Qwen4 on this 16 GB card, and measuring every setting.
    """)
    return


if __name__ == "__main__":
    app.run()
