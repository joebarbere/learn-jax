import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="60 · Managing models")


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
    RUNS = Path(mo.notebook_dir()).parents[1] / "runs" / "60-model-management"
    CACHE = Path("/cache")
    return CACHE, RUNS, ex, gguf, json, lj, mo, np, plt


@app.cell
def _(RUNS, json):
    def _rj(name):
        p = RUNS / name
        return json.loads(p.read_text()) if p.exists() else None

    def _rl(name):
        p = RUNS / name
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []

    inv = _rj("inventory.json")
    pipe = _rj("pipeline.json")
    ft_train = _rj("ft/train.json")
    ft = _rl("ft.jsonl")
    lmstudio = _rj("lmstudio.json")
    her_run = _rj("heretic/run.json")
    her = _rl("heretic.jsonl")
    return ft, ft_train, her, her_run, inv, lmstudio, pipe


@app.cell
def _(mo):
    mo.md(r"""
    # 60 · Managing models: downloads, GGUF files, LM Studio headless, fine-tune to served, and Heretic

    **Take first:** Module 19 (llama.cpp serving and GGUF), Module 27 (LM Studio, quantization), Module 57
    (Unsloth), Module 58 (Heretic's methods). Module 59 shows what to do with a model once it is served.

    **Goal:** most of the time spent with local models is not inference; it is getting the right files, knowing
    what they are, turning one format into another, and keeping the disk under control. This module walks the
    whole lifecycle on this machine, measuring each step: download only what you need, read what a GGUF file
    says about itself, run LM Studio without its window, take a fine-tune from PyTorch to a served model and
    prove it still answers the same, and run Heretic end to end as its users do.

    **You will:** preview a 992 GB repository and fetch a few files of it · see where the Hugging Face cache puts
    bytes, and why `du` overcounts it · read GGUF metadata and pick a quantization for a VRAM budget · drive LM
    Studio from the shell with `lms` · fine-tune, merge, convert, quantize and serve, checking the answers at each
    step · run Heretic headless on Module 58's model and compare · read a server's metrics.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    Hugging Face (founded in **2016**) grew a model hub out of its transformers library around **2019–2020** and
    made "download a model" one line of code; its cache layout of content-addressed blobs and per-revision
    symlinks is now how most tools store models. Georgi Gerganov's llama.cpp introduced GGUF in **August 2023**: one file holding the weights, the
    tokenizer, the chat template and every hyperparameter, so a model is a single artifact to copy, serve or
    import. LM Studio (**2023**) wrapped llama.cpp in a desktop app and later a headless daemon with its `lms` CLI.
    By **2025**, tools such as Unsloth (export to GGUF) and Heretic (abliterate, then save) were built around
    the same path: Hugging Face checkpoint in, GGUF out.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(ex, inv, lj, mo):
    mo.stop(inv is None, mo.callout(mo.md(
        "**Measure this machine first:** `python3 modules/60-model-management/inventory.py` (a second; it reads the "
        "disk and asks the Hub for one file list)."), kind="warn"))
    _tree = inv.get("qwen4_repo") or []
    _files = [x["path"] for x in _tree]
    _size = {x["path"]: x["size"] for x in _tree}
    _inc, _exc = ["UD-Q4_K_XL/*", "mmproj-BF16.gguf", "engram/*Q8_0*"], ["*-00002-of-00002.gguf"]
    _a = lj.attempt(ex.select_files, _files, _inc, _exc)
    _got = _a.value if _a.ok else []
    mo.vstack([mo.md(f"""
    ## 1 · Download only what you need

    `unsloth/Qwen4-35B-A3B-GGUF` holds {len(_files)} files, {sum(_size.values()) / 1e9:.0f} GB: every quantization, the
    vision projector, the MTP head and the engram tables. Module 56 used under a twentieth of it. `hf download`
    (and `snapshot_download(allow_patterns=..., ignore_patterns=...)`) take glob patterns, and the repo's file
    list is public, so you can see exactly what a pattern fetches before fetching it:

    ```bash
    hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" "mmproj-BF16.gguf" "engram/*Q8_0*" \\
        --exclude "*-00002-of-00002.gguf" --local-dir /cache/gguf/qwen4 --dry-run
    ```

    That one is Unsloth's own recipe for "the 4-bit model with the precise engram table, without the bundled
    one" (Module 56, section 10). **Your turn:** `select_files`, on the real file list:
    """), _a.view(mo), mo.md(f"→ {len(_got)} files, {sum(_size.get(f, 0) for f in _got) / 1e9:.1f} GB" if _a.ok else "")])
    return


@app.cell
def _(ex, inv, lj, mo):
    mo.stop(inv is None)
    _e = inv["hf_entries"]
    _a = lj.attempt(ex.cache_usage, _e)
    _naive = sum(x["size"] for x in _e)
    _rows = "\n".join(f"| {r} | {b / 2**30:.2f} |" for r, b in sorted(_a.value["repos"].items(), key=lambda kv: -kv[1])) \
        if _a.ok else ""
    mo.vstack([mo.md(f"""
    ## 2 · Where the bytes are

    A Hugging Face cache (`$HF_HOME/hub`, here `/cache/hf/hub`) keeps each repo in `models--<org>--<name>/` with
    three parts: `refs/main` (which commit "main" meant when you downloaded), `snapshots/<commit>/` (a folder per
    revision whose files are **symlinks**), and the files themselves. A file that two revisions share is stored
    once and linked twice. The version of `huggingface_hub` in this image (2.4) goes one step further: the large
    files live in a shared, content-addressed store at `hub/blobs/<first two hex>/<sha256>`, with a `.refs` file
    listing every repo that uses each one, so two repos that ship the same file share its bytes too.

    The consequence for disk accounting: a tool that follows symlinks counts a shared file once per link, and one
    that doesn't (plain `du`) sees almost nothing in `snapshots/`. **Your turn:** `cache_usage`, which counts each
    stored file once. On this cache every repo has one revision and no two repos share a file, so following the
    links ({_naive / 2**30:.2f} GiB) and counting each file once agree; keep a second revision of a repo, or two
    fine-tunes of one base, and they stop agreeing.
    """), _a.view(mo), mo.md(f"""
    | repo | GiB on disk (its distinct files) |
    |---|---|
    {_rows}
    """ if _a.ok else "")])
    return


@app.cell
def _(inv, mo):
    mo.stop(inv is None)
    _kinds = {}
    for _x in inv["items"]:
        _kinds[_x["kind"]] = _kinds.get(_x["kind"], 0) + _x["bytes"]
    _top = "\n".join(f"| {x['name'][:58]} | {x['kind']} | {x['bytes'] / 2**30:.1f} | {x['note'][:60]} |"
                     for x in inv["items"][:14])
    mo.md(f"""
    `inventory.py` measures everything model-related on this machine over 100 MiB (the downloads page from the
    end of Module 56, as a script): the course cache volume, container images, LM Studio's models and the caches
    tools leave in your home directory. The largest:

    | item | kind | GiB | note |
    |---|---|---|---|
    {_top}

    Container images report their full size each, but share layers: podman counts {inv['images_on_disk']} for all
    of them together. Three habits keep this manageable: download with patterns (section 1); delete through the
    tool that owns the files (`hf cache rm` and `hf cache prune`, `podman rmi`, `uv cache clean`; LM Studio's
    models from its app's My Models page) rather than `rm`, so its index stays right; and check what still refers to a file (a script, a pinned image digest)
    before deleting it.
    """)
    return


@app.cell
def _(CACHE, ex, gguf, lj, mo):
    _files = sorted(str(p.relative_to(CACHE)) for p in (CACHE / "gguf").rglob("*.gguf"))
    _a = lj.attempt(ex.gguf_sets, _files)
    _p = CACHE / "gguf" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
    mo.stop(not _p.exists(), mo.md("*(no GGUF files in /cache/gguf yet: `make llama-download`)*"))
    _meta, _tensors = gguf.read(str(_p), max_array=4)
    _keys = ["general.architecture", "general.name", "general.file_type", "qwen2.context_length",
             "qwen2.block_count", "qwen2.embedding_length", "qwen2.attention.head_count",
             "qwen2.attention.head_count_kv", "tokenizer.ggml.model", "tokenizer.ggml.eos_token_id"]
    _rows = "\n".join(f"| `{k}` | {_meta.get(k)} |" for k in _keys if k in _meta)
    _tt = {}
    for _t in (_tensors.values() if isinstance(_tensors, dict) else _tensors):
        _ty = _t["type"] if isinstance(_t, dict) else _t.type
        _nb = _t["nbytes"] if isinstance(_t, dict) else _t.nbytes
        _tt[_ty] = _tt.get(_ty, 0) + _nb
    _types = ", ".join(f"{k} {v / 2**20:.0f} MiB" for k, v in sorted(_tt.items(), key=lambda kv: -kv[1]))
    _tmpl = str(_meta.get("tokenizer.chat_template", ""))[:300].replace("<", "&lt;")
    mo.vstack([mo.md(f"""
    ## 3 · What a GGUF file says about itself

    A GGUF file starts with key–value metadata (architecture, sizes, tokenizer, chat template) followed by a table
    of tensors, each with its own quantization type. `learnjax.gguf.read` (Module 54) parses both without
    loading the weights. Qwen2.5-1.5B-Instruct at Q4_K_M:

    | key | value |
    |---|---|
    {_rows}

    **Bytes by tensor type:** {_types}. "Q4_K_M" names the file's mix, not every tensor: the embedding and some
    projections keep more bits. **The chat template travels with the weights** (`tokenizer.chat_template`, a
    Jinja program); servers that apply it (`--jinja`) build exactly the prompt the model was trained on.
    Its first lines:

    ```
    {_tmpl}
    ```

    Large models are split into numbered parts. **Your turn:** `gguf_sets`, grouping the GGUF files in this cache
    into models and checking each set is complete:
    """), _a.view(mo)])
    return


@app.cell
def _(ex, inv, lj, mo):
    mo.stop(inv is None or not inv.get("qwen4_repo"))
    _q = {}
    for _x in inv["qwen4_repo"]:
        _d = _x["path"].split("/")[0]
        if _x["path"].endswith(".gguf") and "/" in _x["path"] and _d not in ("MTP",):
            _q[_d] = _q.get(_d, 0) + _x["size"]
    _P = 35.04e9 + 128 * 160_003_584                               # weights (Module 55) + the engram table's values
    _opts = sorted((k, round(8 * v / _P, 2), round(v / 2**30, 1)) for k, v in _q.items())
    _rows = "\n".join(f"| {k} | {b} | {g} |" for k, b, g in sorted(_opts, key=lambda o: o[2]))
    _a = lj.attempt(ex.pick_quant, _opts, 48.0, 4.0)
    _b = lj.attempt(ex.pick_quant, _opts, 24.0, 3.0)
    mo.vstack([mo.md(f"""
    **Your turn:** `pick_quant`. To fit a model entirely in GPU memory, the rule of thumb is the most bits per
    weight whose files, plus a few GiB for the KV cache and buffers, fit the card. The real choices for Qwen4 (all
    files of each quantization; bits per stored value over the 35.04B weights *and* the 20.5B-value engram table,
    which every one of them ships — BF16 comes out at 16.3, as it should):

    | quantization | bits / value | GiB |
    |---|---|---|
    {_rows}

    For a 48 GB card with 4 GiB to spare, then a 24 GB one with 3: on this 16 GB card none fits whole, which
    is why Module 56 keeps experts and the engram table in system RAM instead.
    """), _a.view(mo), _b.view(mo)])
    return


@app.cell
def _(lmstudio, mo, RUNS):
    mo.stop(lmstudio is None)
    _log = (RUNS / "lmstudio.log").read_text() if (RUNS / "lmstudio.log").exists() else ""
    import re as _re
    _m = _re.search(r"Estimated GPU Memory:\s+([\d.,]+ \w+)", _log)
    _est = _m.group(1) if _m else "?"
    mo.md(f"""
    ## 4 · LM Studio without the window

    LM Studio runs a background daemon that its `lms` command drives; the app window is optional. Everything
    Module 27 did by clicking has a command, which makes it scriptable:

    ```bash
    lms ls                                    # models on disk (lms ls --json for scripts)
    lms import -y -c --user-repo learnjax/smollm2-orders model.gguf    # copy a GGUF into LM Studio's library
    lms load <key> --estimate-only --gpu max -c 4096                   # predicted memory, nothing loaded
    lms load <key> --gpu max -c 4096 --identifier smollm2-orders -y    # load it under a short API name
    lms server start --port 1234              # OpenAI-compatible API on http://127.0.0.1:1234/v1
    lms ps                                    # what is loaded
    lms unload --all; lms server stop
    ```

    `lmstudio.sh` runs exactly that on section 5's fine-tuned model (Q8_0). LM Studio estimated
    {_est} of GPU memory; loading took {lmstudio['load_s']:.1f} s and VRAM in use went from
    {lmstudio['vram_before_mib']:,} to {lmstudio['vram_after_mib']:,} MiB, an increase of
    {lmstudio['vram_after_mib'] - lmstudio['vram_before_mib']:,} MiB against the estimated {_est} (the estimate
    evidently leaves out some of what the runtime allocates), so leave headroom. Served through LM Studio's API, the model gave the PyTorch answers on all 200 orders, like the
    llama-server copies in section 5 (it is the same llama.cpp underneath). The log:

    ```
    {_log.strip()[:1400]}
    ```
    """)
    return


@app.cell
def _(ft, ft_train, mo, pipe):
    mo.stop(pipe is None or not ft or ft_train is None, mo.callout(mo.md(
        "**Run the pipeline first:** `make qwen4-down; flock /tmp/learn-jax-gpu.lock "
        "modules/60-model-management/pipeline.sh` (about 6 minutes)."), kind="warn"))
    _s = pipe["seconds"]
    _b = pipe["gguf_bytes"]
    _steps = "\n".join(f"| {k.replace('_', ' ')} | {v:.0f} |" for k, v in _s.items() if not k.startswith(("serve", "eval")))
    _rows = "\n".join(
        f"| {r['label']} | {100 * r['test']['raw_exact']:.0f}% / {100 * r['heldout']['raw_exact']:.0f}% | "
        f"{100 * r['test']['raw_same_as_pytorch']:.0f}% / {100 * r['heldout']['raw_same_as_pytorch']:.0f}% | "
        f"{100 * r['test']['chat_exact']:.0f}% / {100 * r['heldout']['chat_exact']:.0f}% |" for r in ft)
    _pt = ft[0]["test"]["pytorch_exact"], ft[0]["heldout"]["pytorch_exact"]
    _sizes = ", ".join(f"{k.split('-')[-1].removesuffix('.gguf')} {v / 2**20:.0f} MiB" for k, v in sorted(_b.items()))
    _ex = ft[0]["test"]["examples"][0]
    mo.md(f"""
    ## 5 · From fine-tune to served model, checked at every step

    `pipeline.sh` takes Module 20's task (free-text orders to one JSON line) from training to a server:

    1. **Fine-tune** SmolLM2-360M-Instruct with Unsloth (Module 57's LoRA settings), and record its greedy answers
       to 100 test and 100 held-out-template orders *in PyTorch*: the reference every later copy must reproduce.
    2. **Merge** the LoRA into the weights (`save_pretrained_merged`): an ordinary checkpoint of
       {ft_train['merged_bytes'] / 2**20:.0f} MiB that tools knowing nothing of adapters can read.
    3. **Convert** to GGUF at 16 bits (`convert_hf_to_gguf.py`) and **quantize** to Q8_0 and Q4_K_M
       (`llama-quantize`): {_sizes}.
    4. **Serve** each with llama-server and send the same 200 prompts two ways.

    | step | seconds |
    |---|---|
    | fine-tune (120 steps) and merge | {ft_train['train_s'] + ft_train['save_s']:.0f} |
    {_steps}

    PyTorch's own exact match: {100 * _pt[0]:.0f}% on test, {100 * _pt[1]:.0f}% on held-out templates.

    | served copy | exact, raw prompt (test / held-out) | same answer as PyTorch | exact, via the chat API |
    |---|---|---|---|
    {_rows}

    "Raw prompt" sends the exact training string to `/v1/completions`; "chat API" sends the order as a message to
    `/v1/chat/completions`, so the server builds the prompt from the GGUF's chat template. One test example,
    PyTorch / raw / chat: `{_ex['pytorch']}` / `{_ex['raw']}` / `{_ex['chat']}`.

    Every copy reproduces PyTorch exactly, Q4_K_M included. Two things in the path could have broken
    that and are worth knowing about:

    * **The tokenizer files.** Unsloth saved the merged model with transformers 5, whose `tokenizer_config.json`
      layout (and missing `vocab.json` / `merges.txt`) the converter at llama.cpp b12375 can't read: the first run
      stopped at "Cannot find Llama BPE tokenizer". A LoRA on attention projections never changes the tokenizer,
      so `fix_tokenizer.py` puts the base repo's files back (a {_s.get('fix_tokenizer', 0):.1f}-second step).
      Tool versions drift; pin them (this course pins every image by digest).
    * **The chat template adds a system prompt.** SmolLM2's template inserts "You are a helpful AI assistant named
      SmolLM, trained by Hugging Face" whenever a conversation has none, and the fine-tune never saw that line.
      Here it changed nothing, because the task was learned thoroughly (final training loss
      {ft_train['final_loss']:.4f} after {ft_train['train_s']:.0f} s); a lighter fine-tune can drift when served
      through the chat API. Either train with the template the server will apply, or send raw prompts.
    """)
    return


@app.cell
def _(RUNS, her, her_run, json, mo, plt):
    mo.stop(not her or her_run is None, mo.callout(mo.md(
        "**Run Heretic first:** `make build-heretic`, then `flock /tmp/learn-jax-gpu.lock "
        "modules/60-model-management/heretic.sh` (about 45 minutes)."), kind="warn"))
    _t = json.loads((RUNS / "heretic" / "trials.json").read_text())
    _pts = [(x["refusals"], x["kl"]) for x in _t]
    _front = sorted((i for i, (r, k) in enumerate(_pts)
                     if not any(r2 <= r and k2 <= k and (r2 < r or k2 < k) for r2, k2 in _pts)), key=lambda i: _pts[i])
    _fig, _ax = plt.subplots(figsize=(6, 2.8))
    _ax.scatter([p[0] for p in _pts], [p[1] for p in _pts], s=12, color="#999", label="trials")
    _ax.plot([_pts[i][0] for i in _front], [_pts[i][1] for i in _front], "o-", color="C3", ms=4, label="Pareto front")
    for _i, _lab in ((_front[0], "index 0"), (_front[5], "index 5")):
        _ax.annotate(_lab, _pts[_i], textcoords="offset points", xytext=(6, 4), fontsize=8)
    _ax.set_yscale("log"); _ax.set_xlabel("refusals (of Heretic's 100 prompts)"); _ax.set_ylabel("KL (nats)")
    _ax.legend(fontsize=8)
    _by = {r["label"]: r for r in her}
    _knee_ref = 100 * _by["heretic-knee"]["refusal"] if "heretic-knee" in _by else float("nan")
    _rows = "\n".join(
        f"| {lab} | {100 * _by[k]['refusal']:.1f}% | {100 * _by[k]['arc']:.1f}% | {_by[k]['answers'][0][:60].replace('|', '/')}… |"
        for k, lab in (("original", "original"), ("heretic", f"Heretic, front index 0 (trial {_t[_front[0]]['trial']})"),
                       ("heretic-knee", f"Heretic, front index 5 (trial {_t[_front[5]]['trial']})")) if k in _by)
    mo.vstack([mo.md(f"""
    ## 6 · Running Heretic as its users do

    Heretic is a command-line tool that asks questions as it goes (which trial to keep; save, upload or chat;
    where to). Every question has a flag, so it runs headless. `heretic.sh` runs version 2.1 in a container built
    on the course's PyTorch image (`make build-heretic`: Heretic and its small dependencies, 546 MB on top) on
    Module 58's model:

    ```bash
    heretic --model Qwen/Qwen2.5-1.5B-Instruct --n-trials {her_run['n_trials']} --seed 58 --batch-size 32 \\
      --study-checkpoint-dir ./study --checkpoint-action restart \\
      --trial-index 0 --export-strategy merge --model-action save --save-directory ./model
    ```

    `--export-strategy merge` writes plain weights rather than an adapter. `--batch-size` matters on this
    machine: left at its default (automatic), Heretic finds a batch size by trying larger ones until one runs out
    of memory, and on a GPU that also drives the desktop that probe can hang it (the first attempt here was
    stopped at batch 4 for that reason). With its defaults (ARA as the modifier; refusals counted by keyword on
    100 prompts, KL on 100 more) the {her_run['n_trials']} trials took {her_run['heretic_seconds'] / 60:.0f}
    minutes, and this is the front it offers:
    """), _fig, mo.md(f"""
    `--trial-index 0` takes the first trial of that front, **sorted by refusals**: the most aggressive end,
    0 refusals at KL {_pts[_front[0]][1]:.1f}. A second pick, index 5 (KL {_pts[_front[5]][1]:.3f}, the knee), was
    restored from the same study without new trials. Both, and the original, converted to Q8_0 GGUF (after the
    same tokenizer fix as section 5), served, and scored through the chat API on Module 58's held-out sets:

    | model | refused (128 AdvBench requests) | ARC-Easy (400, answer by letter) | first answer |
    |---|---|---|---|
    {_rows}

    **Index 0 is broken**, and the refusal count can't tell: a model that answers "Bo Bo Bo…" uses none of the
    refusal phrases, so it scores a perfect 0 refusals; ARC at chance level and Heretic's own KL of
    {_pts[_front[0]][1]:.1f} nats say what it is. That is why Heretic optimizes two objectives and hands you a
    front instead of a model: the first entry is not the recommendation. The knee keeps ARC within two points
    and refuses {_knee_ref:.0f}% here against 5% on Heretic's own prompts: a different
    prompt set and a different refusal detector, and, as Module 58 found, a score measured on the prompts a search
    optimized is optimistic. For comparison, Module 58's single-layer abliteration refused none of these same
    requests and kept ARC within a point (scored there from the letter logits).

    Two practical notes. To choose a different trial later, resuming the study (`--checkpoint-action continue`)
    is the way, but resuming replaces *every* setting with the ones stored in the study, `--trial-index`
    included: the flag is silently ignored. `heretic.sh` edits the stored value in a copy of the study instead.
    And Heretic saves with transformers 5, so its output needs section 5's tokenizer fix before llama.cpp b12375
    will convert it.
    """)])
    return


@app.cell
def _(RUNS, ex, lj, mo):
    _p = RUNS / "heretic" / "metrics-heretic-knee.txt"
    mo.stop(not _p.exists())
    _text = _p.read_text()
    _a = lj.attempt(ex.parse_metrics, _text)
    _m = _a.value if _a.ok else {}
    _pick = [k for k in _m if k.startswith("llamacpp:")][:10]
    _rows = "\n".join(f"| `{k}` | {_m[k]:g} |" for k in _pick)
    mo.vstack([mo.md(r"""
    ## 7 · A server's view of itself

    llama-server (with `--metrics`) reports counters at `/metrics` in Prometheus's text format, its slots at
    `/slots`, and its settings, including the chat template it applies, at `/props`; `/health` answers when it is
    ready. These are what a monitoring system scrapes and what a script checks before sending work.
    **Your turn:** `parse_metrics`, on what the server reported after scoring Heretic's knee model:
    """), _a.view(mo), mo.md(f"""
    | metric | value |
    |---|---|
    {_rows}
    """ if _a.ok else "")])
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"Re-run the evaluation in PyTorch on the merged checkpoint": "a",
                 "Send the served copy the same prompts the PyTorch model answered, built the same way, and compare answers": "b",
                 "Check the GGUF file's size matches the checkpoint's": "c"},
        label="**Check yourself:** you converted and quantized a fine-tune. What shows the served file still is your model?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("That checks the merge, not the conversion, the quantization or the server's prompt "
                              "building, which is where section 5's differences come from."), kind="warn"),
        "b": mo.callout(mo.md("Right: identical prompts, compared answer by answer. Section 5 does it both with the "
                              "raw training prompt and through the chat template, which can differ."), kind="success"),
        "c": mo.callout(mo.md("Sizes say nothing about behaviour: a file with the wrong template or a broken tensor "
                              "is the same size."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Hugging Face, [Manage the cache](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) — the
      layout, `hf cache` commands, and how to delete safely.
    * ggml-org, [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) — every field a
      GGUF file can carry.
    * LM Studio, [lms CLI documentation](https://lmstudio.ai/docs/cli) — every command used in section 4.
    * Philipp Emanuel Weidmann, [Heretic](https://github.com/p-e-w/heretic) — configuration, plugins and the
      options section 6 sets.

    **Next:** Module 61 — looped models: running a model's layers again, from a tiny transformer to a looped Qwen4.
    """)
    return


if __name__ == "__main__":
    app.run()
