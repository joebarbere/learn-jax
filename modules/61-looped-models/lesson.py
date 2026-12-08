import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="61 · Looped models")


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
    from learnjax import rosetta

    ex = lj.load_exercises(mo.notebook_dir())
    HERE = Path(mo.notebook_dir())
    RUNS = HERE.parents[1] / "runs" / "61-looped-models"
    sys.path.insert(0, str(HERE))
    import models as M
    return M, RUNS, ex, jax, jnp, json, lj, mo, np, plt, rosetta


@app.cell
def _(RUNS, json):
    def _rj(p):
        return json.loads(p.read_text()) if p.exists() else None

    tiny = _rj(RUNS / "tiny" / "results.json")
    sweep = ([json.loads(x) for x in (RUNS / "sweep.jsonl").read_text().splitlines() if x.strip()]
             if (RUNS / "sweep.jsonl").exists() else [])
    adapter = _rj(RUNS / "adapter.json")
    q4 = {n: _rj(RUNS / "qwen4" / f"{n}.json") for n in
          ("stock", "loop20-24x2", "loop20-24x2-a0.5", "loop20-24x3", "loop12-28x2")}
    q4 = {k: v for k, v in q4.items() if v}
    return adapter, q4, sweep, tiny


@app.cell
def _(mo):
    mo.md(r"""
    # 61 · Looped models: running layers again

    **Take first:** Module 14 (the transformer block), Module 55 (Qwen4's anatomy) and Module 56 (serving it with
    llama.cpp). Module 21's evaluation habits come back in section 6.

    **Goal:** a transformer runs each layer once per token. A *looped* model runs some of them again: the same
    weights, applied to their own output, as many times as you like. In December 2026 several people published
    "looped" versions of Qwen4-35B-A3B that run a block of middle layers two or three times, with benchmark gains
    attached. This module asks what looping can do, by building it three ways, and then checks the claims on this
    machine.

    **You will:** train a tiny looped transformer on a task where harder inputs need more steps, and run it longer at
    test time than in training · repeat layers of a pretrained model (Qwen2.5-1.5B) and measure what each choice of
    block does to it · train a small adapter that decides how much of the second pass to keep, against a control ·
    build looped Qwen4 files by copying layers inside the GGUF, serve them with unmodified llama.cpp, and compare
    them with the stock model question by question · read the published numbers with a paired test.

    Everything heavy runs in `train.py` (Qwen2.5 and the tiny models, ~45 minutes) and `qwen4_loop.py` (Qwen4,
    ~2.5 hours); the lesson reads their results.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    In **2018** Mostafa Dehghani and colleagues at Google built the *Universal Transformer*: one block applied over
    and over, with a learned signal for when each position should stop, so depth became a loop that could run
    longer on harder inputs. ALBERT (2019) shared one layer's weights across a whole stack to save memory. In
    **2023** Upstage's SOLAR went the other way, making a pretrained model deeper by copying its middle layers (and
    then training more), while hobbyists stacked copies of layers with no training at all ("self-merges"). In **2025**
    Jonas Geiping and colleagues trained Huginn, a 3.5B model with a looped core that thinks longer by looping more,
    and ByteDance's Ouro trained looped models with a learned exit, while Saunshi et al. showed why a looped block
    can stand in for a deep stack on reasoning tasks. In **December 2026** the idea reached Qwen4 as add-ons from the
    community. Timeline: Module 00b.
    """), kind="info")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · Depth as a loop

    A transformer is a stack: token embeddings go in, each layer reads the residual stream and adds something to it,
    and after the last layer a head turns the stream into next-token probabilities. With L layers there are L steps
    of computation per token, fixed when the model was built.

    A looped model reuses some layers:

    | | layers run per token | weights stored | can change at test time |
    |---|---|---|---|
    | ordinary stack | L | L layers | no |
    | **looped block** (Universal Transformer, Huginn) | prelude + T × core + coda | prelude + core + coda | T |
    | **copied layers** (SOLAR, self-merges, section 5) | L + extra copies | L (+ copies on disk) | no, fixed in the file |

    Two different hopes hide behind "looping":

    * **More steps for harder inputs.** Some problems need a number of sequential steps that grows with the input:
      following a chain of pointers, carrying through a long addition, checking a long proof. A fixed stack can
      only do as many steps as it has layers; a loop can keep going. Section 2 tests this where it can work: a model
      *trained* to loop.
    * **More compute for free, after the fact.** Take a model trained as a stack, run part of it twice, and hope the
      extra pass refines what the first one computed. Nothing in its training asked layer 20 to accept its own
      output as input, so this is an empirical question. Sections 3–5 measure it, on a 1.5B model in JAX and on
      Qwen4 in llama.cpp.

    Looping is not free: each extra pass costs that block's compute again for every token. Qwen4 makes the
    arithmetic simple, because its 40 layers cost nearly the same per token (each activates about 66–71 M
    parameters: 8 of 256 experts, the shared expert, and its attention or DeltaNet mixer, Module 55).
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2 · A task that needs more steps

    The task: a **forest** of 32 nodes in 4 trees. Position *i* of the input holds the parent of node *i* (a root
    is its own parent), and the target at every position is the root of that node's tree. A node at depth *k* is
    *k* pointer hops from its root, so answering needs a number of sequential steps that grows with depth. Node
    labels are shuffled, so a position says nothing about depth, and the four trees are about the same size, so
    guessing one root is right about a quarter of the time.

    `train.py --stages tiny` trains three small transformers (128-dim, 4 heads, a 512-wide MLP) on forests of
    depth 1–8, 4,000 steps each:

    * **deep:** 8 different blocks, each run once (8 steps, 1.6 M parameters);
    * **loop-fixed:** one block run 8 times (0.2 M parameters);
    * **loop-random:** the same one block, run a random 4–12 times per batch, so it can't count on any particular
      number of steps (Huginn's recipe).

    Both looped models add the input embedding back before every pass (*input injection*, as Huginn and Ouro do),
    so the loop can't forget the question. Then every model is tested at every number of steps on forests up to
    depth 28 — far deeper than anything in training. The cells show accuracy on the deepest nodes of each forest,
    the ones that need the most hops.
    """)
    return


@app.cell
def _(mo, np, plt, tiny):
    mo.stop(tiny is None or "deep" not in tiny, mo.callout(mo.md(
        "**Run the experiments first:** `flock /tmp/learn-jax-gpu.lock containers/run.sh python "
        "modules/61-looped-models/train.py --stages tiny` (about 15 minutes; stop the Qwen4 server first). "
        "The exercises work without it."), kind="warn"))
    _fig, _axs = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 0.55]})
    for _ax, _k in zip(_axs, ("loop-random", "loop-fixed", "deep")):
        _r = tiny[_k]
        _a = np.array(_r["acc"])
        _im = _ax.imshow(_a, vmin=0, vmax=1, cmap="viridis", aspect="auto", origin="lower")
        _ax.set_xticks(range(len(_r["depths"])), _r["depths"], fontsize=7)
        _ax.set_yticks(range(len(_r["Ts"])), _r["Ts"], fontsize=7)
        _ax.set_xlabel("forest depth (trained on 1–8)", fontsize=8)
        _ax.set_ylabel("steps T at test time", fontsize=8)
        _ax.axvline(4.5, color="w", lw=0.8, ls="--")
        _ax.set_title(f"{_k} ({_r['params'] / 1e6:.2f} M params)", fontsize=9)
        for (_i, _j), _v in np.ndenumerate(_a):
            _ax.text(_j, _i, f"{100 * _v:.0f}", ha="center", va="center", fontsize=5.5,
                     color="k" if _v > 0.6 else "w")
    _fig.colorbar(_im, ax=_axs, fraction=0.02, label="accuracy on the deepest nodes")
    _fig
    return


@app.cell
def _(mo, np, tiny):
    mo.stop(tiny is None or "deep" not in tiny)

    def _row(k, T):
        r = tiny[k]
        return dict(zip(r["depths"], np.array(r["acc"])[r["Ts"].index(T)]))

    _r8, _f8, _d8 = _row("loop-random", 8), _row("loop-fixed", 8), _row("deep", 8)
    _best = {k: max(range(len(tiny[k]["Ts"])), key=lambda i: np.mean(tiny[k]["acc"][i])) for k in tiny}
    _rows = "\n".join(
        f"| {k} | {100 * _row(k, 8)[8]:.0f}% | {100 * _row(k, 8)[16]:.0f}% | {100 * _row(k, 8)[28]:.0f}% | "
        f"T={tiny[k]['Ts'][_best[k]]}: {100 * np.array(tiny[k]['acc'])[_best[k]][-1]:.0f}% |"
        for k in ("loop-random", "loop-fixed", "deep"))
    mo.md(f"""
    | model | depth 8, T=8 | depth 16, T=8 | depth 28, T=8 | depth 28 at its best T |
    |---|---|---|---|---|
    {_rows}

    Three things to see in the heat maps:

    * **Run longer, reach deeper.** Both looped models answer forests more than three times deeper than any they
      trained on when they get more steps: at depth 28, loop-random is right on
      {100 * _row("loop-random", 32)[28]:.0f}% of the deepest nodes with T = 32, loop-fixed on
      {100 * _row("loop-fixed", 32)[28]:.0f}%. The deep model has no more layers to give and gets
      {100 * _d8[28]:.0f}%. A root is its own parent, so the answer is a *fixed point*: a step that moves each pointer
      toward its root can be repeated any number of times without overshooting, and more steps only help.
    * **Not knowing the count makes each step better.** At the trained T = 8, loop-random handles depth 16
      ({100 * _r8[16]:.0f}%) where loop-fixed manages {100 * _f8[16]:.0f}% and the deep model {100 * _d8[16]:.0f}%.
      A model that always gets exactly 8 passes can leave work for the last ones; one that might get 4 can't.
      This is why Huginn and Ouro train with a random number of loops.
    * **Parameters aren't steps.** The deep model has {tiny["deep"]["params"] / tiny["loop-random"]["params"]:.1f}×
      the parameters and is no better inside its training range: this task is limited by sequential steps, not by
      what one layer can store.
    """)
    return


@app.cell
def _(ex, lj, mo, np):
    _par = np.maximum(np.arange(33) - 1, 0)          # a chain: node i's parent is i - 1, so node i is at depth i
    _a = lj.attempt(ex.pointer_jump, _par, 3, True)
    _b = lj.attempt(ex.pointer_jump, _par, 3, False)
    _txt = ""
    if _a.ok and _b.ok:
        _hops_d = int(np.arange(33)[-1] - np.asarray(_a.value)[-1])
        _hops_f = int(np.arange(33)[-1] - np.asarray(_b.value)[-1])
        _txt = (f"After 3 rounds on a 32-hop chain, node 32's pointer has moved **{_hops_f} hops** by following and "
                f"**{_hops_d} hops** by doubling. In general: following reaches depth T + 1 after T rounds, doubling "
                f"reaches 2^T.")
    mo.vstack([mo.md(r"""
    **Your turn:** `pointer_jump` in exercises.py: two ways to run the loop by hand. *Following* moves every pointer
    one edge per round; *doubling* replaces each pointer with its pointer's pointer, so the distance covered doubles
    each round. Which one did the looped transformer learn? Compare its accuracy frontier (the deepest forest it
    gets right at each T) with T + 1 and 2^T below.
    """), _a.view(mo), _b.view(mo), mo.md(_txt)])
    return


@app.cell
def _(ex, lj, mo, np, plt, tiny):
    mo.stop(tiny is None or "deep" not in tiny)
    _par = np.maximum(np.arange(33) - 1, 0)
    _a = lj.attempt(ex.pointer_jump, _par, 1, True)
    _fig, _ax = plt.subplots(figsize=(6.5, 3))
    for _k, _c in (("loop-random", "C0"), ("loop-fixed", "C1")):
        _r = tiny[_k]
        _acc = np.array(_r["acc"])
        _front = [max([d for d, a in zip(_r["depths"], row) if a >= 0.95] or [0]) for row in _acc]
        _ax.plot(_r["Ts"], _front, "o-", color=_c, label=f"{_k}: deepest forest ≥ 95% right")
    _T = np.arange(1, 33)
    if _a.ok:
        _ax.plot(_T, [_t + 1 for _t in _T], "k--", lw=1, label="following: T + 1 (your pointer_jump)")
        _ax.plot(_T, np.minimum(2.0 ** _T, 40), "k:", lw=1, label="doubling: 2^T")
    _ax.axhline(8, color="grey", lw=0.6)
    _ax.text(1, 8.6, "deepest training forest", fontsize=7, color="grey")
    _ax.set_xscale("log", base=2); _ax.set_ylim(0, 30)
    _ax.set_xlabel("steps T"); _ax.set_ylabel("forest depth"); _ax.legend(fontsize=7)
    _fig
    return


@app.cell
def _(mo):
    t_slider = mo.ui.slider(1, 32, value=8, label="steps T for loop-random", show_value=True)
    d_slider = mo.ui.slider(1, 28, value=16, label="forest depth", show_value=True)
    mo.vstack([mo.md("**Try it:** run the trained loop-random model live on fresh forests."), t_slider, d_slider])
    return d_slider, t_slider


@app.cell
def _(M, RUNS, d_slider, jax, jnp, mo, np, t_slider, tiny):
    mo.stop(tiny is None or not (RUNS / "tiny" / "loop-random.npz").exists())
    _z = np.load(RUNS / "tiny" / "loop-random.npz")
    _like = M.init_tiny(jax.random.key(0))
    _flat, _td = jax.tree_util.tree_flatten_with_path(_like)
    _p = jax.tree_util.tree_unflatten(_td, [jnp.asarray(_z[jax.tree_util.keystr(k)]) for k, _ in _flat])
    _par, _rt, _dp = M.forest_batch(np.random.default_rng(7), 64, d_slider.value, d_slider.value)
    _pred = np.asarray(M.tiny_forward(_p, jnp.asarray(_par), t_slider.value, True)).argmax(-1)
    _by = [(k, float((_pred[_dp == k] == _rt[_dp == k]).mean())) for k in range(d_slider.value + 1)
           if (_dp == k).any()]
    mo.md(f"""
    64 new forests of depth {d_slider.value}, {t_slider.value} steps: **{100 * (_pred == _rt).mean():.1f}%** of all
    nodes right; by node depth: {", ".join(f"{k}: {100 * a:.0f}%" for k, a in _by)}.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3 · Looping a model that wasn't trained to loop

    Now the retrofit. Qwen2.5-1.5B-Instruct (Module 50's model) has 28 layers. To run layers *a … b−1* twice, the
    trunk runs layers 0 … b−1, then a … b−1 again on the result, then b … 27. `models.run_layers` does it with one
    `lax.scan` over that list of layer indices, each step reading its weights out of the one stored stack, so no
    layer is copied: the repeated steps share their weights, as in a real looped model. (A first version gathered a
    copy of the stack in schedule order; at four passes the copies alone took 3.8 GB and the sweep ran out of GPU
    memory.) A scale per step multiplies what that step adds to the residual stream, which is how the damped
    passes below work.

    `train.py --stages sweep` measures every choice three ways, against the original model:

    * **KL divergence** of the next-token distribution from the original's, averaged over every position of 32
      held-out WikiText-103 passages (8,192 tokens): how much the model changed;
    * **perplexity** on the same text: whether it predicts text better or worse;
    * **ARC-Easy accuracy** on Module 58's 400 test questions (letter logits): whether it still answers questions.
    """)
    return


@app.cell
def _(ex, lj, mo):
    _a = lj.attempt(ex.layer_schedule, 28, 12, 16, 2)
    _b = lj.attempt(ex.layer_schedule, 40, 20, 24, 3)
    mo.vstack([mo.md(r"""
    **Your turn:** `layer_schedule`: which stored layer runs at each step. Qwen2.5 with layers 12–15 twice, and
    Qwen4 with layers 20–23 three times (one of section 5's files):
    """), _a.view(mo), _b.view(mo)])
    return


@app.cell
def _(mo, np, plt, sweep):
    mo.stop(not sweep, mo.callout(mo.md(
        "**Run the sweep first:** `flock /tmp/learn-jax-gpu.lock containers/run.sh python "
        "modules/61-looped-models/train.py --stages sweep` (about 10 minutes)."), kind="warn"))
    _o = next(r for r in sweep if r["group"] == "original")
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for _g, _c, _m in (("width 1", "C0", "o"), ("width 4", "C1", "s"), ("width 8", "C2", "^")):
        _rs = sorted((r for r in sweep if r["group"] == _g), key=lambda r: r["start"])
        _x = [(r["start"] + r["stop"] - 1) / 2 for r in _rs]
        _axs[0].plot(_x, [r["kl"] for r in _rs], _m + "-", color=_c, ms=3, label=f"{_g[6:]} layer(s) twice")
        _axs[1].plot(_x, [100 * r["arc"] for r in _rs], _m + "-", color=_c, ms=3)
    _axs[0].set_yscale("log"); _axs[0].set_ylabel("KL from the original (nats/token)")
    _axs[1].axhline(100 * _o["arc"], color="k", lw=0.8, ls="--", label="original")
    _axs[1].set_ylabel("ARC-Easy accuracy (%)")
    for _ax in _axs:
        _ax.set_xlabel("middle of the repeated block (layer)")
    _axs[0].legend(fontsize=7); _axs[1].legend(fontsize=7)
    _fig
    return


@app.cell
def _(mo, sweep):
    mo.stop(not sweep)
    _o = next(r for r in sweep if r["group"] == "original")

    def _fmt(r):
        return (f"| {r['name']} | {r['layers']} | {r['kl']:.3f} | {r['ppl']:.2f} | {100 * r['same_top']:.1f}% | "
                f"{100 * r['arc']:.1f}% |")
    _w4 = sorted((r for r in sweep if r["group"] == "width 4"), key=lambda r: r["kl"])
    _w1 = sorted((r for r in sweep if r["group"] == "width 1"), key=lambda r: r["kl"])
    _rows = [_o, *_w1[:3], _w1[-1], *_w4[:3], _w4[-1]]
    mo.md(f"""
    The least and most damaging choices (all 28 single layers, 13 four-layer and 6 eight-layer blocks were run):

    | loop | layers run | KL | perplexity | same top token | ARC-Easy |
    |---|---|---|---|---|---|
    {chr(10).join(_fmt(r) for r in _rows)}

    **No loop makes the model better at predicting text**: every row's perplexity is above the original's
    {_o['ppl']:.2f}. How much worse depends mostly on *where*:

    * **The ends break it.** Repeating layer 0 or layer 27 alone wrecks the model (perplexity
    {next(r for r in sweep if r['name'] == 'one 0')['ppl']:.0f} and {next(r for r in sweep if r['name'] == 'one 27')['ppl']:,.0f}).
      The first layer turns token embeddings into the kind of stream the rest expect, and the last turns the
      stream into what the output head reads; neither was ever given its own output as input.
    * **The middle tolerates it.** One middle layer (9–18) twice costs a few tenths of perplexity and changes the
      top next-token guess at about one position in ten. Blocks of four and eight show the same U shape, gentlest
      around layers 12–15. This is the old self-merge folklore ("duplicate the middle, never the ends"), measured.
    * **ARC barely notices.** Most middle and late choices stay within about ±2 points of the original's
      {100 * _o['arc']:.1f}%, and that is the noise level: on 400 questions one standard error is
      {100 * (_o['arc'] * (1 - _o['arc']) / 400) ** 0.5:.1f} points. Late blocks (18–26) change the text
      distribution a lot (KL 0.13–0.23) and ARC not at all. "No worse on a benchmark" and "unchanged" are different
      claims; KL sees changes a 400-question test can't.
    """)
    return


@app.cell
def _(mo, np, plt, sweep):
    mo.stop(not any(r["group"] == "passes" for r in sweep))
    _o = next(r for r in sweep if r["group"] == "original")
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3))
    for _i, _base in enumerate(sorted({r["name"].split(" x")[0] for r in sweep if r["group"] in ("passes", "alpha")})):
        _two = next(r for r in sweep if r["name"] == _base)
        _ps = [_two] + sorted((r for r in sweep if r["group"] == "passes" and r["name"].startswith(_base + " ")),
                              key=lambda r: r["passes"])
        _axs[0].plot([r["passes"] for r in _ps], [r["kl"] for r in _ps], "o-", color=f"C{_i}", label=_base)
        _al = [_two] + [r for r in sweep if r["group"] == "alpha" and r["name"].startswith(_base + " ")]
        _al = sorted(_al, key=lambda r: r["alpha"])
        _axs[1].plot([0] + [r["alpha"] for r in _al], [0] + [r["kl"] for r in _al], "o-", color=f"C{_i}",
                     label=f"{_base}, twice")
    _axs[0].set_xlabel("passes through the block"); _axs[0].set_ylabel("KL from the original")
    _axs[1].set_xlabel("α: how much the second pass writes (0 = the original model)")
    _axs[1].set_ylabel("KL from the original")
    _axs[0].legend(fontsize=7); _axs[1].legend(fontsize=7)
    _fig
    return


@app.cell
def _(mo, sweep):
    mo.stop(not any(r["group"] == "passes" for r in sweep))
    _ps = {r["passes"]: r for r in sweep if r["group"] == "passes"}
    _ps[2] = next(r for r in sweep if r["name"] == "block 12-16")
    _al = {r["alpha"]: r for r in sweep if r["group"] == "alpha"}
    mo.md(f"""
    Layers 12–15, the gentlest four-layer block, run 2, 3, 4 and 6 times: perplexity
    {", ".join(f"{_ps[n]['ppl']:.1f}" for n in (2, 3, 4, 6))}, ARC-Easy
    {", ".join(f"{100 * _ps[n]['arc']:.0f}%" for n in (2, 3, 4, 6))}. Each extra pass moves the model further
    from what it learned; there is no number of passes where a retrofit starts paying off, which is the opposite
    of section 2's model trained to loop.

    Damping the second pass (α < 1) walks back toward the original: KL {_al[0.25]['kl']:.3f}, {_al[0.5]['kl']:.3f},
    {_al[0.75]['kl']:.3f} at α = 0.25, 0.5, 0.75, perplexity {_al[0.25]['ppl']:.2f}, {_al[0.5]['ppl']:.2f},
    {_al[0.75]['ppl']:.2f}. The curve is smooth and every point is worse than α = 0, which *is* the original. A
    half-strength pass is a compromise between a change that hurts and no change, not a better setting.
    """)
    return


@app.cell
def _(ex, lj, mo, np):
    # Qwen4's active parameters per token (Module 55's ARCHITECTURE.md): DeltaNet layers 71.0 M, attention layers
    # (3, 7, …, 39) 65.9 M; outside the layers, the output head (508.6 M) runs once per token either way.
    _per = np.array([65.9 if (i + 1) % 4 == 0 else 71.0 for i in range(40)])
    _sched = lj.attempt(ex.layer_schedule, 40, 20, 24, 2)
    _rows = []
    if _sched.ok:
        for _name, (_a, _b, _n) in {"loop20-24x2": (20, 24, 2), "loop20-24x3": (20, 24, 3),
                                    "loop12-28x2": (12, 28, 2)}.items():
            _r = lj.attempt(ex.cost_ratio, _per, ex.layer_schedule(40, _a, _b, _n), 508.6)
            if _r.ok:
                _rows.append(f"| {_name} | {len(ex.layer_schedule(40, _a, _b, _n))} | ×{_r.value:.3f} |")
    _c = lj.attempt(ex.cost_ratio, _per, list(range(40)) + [20, 21, 22, 23], 508.6)
    mo.vstack([mo.md(r"""
    **Your turn:** `cost_ratio`: the compute per token of a looped model relative to the original. For Qwen4,
    using the active parameters per layer (proportional to the multiply-adds per token) and the output head as the
    fixed part:
    """), _c.view(mo), mo.md("| file | layer steps | compute per token |\n|---|---|---|\n" + "\n".join(_rows))
               if _rows else mo.md("")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4 · Teaching the second pass: a trained mixer, and a control

    The community adapters don't just repeat layers: they add small trained modules at the loop boundary. Jason
    Titus's looped Qwen4 adds a "workspace entry" and four "cross-pass mixers", about 11 M parameters (22.8 MB),
    trained on next-token loss with the 40 original layers frozen. A simplified mixer: after the block has run twice,
    keep the first pass's result h₁ plus a learned share of the second pass's change Δ = h₂ − h₁,

    $$h = h_1 + g \odot \Delta + (\Delta U)V, \qquad g \in \mathbb{R}^d,\ U \in \mathbb{R}^{d\times r},\ V \in \mathbb{R}^{r\times d}.$$

    Starting from g = 0 and V = 0, the model is exactly the original (the second pass is computed and thrown away),
    and training moves it only as far as next-token loss rewards. That makes it a fair question: *does the extra
    pass help, once the model may use as much or as little of it as it likes?*

    A gain in loss alone doesn't answer that, because the mixer also adds trainable parameters that fit the
    training text. So `train.py --stages adapter` trains a **control** too: the same parameters at the same place,
    applied to the first pass's output alone, $h = h_1 + g \odot h_1 + (h_1 U)V$, with no second pass. Both train
    for 800 steps of next-token loss on WikiText-103 (0.41 M tokens, each seen twice), on the four-layer block the
    sweep found least harmful, and are measured on the same held-out text and ARC questions as section 3.
    """)
    return


@app.cell
def _(adapter, mo):
    mo.stop(adapter is None or "control" not in adapter, mo.callout(mo.md(
        "**Run it first:** `flock /tmp/learn-jax-gpu.lock containers/run.sh python modules/61-looped-models/train.py "
        "--stages adapter` (about 15 minutes, after the sweep)."), kind="warn"))
    _o = adapter["original"]

    def _fmt(name, r):
        return (f"| {name} | {r['kl']:.3f} | {r['ppl']:.3f} | {100 * (1 - r['ppl'] / _o['ppl']):+.2f}% | "
                f"{100 * r['arc']:.1f}% |")
    _a, _b = adapter["block"]
    mo.md(f"""
    Block {_a}–{_b - 1}, mixer with {adapter['loop']['n_params']:,} trained parameters (rank 16):

    | model | KL from original | WikiText perplexity | perplexity reduction | ARC-Easy |
    |---|---|---|---|---|
    {_fmt("original", _o)}
    {_fmt(f"layers {_a}–{_b - 1} twice, no mixer", adapter["plain loop"])}
    {_fmt("twice + trained mixer", adapter["loop"])}
    {_fmt("control: mixer, no second pass", adapter["control"])}

    The trained mixer cut held-out perplexity by {100 * (1 - adapter['loop']['ppl'] / _o['ppl']):.1f}%, which
    looks like the extra pass paying off, until the control: the same {adapter['control']['n_params']:,}
    parameters with **no second pass** cut it by {100 * (1 - adapter['control']['ppl'] / _o['ppl']):.1f}%. The
    gain is fine-tuning on the evaluation's domain (held-out WikiText, after training on WikiText), and the
    second pass adds nothing to it. Both moved the model further from the original (KL
    {adapter['loop']['kl']:.2f} and {adapter['control']['kl']:.2f}) and left ARC where it was.

    This is the test a trained loop adapter needs and the published ones don't report. Titus's validation loss
    fell from 0.162 (stock) to 0.155 after training his adapter on his own data; a matched adapter *without* the
    loop, trained the same way, is the number that would show how much of that the loop earned.
    """)
    return


@app.cell
def _(M, ex, jax, jnp, lj, mo, np):
    _k = jax.random.split(jax.random.key(4), 5)
    _h1 = jax.random.normal(_k[0], (1, 2, 6)).astype(jnp.bfloat16)
    _h2 = jax.random.normal(_k[1], (1, 2, 6)).astype(jnp.bfloat16)
    _m = {"gate": jax.random.normal(_k[2], (6,)) * 0.1, "U": jax.random.normal(_k[3], (6, 2)) / 3,
          "V": jax.random.normal(_k[4], (2, 6)) / 3}
    _a = lj.attempt(ex.cross_pass_mix, _h1, _h2, _m["gate"], _m["U"], _m["V"])
    _err = None
    if _a.ok:
        _ref = M.mix(_m, _h1.astype(jnp.float32), _h2.astype(jnp.float32))
        _err = float(np.max(np.abs(np.asarray(_a.value) - np.asarray(_ref))))
    mo.vstack([mo.md(r"""
    **Your turn:** `cross_pass_mix`, checked against the mixer `train.py` trained (`models.mix`) on random
    activations.
    """), _a.view(mo), mo.md(f"max difference from models.mix: {_err:.2e}" if _err is not None else "")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · A looped Qwen4, from the GGUF file

    Three community releases loop Qwen4-35B-A3B, and they disagree on almost everything:

    | release | layers looped | passes | trained parts | runs in |
    |---|---|---|---|---|
    | Jason Titus, Looped-Qwen4-35B-A3B | 12–27 | 2–3 | entry + 4 cross-pass mixers, 11.4 M params; its LoRA weights are all zero | vLLM plugin; sushi (Apple Silicon) |
    | SargeDev, Looped-2X / 3X | 20–29 | 2 / 3 | entry gate, mixers, rank-16 LoRA folded into the weights | vLLM plugin |
    | Shokou1, Looped-Qwen4-35B-A3B-2x/3x | 20–23 | 2 / 3 | none: the original weights, run again | a patched llama.cpp |

    Shokou1's is the one that fits this machine: no trained parts, so only the order the layers run in changes. Its
    llama.cpp patch maps extra layer slots onto the stored weights and gives every pass its own KV cache and
    DeltaNet state. There is a way to get the same thing with no C++ at all: **copy the layers inside the GGUF file**.

    llama.cpp learns Qwen4's layout from metadata, not from code (Module 55): `block_count`, a per-layer list saying
    which layers are DeltaNet (`attention.recurrent_layers`), the indexer's per-layer `compress_ratios`, and which
    layer reads the engram (`ple.layers`). `loop_gguf.py` writes a new first split with layers 0–23, then
    copies of 20–23 renamed to blk.24–27, then the old 24–39 renamed to blk.28–43, then the MTP block; it remaps
    the three lists in the same order and hard-links the 11.5 GB engram split instead of copying it. Every copied
    layer gets its own cache automatically, because to llama.cpp it is just another layer. The cost is disk and
    RAM: each copied layer stores its ~0.56 GB again. It is the same surgery as SOLAR's depth up-scaling and the
    "self-merges" people built by hand in 2023, minus the training SOLAR did afterwards.

    `--alpha 0.5` makes a *damped* copy: the four matrices whose output is added to the residual streams
    (attention or DeltaNet output, routed and shared experts' down-projections) are scaled by α in the copies.
    Qwen4 adds a block's output y as X_s += 2σ(inject_s)·y, which is linear in y, so this scales everything the
    extra pass writes. Quantized weights make this cheap: every block of Q8_0, Q4_K, Q5_K or Q6_K values is an fp16
    scale times small integers, so multiplying the fp16 scales by 0.5 halves every weight, with no re-quantization.
    It is exact unless a scale is an fp16 *subnormal* (below 6.1 × 10⁻⁵, where fp16 runs out of exponent and
    keeps fewer bits): then halving can round away its last bit. That turned out to be 99.95% of the Q6_K scales of
    the experts' down-projections, which is why `loop_gguf.py` dequantizes a sample of each type before and after:
    the worst error is about 0.1% of the largest weight in the sample, far below the 6-bit rounding already in the file.

    `qwen4_loop.py` builds each file in under a minute, serves it with Module 56's unmodified llama.cpp server and
    placement (the routed experts of the first 29 stored layers in system RAM, plus every copy), measures it, and
    deletes it. The 16-layer copy needed two more layers' experts moved to RAM: its copied layers' attention and
    DeltaNet weights and caches live on the GPU, and the first attempt crossed the 14,000 MiB watchdog limit
    (Module 56), which stopped the server, as it is there to do.
    """)
    return


@app.cell
def _(mo, q4):
    mo.stop("stock" not in q4, mo.callout(mo.md(
        "**Run it first:** `flock /tmp/learn-jax-gpu.lock python3 modules/61-looped-models/qwen4_loop.py` on the host "
        "(about 2.5 hours; it stops the everyday Qwen4 server, so `make qwen4-up` afterwards)."), kind="warn"))
    _s = q4["stock"]

    def _row(n, r):
        k, lt = r.get("kld", {}), r.get("letters", {})
        sp, sm = r.get("speed", {}), r.get("speed_mtp", {})
        acc = (sm.get("draft_accepted", 0) / sm["draft_n"]) if sm.get("draft_n") else None
        return (f"| {n} | {k.get('kld') if n != 'stock' else 0:.4f} | "
                f"{k.get('same_top', 100.0) if n != 'stock' else 100:.1f}% | {k.get('ppl', float('nan')):.3f} | "
                f"{100 * lt.get('accuracy', float('nan')):.1f}% | {sp.get('tok_s', float('nan')):.1f} | "
                f"{sm.get('tok_s', float('nan')):.1f} | {'' if acc is None else f'{100 * acc:.0f}%'} | "
                f"{lt.get('prompt_tok_s', float('nan')):.0f} |")
    _lt = {n: r["letters"]["accuracy"] for n, r in q4.items() if "letters" in r}
    _sp = {n: r["speed"]["tok_s"] for n, r in q4.items() if "speed" in r}
    _prose = ""
    if all(n in _lt and n in _sp for n in ("stock", "loop20-24x2", "loop20-24x3", "loop20-24x2-a0.5")):
        _kl = sorted((r["kld"]["kld"], n) for n, r in q4.items() if n != "stock" and r.get("kld", {}).get("kld"))
        _prose = f"""
    The JAX sweep's lessons hold at 35B. **Every looped file moved away from the stock model, and none answers
    more questions.** Ordered by KL: {", ".join(f"{n} ({k:.3f})" for k, n in _kl)}: more repetition, more change,
    with the damped copy closest. MMLU-Pro accuracy falls with it: two passes {100 * _lt["loop20-24x2"]:.1f}% and
    three {100 * _lt["loop20-24x3"]:.1f}%, against stock's {100 * _lt["stock"]:.1f}%; the two milder changes, the
    damped copy and Titus's block below, lose least ({100 * _lt["loop20-24x2-a0.5"]:.1f}% each). Shokou1 saw the
    same on GPQA Diamond with the same block: 81 → 65 of 198 at full strength, 73 at half.

    And every one is slower: {_sp["stock"]:.1f} tok/s for stock, {_sp["loop20-24x2"]:.1f} for two passes
    ({100 * (_sp["loop20-24x2"] / _sp["stock"] - 1):+.0f}%), {_sp["loop20-24x3"]:.1f} for three
    ({100 * (_sp["loop20-24x3"] / _sp["stock"] - 1):+.0f}%), close to section 3's `cost_ratio` (×1.085 and
    ×1.169 the compute). Titus's block (layers 12–27) twice, without his adapter, is the costliest:
    {_sp.get("loop12-28x2", float("nan")):.1f} tok/s ({100 * (_sp.get("loop12-28x2", float("nan")) / _sp["stock"] - 1):+.0f}%,
    for ×1.338 the compute) and {100 * _lt.get("loop12-28x2", float("nan")):.1f}% on MMLU-Pro. The copied layers' experts sit in system RAM with the other CPU-side experts, so their cost
    lands on the slowest part of the machine. MTP still accepts about half its drafts, because the layers it reads
    (the last trunk layer and the head) are unchanged."""
    mo.md(f"""
    | file | KL from stock | same top token | perplexity | MMLU-Pro (400, no thinking) | tok/s | tok/s with MTP | MTP drafts accepted | prompt tok/s |
    |---|---|---|---|---|---|---|---|---|
    {chr(10).join(_row(n, r) for n, r in q4.items())}

    KL, top token and perplexity: llama-perplexity on 24 × 512 tokens of held-out WikiText-103, against the stock
    model's saved distributions. MMLU-Pro: 400 questions stratified over its 14 subjects, up to ten options, thinking
    off, the letter with the highest log-probability. Speed: 3 prompts × 256 generated tokens, thinking off.

    {_prose}
    """)
    return


@app.cell
def _(ex, lj, mo, q4):
    mo.stop("stock" not in q4 or "letters" not in q4["stock"])
    _s = {r["id"]: r["correct"] for r in q4["stock"]["letters"]["rows"]}
    _rows = []
    _first = None
    for _n, _r in q4.items():
        if _n == "stock" or "letters" not in _r:
            continue
        _ids = [r["id"] for r in _r["letters"]["rows"]]
        _a = [_s[i] for i in _ids]
        _b = [r["correct"] for r in _r["letters"]["rows"]]
        _t = lj.attempt(ex.mcnemar, _a, _b)
        _first = _first or _t
        if _t.ok:
            _rows.append(f"| {_n} | {sum(_a)} → {sum(_b)} | {_t.value['b_only']} | {_t.value['a_only']} | "
                         f"{_t.value['p']:.3f} |")
    mo.vstack([mo.md(r"""
    **Your turn:** `mcnemar`. Accuracy alone hides how many answers changed. Paired by question, against stock:
    """), _first.view(mo) if _first else mo.md(""),
        mo.md("| file | right answers (stock → looped) | fixed by looping | broken by looping | p (exact, two-sided) |\n"
              "|---|---|---|---|---|\n" + "\n".join(_rows)) if _rows else mo.md(""),
        mo.md(r"""
    Every looped file *fixes* some questions the stock model got wrong, which is all a cherry-picked example
    needs, and breaks more. Because the answers here are greedy (temperature 0, one token), running the same file
    twice gives the same answers, so McNemar's assumption holds and the p-values mean what they say: two and three
    full passes of layers 20–23 are worse than stock beyond reasonable doubt. The damped copy's and the 16-layer
    copy's losses (p ≈ 0.1) are too small for 400 questions to separate from no difference; "not significantly
    worse" is not "as good", and both still cost the speed of their extra passes.
    """) if _rows else mo.md("")])
    return


@app.cell
def _(rosetta, mo):
    rosetta.tabs(mo, "McNemar's exact test", solves="mcnemar")
    return


@app.cell
def _(mo, q4):
    mo.stop(not all(n in q4 and "think" in q4[n] for n in ("stock", "loop20-24x2")))
    _s, _l = q4["stock"]["think"]["rows"], q4["loop20-24x2"]["think"]["rows"]

    def _acc(rows):
        n = sum(r["draft_n"] or 0 for r in rows)
        return sum(r["draft_accepted"] or 0 for r in rows) / n if n else float("nan")

    def _line(name, rows):
        return (f"| {name} | {sum(r['correct'] for r in rows)}/{len(rows)} | "
                f"{sum(r['tokens'] for r in rows) / len(rows):,.0f} | {sum(r['seconds'] for r in rows) / len(rows):.0f} | "
                f"{sum(r['finish'] == 'length' for r in rows)} | {100 * _acc(rows):.0f}% |")
    _both = sum(a["correct"] and b["correct"] for a, b in zip(_s, _l))
    mo.md(f"""
    With thinking on, 24 harder questions (math, physics, chemistry, engineering; up to 8,000 tokens each):

    | file | right | mean tokens | mean seconds | hit the limit | MTP drafts accepted |
    |---|---|---|---|---|---|
    {_line("stock", _s)}
    {_line("loop20-24x2", _l)}

    Both right on {_both}. Every question the loop lost, it lost by running out of room: it thought until it hit
    the 8,000-token cap without writing an answer, on questions where the stock model finished. The looped model
    thinks *longer*, not better: {sum(r['tokens'] for r in _l) / sum(r['tokens'] for r in _s):.1f}× the tokens, each
    of them slower. MTP keeps working because nothing about the model's last layers or head changed (SargeDev,
    whose release folds trained LoRA weights into the model, reports acceptance falling below 1%). Twenty-four
    questions is a small sample: this table can show a cost, not settle a small difference in accuracy.
    """)
    return


@app.cell
def _(ex, lj, mo, np):
    def _pairs(fixed, broken, same=0):
        a = np.array([False] * fixed + [True] * broken + [True] * same)
        b = np.array([True] * fixed + [False] * broken + [True] * same)
        return a, b

    _t = lj.attempt(ex.mcnemar, *_pairs(14, 3))
    _s = lj.attempt(ex.mcnemar, *_pairs(19, 35))
    _pt = f"{_t.value['p']:.3f}" if _t.ok else "(your mcnemar)"
    _ps = f"{_s.value['p']:.3f}" if _s.ok else "(your mcnemar)"
    mo.md(f"""
    ## 6 · Reading the published numbers

    Every release came with numbers, and the numbers disagree. What each one reported as of 6 December 2026 (the
    first row has since been withdrawn; see the update below):

    | source | comparison | result |
    |---|---|---|
    | Titus (the author) | stock vs 3 passes, his adapter, vLLM, one run each | LiveCodeBench v6: 29/60 → 40/60; AIME 2024: 26 → 28 of 30; all 681 problems: 561 → 585 |
    | Titus, same table | stock vs "d = 1 control" (meant to equal stock) | LiveCodeBench 29 → 24 of 60; AIME 2025: 26 → 28 of 30; total 561 → 561 |
    | Akhila Datta (rerun, via Pasquale Pillitteri) | stock vs 3 passes, 475 attempts each (AIME ×5, all 175 LCB v6) | 368 vs 368 |
    | ai-muninn (RTX 5090) | stock / 2 / 3 passes, 110 prompts | 88 / 91 / 88; alone (one request at a time) AIME 28 / 27 / 27; tool cases 8 / 5 / 2 of 21; 3 passes took 3.6× as long |
    | Shokou1 (llama.cpp, no adapter) | 1 vs 2 passes of layers 20–23, GPQA Diamond, no thinking | 81 → 65 of 198; half-strength second pass: 73 |

    Two of these come with the paired counts `mcnemar` needs. Titus's LiveCodeBench row is "+14 / −3" (14 problems
    fixed by looping, 3 broken): p = {_pt}. Shokou1's GPQA comparison is 19 fixed, 35 broken: p = {_ps}, in the
    *other* direction.

    So is Titus's gain real? McNemar's test answers one question: *if the two models were equally good, how often
    would the questions they disagree on split this unevenly?* It treats each model's answer to a question as fixed.
    With sampled decoding (temperature 0.6–1.0, as every one of these runs used) it isn't: run the *same* model twice
    and it disagrees with itself on some questions. Titus's own table measures how much, by accident: the "d = 1
    control" is the stock model's weights run through his code path, and it moved LiveCodeBench by 5 of 60 problems
    and AIME 2025 by 2 of 30, as much as most of the claimed gains. ai-muninn found that merely changing how many
    requests ran at once flipped 10–12 of 110 answers per model. A test can't tell a loop's effect from noise of
    the same size, and the larger rerun (475 attempts per arm) found a tie.

    **Update, 7 December 2026.** Titus re-tested with 3 random seeds per math and coding problem, and with "a fair
    wrap-up prompt before the token limit" for every model. Three passes now *tie* stock: 82.6% vs 82.0% averaged
    over his 8 benchmarks, 66.7% vs 65.0% on LiveCodeBench v6. Independent replications agree (chenjiel: 71.7% looped
    vs 70.9% stock on all 454 LiveCodeBench problems). In his words, the +18.3-point jump "came from single-run luck
    plus context-limit cutoffs penalizing stock Qwen 4 when it hadn't finished thinking." Both causes are on the list
    below: the first is the noise the d = 1 control had already measured; the second is the token limit, and the
    exercise after this section measures what a limit does to a comparison.

    What to ask of a benchmark claim, looped or not:

    * **A control run through the same pipeline**, and its spread: the floor any effect must clear.
    * **Paired counts** (fixed / broken), not just two accuracies, and a test on them; several runs or greedy
      decoding when the test assumes fixed answers.
    * **How many comparisons were made.** Eight suites × three settings is 24 chances for one p < 0.05.
    * **The token limit.** A thinking model that hasn't finished when the limit arrives is scored wrong, so a limit
      favours whichever model thinks less, by an amount that depends on the limit, not on the models. Ask for the
      limit, how many answers hit it, and whether the comparison survives a larger one.
    * **The cost.** Every looped variant here is slower per token, and some use more tokens.

    Section 5's comparison was built to answer these: the stock file and each looped file read the same 400
    questions with greedy decoding (temperature 0, one token), so an answer is fixed and McNemar's assumption holds;
    KL on held-out text needs no sampling at all.

    **What this module found**, against those claims: a model *trained* to loop uses extra passes well (section 2:
    run longer, solve deeper problems than it trained on). A model trained as a stack does not: repeating its
    layers, in Qwen2.5 or in Qwen4, moved it away from what it learned and cost speed in proportion, and the best
    a damping factor could do was move less. A trained mixer on top improved perplexity, but a matched control with
    no second pass improved it as much (section 4), so on this evidence the improvement comes from fitting the
    training data, not from the loop. None of this rules out that Titus's adapter, trained on his data, helps on his
    tasks; it says what evidence would show it: a matched no-loop control, paired counts over repeated or greedy
    runs, and the cost per answer.

    Titus's update moves the claim from accuracy to efficiency: on structured planning and bug repair, the same
    97.5–98.8% accuracy "in half the thinking tokens", about 9% faster in wall-clock time; on hard math and coding,
    median thinking 15–24% shorter, unsolved problems still running to the limit, and 3 passes about 1.8× slower
    for the same score. **This module has not tested that.** His adapter needs his vLLM plugin or Apple Silicon,
    and llama.cpp can't run its mixers, so none of section 5's files has it. What section 5 did measure points the
    other way for a loop *without* an adapter: 1.7× the thinking tokens. The evidence that would settle the
    efficiency claim is the same as for accuracy: the same comparison with the adapter trained but the second pass
    off (section 4's control), and the stock model with a shorter thinking budget, since his own table shows stock
    at "low" effort losing 6–9 points, a cheaper baseline to beat than full effort.
    """)
    return


@app.cell
def _(ex, lj, mo, np, plt, q4):
    # 1. the two models of section 5 at shorter limits: the same 24 thinking runs, re-scored
    _caps = np.array([500, 1000, 2000, 4000, 8000])
    _have = all(n in q4 and "think" in q4[n] for n in ("stock", "loop20-24x2"))
    _real = {}
    _first = None
    for _n in ("stock", "loop20-24x2") if _have else ():
        _rows = q4[_n]["think"]["rows"]
        _a = lj.attempt(ex.capped_accuracy, [r["correct"] for r in _rows], [r["tokens"] for r in _rows], _caps)
        _first = _first or _a
        if _a.ok:
            _real[_n] = np.asarray(_a.value)
    # 2. a simulation: two models that would answer exactly as well given room, one thinking 1.7x as long
    _rng = np.random.default_rng(61)
    _n_q = 4000
    _right = _rng.random(_n_q) < 0.8
    _base = _rng.lognormal(np.log(2500), 0.9, _n_q)
    _tok = {"short thinker": _base, "1.7× as long": 1.7 * _base}
    _sim_caps = np.array([1000, 2000, 4000, 8000, 16000, 28672, 65536, 131072])
    _sim = {}
    for _n, _t in _tok.items():
        _a = lj.attempt(ex.capped_accuracy, _right, _t.astype(int), _sim_caps)
        if _a.ok:
            _sim[_n] = np.asarray(_a.value)
    _intro = mo.md(r"""
    **Your turn:** `capped_accuracy`: re-score one run at shorter token limits. An answer that needed more tokens
    than the limit would not have been written, so it counts as wrong. First section 5's 24 thinking questions,
    run once with an 8,000-token limit:
    """)
    _out = [_intro, _first.view(mo) if _first else mo.md("")]
    if len(_real) == 2:
        _out.append(mo.md("| limit | " + " | ".join(f"{c:,}" for c in _caps) + " |\n|---|" + "---|" * len(_caps) + "\n"
                          + "\n".join(f"| {n} | " + " | ".join(f"{round(24 * v)}/24" for v in _real[n]) + " |"
                                       for n in _real)))
    _rl = q4["loop20-24x2"]["think"]["rows"] if _have else []
    _rs = q4["stock"]["think"]["rows"] if _have else []
    _m, _ml = sum(not r["correct"] for r in _rl), sum(r["finish"] == "length" for r in _rl)
    _sm, _sl = sum(not r["correct"] for r in _rs), sum(r["finish"] == "length" for r in _rs)
    if len(_sim) == 2:
        _fig, _ax = plt.subplots(figsize=(6.5, 3))
        for _n, _v in _sim.items():
            _ax.plot(_sim_caps, 100 * _v, marker="o", label=_n)
        _ax.axhline(100 * _right.mean(), color="gray", ls=":", lw=1, label="accuracy with no limit (both)")
        _ax.axvline(28672, color="gray", lw=0.8)
        _ax.text(28672 * 1.08, 12, "Titus's v1.0 limit", fontsize=8, color="gray")
        _ax.set_xscale("log")
        _ax.set_xlabel("token limit")
        _ax.set_ylabel("% right")
        _ax.set_ylim(0, 100)
        _ax.legend(fontsize=8, loc="lower right")
        _gap = {int(c): 100 * (_sim["short thinker"][i] - _sim["1.7× as long"][i]) for i, c in enumerate(_sim_caps)}
        _out += [mo.md(f"""
    Then a simulation that isolates the limit. {_n_q:,} questions; both models would get exactly the same
    {100 * _right.mean():.0f}% right if allowed to finish; the second needs 1.7× the tokens of the first on every
    question (section 5's ratio), with lengths spread like real thinking traces (log-normal, median 2,500):
    """), _fig, mo.md(f"""
    Identical models, as far as answers go, and the limit alone separates them: {_gap[4000]:.1f} points at 4,000
    tokens, {_gap[16000]:.1f} at 16,000, {_gap[28672]:.1f} at 28,672. The gap is widest where the limit falls among
    the traces and vanishes once it is far above nearly all of them. That makes a 28,672-token limit look safe here
    only because these traces are short (median 2,500): hard competition problems run far longer, and Titus's update
    says his unsolved ones "think all the way to the token limit". A gap between two runs under one limit, of any
    size, is partly a measurement of thinking length, and nothing in the accuracy alone says how much.

    In section 5 the looped file was the longer thinker and the limit counted against it: {_ml} of its {_m} misses
    were runs that never finished (stock's: {_sl} of {_sm}). In Titus's first test it went the other way, by his account: stock Qwen 4, cut
    off "when it hadn't finished thinking", lost points the looped model didn't. Neither run can say what either
    model would have answered with more room. The fixes are the ones his re-test used: a limit few answers reach,
    a prompt to wrap up before it, and a count of how many hit it, reported next to the accuracy.
    """)]
    mo.vstack(_out)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"Looping helps any pretrained model, because more computation per token is always better": "a",
                 "A model trained to loop can use more steps on harder inputs; a model trained as a stack mostly "
                 "can't, and a small benchmark gain needs a paired test and a control before it means anything": "b",
                 "Looping is free, because the repeated layers share their weights": "c"},
        label="**Check yourself:** which summary fits this module's measurements?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("Sections 3 and 5 say otherwise: repeating a pretrained model's layers moves it away "
                              "from what it learned, and the extra computation has to be paid for every token."),
                        kind="warn"),
        "b": mo.callout(mo.md("Right. Section 2's model extrapolates because it was trained to loop with no fixed "
                              "count; sections 3–5 retrofit models that weren't; section 6 is why one benchmark run "
                              "settles little."), kind="success"),
        "c": mo.callout(mo.md("Shared weights save memory, not computation: every pass costs that block's work again "
                              "for every token (section 3's `cost_ratio`, section 5's tokens per second)."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(61))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Geiping et al., [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
      — Huginn: how a model trained to loop is built, trained and run, and what more loops buy.
    * Zhu et al., [Scaling Latent Reasoning via Looped Language Models](https://arxiv.org/abs/2510.25741) — Ouro:
      looped models pretrained at scale, with a learned exit.
    * Jason Titus, [Looped Qwen4-35B-A3B](https://blog.tiltastech.com/projects/looped-qwen4-35b-recurrent-depth/)
      — the release that started it, with its scorecard and its d = 1 control.
    * ai-muninn, [Looped Qwen4-35B-A3B on an RTX 5090](https://ai-muninn.com/en/blog/looped-qwen4-35b-a3b-rtx5090)
      — an independent rerun, with speed, KV capacity and tool-use cases.
    * Shokou1, [Looped-Qwen4-35B-A3B-2x-q4](https://huggingface.co/Shokou1/looped-qwen4-35b) — the llama.cpp
      build, with a paired McNemar test against single-pass on GPQA Diamond.

    **Next:** this is the newest module; Module 00b's timeline places looped models among the rest.
    """)
    return


if __name__ == "__main__":
    app.run()
