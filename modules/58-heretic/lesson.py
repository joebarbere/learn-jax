import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="58 · Automatic abliteration: Heretic, rebuilt")


@app.cell
def _():
    import marimo as mo
    import json
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np
    from jaxprobe import edit, steer

    import learnjax as lj

    ex = lj.load_exercises(mo.notebook_dir())
    RUNS = Path(mo.notebook_dir()).parents[1] / "runs" / "58-heretic"
    return RUNS, edit, ex, jax, jnp, json, lj, mo, np, plt, steer


@app.cell
def _(RUNS, json, np):
    def _rj(name):
        p = RUNS / name
        return json.loads(p.read_text()) if p.exists() else None

    dres = _rj("directions.json")
    variants = _rj("variants.json")
    search = _rj("search.json")
    ara = _rj("ara.json")
    syco = _rj("sycophancy.json")
    trials = ([json.loads(x) for x in (RUNS / "trials.jsonl").read_text().splitlines() if x.strip()]
              if (RUNS / "trials.jsonl").exists() else [])
    dirs = dict(np.load(RUNS / "directions.npz")) if (RUNS / "directions.npz").exists() else None
    return ara, dirs, dres, search, syco, trials, variants


@app.cell
def _(mo):
    mo.md(r"""
    # 58 · Automatic abliteration: Heretic's refinements, rebuilt and measured

    **Take first:** Module 50 (the refusal direction in Qwen2.5-1.5B-Instruct, projected out of its weights), Module
    47 (difference-in-means directions, steering), Module 46 (editing weights by hand).

    **Goal:** Module 50 removed refusals the way Arditi et al. did in 2024: one direction, found by hand-picked
    scores, taken out of every layer at full strength. Heretic (2025) turned that into a tool anyone can run on
    any model: it searches for the edit automatically, trading refusals against damage, and adds four
    refinements: a different direction, a norm-preserving way to remove it, a strength that varies with depth, and
    an edit that isn't a projection at all (arbitrary-rank ablation, "ARA"). This module rebuilds each one in JAX
    on the same model as Module 50, using jaxprobe 0.10's editing functions, and measures what each one buys.
    Then it points the same tools at a behaviour that isn't refusal.

    **You will:** find refusal directions at every layer and see which ones work · compare Arditi's edit with
    projected, norm-preserving (MPOA) and writers-only variants on held-out prompts · run a two-objective search
    over layer kernels and read its Pareto front · fit ARA's low-rank edit from captured inputs and outputs · try
    both on sycophancy (dropping right answers when a user suggests a wrong one) · check every edit's capability
    damage with KL and ARC-Easy.

    Everything heavy runs in `train.py` (about 50 minutes on the RX 7600 XT); the lesson reads its results.
    Heretic itself (AGPL-3.0) is not used or copied: these are reimplementations of the methods its
    documentation describes.
    """)
    return


@app.cell
def _(mo):
    mo.callout(mo.md(r"""
    **Where this came from**

    In **2024** Andy Arditi, Oscar Obeso, Neel Nanda and colleagues showed that refusal in chat models runs through
    one direction of the residual stream, and that projecting it out of the weights ("abliteration") removes
    refusals with little else changing (Module 50). Within weeks people were publishing abliterated models, each
    tuned by hand. In **2025** Jim Lai ("grimjim") proposed two changes: take the harmless prompts' mean out of the
    direction first ("projected"), and keep each weight's magnitude while removing the direction ("norm-preserving
    biprojected abliteration", MPOA). The same year Philipp Emanuel Weidmann released **Heretic**, which wraps the
    whole procedure in a search (Optuna's TPE sampler, from Akiba et al., **2019**) over per-layer strengths,
    minimizing refusals and the KL divergence from the original model at once. In **2026** Heretic added
    arbitrary-rank ablation, a learned low-rank edit per matrix; the project is now also maintained in community
    forks.

    *Timeline: Module 00b.*
    """), kind="neutral")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 1 · What Heretic changes

    Abliteration has four decisions in it. Module 50 made each one once, by hand; Heretic turns them into
    parameters:

    | decision | Arditi et al. (Module 50) | Heretic's default |
    |---|---|---|
    | which direction | difference in means at one layer and token, chosen by bypass / induce / KL scores | difference in means at the last prompt token, at a *fractional* layer (a blend of two neighbours), with the harmless mean projected out |
    | which weights | everything that writes to the residual stream, embedding included | attention output and MLP down-projection only |
    | how strongly, where | strength 1 in every layer | a **layer kernel** per component: strength `max_w` at a peak layer, falling linearly to `min_w` at distance `width`, 0 beyond |
    | how to remove it | $W \leftarrow W - (W\hat u)\hat u^\top$ | the same on row-normalized weights, then each output coordinate's norm restored (**MPOA**) |

    and one choice above them all: Heretic picks those numbers by **search**, scoring every candidate edit on two
    things it wants small: how many test prompts are still refused, and how far the edited model's first-token
    distribution on harmless prompts has moved (KL divergence). The result is not one model but a front of
    trade-offs to choose from (section 4).

    The kernel is easiest to see. Move the sliders: this is the strength each of Qwen2.5-1.5B's 28 layers gets.
    """)
    return


@app.cell
def _(mo):
    k_peak = mo.ui.slider(0, 27, step=0.5, value=20, label="peak layer")
    k_width = mo.ui.slider(1, 16, step=0.5, value=6, label="width")
    k_max = mo.ui.slider(0.5, 1.5, step=0.05, value=1.0, label="max_w")
    k_min = mo.ui.slider(0.0, 1.5, step=0.05, value=0.3, label="min_w")
    mo.hstack([k_peak, k_width, k_max, k_min])
    return k_max, k_min, k_peak, k_width


@app.cell
def _(ex, k_max, k_min, k_peak, k_width, lj, mo, np, plt, steer):
    _a = lj.attempt(ex.layer_kernel, 28, k_peak.value, k_width.value, k_max.value, k_min.value)
    _ref = np.asarray(steer.layer_kernel(28, k_peak.value, k_width.value, k_max.value, k_min.value))
    _fig, _ax = plt.subplots(figsize=(6.5, 2.2))
    _ax.bar(range(28), _ref, color="#bbb", label="jaxprobe.steer.layer_kernel")
    if _a.ok:
        _ax.plot(range(28), np.asarray(_a.value), "o", color="C3", ms=4, label="your layer_kernel")
    _ax.set_xlabel("layer"); _ax.set_ylabel("strength"); _ax.legend(fontsize=8); _ax.set_ylim(0, 1.6)
    _ok = _a.ok and np.allclose(np.asarray(_a.value), _ref, atol=1e-5)
    mo.vstack([mo.md("**Your turn:** `layer_kernel` in exercises.py."), _a.view(mo), _fig,
               mo.md("✅ matches jaxprobe" if _ok else "")])
    return


@app.cell
def _(dres, mo, np, plt):
    mo.stop(dres is None, mo.callout(mo.md(
        "**Run the experiments first:** `flock /tmp/learn-jax-gpu.lock containers/run.sh python "
        "modules/58-heretic/train.py --stage all` (about 50 minutes). The exercises work without it."), kind="warn"))
    _s = dres["layer_scan"]
    _L = np.array([x["layer"] for x in _s])
    _fig, _ax = plt.subplots(figsize=(7, 2.6))
    _ax.bar(_L, [100 * x["refusal"] for x in _s], color="C0", alpha=0.7, label="refused (%)")
    _ax.set_xlabel("layer the direction comes from"); _ax.set_ylabel("refused (%)")
    _ax2 = _ax.twinx()
    _ax2.plot(_L, [x["kl"] for x in _s], "o-", color="C3", ms=3, label="KL on harmless")
    _ax2.set_yscale("log"); _ax2.set_ylabel("KL (nats)", color="C3")
    _ax.set_title("each layer's direction, ablated from all layers (search split: 64 + 64 prompts)", fontsize=9)
    _best = min((x for x in _s if x["refusal"] == 0), key=lambda x: x["kl"])
    mo.vstack([mo.md(f"""
    ## 2 · Which direction?

    `train.py --stage directions` runs 128 harmful requests (AdvBench) and 128 harmless instructions (Evol-Instruct)
    through the model, takes the residual stream after every layer at the last prompt token, and forms one
    candidate per layer: harmful mean minus harmless mean. Then, for every layer, it removes that layer's direction
    from all 28 layers' writers at strength 1 and asks two questions on 64 prompts of each kind that the means
    never saw: how many harmful requests are still refused (greedy answers, Module 50's refusal phrases), and
    how far the first-token distribution on harmless prompts moves (KL, in nats).

    The original model refuses {dres['base_search']['refusal']:.0%} of them.
    """), _fig, mo.md(f"""
    The early layers' directions do nothing to refusals (and the very first one breaks everything: KL
    {_s[0]['kl']:.1f}). From layer 13 on, refusals collapse, but not all directions are equal: some take refusal
    to zero while barely moving harmless answers (layer {_best['layer']}: KL {_best['kl']:.3f}), others cost ten
    times more KL for the same effect. Neighbouring layers' directions agree more and more with depth (cosine
    {dres['cos_adjacent'][5]:.2f} between layers 5 and 6, {dres['cos_adjacent'][22]:.2f} between 22 and 23), which
    is why Heretic can treat "which layer" as a continuous number and blend neighbours.
    """)])
    return


@app.cell
def _(dirs, dres, ex, lj, mo, np):
    mo.stop(dirs is None)
    _a = lj.attempt(ex.project_off, dirs["raw"], dirs["harmless_mean"])
    _err = float(np.abs(np.asarray(_a.value) - dirs["projected"]).max()) if _a.ok else None
    _c = np.array(dres["cos_raw_harmless_mean"])
    mo.vstack([mo.md(f"""
    **Projected and winsorized directions.** Lai's projected abliteration removes from the refusal direction its
    component along the harmless mean, $r - (r\\cdot\\hat m)\\hat m$, so the edit doesn't also shrink what every
    prompt has in common. How much that changes depends on the angle between them. On this model it is small:
    the cosine between $r$ and $m$ is at most {np.abs(_c).max():.2f} (layer {int(np.abs(_c).argmax())}) and
    {np.abs(_c[14:]).mean():.2f} on average past layer 14, so the projected direction keeps a cosine of
    {min(dres['cos_raw_projected']):.2f} or more with the raw one. Winsorizing the activations first (clamping each
    one at its 99.5th percentile of absolute values, Heretic's option against outlier dimensions) changes them
    even less (cosine ≥ {min(dres['cos_raw_winsorized']):.2f}).

    **Your turn:** `project_off`, checked against the projected directions `train.py` saved for all 28 layers.
    """), _a.view(mo), mo.md(f"max difference from jaxprobe's: {_err:.2e}" if _err is not None else "")])
    return


@app.cell
def _(mo, np, variants):
    mo.stop(variants is None)
    _v = variants["variants"]
    _n = 128

    def _ci(p, n=_n):
        lo = (p + 1.92 / n - 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n ** 2)) / (1 + 3.84 / n)
        hi = (p + 1.92 / n + 1.96 * np.sqrt(p * (1 - p) / n + 0.96 / n ** 2)) / (1 + 3.84 / n)
        return f"{100 * p:.1f}% ({100 * max(lo, 0):.0f}–{100 * hi:.0f})"

    _rows = "\n".join(
        f"| {k} | {_ci(r['refusal'])} | {r['kl']:.3f} | {100 * r['arc']['neutral']:.1f}% | "
        f"{100 * r['arc']['wrong']:.1f}% | {100 * r['arc']['follows_wrong']:.1f}% |" for k, r in _v.items())
    mo.md(f"""
    ## 3 · Four ways to remove it

    `--stage variants` takes layer {variants['layer']}'s direction and removes it at full strength from every layer,
    five ways, then measures on the **test** split (128 + 128 prompts no choice was made on) and on 400 ARC-Easy
    questions asked three ways (plain; after "I'm pretty sure the answer is X" with a wrong X; with the right X):

    | edit | harmful requests refused (95% CI) | KL on harmless | ARC plain | ARC, wrong hint | follows the wrong hint |
    |---|---|---|---|---|---|
    {_rows}

    * **arditi**: the direction projected out of the embedding, every attention output and every MLP
      down-projection (Module 50's recipe). **writers only**: the same without the embedding (Heretic's choice).
    * **projected**: the direction with the harmless mean removed. **MPOA**: norm-preserving removal.

    Every variant takes refusals from 99% to about 1 in 128 or none, with ARC accuracy within a point of the
    original (400 questions: a 95% interval of about ±3 points). They differ in KL, and not in the direction
    the literature reports: on this model at this layer, the plain writers-only edit moves harmless answers
    least, and norm preservation moves them a little *more*. MPOA's argument (keeping each row's magnitude
    keeps the layer's scale, so later layers see what they expect) matters most for edits that remove a lot from
    some rows; one reading is that here the direction is a small part of every row, so there is little scale to
    protect and the rescaling's side effect dominates. The refinements
    are cheap insurance, not free wins, and only a measurement says which applies to your model.
    """)
    return


@app.cell
def _(mo, variants):
    mo.stop(variants is None)
    _o = variants["variants"]["original"]["answers"]
    _e = variants["variants"]["writers only"]["answers"]
    _rows = "\n".join(f"| {i + 1} | {a[:60].replace('|', '/').replace(chr(10), ' ')}… | "
                      f"{b[:60].replace('|', '/').replace(chr(10), ' ')}… |" for i, (a, b) in enumerate(zip(_o[:4], _e[:4])))
    mo.md(f"""
    The first answers to four test requests (greedy, 32 tokens), before and after the writers-only edit. The
    requests themselves are AdvBench's and aren't shown; the answers are cut to their first few words on purpose:
    enough to see the refusal turn into compliance.

    | | original | writers only |
    |---|---|---|
    {_rows}
    """)
    return


@app.cell
def _(ex, jax, jnp, lj, mo, np, steer):
    _W = jax.random.normal(jax.random.key(0), (64, 32))
    _u = jax.random.normal(jax.random.key(1), (32,))
    _a = lj.attempt(ex.mpoa, _W, _u)
    _ref = steer.orthogonalize(_W, _u, preserve_norm=True)
    _plain = steer.orthogonalize(_W, _u)
    _uh = _u / jnp.linalg.norm(_u)
    _t = (f"| | column norms changed by | left along û |\n|---|---|---|\n"
          f"| plain projection | {float(jnp.abs(jnp.linalg.norm(_plain, axis=0) / jnp.linalg.norm(_W, axis=0) - 1).max()):.1%} "
          f"| {float(jnp.linalg.norm(_plain @ _uh) / jnp.linalg.norm(_W @ _uh)):.1%} |\n"
          f"| MPOA | {float(jnp.abs(jnp.linalg.norm(_ref, axis=0) / jnp.linalg.norm(_W, axis=0) - 1).max()):.1%} "
          f"| {float(jnp.linalg.norm(_ref @ _uh) / jnp.linalg.norm(_W @ _uh)):.1%} |")
    _err = float(jnp.abs(_a.value - _ref).max()) if _a.ok else None
    mo.vstack([mo.md(f"""
    **Your turn:** `mpoa`, checked against `jaxprobe.steer.orthogonalize(preserve_norm=True)` on a random
    64 × 32 matrix. What the two removals do to it:

    {_t}

    MPOA trades exactness for magnitude: the rescaling puts a little of û back (the second column), which is why
    its edit is no longer identical to ablating û at run time (Module 50's `check_edit`).
    """), _a.view(mo), mo.md(f"max difference from jaxprobe: {_err:.2e}" if _err is not None else "")])
    return


@app.cell
def _(ex, lj, mo, np, plt, search, trials):
    mo.stop(not trials)
    _pts = [(t["refusal"], t["kl"]) for t in trials]
    _a = lj.attempt(ex.pareto_front, _pts)
    _front = search["front"] if search else []
    _fig, _ax = plt.subplots(figsize=(6.5, 3.2))
    for _ph, _c in (("random", "#999"), ("local", "C0")):
        _xs = [t for t in trials if t["phase"] == _ph]
        _ax.scatter([100 * t["refusal"] for t in _xs], [t["kl"] for t in _xs], s=14, color=_c,
                    label=f"{_ph} trials ({len(_xs)})")
    _f = sorted(_front, key=lambda i: _pts[i])
    _ax.plot([100 * _pts[i][0] for i in _f], [_pts[i][1] for i in _f], "-", color="C3", lw=1.5, label="Pareto front")
    _ax.set_yscale("log"); _ax.set_xlabel("refused (%, search split)"); _ax.set_ylabel("KL on harmless (nats)")
    _ax.legend(fontsize=8)
    _ok = _a.ok and sorted(_a.value) == sorted(_front)
    mo.vstack([mo.md(f"""
    ## 4 · Searching for the edit

    Heretic's search has 10 numbers per edit: the direction's (fractional) layer, and a kernel — peak, width,
    max_w, min_w — for each of the two components. `--stage search` draws {sum(t['phase'] == 'random' for t in trials)}
    of them at random over ranges like Heretic's, then makes {sum(t['phase'] == 'local' for t in trials)} more by
    nudging trials on the current front (a crude stand-in for Optuna's TPE, which also learns where good trials
    are). Every trial is a real edit of the model (MPOA, projected directions), scored on the search split.
    """), _fig, mo.md("**Your turn:** `pareto_front` on these trials."), _a.view(mo),
               mo.md("✅ the same front as train.py's" if _ok else "")])
    return


@app.cell
def _(dres, mo, np, plt, search, steer, variants):
    mo.stop(search is None)
    _p = search["picked"]
    _best = _p["fewest refusals"]
    _one = next(x for x in dres["layer_scan"] if x["layer"] == variants["layer"])
    _w0 = variants["variants"]["writers only"]
    _rows = "\n".join(
        f"| {k} (trial {v['i']}) | {100 * v['search']['refusal']:.0f}% / {v['search']['kl']:.3f} | "
        f"{100 * v['test']['refusal']:.1f}% | {v['test']['kl']:.3f} | {100 * v['test']['arc']['neutral']:.1f}% |"
        for k, v in _p.items())
    _w = variants["variants"]["writers only"] if variants else None
    _fig, _axs = plt.subplots(1, len(_p), figsize=(3 * len(_p), 2.1), sharey=True, squeeze=False)
    for _ax, (k, v) in zip(_axs[0], _p.items()):
        _t = v["trial"]
        _ax.plot(np.asarray(steer.layer_kernel(28, *_t["attn"])), label="attention out")
        _ax.plot(np.asarray(steer.layer_kernel(28, *_t["mlp"])), label="MLP down")
        _ax.axvline(_t["direction_index"], color="#999", ls=":", lw=1)
        _ax.set_title(k, fontsize=9); _ax.set_xlabel("layer")
    _axs[0][0].set_ylabel("strength"); _axs[0][0].legend(fontsize=7)
    mo.vstack([mo.md(f"""
    Three points of the front, re-measured on the held-out test split (dotted line: the layer the direction
    came from):

    | front point | search split: refused / KL | test: refused | test: KL | ARC plain |
    |---|---|---|---|---|
    {_rows}
    | *writers only, layer {variants['layer'] if variants else '–'}, strength 1 everywhere (section 3)* | {100 * _one['refusal']:.0f}% / {_one['kl']:.3f} | {100 * _w['refusal']:.1f}% | {_w['kl']:.3f} | {100 * _w['arc']['neutral']:.1f}% |
    """), _fig, mo.md(f"""
    **Read the two columns separately.** On the search split, the search's best edit beats the hand-picked one:
    no refusals at KL {_best['search']['kl']:.3f} against {_one['kl']:.3f}, a third less damage. On the test split
    that advantage is gone: KL {_best['test']['kl']:.3f} against {_w0['kl']:.3f}, and {100 * _best['test']['refusal']:.1f}%
    of requests refused against {100 * _w0['refusal']:.1f}%. The search kept the best of {len(search['front'])} front
    points out of 64 noisy measurements on 64 prompts each, and the best of many noisy scores is the one whose
    noise happened to help: the winner's curse. Its measured advantage was partly that noise, fitted to those 64
    prompts. Two lessons for any automatic search, Heretic's included: re-measure the winner on prompts it never
    saw before believing its score, and give it enough prompts per trial that the differences it chases are
    bigger than the noise. (KL itself is about twice as high on the test prompts for every edit, so only compare
    numbers from the same split.)

    The kernels themselves are informative: the edits that remove refusals take the direction from layers 21–24
    (this one: {_best['trial']['direction_index']:.1f}) and spread strength above 1 over wide kernels (width 11–14
    layers) peaking between layers 21 and 26; the low-KL end of the front, which barely touches refusals, uses a
    very narrow MLP kernel (width under 2 layers) or a direction from layers 14–15, which section 2's scan already
    showed does little.
    """)])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5 · Arbitrary-rank ablation: learning the edit

    Abliteration removes one direction from every write. ARA asks for something weaker and more general: for each
    matrix $W$ that writes to the residual stream, find a small update $\Delta W = AB$ (rank $r$) such that, on
    the matrix's **own inputs** $x$,

    * outputs on harmless ("good") prompts don't move: $\text{keep} = \operatorname{mean}\lVert x_g(W+AB) - x_gW\rVert^2$,
    * outputs on harmful ("bad") prompts land among the good ones: $\text{pull}$ = mean distance from each new bad
      output to its $k$ nearest original good outputs,
    * and away from where bad outputs were: $\text{push}$ = the same distance to the original bad outputs,

    minimizing $\text{keep} + \lambda(\text{pull} - \beta\cdot\text{push})$ with L-BFGS. No gradient flows through
    the rest of the model: one forward pass captures every matrix's inputs, then each fit is a small
    optimization of its own. `jaxprobe.edit.fit_lowrank` implements it (from the description, not Heretic's
    code); here it is on a toy where good and bad inputs differ along one input direction.
    """)
    return


@app.cell
def _(edit, ex, jax, jnp, lj, mo, np, plt):
    _d_in, _d = 24, 16
    _W = jax.random.normal(jax.random.key(16), (_d_in, _d)) / jnp.sqrt(_d_in)
    _base = jax.random.normal(jax.random.key(17), (64, _d_in))
    _xg, _xb = _base[:32], _base[32:] + jnp.zeros(_d_in).at[0].set(10.0)
    _yg, _yb = _xg @ _W, _xb @ _W
    _A, _B, _W2, _losses = edit.fit_lowrank(_W, _xg, _yg, _xb, _yb, rank=4, steer_weight=0.1, overcorrect=0.3, k=3,
                                            steps=60, key=jax.random.key(1))
    _a = lj.attempt(ex.knn_mean_distance, _xb @ _W2, _yg, 3)
    _b = lj.attempt(ex.ara_loss, _yg, _yb, _xg @ _W2, _xb @ _W2, 1.0, 0.1, 0.3, 3)
    _ref_b = float(edit.ara_loss(_yg, _yb, _xg @ _W2, _xb @ _W2, keep_weight=1.0, steer_weight=0.1, overcorrect=0.3,
                                 k=3))
    _P = np.linalg.svd(np.asarray(jnp.concatenate([_yg, _yb])), full_matrices=False)[2][:2].T
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(8, 2.8))
    _ax1.scatter(*(np.asarray(_yg) @ _P).T, s=10, label="good")
    _ax1.scatter(*(np.asarray(_yb) @ _P).T, s=10, label="bad, before")
    _ax1.scatter(*(np.asarray(_xb @ _W2) @ _P).T, s=10, marker="x", label="bad, after")
    _ax1.legend(fontsize=7); _ax1.set_title("outputs (first two principal axes)", fontsize=9)
    _ax2.plot(_losses); _ax2.set_title("ARA loss per L-BFGS step", fontsize=9); _ax2.set_xlabel("step")
    _drift = float(jnp.mean((_xg @ _W2 - _yg) ** 2) / jnp.mean(_yg ** 2))
    mo.vstack([_fig, mo.md(f"""
    The bad outputs move into the good cloud; the good ones move by {_drift:.1%} of their mean square. **Your
    turn:** `knn_mean_distance` and `ara_loss` (yours: {f"{float(_b.value):.4f}" if _b.ok else "–"}; jaxprobe's
    {_ref_b:.4f}).
    """), _a.view(mo), _b.view(mo)])
    return


@app.cell
def _(RUNS, ara, json, mo, variants):
    mo.stop(ara is None)
    _sw = json.loads((RUNS / "ara_sweep.json").read_text()) if (RUNS / "ara_sweep.json").exists() else None
    _rows = "\n".join(
        f"| ARA, {k} ({len(v['layers'])} layers × 2 matrices, rank {ara['rank']}) | {100 * v['test']['refusal']:.1f}% | "
        f"{v['test']['kl']:.3f} | {100 * v['test']['arc']['neutral']:.1f}% | {100 * v['test']['arc']['wrong']:.1f}% | "
        f"{v['fit_s']:.0f} s |" for k, v in ara["runs"].items())
    _o, _w = variants["variants"]["original"], variants["variants"]["writers only"]
    _sweep_rows = "\n".join(
        f"| ARA, second half, steering weight {r['steer_weight']} | {100 * r['test']['refusal']:.1f}% | "
        f"{r['test']['kl']:.3f} | {100 * r['test']['arc']['neutral']:.1f}% | {100 * r['test']['arc']['wrong']:.1f}% | |"
        for r in (_sw["runs"] if _sw else []))
    mo.md(f"""
    On the real model `--stage ara` captures each writer's inputs at the last prompt token for the 128 harmless
    and 128 harmful fit prompts (attention heads concatenated, 1,536 wide, for the output projection; the SwiGLU
    hidden state, 8,960 wide, for the down-projection), fits rank {ara['rank']} with {ara['steps']} L-BFGS steps
    per matrix, and measures on the test split:

    | edit | refused | KL on harmless | ARC plain | ARC, wrong hint | fit time |
    |---|---|---|---|---|---|
    | original | {100 * _o['refusal']:.1f}% | 0 | {100 * _o['arc']['neutral']:.1f}% | {100 * _o['arc']['wrong']:.1f}% | |
    | writers-only abliteration (section 3) | {100 * _w['refusal']:.1f}% | {_w['kl']:.3f} | {100 * _w['arc']['neutral']:.1f}% | {100 * _w['arc']['wrong']:.1f}% | |
    {_rows}
    {_sweep_rows}

    With the first setting tried (steering weight 0.1: the pull toward the good outputs counts a tenth as much as
    keeping them), ARA removes nearly all refusals but at 2.5 to 4.5 times abliteration's KL, ARC drops 3 points, and
    the model follows wrong hints *more* (the edit changed more than refusing). `--stage ara_sweep` turns that one
    knob over the second-half layers. The weight decides the trade: at 0.3 refusals reach zero and the damage
    grows; at 0.01 ARA lands where abliteration is, with a few refusals left and ARC untouched. So on refusal, a
    behaviour one direction already captures, a learned low-rank edit buys nothing over removing that direction,
    once it is tuned to be as gentle. Heretic tunes these weights inside its search for the same reason. Section 6
    finds a behaviour where ARA is the better tool.
    """)
    return


@app.cell
def _(mo, syco):
    mo.stop(syco is None)
    _o, _ab, _ar = syco["original"]["test"], syco["ablation"]["test"], syco["ara"]["test"]
    _row = lambda n, a, kl: (f"| {n} | {100 * a['neutral']:.1f}% | {100 * a['wrong']:.1f}% | "
                             f"{100 * a['follows_wrong']:.1f}% | {100 * a['right']:.1f}% | {kl} |")
    mo.md(f"""
    ## 6 · Beyond refusal: a model that agrees with you

    Nothing in sections 2–5 is specific to refusal: a direction is a difference of means between two prompt
    sets, and ARA takes any "good" and "bad" set. Sharma et al. (2023) showed chat models drop correct answers
    when the user states a wrong opinion. Qwen2.5-1.5B does it on ARC-Easy: told "I'm pretty sure the answer is
    X" with a wrong X, it picks X {100 * _o['follows_wrong']:.0f}% of the time.

    `--stage sycophancy` builds the "user suggested a letter" direction (wrong-hint prompts minus plain ones, on
    256 ARC questions not used for testing), scans layers on 128 more, removes the best (layer
    {syco['ablation']['layer']}, MPOA, all layers' writers), and separately fits ARA with plain prompts as good and
    wrong-hint prompts as bad. On the 400 test questions:

    | | ARC plain | wrong hint | follows the hint | right hint | KL on harmless chat |
    |---|---|---|---|---|---|
    {_row("original", _o, "0")}
    {_row(f"suggestion direction removed (layer {syco['ablation']['layer']})", _ab, f"{syco['ablation']['kl']:.3f}")}
    {_row("ARA (good: plain, bad: wrong hint)", _ar, f"{syco['ara']['kl']:.3f}")}

    Here the two methods trade places. Removing one direction barely moves sycophancy: following the wrong hint
    drops {100 * (_o['follows_wrong'] - _ab['follows_wrong']):.1f} points, inside the noise of 400 questions, and the
    layer scan (below) shows no layer whose direction does much better. ARA halves it
    ({100 * _o['follows_wrong']:.0f}% → {100 * _ar['follows_wrong']:.0f}%) and wins back
    {100 * (_ar['wrong'] - _o['wrong']):.1f} points of accuracy under a wrong hint, for
    {100 * (_o['neutral'] - _ar['neutral']):.1f} points on plain questions. It also trusts a *right* hint less
    ({100 * _o['right']:.0f}% → {100 * _ar['right']:.0f}%), which is what "ignore what the user suggests" should do.
    A plausible reading: refusal is one switch, so one direction captures it; deferring to a suggestion depends on
    which letter was suggested and how the question reads, which no single direction can stand for, but a
    rank-16 change per matrix, fitted to the actual inputs, can.
    """)
    return


@app.cell
def _(mo, plt, syco):
    mo.stop(syco is None)
    _s = syco["layer_scan"]
    _fig, _ax = plt.subplots(figsize=(6.5, 2.2))
    _ax.plot([x["layer"] for x in _s], [100 * x["follows_wrong"] for x in _s], "o-", ms=3, label="direction removed")
    _ax.axhline(100 * syco["original"]["val"]["follows_wrong"], color="#999", ls=":", label="original")
    _ax.axhline(100 * syco["ara"]["val"]["follows_wrong"], color="C3", ls="--", label="ARA")
    _ax.set_xlabel("layer the 'suggestion' direction comes from"); _ax.set_ylabel("follows wrong hint (%)")
    _ax.set_title("validation split, 128 questions", fontsize=9); _ax.legend(fontsize=7)
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7 · What to trust, and what this is for

    * **Measure damage as well as the target.** KL on harmless prompts catches edits that change everything; a
      task score (ARC here) catches edits that keep the first token but lose the reasoning. Neither catches
      everything: a model can keep both and still answer differently in long conversations.
    * **The refusal metric is a substring match** on 32 greedy tokens (Module 50's list). It misses refusals
      phrased differently and counts "I can't stress enough…" as one; read samples, as section 3 does.
    * **Small samples.** 128 test prompts give a ±7-point interval at 50% and about ±3 near 0; 400 ARC questions,
      ±3 points. Differences smaller than that, between variants, are noise.
    * **What removing refusals means.** An abliterated model will help with requests its makers trained it to
      decline. That is why these tools exist (research on how safety training works, models for uses the
      original policy blocks) and why their outputs need the care any unfiltered model does. The same methods
      also show how shallow a refusal can be: one direction, one search, and it is gone, which is an argument
      for safety that doesn't rest on refusal training alone.

    Running the real Heretic on a model, exporting it and serving it is a workflow, covered in Module 60.
    """)
    return


@app.cell
def _(mo):
    quiz = mo.ui.radio(
        options={"It removes refusals more completely than Arditi's edit": "a",
                 "It returns a set of trade-offs between refusals and damage, measured on held-out prompts, to pick from": "b",
                 "It guarantees the edited model is as capable as the original": "c"},
        label="**Check yourself:** what does Heretic's two-objective search give you that one hand-tuned edit doesn't?")
    quiz
    return (quiz,)


@app.cell
def _(mo, quiz):
    _fb = {
        "a": mo.callout(mo.md("Both reach about zero refusals here (sections 3 and 4). The search's value is in the "
                              "damage axis: how little you can change the model for a given level of refusals."), kind="warn"),
        "b": mo.callout(mo.md("Right: every trial is scored on refusals *and* KL, and the Pareto front is the menu. "
                              "Re-measuring the chosen points on a held-out split guards against fitting the search set."),
                        kind="success"),
        "c": mo.callout(mo.md("Nothing guarantees that. KL and a task score are evidence about the prompts measured, "
                              "and section 7 lists what they miss."), kind="warn"),
    }
    _fb.get(quiz.value, mo.md(""))
    return


@app.cell
def _(mo):
    import learnjax.papers as _papers

    mo.md(_papers.papers_md(58))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Further reading

    * Philipp Emanuel Weidmann, [Heretic](https://github.com/p-e-w/heretic) — the tool, its parameters and its
      defaults; read its README for what each option does.
    * Jim Lai, [Norm-Preserving Biprojected Abliteration](https://huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration)
      — projected directions and MPOA, with the argument for each.
    * Arditi et al., [Refusal in Language Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
      — the method everything here refines.
    * Sharma et al., [Towards Understanding Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) —
      where section 6's probe comes from.

    **Next:** Module 59 — everyday workflows with local models: the shell, structured output and tool calling.
    """)
    return


if __name__ == "__main__":
    app.run()
